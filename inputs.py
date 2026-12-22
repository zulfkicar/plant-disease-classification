"""Read fixed public metadata, pilot scores and optional local inputs. No downloads."""
import csv
from hashlib import sha256
from io import BytesIO, StringIO
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np

DIGEST = {
    "extended.csv": "c2c1c8a21240c4973cdc20b48fa164d595a992d0159ea2b3e2fe99f0f5f2b416",
    "sources.csv": "016c01735d1a6caec75bc3515a4be90fff2a20d33580b44754b0c8517228fcad",
    "rgb.csv": "c8e86aa7978b57646eedc534d900c44892ac4b2d5d1a71ab6364f7d9fd3af8d5",
    "squeezenet.csv": "7b5f100ec96c7f834ddc1d7984533d3f1018f781b9c6ee286545077c57ab5d1c",
}
MODEL = "1eeff551a67ae8d565ca33b572fc4b66e3ef357b0eb2863bb9ff47a918cc4088"


def checked_csv(name):
    data = Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != DIGEST[name]:
        raise ValueError(f"Unexpected contents of {name}")
    return list(csv.DictReader(StringIO(data.decode("utf-8"))))


def replay(field):
    """Align both models to the manifest, independently of export order."""
    truth = {Path(r["file"]).stem: r["label"].lower() for r in field}
    if len(truth) != len(field):
        raise ValueError("Repeated case ID")
    scores = {}
    for model in ("RGB", "SqueezeNet"):
        rows = checked_csv(model.lower() + ".csv")
        by_key = {(r["id"], r["view"]): r for r in rows}
        if len(by_key) != len(rows) or len(rows) != 2 * len(field):
            raise ValueError("Repeated or missing rows")
        for view, token in (("Field", "clean"), ("Warm", "shifted")):
            ordered = [by_key[key, token] for key in truth]
            if any(r["truth"] != truth[r["id"]] for r in ordered):
                raise ValueError("Reference mismatch")
            p = np.array([[float(r["p_healthy"]), float(r["p_early_blight"])] for r in ordered])
            if not ((0 <= p) & (p <= 1)).all() or not np.allclose(p.sum(1), 1, rtol=0, atol=1e-12):
                raise ValueError("Invalid probabilities")
            scores[model, view] = p
    return scores


def extended(train, field, models, views, fold):
    """Bind validation rows to folds and each field block to manifest order."""
    rows = checked_csv("extended.csv")
    n = len(train)
    for i, (record, source) in enumerate(zip(rows, train + field*len(views), strict=True)):
        expected = (Path(source["file"]).stem, source["label"].lower(),
                    "OOF" if i < n else views[(i-n)//len(field)],
                    str(fold[i]+1) if i < n else "")
        if tuple(record[k] for k in ("id", "truth", "view", "fold")) != expected:
            raise ValueError(f"Incorrect score alignment at row {i}")
    return {m: np.array([float(r[m]) for r in rows]) for m in models}


def fingerprints(rgb):
    """63 non-DC coefficients per orientation, median threshold, eight symmetries."""
    from PIL import Image
    from scipy.fft import dctn

    gray = np.asarray(rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS))
    for side in (gray, gray[:, ::-1]):
        for k in range(4):
            ac = dctn(np.rot90(side, k), norm="ortho", workers=1)[:8, :8].ravel()[1:]
            yield int.from_bytes(np.packbits(ac > np.median(ac)), "big")


def crops(root, rows, *, audit=False):
    """Read from flat JPEG cache or original ZIPs. Refuse changes to the fixed sample."""
    from contextlib import ExitStack
    from PIL import Image, ImageOps

    codes, pixels, batch = [], set(), []
    previews, dimensions, stretch = [], [], []
    archives = {}
    with ExitStack() as stack:
        for row in rows:
            path = root / row["file"]
            if path.is_file():
                data = path.read_bytes()
            else:
                name = "data.zip" if row["collection"] == "PlantVillage" else row["member"].split("/")[0] + ".zip"
                if name not in archives:
                    archives[name] = stack.enter_context(ZipFile(root / name))
                with archives[name].open(row["member"]) as member:
                    data = member.read(1_000_001)
            if sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Wrong JPEG for {path.name}")
            with Image.open(BytesIO(data)) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                pixels.add(sha256(rgb.tobytes()).digest())
                codes.append(list(fingerprints(rgb)))
                crop = ImageOps.fit(rgb, (224, 224), method=Image.Resampling.BILINEAR)
                batch.append(np.asarray(crop, dtype=np.float32) / 255)
                if audit:
                    dimensions.append(rgb.size)
                    if row["collection"] == "Mbeya":
                        stretch.append(np.asarray(rgb.resize((224,224), Image.Resampling.BILINEAR),
                                                  dtype=np.float32) / 255)
                    rgb.thumbnail((380, 380))
                    previews.append(np.array(rgb))
    closest = min((a[0] ^ h).bit_count() for a, b in combinations(codes, 2) for h in b)
    if len(pixels) != len(rows) or closest <= 6:
        raise ValueError("Possible duplicate. Review grouping before fitting.")
    print(f"{len(rows)} JPEGs verified. Minimum perceptual distance = {closest} bits.")
    if audit:
        return np.stack(batch), previews, np.array(dimensions), np.stack(stretch)
    return np.stack(batch)


def frozen(root, images):
    """One crop per forward pass. Only load the pinned network."""
    import onnxruntime as ort

    path = root / "squeezenet.onnx"
    if not path.exists():
        path = root / "squeezenet1.1-7.onnx"
    data = path.read_bytes()
    if sha256(data).hexdigest() != MODEL:
        raise ValueError("Wrong SqueezeNet weights")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    net = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
    vectors = []
    for im in images:
        x = (im - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        tensor = x.transpose(2, 0, 1)[None].astype("float32")
        vectors.append(net.run(None, {"data": tensor})[0].ravel())
    return np.stack(vectors)
