"""Build and run the companion study locally. No training or downloads."""
import os
import sys
import asyncio
import ast
import argparse
import hashlib
from pathlib import Path
import re
import tempfile
from base64 import b64decode
from io import BytesIO

sys.dont_write_bytecode = True
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
from PIL import Image
import nbformat as nb
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
SCRIPTS = ("prepare.py", "train.py", "eval_field.py","duplicates.py","resolve.py")
DATA = ("out/groups.npz", "out/history.json", "out/meta.json", "out/results.npz")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def compose():
    raw = (ROOT / "analysis.py").read_text(encoding="utf-8")
    cells = []
    for chunk in raw.split("# %% ")[1:]:
        kind, body = chunk.strip().split("\n", 1)
        if kind == "markdown":
            text = ast.literal_eval(body).strip()
            for src in SCRIPTS:
                token = "{{" + src + "}}"
                if token in text:
                    code = (ROOT / src).read_text(encoding="utf-8").strip()
                    if re.search(r"(?:hf_[\w]{20,}|gh[pousr]_\w{20,}|sk-[\w-]{24,}|-----BEGIN .*PRIVATE KEY)", code):
                        raise ValueError("Review source for credentials before embedding")
                    fence = chr(96)*3
                    text = text.replace(token, fence+"python\n"+code+"\n"+fence)
            cell = nb.v4.new_markdown_cell(text)
        elif kind == "code":
            compile(body, "analysis.py", "exec")
            cell = nb.v4.new_code_cell(body)
        else:
            raise ValueError(kind)
        cell.id = f"crop-{len(cells):03}"
        cells.append(cell)
    doc = nb.v4.new_notebook(cells=cells)
    doc.metadata.kernelspec = dict(name="python3", language="python", display_name="Python 3")
    return doc


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--early",action="store_true",help="Use .local/early for the preliminary two-source study")
    args = parser.parse_args()
    data = [f.replace("out/",".local/early/") for f in DATA] if args.early else DATA
    missing = [f for f in (*SCRIPTS, *data) if not Path(f).is_file()]
    if missing:
        raise SystemExit("Missing local inputs: " + ", ".join(missing))
    initial = {name: sha(Path(name)) for name in (*SCRIPTS, *data)}
    doc = compose()
    if args.early:
        for cell in doc.cells:
            cell.source = cell.source.replace('out = Path("out")','out = Path(".local/early")')
            cell.source = cell.source.replace('](out/','](.local/early/')
            cell.source = cell.source.replace("python -B build_analysis.py**","python -B build_analysis.py --early**")
        doc.cells[0].source = doc.cells[0].source.replace("\n\n",
            "\n\n**Preliminary execution · PlantVillage and PlantDoc only. Mbeya results are pending.**\n\n",1)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        for k in ("JUPYTER_RUNTIME_DIR", "IPYTHONDIR", "MPLCONFIGDIR", "JUPYTER_CONFIG_DIR",
                  "TMPDIR", "TEMP", "TMP"):
            os.environ[k] = tmp
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[k] = "1"
        os.environ.update(PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
        client = NotebookClient(doc, timeout=180, kernel_name="python3", record_timing=False,
                                shutdown_kernel="immediate")
        client.km = client.create_kernel_manager()
        client.km.kernel_spec.argv[0] = sys.executable
        asyncio.run(client.async_execute(cwd=str(ROOT), env=os.environ.copy()))
        nb.validate(doc)
        code = [c for c in doc.cells if c.cell_type=="code"]
        assert [c.execution_count for c in code]==list(range(1,len(code)+1))
        figs = []
        for c in code:
            for o in c.outputs:
                if o.output_type=="error":
                    raise RuntimeError(o.ename)
                if o.get("name")=="stderr":
                    print(o.text, file=sys.stderr)
                if "image/png" in o.get("data",{}):
                    png = b64decode(o.data["image/png"])
                    with Image.open(BytesIO(png)) as im:
                        assert min(im.size)>180
                        im.verify()
                    figs.append(hashlib.sha256(png).hexdigest())
        assert len(set(figs))>=9, len(figs)
        for name,digest in initial.items():
            if sha(Path(name))!=digest:
                raise RuntimeError("An input changed during execution: "+name)
        candidate = Path(tmp)/"analysis.ipynb"
        nb.write(doc, candidate)
        nb.validate(nb.read(candidate, as_version=4))
        candidate.replace(ROOT/"analysis.ipynb")
        print(f"Verified {len(code)} executed cells, {len(figs)} PNGs and stable input digests.")
        for o in code[-1].outputs:
            if o.get("name")=="stdout":
                print(o.text)

if __name__=="__main__":
    main()
