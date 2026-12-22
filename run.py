"""Execute in a fresh kernel using this interpreter. Default: check without writing."""
import argparse
import asyncio
import os
from pathlib import Path
import sys
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--inputs", type=Path, help="Refit from local images and ONNX weights")
parser.add_argument("--save", action="store_true", help="Replace notebook after successful checks")
args = parser.parse_args()
if args.save and not args.inputs:
    parser.error("Saving requires --inputs to preserve the photo panels")
root = Path(__file__).resolve().parent
path = root / "study.ipynb"
nb = nbformat.read(path, as_version=4)
for cell in nb.cells:
    if cell.cell_type == "code":
        cell.outputs = []
        cell.execution_count = None
        cell.metadata = {}
with TemporaryDirectory(dir=root) as temp:
    env = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    for key in ("MPLCONFIGDIR", "IPYTHONDIR", "JUPYTER_CONFIG_DIR", "JUPYTER_RUNTIME_DIR", "TMPDIR", "TEMP", "TMP"):
        env[key] = temp
    # Kernel discovery runs in the parent before the child receives env.
    for key in ("IPYTHONDIR", "JUPYTER_CONFIG_DIR", "JUPYTER_RUNTIME_DIR"):
        os.environ[key] = temp
    env.update(PYTHONDONTWRITEBYTECODE="1", CROP_INPUTS=str(args.inputs.resolve()) if args.inputs else "")
    client = NotebookClient(nb, timeout=120, kernel_name="python3", record_timing=False,
                            shutdown_kernel="immediate")
    client.km = client.create_kernel_manager()
    client.km.kernel_spec.argv[0] = sys.executable
    asyncio.run(client.async_execute(cwd=str(root), env=env))
nbformat.validate(nb)
cells = [c for c in nb.cells if c.cell_type == "code"]
assert [c.execution_count for c in cells] == list(range(1, len(cells)+1))
outputs = [o for c in cells for o in c.outputs]
figures = [o.data["image/png"] for o in outputs if "image/png" in o.get("data", {})]
assert len(figures) == len(set(figures)) == (15 if args.inputs else 6 + (root/"potatoes.npz").exists())
if not args.inputs and (root/"potatoes.npz").exists():
    original = nbformat.read(path, as_version=4)
    for current, previous in zip(nb.cells, original.cells, strict=True):
        for output in current.get("outputs", []):
            if "image/png" in output.get("data", {}):
                assert output in previous.outputs, current.id
assert len(cells) == 24
from base64 import b64decode
from io import BytesIO
from PIL import Image
for png in figures:
    with Image.open(BytesIO(b64decode(png))) as im:
        assert im.width >= 700 and im.height >= 320
        im.verify()
for output in outputs:
    if output.output_type == "stream":
        print(output.text.rstrip())
if args.save:
    nbformat.write(nb, path)
print(f"Verified {len(cells)} cells and {len(figures)} distinct embedded figures.")
