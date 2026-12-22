# Crop disease classification

## Replay the illustrated release

Both notebooks open with saved outputs. In the extracted release, use Python 3.13 and the included requirements.txt. From the root, run:

```sh
python -m pip install -r requirements.txt
python -B run.py
python -B full/build_analysis.py
```

Neither replay trains or downloads anything. Leave CROP_INPUTS unset. The first checks saved potato scores and regenerates seven figures, including the field decisions from potatoes.npz (80 RGB center crops in manifest collection order, without camera metadata). Other photographic and masked-model outputs remain embedded from the original run. The second replaces the CNN notebook. Its photos.npz holds 539 RGB inputs indexed into results.npz. Each is checked against a pixel digest. File, leaf and component names use ordered codes. The clear PlantDoc subset overlaps the full set. dropped.json predates the final conflict screen.

## CNN analysis

For a separate original export, put `groups.npz`, `history.json`, `meta.json` and `results.npz` (with embedded images) in `full/out/`. Run from the project root:

```sh
cd full
python -m pip install numpy scipy matplotlib Pillow ipython ipykernel nbformat nbclient
python -B build_analysis.py
```

This updates [analysis.ipynb](full/analysis.ipynb). To check both checkpoints against the saved photographs, install PyTorch and torchvision and run `python verify_weights.py` beside the two .pt files.

### Train from scratch

We used a Tesla T4 with PyTorch, torchvision, OpenCV, scikit-learn, NumPy and requests. Run these scripts in order as cells in one GPU notebook so they share variables:

1. `fetch.py`, `prepare.py` — download the images and group them by leaf ID and image hash.
2. `train.py` — train for eight epochs and keep the checkpoint with the highest validation macro recall.
3. `mbeya.py`, `eval_field.py`, `before_screen.py` — score the three collections.
4. `duplicates.py`, `resolve.py` — remove identical images with conflicting labels.
5. `bundle.py` — export the results. Extract the ZIP in `full/`.

## Potato leaf study

From the project root, run the analysis on the included scores:

```sh
python -m pip install numpy matplotlib Pillow nbformat nbclient ipykernel
python -B run.py
```

Optional refit only (trains classifiers): put the 80 JPEGs named in [sources.csv](sources.csv) and `squeezenet1.1-7.onnx` in one folder.

```sh
python -m pip install scipy scikit-learn onnxruntime
python -B run.py --inputs /path/to/images
```

[Datasets and model weights](CREDITS.md)
