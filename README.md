# Can a leaf classifier work outside the lab?

**Group Project · AI-319 Computer Vision**

**Members:** Muhammad Zulfiqar Ali, Hamza Hasan Ellahie, Muhammad Musa

A leaf photographed against a plain background looks different from one surrounded by soil, shadows and other leaves. We tested whether classifiers trained on isolated leaves could identify both the crop and its condition in field photos. When they failed, we checked whether they had mistaken the crop or the disease.

ResNet-18 got both the crop and the condition right in **99.13%** of [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) test photos but only **0.04%** of potato field photos from Mbeya. It called just 14 of 37,905 field photos potato.

![Six potato field photos misclassified by both models. ResNet-18 called three squash and three strawberry.](mbeya-predictions.png)

Six selected errors. The dataset label appears above each photo. Below it are predictions from the CNN trained from scratch (S) and ResNet-18 (R). [Mbeya photos: Laizer et al., CC BY 4.0](CREDITS.md).

## Quick start

If the notebook preview stalls, download the repository and run these commands to view the saved figures in your browser without training either model:

```sh
python -m pip install nbconvert
python -m nbconvert --to html --embed-images full/analysis.ipynb study.ipynb
```

Open `full/analysis.html` or `study.html`.

Open the [CNN analysis](full/analysis.ipynb) or the [potato study](study.ipynb) to see the saved results. To check the potato scores and rebuild the CNN notebook, run these commands from the project root in a Python 3.13 virtual environment:

```sh
python -m pip install -r requirements.txt
python -B run.py
python -B full/build_analysis.py
```

Both scripts use local data and saved predictions. Neither trains a model. [Methods](METHODS.md) · [Data and model credits](CREDITS.md)

## Two ways to classify a leaf

Most PlantVillage photos show a single leaf against a plain background. We split 54,305 colour images across 14 crops, keeping photos of the same known leaf together and checking for duplicates across splits. Each of the 38 labels names both a crop and a condition.

```mermaid
flowchart LR
    I["128 × 128 RGB"] --> A["4 convolution blocks<br/>32 → 64 → 128 → 192 channels"]
    A --> P["Global average pool<br/>Dropout 0.2"]
    P --> S["38 scores"]
    I --> B["ResNet-18<br/>ImageNet weights"]
    B --> F["Fine-tuned backbone<br/>New linear layer"]
    F --> T["38 scores"]
```

We trained the first CNN from scratch and fine-tuned [ResNet-18](https://openaccess.thecvf.com/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf). Both had eight epochs. We chose each checkpoint by average recall across classes on PlantVillage validation photos.

![Correct predictions, wrong conditions and wrong crops by collection](crop-errors.png)

| Top choice among 38 labels | Scratch CNN | ResNet-18 |
|---|---:|---:|
| PlantVillage test | 96.70% | 99.13% |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset), web photos | 8.97% | 11.64% |
| [Mbeya](https://zenodo.org/records/8286529), potato fields | 0.41% | 0.04% |

What if we already know the crop? After seeing the errors, we restricted the same ResNet-18 scores to three potato labels: healthy, early blight and late blight. Accuracy on Mbeya rose to **79.47%**. Always choosing the most common label would score 50.85%.

We’d already inspected 32 Mbeya photos in the potato study. The reference labels are dataset annotations, not independently confirmed diagnoses.

