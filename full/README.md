# Crop and disease recognition with CNNs

*Computer Vision*

I compared an eight-convolution network with a fine-tuned ResNet18 on 38 [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage/tree/9e97599868962bd0079b8db4b7f1efa9185fa1e7) labels.

![Share of exact predictions, wrong conditions and wrong crops](../crop-errors.png)

ResNet18 accuracy fell from 99.13% on PlantVillage to 11.64% on PlantDoc. In Mbeya it got 0.04% right across all 38 labels. When I limited the choices to three potato labels, it got 79.47% right.

[Open notebook](analysis.ipynb) · [Run locally](../METHODS.md#cnn-analysis) · [Potato leaf study](../study.ipynb)
