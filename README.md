# Melanoma Skin Lesion Classification

A PyTorch benchmark of nine CNN models that classify skin lesion images as **Benign** or **Malignant**.

> **Research prototype only.** This is not a medical device and must not be used for diagnosis.

## Models

- EfficientNet-B0, with and without CBAM attention
- ResNet50, with and without CBAM
- DenseNet121, with and without CBAM
- InceptionV3, with and without CBAM
- ConvNeXt-Tiny

All start from ImageNet-pretrained weights.

## Dataset

[`bhaveshmittal/melanoma-cancer-dataset`](https://www.kaggle.com/datasets/bhaveshmittal/melanoma-cancer-dataset) on Kaggle, downloaded by the notebook with `kagglehub`.

| Split | Images |
|---|---|
| Train | 8,947 |
| Validation | 2,251 |
| Test | 2,000 (1,000 per class) |

Train and validation counts are after removing near-duplicates found across splits.

## Setup

A CUDA GPU is strongly recommended (the saved run used a T4 on Colab).

```bash
pip install torch torchvision opencv-python numpy pandas matplotlib seaborn pillow tqdm scikit-learn kagglehub jupyter
jupyter notebook final_notebook.ipynb
```

Run all cells in order. The first run downloads the dataset and pretrained weights. Kaggle may ask you to sign in.

## Method

- **Input:** 224×224, or 299×299 for InceptionV3, with ImageNet normalization
- **Augmentation (training only):** horizontal and vertical flips, mild HSV jitter
- **Training:** RAdam, one-cycle learning rate, batch size 32, label smoothing 0.05, seed 42
- **Tuning:** four learning rate and weight decay settings tried on EfficientNet-B0; the best (1e-3, 1e-5) is reused elsewhere
- **Checkpoint selection:** mean of validation recall, F1 and ROC-AUC
- **Decision threshold:** targets at least 95% melanoma recall on validation

## Results

Test set, each model at its own threshold:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| EfficientNet-B0 CBAM | 92.6% | 90.6% | 95.1% | 0.928 | 0.980 |
| EfficientNet-B0 | 92.0% | 90.1% | 94.3% | 0.921 | 0.978 |
| InceptionV3 | 91.3% | 88.2% | 95.2% | 0.916 | 0.974 |
| **ConvNeXt-Tiny (selected)** | 91.3% | 89.1% | 94.1% | 0.915 | 0.978 |
| DenseNet121 | 90.1% | 87.3% | 93.7% | 0.904 | 0.970 |
| InceptionV3 CBAM | 89.7% | 85.3% | 95.8% | 0.903 | 0.969 |
| ResNet50 CBAM | 89.0% | 86.2% | 92.9% | 0.894 | 0.961 |
| DenseNet121 CBAM | 88.9% | 86.1% | 92.6% | 0.893 | 0.965 |
| ResNet50 | 88.5% | 84.9% | 93.5% | 0.890 | 0.961 |

ConvNeXt-Tiny was selected for having the best **validation** score (0.941), not the best test result.

## Outputs

For each model, the notebook saves:

- `best_<model_name>.pth`: model weights
- `best_<model_name>.pt2`: exported program (`torch.export`)

It also produces training curves, confusion matrices, ROC and precision-recall curves, and Grad-CAM overlays for the DenseNet121 pair.

## Inference

After training, in the notebook:

```python
predict_single_image("path/to/image.jpg", "ConvNeXt-Tiny")
```

## Limitations

- Results come from one random seed.
- Duplicate detection cannot catch different photos of the same lesion or patient.
- No external validation was done.
- The test set is 50% melanoma. At 2% prevalence, estimated precision for the selected model is about 14%.
- A max-accuracy threshold for ConvNeXt-Tiny was rejected after checking test results, so its test figures are not fully independent of that choice.