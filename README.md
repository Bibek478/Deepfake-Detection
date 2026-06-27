# Deepfake Detection Using Vision Transformers with Pixel-Level Localization

This project implements a three-class deepfake detection system that classifies an image as Real, Synthetic or Tampered while also producing patch-level localization maps that highlight manipulated regions.

The implementation combines a pretrained Vision Transformer backbone with three task-specific heads:

- a global classification head for the final three-class prediction,
- a patch-level head for localization heatmaps,
- a spatial decoder that reconstructs the input image and helps derive reconstruction-based pseudo-labels.

The repository contains two main code artifacts:

- [deepfakeDetection.ipynb](deepfakeDetection.ipynb) for model development, training, evaluation and visualization,
- [inference.py](inference.py) for standalone prediction and visualization on new images.

## Project Idea

Traditional deepfake detectors often only answer whether an image is fake or real. This project goes further by also trying to show where the manipulation is likely to be. The notebook describe a pipeline that:

1. extracts patch tokens from a ViT-B/16 backbone
2. predicts a global class label from the CLS token
3. scores each patch for manipulation
4. reconstructs the image with a spatial decoder
5. uses reconstruction error to build pseudo-labels for tampered samples

## Dataset Used

To obtain the reported results, the model was trained on the Kaggle dataset [SIDA-10K](https://www.kaggle.com/datasets/roybibek478/sida-10k). The dataset is organized into three classes and three splits:

- Classes: `real`, `synthetic`, `tampered`
- Folders: `train`, `validation`, `test`
- Training split: about 8,000 images per class
- Validation split: about 1,000 images per class
- Test split: about 1,000 images per class

This setup gives the model balanced supervision across all three classes during training, validation and final evaluation.

## Model Overview

The model architecture follows the report and notebook design:

- ViT-B/16 backbone pretrained on ImageNet,
- last four transformer blocks kept trainable,
- global head for 3-class classification,
- patch head for 14 x 14 patch logits,
- decoder that upsamples 14 x 14 features back to 224 x 224,
- skip connection from block-8 features into the decoder.

The training process is split into two phases:

- Phase 1: decoder pretraining on real images only,
- Phase 2: joint training with classification loss, patch supervision, and reconstruction loss.

## System Architecture

![System architecture](assets/architecture.png)

## Spatial Decoder Architecture

![Spatial decoder](assets/Spatial.jpg)

### Evaluation Results

![Confusion matrix](assets/validationConfusionMatrix.png)

### Tampered Image Localization Example

![Tampered image result](assets/tamperedResult.jpg)

## Inference Workflow

The `inference.py` script loads the trained model checkpoint, preprocesses a single image or a folder of images, and returns:

- the predicted class,
- class probabilities,
- patch-level fakeness scores,
- reconstructed image output,
- combined visualization maps.

It can also save a visualization for each prediction, including the original image, reconstruction, patch heatmap, reconstruction-error heatmap, and a combined overlay.

## Data Expectations

The notebook expects a folder structure with three classes:

- `real`
- `synthetic`
- `tampered`

The dataset loader in the notebook builds labels from those folder names and applies augmentation during training.


## Notes

- The notebook and inference script were written for a ViT-based workflow that uses PyTorch, timm, OpenCV, NumPy, Matplotlib, and torchvision.
- Some paths in the notebook are Kaggle-specific and should be changed before running locally.