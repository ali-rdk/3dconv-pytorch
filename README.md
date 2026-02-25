# 3D Convolution CT Scan Classifier

A PyTorch-based 3D convolutional neural network for binary classification of CT scan volumes.

## Overview

This project implements a 3D CNN to classify CT scan images as normal (CT-0) or abnormal (CT-23). The model processes volumetric medical imaging data using 3D convolutions, batch normalization, and residual learning techniques.

## Dataset

- **CT-0**: Normal CT scans (label: 0)
- **CT-23**: Abnormal CT scans (label: 1)
- **Format**: NIFTI (.nii) files
- **Preprocessing**:
  - Normalization: Clipped to [-1000, 400] HU range
  - Resizing: 128×128×64 voxels
  - Data split: 70% train, 30% validation

## Model Architecture

3D CNN with:

- 4 Conv3d blocks with batch normalization and ReLU activation
- Progressive pooling (2×2×2) to reduce spatial dimensions
- Global average pooling for feature aggregation
- Fully connected classifier with sigmoid activation
- Binary cross-entropy loss with AdamW optimizer

```
Input: (4, 1, 128, 128, 64)
Output: Binary classification (normal/abnormal)
```

## Usage

Run the notebook cells sequentially:

```jupyter
1. Load libraries and configure device
2. Define CTDataset class for NIFTI file loading
3. Prepare train/validation dataloaders
4. Initialize model and optimizer
5. Train for 30 epochs
6. Evaluate on validation set
```

## Results

- **Metric**: Accuracy, Loss
- **Validation Performance**: Computed after each epoch
- **Model Checkpoints**: Save trained weights for inference

## Requirements

- PyTorch
- nibabel
- scipy
- torchinfo
- tqdm
- numpy
- matplotlib

## References

This project implements a 3D convolutional architecture based on:

- **[3D CNNs for Medical Image Segmentation](https://arxiv.org/abs/2007.13224)**
