# ResNet-Attention for DISFA+ AU Detection

This implementation provides a ResNet-Attention based architecture for Facial Action Unit (AU) detection on the DISFA+ dataset.

## Architecture

The model uses:
- **ResNet50** as the backbone (pretrained on ImageNet)
- **CBAM (Convolutional Block Attention Module)** with both channel and spatial attention
- **AU-specific branches** for multi-task learning of 12 AUs
- **Focal Loss** for handling class imbalance

## Dataset Structure

The code expects the following directory structure:
```
/kaggle/input/disfa/
├── Images/
│   ├── SN001/
│   │   └── SN001/
│   │       ├── A1_AU1_TrailNo_1/
│   │       │   ├── 000.jpg
│   │       │   ├── 001.jpg
│   │       │   └── ...
│   │       └── ...
│   └── ...
├── Labels/
│   ├── SN001/
│   │   ├── A1_AU1_TrailNo_1/
│   │   │   ├── AU1.txt
│   │   │   ├── AU2.txt
│   │   │   └── ...
│   │   └── ...
│   └── ...
└── FaceLandmarks/
    ├── SN001/
    │   ├── A1_AU1_TrailNo_1_FaceCropped.mat
    │   └── ...
    └── ...
```

## Usage

### For Kaggle

1. Upload the dataset to Kaggle
2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the training:
```bash
python main.py
```

### Configuration

Edit `main.py` to adjust:
- Dataset paths
- Train/validation split
- Batch size
- Learning rate
- Number of epochs
- Image size

## Model Output

The model outputs predictions for 12 AUs:
- AU1, AU2, AU4, AU5, AU6, AU9, AU12, AU15, AU17, AU20, AU25, AU26

Each AU is classified into 6 classes (0-5 intensity levels, where 0 means absence).

## Saved Models

The training script saves:
- `best_model.pth`: Best model based on validation accuracy
- `checkpoint_epoch_X.pth`: Checkpoints every 10 epochs
- Final model with complete training history

## Features

- **Attention Mechanism**: CBAM modules after each ResNet block
- **Multi-task Learning**: Separate branches for each AU
- **Data Augmentation**: Random horizontal flip, rotation, color jitter
- **Focal Loss**: Handles class imbalance in AU intensity levels
- **Learning Rate Scheduling**: Adaptive learning rate reduction
- **Comprehensive Metrics**: Per-AU accuracy tracking

## Results

The model will output:
- Overall accuracy
- Per-AU validation accuracies
- Training and validation loss curves
- Best model checkpoint

