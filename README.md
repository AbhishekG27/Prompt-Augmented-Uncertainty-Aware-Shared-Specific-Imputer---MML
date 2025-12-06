# PAUIS: Prompt-Augmented Uncertainty-Aware Shared-Specific Imputer

A multimodal deep learning framework for handling missing modalities across different datasets with uncertainty quantification.

## Authors

- **Aastha**
- **Abhishek**
- **Aditya Ravidas**

## Overview

PAUIS (Prompt-Augmented Uncertainty-Aware Shared-Specific Imputer) is a robust multimodal learning framework that addresses the challenge of missing modalities in real-world scenarios. The model combines:

- **Shared-Specific Feature Disentanglement**: Separates common features from modality-unique features
- **Prompt-Based Adaptation**: Uses learnable prompts to adapt to different missing modality patterns
- **Probabilistic Imputation (PC-VAE)**: Prompt-Conditioned Variational Autoencoder for imputing missing features with uncertainty
- **Residual Fusion**: Combines real and imputed features effectively
- **Uncertainty-Aware Prediction**: Provides both epistemic and aleatoric uncertainty estimates

## Features

- ✅ Handles missing modalities gracefully
- ✅ Quantifies prediction uncertainty
- ✅ Works with multiple datasets (MM-IMDb, avMNIST, BraTS2018)
- ✅ Supports classification and segmentation tasks
- ✅ Interactive CLI and Streamlit web demos

## Installation

### Prerequisites

- Python 3.7+
- CUDA-capable GPU (recommended for training)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd MML_final
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. For the demo (requires OpenAI API key):
```bash
# Set your OpenAI API key as environment variable
export OPENAI_API_KEY="your-api-key-here"
```

## Project Structure

```
MML_final/
├── config.py                 # Configuration dataclasses
├── train_pauis.py           # Main training script
├── demo_interactive.py      # CLI interactive demo
├── demo_pauis.py            # Demo core logic
├── app.py                   # Streamlit web demo
├── models/
│   ├── pauis_components.py  # Core PAUIS components
│   └── uncertainty_head.py  # Uncertainty-aware task head
├── data/
│   ├── datasets.py          # Dataset loaders
│   └── datasets_fixed.py    # Fixed dataset implementations
├── utils/
│   └── wav2mfcc.py          # Audio feature extraction
└── scripts/
    └── generate_brats_list.py  # BraTS data preparation
```

## Usage

### Training

Train PAUIS on a specific dataset:

```bash
# MM-IMDb (Image + Text classification)
python train_pauis.py --dataset mmimdb --data_root ./data --batch_size 16 --num_epochs 100

# avMNIST (Image + Audio classification)
python train_pauis.py --dataset avmnist --data_root ./data --batch_size 32 --num_epochs 50

# BraTS2018 (MRI segmentation)
python train_pauis.py --dataset brats --data_root ./data --batch_size 8 --num_epochs 100
```

**Training Arguments:**
- `--dataset`: Dataset name (`mmimdb`, `avmnist`, `brats`)
- `--data_root`: Root directory containing datasets
- `--batch_size`: Batch size (default: 16)
- `--num_epochs`: Number of training epochs (default: 100)
- `--learning_rate`: Learning rate (default: 2e-4)
- `--missing_rate`: Initial missing rate (default: 0.1, increases gradually)
- `--checkpoint_dir`: Directory to save checkpoints (default: `./checkpoints`)

### Interactive CLI Demo

Run the command-line interactive demo:

```bash
python demo_interactive.py
```

This will guide you through:
1. Selecting a dataset (MM-IMDb, avMNIST, or BraTS2018)
2. Providing input files (images, text, audio, MRI sequences)
3. Viewing predictions and uncertainty estimates

### Streamlit Web Demo

Launch the web-based demo:

```bash
streamlit run app.py
```

Then open your browser to the URL shown (typically `http://localhost:8501`).

The web demo provides:
- **MM-IMDb Tab**: Upload movie poster image and/or enter plot text
- **avMNIST Tab**: Upload digit image and/or audio file
- **BraTS2018 Tab**: Upload MRI sequences (T1, T1CE, T2, FLAIR)
- **Quick Demo Tab**: Simulated scenarios showing uncertainty changes

## Datasets

### MM-IMDb
- **Task**: Multi-label genre classification
- **Modalities**: Image (movie poster) + Text (plot)
- **Classes**: 19 genres (Action, Drama, Comedy, etc.)
- **Format**: HDF5 file with image and text features

### avMNIST
- **Task**: Digit classification (0-9)
- **Modalities**: Image (digit) + Audio (spoken digit)
- **Classes**: 10 digits
- **Format**: Image files and audio WAV files

### BraTS2018
- **Task**: Brain tumor segmentation
- **Modalities**: 4 MRI sequences (T1, T1CE, T2, FLAIR)
- **Classes**: Background, Necrotic, Edema, Enhancing
- **Format**: NIfTI files (.nii.gz)

## Architecture

### Key Components

1. **SharedSpecificEncoder**: Extracts shared and modality-specific features
   - Shared features capture common information across modalities
   - Specific features capture modality-unique information

2. **PromptModule**: Learnable prompts that adapt to missing modality patterns
   - Different prompts for different missing patterns
   - Helps guide the imputation process

3. **PromptConditionedVAE (PC-VAE)**: Probabilistic imputation model
   - Encoder: Maps available features + prompt → latent distribution
   - Decoder: Maps latent sample → imputed features
   - Provides uncertainty through latent variance

4. **ResidualFusion**: Combines real and imputed features
   - Residual connections for stable training
   - Handles variable number of available modalities

5. **UncertaintyAwareTaskHead**: Task-specific prediction with uncertainty
   - Epistemic uncertainty: From VAE latent variance
   - Aleatoric uncertainty: Learned data uncertainty
   - Outputs: Predictions + Uncertainty estimates

### Training Strategy

- **Gradual Missing Rate**: Starts at 10%, increases to 50% over epochs
- **Self-Supervised VAE Loss**: Uses actual features as reconstruction target
- **Multi-Component Loss**: Task loss + VAE loss (reconstruction + KL) + Prompt regularization
- **Numerical Stability**: Gradient clipping, value clamping, NaN checks
- **Learning Rate Scheduling**: Cosine annealing for better convergence

## Results

The model demonstrates:
- Robust performance with missing modalities
- Uncertainty quantification that increases with missing data
- Effective imputation using PC-VAE
- Adaptability across different datasets and tasks

## Requirements

See `requirements.txt` for full list. Key dependencies:
- `torch>=1.10.0`
- `torchvision>=0.11.0`
- `numpy>=1.21.0`
- `Pillow>=8.0.0`
- `h5py>=3.6.0`
- `nibabel>=3.2.0` (for BraTS)
- `librosa>=0.9.0` (for avMNIST)
- `streamlit` (for web demo)
- `openai` (for demo simulation)

## Notes

- The demo uses OpenAI API for simulation purposes. For actual inference, use trained model checkpoints.
- Training requires GPU for reasonable performance.
- Dataset paths should be configured in `config.py` or via command-line arguments.

## License

[Specify your license here]

## Citation

If you use this code, please cite:

```bibtex
@misc{pauis2024,
  title={PAUIS: Prompt-Augmented Uncertainty-Aware Shared-Specific Imputer},
  author={Aastha and Abhishek and Aditya Ravidas},
  year={2024}
}
```

