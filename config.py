"""
Configuration file for PAUIS training
"""
import os
from dataclasses import dataclass
from typing import Optional, List, Tuple

@dataclass
class DatasetConfig:
    """Dataset configuration"""
    name: str  # 'mmimdb', 'avmnist', 'brats'
    root: str
    split: str = 'train'
    missing_pattern: str = 'MCAR'  # 'MCAR' or 'MNAR'
    missing_rate: float = 0.3
    
    # Dataset-specific
    hdf5_path: Optional[str] = None  # For MM-IMDb
    image_root: Optional[str] = None  # For avMNIST
    sound_root: Optional[str] = None  # For avMNIST
    list_path: Optional[str] = None  # For BraTS
    per_class_num: int = 100  # For avMNIST
    crop_size: Tuple[int, int, int] = (128, 160, 200)  # For BraTS


@dataclass
class ModelConfig:
    """PAUIS model configuration"""
    # Encoder
    shared_dim: int = 256
    specific_dims: List[int] = None  # Per-modality dimensions
    
    # Prompt
    prompt_length: int = 10
    prompt_type: str = 'attention'  # 'input' or 'attention'
    prompt_layers: List[int] = None  # Which layers to inject prompts
    learnt_p: bool = True
    
    # Imputer (PC-VAE)
    latent_dim: int = 128
    hidden_dim: int = 256
    
    # Fusion
    fusion_type: str = 'residual'  # 'residual' or 'attention'
    
    # Task head
    num_classes: int = None  # Dataset-specific
    task_type: str = 'classification'  # 'classification', 'segmentation', 'regression'


@dataclass
class TrainingConfig:
    """Training configuration"""
    # Data
    batch_size: int = 16
    num_workers: int = 4
    pin_memory: bool = True
    
    # Optimization
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    num_epochs: int = 100
    warmup_epochs: int = 10
    
    # Loss weights (improved for better training)
    task_loss_weight: float = 1.0
    vae_loss_weight: float = 0.5  # Increased from 0.1 to give more importance to imputation
    prompt_loss_weight: float = 0.1  # Increased from 0.01 to ensure prompts are learned
    kl_weight: float = 0.01  # Increased from 0.001 for better latent regularization
    
    # Training strategy
    gradual_dropout: bool = True
    initial_missing_rate: float = 0.1
    final_missing_rate: float = 0.5
    
    # Checkpointing
    checkpoint_dir: str = './checkpoints'
    save_every: int = 10
    resume_from: Optional[str] = None
    
    # Logging
    log_dir: str = './logs'
    log_every: int = 100


# Default configurations for each dataset
MMIMDB_CONFIG = DatasetConfig(
    name='mmimdb',
    root='./',
    hdf5_path='multimodal_imdb.hdf5',  # Relative to root
    missing_pattern='MCAR',
    missing_rate=0.3
)

AVMNIST_CONFIG = DatasetConfig(
    name='avmnist',
    root='./',
    image_root='mnist',
    sound_root='sound_450',
    missing_pattern='MCAR',
    missing_rate=0.3,
    per_class_num=100
)

BRATS_CONFIG = DatasetConfig(
    name='brats',
    root='./',
    list_path='PAUIS/datalist/BraTS18/BraTS18_train_all.csv',
    missing_pattern='MCAR',
    missing_rate=0.3,
    crop_size=(128, 160, 200)
)

# Model configs
MMIMDB_MODEL_CONFIG = ModelConfig(
    shared_dim=256,
    specific_dims=[256, 256],  # image, text
    prompt_length=10,
    prompt_layers=[3, 6, 9],
    num_classes=23,  # MM-IMDb has 23 genres
    task_type='classification'
)

AVMNIST_MODEL_CONFIG = ModelConfig(
    shared_dim=128,
    specific_dims=[128, 128],  # image, audio
    prompt_length=8,
    prompt_layers=[2, 4, 6],
    num_classes=10,  # Digits 0-9
    task_type='classification'
)

BRATS_MODEL_CONFIG = ModelConfig(
    shared_dim=256,
    specific_dims=[256, 256, 256, 256],  # flair, t1, t1ce, t2
    prompt_length=10,
    prompt_layers=[3, 6, 9],
    num_classes=3,  # ET, WT, TC
    task_type='segmentation'
)


