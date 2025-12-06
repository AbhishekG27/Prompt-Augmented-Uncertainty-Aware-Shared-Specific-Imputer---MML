"""
Unified data loaders for PAUIS training
Supports: MM-IMDb, avMNIST, BraTS2018
"""
import os
import torch
import torch.utils.data as data
import numpy as np
import h5py
from PIL import Image
import torchvision.transforms as transforms
import nibabel as nib
import random
from typing import Dict, List, Tuple, Optional
import sys

# Add paths for utilities
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))


class MMIMDbDataset(data.Dataset):
    """MM-IMDb: Poster image + plot text for multi-label classification"""
    
    def __init__(
        self,
        hdf5_path: str,
        split: str = 'train',
        missing_pattern: str = 'MCAR',
        missing_rate: float = 0.3,
        transform=None,
        root: str = None
    ):
        """
        Args:
            hdf5_path: Path to multimodal_imdb.hdf5 (can be absolute or relative)
            split: 'train' or 'test'
            missing_pattern: 'MCAR' (Missing Completely At Random) or 'MNAR'
            missing_rate: Probability of missing each modality
            transform: Optional transform
            root: Root directory (for compatibility, used if hdf5_path is relative)
        """
        # Handle relative paths - join with root if provided
        if root:
            if os.path.isabs(hdf5_path):
                self.hdf5_path = hdf5_path
            else:
                self.hdf5_path = os.path.join(root, hdf5_path)
        else:
            self.hdf5_path = hdf5_path
        
        # Expand user path and resolve
        self.hdf5_path = os.path.expanduser(self.hdf5_path)
        self.hdf5_path = os.path.abspath(self.hdf5_path)
        
        self.split = split
        self.missing_pattern = missing_pattern
        self.missing_rate = missing_rate
        self.transform = transform
        
        # Check if file exists
        if not os.path.exists(self.hdf5_path):
            raise FileNotFoundError(
                f"HDF5 file not found: {self.hdf5_path}\n"
                f"Please check the path. Current working directory: {os.getcwd()}\n"
                f"Root directory: {root if root else 'Not provided'}"
            )
        
        # Load HDF5 file
        with h5py.File(self.hdf5_path, 'r') as f:
            # First, inspect available keys
            available_keys = list(f.keys())
            print(f"Available keys in HDF5 file: {available_keys}")
            
            # Handle MM-IMDb specific structure: images, sequences (text), genres (labels)
            # This dataset doesn't have train/test splits in the HDF5, we'll use all data
            if 'images' in f.keys():
                self.images = f['images'][:]
            elif 'image' in available_keys:
                # Try singular form
                self.images = f['image'][:]
            else:
                raise KeyError(f"Could not find image data. Available keys: {available_keys}")
            
            # Text data - try sequences, word_grams, or three_grams
            if 'sequences' in f.keys():
                self.texts = f['sequences'][:]
            elif 'word_grams' in f.keys():
                self.texts = f['word_grams'][:]
            elif 'three_grams' in f.keys():
                self.texts = f['three_grams'][:]
            elif 'text' in available_keys or 'texts' in available_keys:
                text_key = 'text' if 'text' in available_keys else 'texts'
                self.texts = f[text_key][:]
            else:
                # Create dummy text data if not found
                print(f"Warning: Text data not found in keys {available_keys}. Creating dummy text data.")
                self.texts = np.zeros((len(self.images), 512), dtype=np.float32)
            
            # Labels - try genres
            if 'genres' in f.keys():
                self.labels = f['genres'][:]
            elif 'labels' in f.keys():
                self.labels = f['labels'][:]
            elif 'y' in available_keys:
                self.labels = f['y'][:]
            else:
                raise KeyError(f"Could not find label data. Available keys: {available_keys}")
        
        self.num_samples = len(self.images)
        print(f'Loaded {self.num_samples} {split} samples from MM-IMDb')
    
    def __len__(self):
        return self.num_samples
    
    def generate_missing_mask(self) -> Dict[str, bool]:
        """Generate missing modality mask"""
        if self.missing_pattern == 'MCAR':
            # Missing Completely At Random
            return {
                'image': random.random() < self.missing_rate,
                'text': random.random() < self.missing_rate
            }
        elif self.missing_pattern == 'MNAR':
            # Missing Not At Random - text more likely to be missing
            return {
                'image': random.random() < self.missing_rate * 0.5,
                'text': random.random() < self.missing_rate * 1.5
            }
        else:
            raise ValueError(f"Unknown missing pattern: {self.missing_pattern}")
    
    def __getitem__(self, idx):
        # Load data
        image = self.images[idx]
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Convert to tensors
        if isinstance(image, np.ndarray):
            if len(image.shape) == 2:  # Grayscale
                image = Image.fromarray(image, mode='L').convert('RGB')
            else:
                image = Image.fromarray(image)
        
        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)
        
        # Text preprocessing
        if isinstance(text, np.ndarray):
            text = torch.from_numpy(text).float()
        elif isinstance(text, str):
            # Simple tokenization if text is string
            text = torch.tensor([ord(c) for c in text[:512]]).float()
            if len(text) < 512:
                text = torch.cat([text, torch.zeros(512 - len(text))])
        
        # Generate missing mask
        missing_mask = self.generate_missing_mask()
        
        # Apply missing mask
        if missing_mask['image']:
            image = None
        if missing_mask['text']:
            text = None
        
        return {
            'image': image,
            'text': text,
            'label': torch.tensor(label).long(),
            'missing_mask': missing_mask,
            'modalities': ['image', 'text']
        }

