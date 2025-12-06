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
        
        # Check if file exists
        if not os.path.exists(self.hdf5_path):
            raise FileNotFoundError(
                f"HDF5 file not found: {self.hdf5_path}\n"
                f"Please check the path. Current working directory: {os.getcwd()}\n"
                f"Root directory: {root if root else 'Not provided'}"
            )
        
        self.split = split
        self.missing_pattern = missing_pattern
        self.missing_rate = missing_rate
        self.transform = transform
        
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
            elif 'text' in available_keys:
                self.texts = f['text'][:]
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
            
            # Handle train/test split if needed
            # For MM-IMDb, we might need to split the data manually
            # For now, use all data and let the dataset handle splitting if needed
            if split == 'train' or split == 'test':
                # If there's no explicit split, use all data
                # You might want to add a split ratio parameter later
                pass
        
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
        # Handle image data - could be feature vector or actual image
        if isinstance(image, np.ndarray):
            # Check if it's a feature vector (small dimensions, not image-like)
            # Feature vectors typically have small last dimension (< 1000) or weird shapes
            is_feature_vector = (
                len(image.shape) <= 3 and 
                (max(image.shape) < 1000 or 
                 (len(image.shape) == 3 and image.shape[0] == 1 and image.shape[1] == 1) or
                 image.shape == (1, 1, 160))
            )
            
            if is_feature_vector:
                # This is a feature vector, not an actual image
                # Squeeze singleton dimensions and convert to tensor
                image = image.squeeze()
                if len(image.shape) == 0:
                    image = image.reshape(1)
                image = torch.from_numpy(image.astype(np.float32))
            elif len(image.shape) == 2 and image.shape[0] > 100 and image.shape[1] > 100:  # Grayscale 2D image
                # Ensure uint8 for PIL
                if image.dtype != np.uint8:
                    # Normalize to 0-255 range
                    if image.max() > 1.0:
                        image = ((image - image.min()) / (image.max() - image.min() + 1e-8) * 255).astype(np.uint8)
                    else:
                        image = (image * 255).astype(np.uint8)
                image = Image.fromarray(image, mode='L').convert('RGB')
            elif len(image.shape) == 3 and image.shape[2] in [1, 3, 4] and image.shape[0] > 100:  # RGB/RGBA image
                # Ensure uint8 for PIL
                if image.dtype != np.uint8:
                    if image.max() > 1.0:
                        image = ((image - image.min()) / (image.max() - image.min() + 1e-8) * 255).astype(np.uint8)
                    else:
                        image = (image * 255).astype(np.uint8)
                if image.shape[2] == 1:
                    image = Image.fromarray(image.squeeze(2), mode='L').convert('RGB')
                else:
                    image = Image.fromarray(image)
            else:
                # Fallback: convert to tensor directly (feature vector)
                image = image.squeeze()
                image = torch.from_numpy(image.astype(np.float32))
        else:
            # Already a tensor or other type
            image = torch.from_numpy(np.array(image).astype(np.float32))
        
        # Apply transform if image is PIL Image, otherwise it's already a tensor
        if isinstance(image, Image.Image):
            if self.transform:
                image = self.transform(image)
            else:
                image = transforms.ToTensor()(image)
        elif isinstance(image, torch.Tensor):
            # Already a tensor, ensure it's float32 and has at least 1D
            if image.dtype != torch.float32:
                image = image.float()
            # Ensure it's at least 1D
            if len(image.shape) == 0:
                image = image.unsqueeze(0)
        
        # Text preprocessing
        if isinstance(text, np.ndarray):
            # Handle different text formats
            if len(text.shape) > 1:
                # If text is 2D, flatten or take mean
                if text.shape[0] == 1:
                    text = text.squeeze(0)
                else:
                    text = text.flatten()
            text = torch.from_numpy(text.astype(np.float32))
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
        
        # Handle label - MM-IMDb is multi-label (multiple genres per movie)
        if isinstance(label, np.ndarray):
            if len(label.shape) > 1:
                label = label.squeeze()
            # Convert to tensor
            if label.dtype in [np.int32, np.int64]:
                label = torch.from_numpy(label).long()
            else:
                # Binary multi-label vector
                label = torch.from_numpy(label.astype(np.float32))
        else:
            # Single label
            label = torch.tensor(label).long()
        
        return {
            'image': image,
            'text': text,
            'label': label,
            'missing_mask': missing_mask,
            'modalities': ['image', 'text']
        }


class AVMNISTDataset(data.Dataset):
    """avMNIST: Image + Audio digits for classification"""
    
    def __init__(
        self,
        image_root: str,
        sound_root: str,
        split: str = 'train',
        missing_pattern: str = 'MCAR',
        missing_rate: float = 0.3,
        per_class_num: int = 100
    ):
        """
        Args:
            image_root: Path to mnist/ directory
            sound_root: Path to sound/ or sound_450/ directory
            split: 'train' or 'test'
            missing_pattern: 'MCAR' or 'MNAR'
            missing_rate: Probability of missing each modality
            per_class_num: Number of samples per class
        """
        self.image_root = image_root
        self.sound_root = sound_root
        self.split = split
        self.missing_pattern = missing_pattern
        self.missing_rate = missing_rate
        self.per_class_num = per_class_num
        
        # Get file lists
        self.image_list, self.sound_list = self._get_file_lists()
        
        print(f'Loaded {len(self.image_list)} {split} samples from avMNIST')
    
    def _get_file_lists(self):
        """Get lists of image and sound files"""
        split_dir = 'train' if self.split == 'train' else 'test'
        img_dir = os.path.join(self.image_root, split_dir)
        sound_dir = os.path.join(self.sound_root, split_dir)
        
        image_list = []
        sound_list = []
        
        # Get class directories
        classes = sorted([d for d in os.listdir(img_dir) if os.path.isdir(os.path.join(img_dir, d))])
        
        for cls in classes:
            img_cls_dir = os.path.join(img_dir, cls)
            sound_cls_dir = os.path.join(sound_dir, cls)
            
            if not os.path.exists(sound_cls_dir):
                continue
            
            # Get images
            images = sorted([f for f in os.listdir(img_cls_dir) if f.endswith('.png') or f.endswith('.jpg')])
            sounds = sorted([f for f in os.listdir(sound_cls_dir) if f.endswith('.wav') or f.endswith('.npy')])
            
            num_samples = min(len(images), len(sounds), self.per_class_num)
            
            for i in range(num_samples):
                if i < len(images) and i < len(sounds):
                    image_list.append(os.path.join(img_cls_dir, images[i]))
                    sound_list.append(os.path.join(sound_cls_dir, sounds[i]))
        
        return image_list, sound_list
    
    def generate_missing_mask(self) -> Dict[str, bool]:
        """Generate missing modality mask"""
        if self.missing_pattern == 'MCAR':
            return {
                'image': random.random() < self.missing_rate,
                'audio': random.random() < self.missing_rate
            }
        elif self.missing_pattern == 'MNAR':
            # Audio more likely to be missing
            return {
                'image': random.random() < self.missing_rate * 0.5,
                'audio': random.random() < self.missing_rate * 1.5
            }
        else:
            raise ValueError(f"Unknown missing pattern: {self.missing_pattern}")
    
    def __len__(self):
        return len(self.image_list)
    
    def __getitem__(self, idx):
        # Load image
        image_path = self.image_list[idx]
        image = Image.open(image_path).convert('RGB')
        image = transforms.Compose([
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])(image)
        
        # Load audio (MFCC features)
        sound_path = self.sound_list[idx]
        if sound_path.endswith('.npy'):
            audio = np.load(sound_path)
        else:
            # Convert WAV to MFCC if needed
            from utils.wav2mfcc import wav2mfcc
            audio = np.asarray(wav2mfcc(sound_path))
        
        audio = torch.from_numpy(audio).float()
        if len(audio.shape) == 1:
            audio = audio.unsqueeze(0)
        
        # Get label from path
        label = int(os.path.basename(os.path.dirname(image_path)))
        
        # Generate missing mask
        missing_mask = self.generate_missing_mask()
        
        # Apply missing mask
        if missing_mask['image']:
            image = None
        if missing_mask['audio']:
            audio = None
        
        return {
            'image': image,
            'audio': audio,
            'label': torch.tensor(label).long(),
            'missing_mask': missing_mask,
            'modalities': ['image', 'audio']
        }


class BraTSDataset(data.Dataset):
    """BraTS2018: MRI (T1, T1c, T2, FLAIR) for brain tumor segmentation"""
    
    def __init__(
        self,
        root: str,
        list_path: str,
        split: str = 'train',
        missing_pattern: str = 'MCAR',
        missing_rate: float = 0.3,
        crop_size: Tuple[int, int, int] = (128, 160, 200),
        max_iters: Optional[int] = None
    ):
        """
        Args:
            root: Root directory containing BraTS data
            list_path: Path to CSV file with file list
            split: 'train' or 'val'
            missing_pattern: 'MCAR' or 'MNAR'
            missing_rate: Probability of missing each modality
            crop_size: (depth, height, width) for cropping
        """
        self.root = root
        self.list_path = list_path
        self.split = split
        self.missing_pattern = missing_pattern
        self.missing_rate = missing_rate
        self.crop_d, self.crop_h, self.crop_w = crop_size
        
        # Load file list
        with open(os.path.join(root, list_path), 'r') as f:
            self.img_ids = [line.strip().split() for line in f.readlines()]
        
        if max_iters is not None:
            self.img_ids = self.img_ids * int(np.ceil(float(max_iters) / len(self.img_ids)))
        
        self.files = []
        for item in self.img_ids:
            if item[0] == 'BraTS_2020_subject_ID' or len(item) == 0:
                continue
            filepath = os.path.join(root, item[0])
            name = os.path.splitext(os.path.basename(item[0]))[0]
            
            self.files.append({
                "flair": os.path.join(filepath, f"{name}_flair.nii"),
                "t1": os.path.join(filepath, f"{name}_t1.nii"),
                "t1ce": os.path.join(filepath, f"{name}_t1ce.nii"),
                "t2": os.path.join(filepath, f"{name}_t2.nii"),
                "label": os.path.join(filepath, f"{name}_seg.nii"),
                "name": name
            })
        
            print(f'Loaded {len(self.files)} {split} samples from BraTS2018')
        
        def generate_missing_mask(self) -> Dict[str, bool]:
            """Generate missing modality mask"""
            modalities = ['flair', 't1', 't1ce', 't2']
            
            if self.missing_pattern == 'MCAR':
                return {mod: random.random() < self.missing_rate for mod in modalities}
            elif self.missing_pattern == 'MNAR':
                # T1c and FLAIR more likely to be missing (common in practice)
                weights = {'flair': 1.5, 't1': 0.5, 't1ce': 1.5, 't2': 0.5}
                return {mod: random.random() < self.missing_rate * weights[mod] 
                    for mod in modalities}
            else:
                raise ValueError(f"Unknown missing pattern: {self.missing_pattern}")
        
        def truncate(self, img, min_percentile=1, max_percentile=99):
            """Truncate image intensities"""
            p1, p2 = np.percentile(img, (min_percentile, max_percentile))
            img = np.clip(img, p1, p2)
            return img
        
        def __len__(self):
            return len(self.files)
        
        def __getitem__(self, idx):
            datafiles = self.files[idx]
            
            # Load modalities
            modalities_data = {}
            for mod in ['flair', 't1', 't1ce', 't2']:
                if os.path.exists(datafiles[mod]):
                    nii = nib.load(datafiles[mod])
                    data = self.truncate(nii.get_fdata())
                    modalities_data[mod] = data.astype(np.float32)
                else:
                    modalities_data[mod] = None
            
            # Load label
            label_nii = nib.load(datafiles['label'])
            label = label_nii.get_fdata().astype(np.float32)
            
            # Convert to one-hot (ET, WT, TC)
            label_onehot = np.zeros((3, *label.shape))
            label_onehot[0] = (label == 4).astype(np.float32)  # ET
            label_onehot[1] = (label >= 1).astype(np.float32)  # WT
            label_onehot[2] = ((label == 1) | (label == 4)).astype(np.float32)  # TC
            
            # Generate missing mask
            missing_mask = self.generate_missing_mask()
            
            # Apply missing mask and stack
            image_stack = []
            for mod in ['flair', 't1', 't1ce', 't2']:
                if missing_mask[mod] or modalities_data[mod] is None:
                    # Create zero volume if missing
                    image_stack.append(np.zeros_like(label))
                else:
                    image_stack.append(modalities_data[mod])
            
            image = np.stack(image_stack, axis=0)  # 4 x D x H x W
            
            # Simple cropping (center crop)
            d, h, w = image.shape[1:]
            d0 = max(0, (d - self.crop_d) // 2)
            h0 = max(0, (h - self.crop_h) // 2)
            w0 = max(0, (w - self.crop_w) // 2)
            
            image = image[:, d0:d0+self.crop_d, h0:h0+self.crop_h, w0:w0+self.crop_w]
            label_onehot = label_onehot[:, d0:d0+self.crop_d, h0:h0+self.crop_h, w0:w0+self.crop_w]
            
            # Convert to tensors
            image = torch.from_numpy(image).float()
            label_onehot = torch.from_numpy(label_onehot).float()
            
            return {
                'flair': image[0:1] if not missing_mask['flair'] else None,
                't1': image[1:2] if not missing_mask['t1'] else None,
                't1ce': image[2:3] if not missing_mask['t1ce'] else None,
            't2': image[3:4] if not missing_mask['t2'] else None,
            'label': label_onehot,
            'missing_mask': missing_mask,
            'modalities': ['flair', 't1', 't1ce', 't2']
        }


def get_dataset(dataset_name: str, **kwargs):
    """Factory function to get dataset"""
    dataset_name_lower = dataset_name.lower()
    
    if dataset_name_lower == 'mmimdb':
        # Filter kwargs to only include MMIMDbDataset parameters
        valid_keys = {'hdf5_path', 'split', 'missing_pattern', 'missing_rate', 'transform', 'root'}
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_keys}
        return MMIMDbDataset(**filtered_kwargs)
    elif dataset_name_lower == 'avmnist':
        # Filter kwargs to only include AVMNISTDataset parameters
        valid_keys = {'image_root', 'sound_root', 'split', 'missing_pattern', 'missing_rate', 'per_class_num'}
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_keys}
        return AVMNISTDataset(**filtered_kwargs)
    elif dataset_name_lower == 'brats' or dataset_name_lower == 'brats2018':
        # Filter kwargs to only include BraTSDataset parameters
        valid_keys = {'root', 'list_path', 'split', 'missing_pattern', 'missing_rate', 'crop_size', 'max_iters'}
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_keys}
        return BraTSDataset(**filtered_kwargs)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

