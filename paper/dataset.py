import os
import numpy as np
import scipy.io
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class DISFADataset(Dataset):
    """DISFA+ Dataset Loader"""
    def __init__(self, images_dir, labels_dir, landmarks_dir, subjects, transform=None):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.landmarks_dir = landmarks_dir
        self.subjects = subjects
        self.transform = transform
        
        # AU list (12 AUs in DISFA+)
        self.au_list = ['AU1', 'AU2', 'AU4', 'AU5', 'AU6', 'AU9', 'AU12', 'AU15', 'AU17', 'AU20', 'AU25', 'AU26']
        
        # Build dataset
        self.samples = []
        self._build_dataset()
        
    def _build_dataset(self):
        """Build the dataset by scanning all subjects and expressions"""
        for subject in self.subjects:
            subject_images_dir = os.path.join(self.images_dir, subject, subject)
            subject_labels_dir = os.path.join(self.labels_dir, subject)
            subject_landmarks_dir = os.path.join(self.landmarks_dir, subject)
            
            if not os.path.exists(subject_images_dir):
                continue
                
            # Get all expression directories
            expressions = [d for d in os.listdir(subject_images_dir) 
                          if os.path.isdir(os.path.join(subject_images_dir, d))]
            
            for expression in expressions:
                expr_images_dir = os.path.join(subject_images_dir, expression)
                expr_labels_dir = os.path.join(subject_labels_dir, expression)
                
                if not os.path.exists(expr_labels_dir):
                    continue
                
                # Get all image files
                image_files = sorted([f for f in os.listdir(expr_images_dir) 
                                    if f.endswith('.jpg')])
                
                # Load labels for this expression
                labels = {}
                for au in self.au_list:
                    label_file = os.path.join(expr_labels_dir, f'{au}.txt')
                    if os.path.exists(label_file):
                        with open(label_file, 'r') as f:
                            labels[au] = [int(line.strip()) for line in f.readlines()]
                
                # Create samples
                for img_file in image_files:
                    frame_num = int(img_file.split('.')[0])
                    if frame_num < len(labels.get(self.au_list[0], [])):
                        self.samples.append({
                            'subject': subject,
                            'expression': expression,
                            'image_path': os.path.join(expr_images_dir, img_file),
                            'frame_num': frame_num,
                            'labels': {au: labels[au][frame_num] if au in labels else 0 
                                      for au in self.au_list}
                        })
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load image
        image = Image.open(sample['image_path']).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        # Load labels (convert to 0-5 scale, where 0 means absence)
        labels = torch.tensor([sample['labels'][au] for au in self.au_list], dtype=torch.long)
        
        return image, labels, sample['subject'], sample['expression'], sample['frame_num']


def get_data_loaders(images_dir, labels_dir, landmarks_dir, 
                     train_subjects, val_subjects, 
                     batch_size=32, num_workers=4, image_size=224):
    """Create train and validation data loaders"""
    
    # Data augmentation for training
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # No augmentation for validation
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    train_dataset = DISFADataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        landmarks_dir=landmarks_dir,
        subjects=train_subjects,
        transform=train_transform
    )
    
    val_dataset = DISFADataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        landmarks_dir=landmarks_dir,
        subjects=val_subjects,
        transform=val_transform
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader

