# Run this cell first in Kaggle to create all necessary files
# Copy and paste this entire code into a Kaggle notebook cell

import os

# Create model.py
model_code = '''import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class AttentionModule(nn.Module):
    """Channel Attention Module"""
    def __init__(self, in_channels, reduction=16):
        super(AttentionModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        b, c, _, _ = x.size()
        
        # Channel attention
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        out = avg_out + max_out
        attention = self.sigmoid(out).view(b, c, 1, 1)
        
        return x * attention.expand_as(x)


class SpatialAttentionModule(nn.Module):
    """Spatial Attention Module"""
    def __init__(self, kernel_size=7):
        super(SpatialAttentionModule, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        attention = self.sigmoid(out)
        
        return x * attention


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Channel + Spatial)"""
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = AttentionModule(in_channels, reduction)
        self.spatial_attention = SpatialAttentionModule(kernel_size)
        
    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class ResNetAttention(nn.Module):
    """ResNet with Attention for AU Detection"""
    def __init__(self, num_aus=12, pretrained=True):
        super(ResNetAttention, self).__init__()
        
        # Load pretrained ResNet50
        resnet = models.resnet50(pretrained=pretrained)
        
        # Remove the last fully connected layer
        self.features = nn.Sequential(*list(resnet.children())[:-2])
        
        # Get the number of input features
        self.in_features = resnet.fc.in_features
        
        # Add attention modules after each ResNet block
        self.attention1 = CBAM(256, reduction=16)
        self.attention2 = CBAM(512, reduction=16)
        self.attention3 = CBAM(1024, reduction=16)
        self.attention4 = CBAM(2048, reduction=16)
        
        # Global Average Pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.5)
        
        # AU-specific branches (12 AUs: 1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26)
        self.au_branches = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.in_features, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(256, 6)  # 5 intensity levels + 1 for absence (0-5)
            ) for _ in range(num_aus)
        ])
        
    def forward(self, x):
        # Extract features
        x = self.features[0](x)  # conv1
        x = self.features[1](x)  # bn1
        x = self.features[2](x)  # relu
        x = self.features[3](x)  # maxpool
        
        # ResNet blocks with attention
        x = self.features[4](x)  # layer1
        x = self.attention1(x)
        
        x = self.features[5](x)  # layer2
        x = self.attention2(x)
        
        x = self.features[6](x)  # layer3
        x = self.attention3(x)
        
        x = self.features[7](x)  # layer4
        x = self.attention4(x)
        
        # Global average pooling
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        
        # AU-specific predictions
        au_outputs = []
        for branch in self.au_branches:
            au_outputs.append(branch(x))
        
        return torch.stack(au_outputs, dim=1)  # Shape: (batch, num_aus, 6)


def create_model(num_aus=12, pretrained=True):
    """Create and return the ResNet-Attention model"""
    model = ResNetAttention(num_aus=num_aus, pretrained=pretrained)
    return model
'''

# Create dataset.py
dataset_code = '''import os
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
'''

# Create train.py
train_code = '''import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from tqdm import tqdm
import os
from model import create_model
from dataset import get_data_loaders


class FocalLoss(nn.Module):
    """Focal Loss for imbalanced classification"""
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def calculate_accuracy(outputs, targets):
    """Calculate accuracy for AU detection"""
    # outputs: (batch, num_aus, num_classes)
    # targets: (batch, num_aus)
    predictions = torch.argmax(outputs, dim=2)  # (batch, num_aus)
    correct = (predictions == targets).float()
    accuracy = correct.mean()
    return accuracy.item()


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    running_acc = 0.0
    num_batches = 0
    
    pbar = tqdm(train_loader, desc='Training')
    for images, labels, _, _, _ in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)  # (batch, num_aus, num_classes)
        
        # Calculate loss for each AU
        loss = 0
        batch_size = outputs.size(0)
        num_aus = outputs.size(1)
        
        for au_idx in range(num_aus):
            au_output = outputs[:, au_idx, :]  # (batch, num_classes)
            au_target = labels[:, au_idx]  # (batch,)
            loss += criterion(au_output, au_target)
        
        loss = loss / num_aus
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Calculate accuracy
        acc = calculate_accuracy(outputs, labels)
        
        running_loss += loss.item()
        running_acc += acc
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{acc:.4f}'
        })
    
    return running_loss / num_batches, running_acc / num_batches


def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    running_acc = 0.0
    num_batches = 0
    
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc='Validation')
        for images, labels, _, _, _ in pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            
            # Calculate loss
            loss = 0
            num_aus = outputs.size(1)
            
            for au_idx in range(num_aus):
                au_output = outputs[:, au_idx, :]
                au_target = labels[:, au_idx]
                loss += criterion(au_output, au_target)
            
            loss = loss / num_aus
            
            # Calculate accuracy
            acc = calculate_accuracy(outputs, labels)
            
            running_loss += loss.item()
            running_acc += acc
            num_batches += 1
            
            # Store predictions and targets
            predictions = torch.argmax(outputs, dim=2)
            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(labels.cpu().numpy())
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{acc:.4f}'
            })
    
    # Calculate per-AU accuracy
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    au_accuracies = []
    for au_idx in range(num_aus):
        au_acc = np.mean(all_predictions[:, au_idx] == all_targets[:, au_idx])
        au_accuracies.append(au_acc)
    
    return running_loss / num_batches, running_acc / num_batches, au_accuracies


def train_model(model, train_loader, val_loader, num_epochs=50, 
                learning_rate=0.001, device='cuda', save_dir='./checkpoints'):
    """Main training function"""
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Loss function
    criterion = FocalLoss(alpha=1, gamma=2)
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    
    # Learning rate scheduler
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'au_accuracies': []
    }
    
    best_val_acc = 0.0
    
    print(f"Starting training for {num_epochs} epochs...")
    print(f"Device: {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    for epoch in range(num_epochs):
        print(f"\\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 50)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc, au_accuracies = validate(model, val_loader, criterion, device)
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['au_accuracies'].append(au_accuracies)
        
        # Print per-AU accuracies
        print(f"\\nPer-AU Validation Accuracies:")
        au_names = ['AU1', 'AU2', 'AU4', 'AU5', 'AU6', 'AU9', 'AU12', 'AU15', 'AU17', 'AU20', 'AU25', 'AU26']
        for au_name, au_acc in zip(au_names, au_accuracies):
            print(f"  {au_name}: {au_acc:.4f}")
        
        print(f"\\nTrain Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'history': history
            }, os.path.join(save_dir, 'best_model.pth'))
            print(f"Saved best model with validation accuracy: {val_acc:.4f}")
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'history': history
            }, os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pth'))
    
    print(f"\\nTraining completed! Best validation accuracy: {best_val_acc:.4f}")
    
    return history
'''

# Write files
with open('/kaggle/working/model.py', 'w') as f:
    f.write(model_code)

with open('/kaggle/working/dataset.py', 'w') as f:
    f.write(dataset_code)

with open('/kaggle/working/train.py', 'w') as f:
    f.write(train_code)

print("Files created successfully!")
print("Files created in /kaggle/working/:")
print("  - model.py")
print("  - dataset.py")
print("  - train.py")

