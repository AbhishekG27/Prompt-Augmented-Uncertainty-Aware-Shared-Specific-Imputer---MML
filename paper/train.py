import torch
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
        print(f"\nEpoch {epoch+1}/{num_epochs}")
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
        print(f"\nPer-AU Validation Accuracies:")
        au_names = ['AU1', 'AU2', 'AU4', 'AU5', 'AU6', 'AU9', 'AU12', 'AU15', 'AU17', 'AU20', 'AU25', 'AU26']
        for au_name, au_acc in zip(au_names, au_accuracies):
            print(f"  {au_name}: {au_acc:.4f}")
        
        print(f"\nTrain Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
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
    
    print(f"\nTraining completed! Best validation accuracy: {best_val_acc:.4f}")
    
    return history

