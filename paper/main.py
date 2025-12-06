import torch
import torch.nn as nn
import os
from model import create_model
from dataset import get_data_loaders
from train import train_model


def main():
    # Configuration
    config = {
        # Dataset paths (Kaggle paths)
        'images_dir': '/kaggle/input/disfa/Images',
        'labels_dir': '/kaggle/input/disfa/Labels',
        'landmarks_dir': '/kaggle/input/disfa/FaceLandmarks',
        
        # DISFA+ subjects (9 subjects)
        'subjects': ['SN001', 'SN003', 'SN004', 'SN007', 'SN009', 'SN010', 'SN013', 'SN025', 'SN027'],
        
        # Train/Val split (use 7 subjects for training, 2 for validation)
        'train_subjects': ['SN001', 'SN003', 'SN004', 'SN007', 'SN009', 'SN010', 'SN013'],
        'val_subjects': ['SN025', 'SN027'],
        
        # Training parameters
        'num_aus': 12,
        'batch_size': 32,
        'num_epochs': 50,
        'learning_rate': 0.001,
        'image_size': 224,
        'num_workers': 4,
        
        # Model saving
        'save_dir': '/kaggle/working/checkpoints',
        'model_save_path': '/kaggle/working/best_model.pth',
    }
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create data loaders
    print("Loading dataset...")
    train_loader, val_loader = get_data_loaders(
        images_dir=config['images_dir'],
        labels_dir=config['labels_dir'],
        landmarks_dir=config['landmarks_dir'],
        train_subjects=config['train_subjects'],
        val_subjects=config['val_subjects'],
        batch_size=config['batch_size'],
        num_workers=config['num_workers'],
        image_size=config['image_size']
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    
    # Create model
    print("Creating model...")
    model = create_model(num_aus=config['num_aus'], pretrained=True)
    model = model.to(device)
    
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Train model
    print("\nStarting training...")
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config['num_epochs'],
        learning_rate=config['learning_rate'],
        device=device,
        save_dir=config['save_dir']
    )
    
    # Save final model
    print("\nSaving final model...")
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'history': history
    }, config['model_save_path'])
    
    print(f"Model saved to: {config['model_save_path']}")
    
    # Print final results
    print("\n" + "="*50)
    print("Training Summary")
    print("="*50)
    print(f"Best Validation Accuracy: {max(history['val_acc']):.4f}")
    print(f"Final Training Accuracy: {history['train_acc'][-1]:.4f}")
    print(f"Final Validation Accuracy: {history['val_acc'][-1]:.4f}")
    
    # Print per-AU final accuracies
    print("\nFinal Per-AU Validation Accuracies:")
    au_names = ['AU1', 'AU2', 'AU4', 'AU5', 'AU6', 'AU9', 'AU12', 'AU15', 'AU17', 'AU20', 'AU25', 'AU26']
    final_au_accs = history['au_accuracies'][-1]
    for au_name, au_acc in zip(au_names, final_au_accs):
        print(f"  {au_name}: {au_acc:.4f}")


if __name__ == '__main__':
    main()

