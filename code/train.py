"""
Training script for Vision Transformer.
"""
#train.py

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import time
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# Import project modules
from data.dataset import get_data_loaders
from model.vit import create_vit_model
from utils.config import get_fashion_mnist_config, get_cifar100_config


def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
    epoch,
    log_interval=10
):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    progress_bar = tqdm(enumerate(train_loader), total=len(train_loader))
    for batch_idx, (inputs, targets) in progress_bar:
        # Move data to device
        inputs, targets = inputs.to(device), targets.to(device)
        
        # Zero the parameter gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        # Backward pass and optimize
        loss.backward()
        optimizer.step()
        
        # Update statistics
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        # Update progress bar
        if (batch_idx + 1) % log_interval == 0 or (batch_idx + 1) == len(train_loader):
            progress_bar.set_description(
                f"Epoch: {epoch+1} | "
                f"Loss: {running_loss / (batch_idx + 1):.3f} | "
                f"Acc: {100. * correct / total:.2f}% ({correct}/{total})"
            )
    
    # Return epoch statistics
    return {
        'loss': running_loss / len(train_loader),
        'accuracy': 100. * correct / total
    }


def validate(model, val_loader, criterion, device):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        progress_bar = tqdm(enumerate(val_loader), total=len(val_loader))
        for batch_idx, (inputs, targets) in progress_bar:
            # Move data to device
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # Update statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Update progress bar
            progress_bar.set_description(
                f"Validation | "
                f"Loss: {running_loss / (batch_idx + 1):.3f} | "
                f"Acc: {100. * correct / total:.2f}% ({correct}/{total})"
            )
    
    # Return validation statistics
    return {
        'loss': running_loss / len(val_loader),
        'accuracy': 100. * correct / total
    }


def train(config, device, output_dir):
    """Main training function."""
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Set up data loaders
    train_loader, val_loader, test_loader = get_data_loaders(
        dataset_name=config.data.dataset_name,
        batch_size=config.data.batch_size,
        val_split=config.data.val_split,
        num_workers=config.data.num_workers,
        root=config.data.data_dir
    )
    
    # Create model
    model = create_vit_model(config)
    model = model.to(device)
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss(label_smoothing=config.training.label_smoothing)
    
    if config.training.optimizer.lower() == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay
        )
    elif config.training.optimizer.lower() == "adamw":
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay
        )
    elif config.training.optimizer.lower() == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=config.training.learning_rate,
            momentum=0.9,
            weight_decay=config.training.weight_decay
        )
    else:
        raise ValueError(f"Optimizer {config.training.optimizer} not supported")
    
    # Learning rate scheduler
    if config.training.lr_scheduler.lower() == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=config.training.num_epochs
        )
    elif config.training.lr_scheduler.lower() == "step":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=30,
            gamma=0.1
        )
    elif config.training.lr_scheduler.lower() == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=config.training.lr_scheduler_factor,
            patience=config.training.lr_scheduler_patience,
            verbose=True
        )
    else:
        scheduler = None
    
    # Training loop
    best_accuracy = 0
    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    
    for epoch in range(config.training.num_epochs):
        # Train for one epoch
        train_stats = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch
        )
        
        # Validate the model
        val_stats = validate(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device
        )
        
        # Save statistics
        train_losses.append(train_stats['loss'])
        train_accs.append(train_stats['accuracy'])
        val_losses.append(val_stats['loss'])
        val_accs.append(val_stats['accuracy'])
        
        # Update learning rate
        if scheduler is not None:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_stats['accuracy'])
            else:
                scheduler.step()
        
        # Save model if it's the best so far
        if val_stats['accuracy'] > best_accuracy:
            best_accuracy = val_stats['accuracy']
            model_path = os.path.join(output_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': val_stats['accuracy'],
                'val_loss': val_stats['loss'],
            }, model_path)
            print(f"Saved best model with accuracy {best_accuracy:.2f}% to {model_path}")
        
        # Print epoch summary
        print(f"Epoch {epoch+1}/{config.training.num_epochs} summary:")
        print(f"  Train Loss: {train_stats['loss']:.4f}, Train Acc: {train_stats['accuracy']:.2f}%")
        print(f"  Val Loss: {val_stats['loss']:.4f}, Val Acc: {val_stats['accuracy']:.2f}%")
        print(f"  Best Val Acc: {best_accuracy:.2f}%")
        print(f"  Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
    
    # Plot training curves
    plot_training_curves(
        train_losses=train_losses,
        val_losses=val_losses,
        train_accs=train_accs,
        val_accs=val_accs,
        output_dir=output_dir
    )
    
    # Final checkpoint
    final_model_path = os.path.join(output_dir, 'final_model.pth')
    torch.save({
        'epoch': config.training.num_epochs - 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_accuracy': val_stats['accuracy'],
        'val_loss': val_stats['loss'],
    }, final_model_path)
    print(f"Saved final model to {final_model_path}")
    
    # Evaluate on test set
    test_stats = validate(
        model=model,
        val_loader=test_loader,
        criterion=criterion,
        device=device
    )
    print(f"Test Loss: {test_stats['loss']:.4f}, Test Acc: {test_stats['accuracy']:.2f}%")
    
    return model, best_accuracy


def plot_training_curves(train_losses, val_losses, train_accs, val_accs, output_dir):
    """Plot training and validation curves."""
    plt.figure(figsize=(12, 5))
    
    # Plot losses
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    
    # Plot accuracies
    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Train Accuracy')
    plt.plot(val_accs, label='Val Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'))
    plt.close()


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Train Vision Transformer')
    parser.add_argument('--dataset', type=str, default='fashion_mnist', 
                        choices=['fashion_mnist', 'cifar100'],
                        help='Dataset name (default: fashion_mnist)')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Batch size (default: 64)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs (default: 100)')
    parser.add_argument('--lr', type=float, default=3e-4,
                        help='Learning rate (default: 3e-4)')
    parser.add_argument('--output-dir', type=str, default='./outputs',
                        help='Output directory (default: ./outputs)')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='Disable CUDA training')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Set device
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"Using device: {device}")
    
    # Get config
    if args.dataset == 'fashion_mnist':
        config = get_fashion_mnist_config()
    else:
        config = get_cifar100_config()
    
    # Update config with command line arguments
    config.data.batch_size = args.batch_size
    config.training.num_epochs = args.epochs
    config.training.learning_rate = args.lr
    
    # Create output directory with timestamp
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(args.output_dir, f"{args.dataset}_{timestamp}")
    
    # Print configuration
    print(f"Configuration:")
    print(f"  Dataset: {config.data.dataset_name}")
    print(f"  Batch size: {config.data.batch_size}")
    print(f"  Epochs: {config.training.num_epochs}")
    print(f"  Learning rate: {config.training.learning_rate}")
    print(f"  Output directory: {output_dir}")
    
    # Train the model
    model, best_accuracy = train(config, device, output_dir)
    
    print(f"Training complete! Best validation accuracy: {best_accuracy:.2f}%")


if __name__ == "__main__":
    main()