"""
Evaluation script for Vision Transformer.

Evaluates a trained model on test data and generates performance metrics.
"""

#evaluate.py

import os
import argparse
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

# Import project modules
from data.dataset import get_data_loaders, ImageDatasetWrapper
from model.vit import create_vit_model
from utils.config import get_fashion_mnist_config, get_cifar100_config
from utils.visualization import plot_confusion_matrix

def evaluate_model(model, test_loader, criterion, device):
    """
    Evaluate the model on test data.
    
    Args:
        model: The trained model
        test_loader: DataLoader for test data
        criterion: Loss function
        device: Device to run evaluation on
        
    Returns:
        Dictionary containing evaluation metrics
    """
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    
    # For confusion matrix
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        progress_bar = tqdm(enumerate(test_loader), total=len(test_loader))
        for batch_idx, (inputs, targets) in progress_bar:
            # Move data to device
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # Update statistics
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Store predictions and targets for confusion matrix
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
            # Update progress bar
            progress_bar.set_description(
                f"Test | "
                f"Loss: {test_loss / (batch_idx + 1):.3f} | "
                f"Acc: {100. * correct / total:.2f}% ({correct}/{total})"
            )
    
    # Calculate metrics
    accuracy = 100. * correct / total
    avg_loss = test_loss / len(test_loader)
    
    # Create confusion matrix
    cm = confusion_matrix(all_targets, all_preds)
    
    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'predictions': all_preds,
        'targets': all_targets
    }

def load_model(model_path, config, device):
    """
    Load a trained model from checkpoint.
    
    Args:
        model_path: Path to the model checkpoint
        config: Model configuration
        device: Device to load the model on
        
    Returns:
        Loaded model
    """
    model = create_vit_model(config)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    return model

def visualize_results(results, dataset, output_dir):
    """
    Visualize evaluation results.
    
    Args:
        results: Dictionary of evaluation results
        dataset: Dataset wrapper for class names
        output_dir: Directory to save visualizations
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    plot_confusion_matrix(
        results['confusion_matrix'],
        dataset.class_names,
        normalize=True,
        title=f'Confusion Matrix (Accuracy: {results["accuracy"]:.2f}%)'
    )
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
    plt.close()
    
    # Save results to text file
    with open(os.path.join(output_dir, 'evaluation_results.txt'), 'w') as f:
        f.write(f"Test Loss: {results['loss']:.4f}\n")
        f.write(f"Test Accuracy: {results['accuracy']:.2f}%\n")
        f.write("\nClass-wise Accuracy:\n")
        
        # Calculate per-class accuracy
        cm = results['confusion_matrix']
        class_accuracy = np.diag(cm) / np.sum(cm, axis=1)
        
        for i, (class_name, acc) in enumerate(zip(dataset.class_names, class_accuracy)):
            f.write(f"{i}. {class_name}: {acc * 100:.2f}%\n")

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Evaluate Vision Transformer')
    parser.add_argument('--model-path', type=str, required=True,
                        help='Path to the trained model checkpoint')
    parser.add_argument('--dataset', type=str, default='fashion_mnist',
                        choices=['fashion_mnist', 'cifar100'],
                        help='Dataset name (default: fashion_mnist)')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Batch size (default: 64)')
    parser.add_argument('--output-dir', type=str, default='./evaluation',
                        help='Output directory (default: ./evaluation)')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='Disable CUDA evaluation')
    
    args = parser.parse_args()
    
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
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load model
    model = load_model(args.model_path, config, device)
    print(f"Loaded model from {args.model_path}")
    
    # Create data loaders
    _, _, test_loader = get_data_loaders(
        dataset_name=config.data.dataset_name,
        batch_size=config.data.batch_size,
        val_split=config.data.val_split,
        num_workers=config.data.num_workers,
        root=config.data.data_dir
    )
    
    # Create dataset for class names
    dataset = ImageDatasetWrapper(
        dataset_name=config.data.dataset_name,
        split="test",
        root=config.data.data_dir
    )
    
    # Define loss function
    criterion = nn.CrossEntropyLoss()
    
    # Evaluate model
    print("Evaluating model on test set...")
    results = evaluate_model(model, test_loader, criterion, device)
    
    # Visualize results
    print("Generating visualizations...")
    visualize_results(results, dataset, args.output_dir)
    
    print(f"Evaluation complete! Results saved to {args.output_dir}")
    print(f"Test Accuracy: {results['accuracy']:.2f}%")

if __name__ == "__main__":
    main()
