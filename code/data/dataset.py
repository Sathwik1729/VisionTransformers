"""
Dataset handling for Vision Transformer project.
Supports loading Fashion MNIST or CIFAR-100 datasets.
"""
#dataset.py
import os
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import datasets, transforms
from typing import Tuple, Optional, Dict, List
import numpy as np

from .transforms import get_transforms

class ImageDatasetWrapper(Dataset):
    """
    Wrapper around torchvision datasets to handle patching and transformations
    for Vision Transformers.
    """
    def __init__(
        self, 
        dataset_name: str = "fashion_mnist",
        split: str = "train",
        root: str = "./data",
        transform = None,
        download: bool = True
    ):
        """
        Args:
            dataset_name: Name of the dataset ('fashion_mnist' or 'cifar100')
            split: 'train' or 'test'
            root: Root directory where datasets are stored
            transform: Optional transforms to apply
            download: Whether to download the dataset if not found
        """
        self.dataset_name = dataset_name.lower()
        self.split = split
        self.root = root
        
        # Set up transforms if not provided
        self.transform = transform if transform is not None else get_transforms(
            dataset_name=self.dataset_name, 
            split=self.split
        )
        
        # Load the appropriate dataset
        if self.dataset_name == "fashion_mnist":
            self.dataset = datasets.FashionMNIST(
                root=root,
                train=(split == "train"),
                download=download,
                transform=self.transform
            )
            self.num_classes = 10
            self.class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 
                          'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
            
        elif self.dataset_name == "cifar100":
            self.dataset = datasets.CIFAR100(
                root=root,
                train=(split == "train"),
                download=download,
                transform=self.transform
            )
            self.num_classes = 100
            # CIFAR-100 has 100 classes, defining all names would be verbose
            self.class_names = self.dataset.classes
        else:
            raise ValueError(f"Dataset {dataset_name} not supported. Choose 'fashion_mnist' or 'cifar100'")
    
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image, label = self.dataset[idx]
        return image, label
    
    def get_class_name(self, label: int) -> str:
        """Returns the class name for a given label."""
        return self.class_names[label]


def get_data_loaders(
    dataset_name: str = "fashion_mnist",
    batch_size: int = 64,
    val_split: float = 0.1,
    num_workers: int = 4,
    root: str = "./data",
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test data loaders.
    
    Args:
        dataset_name: Name of the dataset ('fashion_mnist' or 'cifar100')
        batch_size: Batch size for the data loaders
        val_split: Fraction of training data to use for validation
        num_workers: Number of workers for data loading
        root: Root directory for datasets
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Create training dataset
    train_dataset = ImageDatasetWrapper(
        dataset_name=dataset_name,
        split="train",
        root=root
    )
    
    # Split training data into train and validation
    val_size = int(len(train_dataset) * val_split)
    train_size = len(train_dataset) - val_size
    
    train_subset, val_subset = random_split(
        train_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)  # For reproducibility
    )
    
    # Create test dataset
    test_dataset = ImageDatasetWrapper(
        dataset_name=dataset_name,
        split="test",
        root=root
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Quick test to ensure the dataset loading works
    train_loader, val_loader, test_loader = get_data_loaders(
        dataset_name="fashion_mnist", 
        batch_size=64
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Get a batch to check shapes
    images, labels = next(iter(train_loader))
    print(f"Image batch shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")