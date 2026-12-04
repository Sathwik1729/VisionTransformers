import torch
import torchvision.transforms as T

def get_transforms(dataset_name: str, split: str):
    """
    Get appropriate transforms for dataset and split with enhanced preprocessing
    for real-world data compatibility.
    """
    if dataset_name == "fashion_mnist":
        # Fashion MNIST is grayscale, we'll convert to 3 channels for compatibility
        if split == "train":
            return T.Compose([
                T.RandomHorizontalFlip(),
                T.RandomRotation(15),  # Increased rotation
                T.ColorJitter(brightness=0.2, contrast=0.2),  # Add color variation
                T.ToTensor(),
                T.Normalize((0.2860,), (0.3530,)),  # Fashion MNIST mean and std
                T.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x),  # Convert to 3 channels
                T.Resize((224, 224), antialias=True),  # Resize to standard ViT input size
            ])
        else:
            return T.Compose([
                T.ToTensor(),
                T.Normalize((0.2860,), (0.3530,)),
                T.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x),  # Convert to 3 channels
                T.Resize((224, 224), antialias=True),
            ])
    elif dataset_name == "cifar100":
        # CIFAR-100 is already RGB
        if split == "train":
            return T.Compose([
                T.RandomCrop(32, padding=4),
                T.RandomHorizontalFlip(),
                T.RandomRotation(15),  # Added rotation
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),  # Added color jitter
                T.ToTensor(),
                T.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),  # CIFAR-100 mean and std
                T.Resize((224, 224), antialias=True),  # Resize to standard ViT input size
            ])
        else:
            return T.Compose([
                T.ToTensor(),
                T.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
                T.Resize((224, 224), antialias=True),
            ])
    else:
        raise ValueError(f"Dataset {dataset_name} not supported. Choose 'fashion_mnist' or 'cifar100'")

def get_robust_transforms(split="train"):
    """
    Get more aggressive transforms for domain generalization
    """
    if split == "train":
        return T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomRotation(20),
            T.RandomResizedCrop(224, scale=(0.8, 1.0)),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            T.RandomGrayscale(p=0.2),  # Sometimes convert to grayscale during training
            T.RandomPerspective(distortion_scale=0.2, p=0.5),
            T.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            T.ToTensor(),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # General normalization
        ])
    else:
        return T.Compose([
            T.Resize((224, 224), antialias=True),
            T.ToTensor(),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
