"""
Configuration settings for Vision Transformer project.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Tuple

@dataclass
class DataConfig:
    """Data configuration"""
    dataset_name: str = "fashion_mnist"  # or "cifar100"
    img_size: int = 224  # Standard ViT input size
    data_dir: str = "./data"
    batch_size: int = 64
    num_workers: int = 4
    val_split: float = 0.1  # Fraction of training data used for validation
    
    # Dataset-specific metadata
    in_channels: int = 3  # 3 channels (RGB)
    patch_size: int = 16  # Size of image patches
    
    @property
    def num_classes(self) -> int:
        """Get number of classes based on dataset name"""
        if self.dataset_name == "fashion_mnist":
            return 10
        elif self.dataset_name == "cifar100":
            return 100
        else:
            raise ValueError(f"Unknown dataset: {self.dataset_name}")
    
    @property
    def num_patches(self) -> int:
        """Calculate number of patches per image"""
        return (self.img_size // self.patch_size) ** 2

@dataclass
class ModelConfig:
    """Vision Transformer model configuration"""
    # Architecture parameters
    hidden_dim: int = 768  # Embedding dimension
    num_layers: int = 12  # Number of transformer layers
    num_heads: int = 12  # Number of attention heads
    mlp_dim: int = 3072  # MLP dimension (4 * hidden_dim is common)
    dropout: float = 0.1  # Dropout rate
    attention_dropout: float = 0.0  # Attention dropout rate
    
    # Additional settings
    use_cls_token: bool = True  # Whether to use CLS token for classification
    use_positional_embedding: bool = True  # Whether to use positional embeddings
    use_hybrid: bool = False  # Whether to use hybrid CNN-ViT architecture

@dataclass
class TrainingConfig:
    """Training configuration"""
    num_epochs: int = 100
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 10000
    max_grad_norm: float = 1.0
    label_smoothing: float = 0.1
    
    # Optimizer settings
    optimizer: str = "adamw"  # "adam", "adamw", or "sgd"
    
    # LR scheduler settings
    lr_scheduler: str = "cosine"  # "cosine", "linear", "constant", or "step"
    lr_scheduler_patience: int = 10  # For ReduceLROnPlateau
    lr_scheduler_factor: float = 0.1  # For ReduceLROnPlateau
    
    # Early stopping
    early_stopping_patience: int = 20
    
    # Model checkpointing
    checkpoint_dir: str = "./checkpoints"
    save_top_k: int = 3
    
    # Logging
    log_dir: str = "./logs"
    log_every_n_steps: int = 50

@dataclass
class Config:
    """Main configuration object"""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

def get_fashion_mnist_config() -> Config:
    """Get configuration for Fashion MNIST dataset"""
    config = Config()
    
    # Update model configuration for Fashion MNIST
    config.model.hidden_dim = 512
    config.model.num_layers = 6
    config.model.num_heads = 8
    config.model.mlp_dim = 2048
    
    # Set dataset name
    config.data.dataset_name = "fashion_mnist"
    
    return config

def get_cifar100_config() -> Config:
    """Get configuration for CIFAR-100 dataset"""
    config = Config()
    
    # Set dataset name
    config.data.dataset_name = "cifar100"
    
    return config

if __name__ == "__main__":
    # Test the configuration
    fashion_config = get_fashion_mnist_config()
    cifar_config = get_cifar100_config()
    
    print("Fashion MNIST Configuration:")
    print(f"Number of classes: {fashion_config.data.num_classes}")
    print(f"Model hidden dimension: {fashion_config.model.hidden_dim}")
    print(f"Number of patches: {fashion_config.data.num_patches}")
    
    print("\nCIFAR-100 Configuration:")
    print(f"Number of classes: {cifar_config.data.num_classes}")
    print(f"Model hidden dimension: {cifar_config.model.hidden_dim}")
    print(f"Number of patches: {cifar_config.data.num_patches}")
