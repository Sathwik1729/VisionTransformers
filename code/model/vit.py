#DRIVE LINK
#https://drive.google.com/file/d/1k4OGJn3G5LVt-v96kGXyjMAuDTXI0mEY/view?usp=sharing


import torch
import torch.nn as nn
from .transformer_blocks import TransformerEncoder
from .embeddings import PositionalEmbedding

class VisionTransformer(nn.Module):
    """
    Vision Transformer implementation with regularization and real-world data handling
    """
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_channels=3,
        num_classes=10,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_dim=3072,
        dropout=0.1,
        attention_dropout=0.0,
        use_cls_token=True
    ):
        super().__init__()
        
        # Calculate number of patches
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        
        # Patch embedding
        self.patch_embedding = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        
        # Positional embedding with dropout
        self.positional_embedding = PositionalEmbedding(
            num_patches=self.num_patches,
            embed_dim=embed_dim,
            dropout=dropout,
            use_cls_token=use_cls_token
        )
        
        # Transformer encoder
        self.transformer = TransformerEncoder(
            dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_dim=mlp_dim,
            dropout=dropout,
            attention_dropout=attention_dropout
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes)
        )
        
        # Flag for using class token
        self.use_cls_token = use_cls_token
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)
    
    def forward_features(self, x):
        # Convert image to patches
        x = self.patch_embedding(x)  # (B, C, H, W) -> (B, E, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, E, H/P, W/P) -> (B, N, E)
        
        # Add positional embeddings
        x = self.positional_embedding(x)
        
        # Apply transformer
        x = self.transformer(x)
        
        # Get classification token or global average pooling
        if self.use_cls_token:
            x = x[:, 0]  # Use CLS token
        else:
            x = x.mean(dim=1)  # Global average pooling
        
        return x
    
    def forward(self, x):
        x = self.forward_features(x)
        x = self.classifier(x)
        return x

class HybridVisionTransformer(nn.Module):
    """
    Hybrid Vision Transformer with CNN stem for better real-world performance
    """
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_channels=3,
        num_classes=10,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_dim=3072,
        dropout=0.1,
        attention_dropout=0.0,
        use_cls_token=True
    ):
        super().__init__()
        
        # CNN stem instead of patch embedding
        self.cnn_stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(64, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )
        
        # Calculate new effective image size and patch count
        self.effective_img_size = img_size // 8  # After 3 stride-2 operations
        self.num_patches = (self.effective_img_size // patch_size) ** 2
        
        # Positional embedding with dropout
        self.positional_embedding = PositionalEmbedding(
            num_patches=self.num_patches,
            embed_dim=embed_dim,
            dropout=dropout,
            use_cls_token=use_cls_token
        )
        
        # Transformer encoder
        self.transformer = TransformerEncoder(
            dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_dim=mlp_dim,
            dropout=dropout,
            attention_dropout=attention_dropout
        )
        
        # Classification head
        self.classifier = ViTClassifier(
            in_features=embed_dim,
            num_classes=num_classes,
            use_cls_token=use_cls_token
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv2d):
            torch.nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
    
    def forward_features(self, x):
        # Process through CNN stem
        x = self.cnn_stem(x)
        # Reshape to sequence format
        x = x.flatten(2).transpose(1, 2)  # (B, C, H, W) -> (B, H*W, C)
        # Add positional embeddings
        x = self.positional_embedding(x)
        # Apply transformer
        x = self.transformer(x)
        return x
    
    def forward(self, x):
        features = self.forward_features(x)
        logits = self.classifier(features)
        return logits

        
def create_vit_model(config):
    """
    Create a Vision Transformer model based on configuration
    """
    # Get configuration parameters with defaults if not specified
    img_size = getattr(config.data, 'img_size', 224)
    patch_size = getattr(config.data, 'patch_size', 16)
    in_channels = getattr(config.data, 'in_channels', 3)
    num_classes = getattr(config.data, 'num_classes', 10)
    dim = getattr(config.model, 'dim', 768)
    depth = getattr(config.model, 'depth', 12)
    heads = getattr(config.model, 'heads', 12)
    mlp_dim = getattr(config.model, 'mlp_dim', 3072)
    dropout = getattr(config.model, 'dropout', 0.1)
    emb_dropout = getattr(config.model, 'emb_dropout', 0.1)
    use_hybrid = getattr(config.model, 'use_hybrid', False)
    
    # Create model based on configuration
    if use_hybrid:
        return HybridVisionTransformer(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            num_classes=num_classes,
            embed_dim=dim,
            depth=depth,
            num_heads=heads,
            mlp_dim=mlp_dim,
            dropout=dropout,
            attention_dropout=emb_dropout,
            use_cls_token=True
        )
    else:
        return VisionTransformer(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            num_classes=num_classes,
            embed_dim=dim,
            depth=depth,
            num_heads=heads,
            mlp_dim=mlp_dim,
            dropout=dropout,
            attention_dropout=emb_dropout,
            use_cls_token=True
        )
