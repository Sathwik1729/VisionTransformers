"""
Embedding layers for Vision Transformer.
"""
#embeddings.py

import torch
import torch.nn as nn
import math
from typing import Tuple

class PatchEmbedding(nn.Module):
    """
    Split image into patches and embed them.
    """
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        
        # Number of patches
        self.num_patches = (img_size // patch_size) ** 2
        
        # Linear projection of flattened patches
        self.projection = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        """
        # Check input dimensions
        batch_size, channels, height, width = x.shape
        assert height == self.img_size and width == self.img_size, \
            f"Input image size ({height}*{width}) doesn't match expected size ({self.img_size}*{self.img_size})"
        assert channels == self.in_channels, \
            f"Input channels ({channels}) doesn't match expected channels ({self.in_channels})"
        
        # Project patches
        x = self.projection(x)  # (batch_size, embed_dim, grid_size, grid_size)
        
        # Flatten spatial dimensions and transpose
        x = x.flatten(2)  # (batch_size, embed_dim, num_patches)
        x = x.transpose(1, 2)  # (batch_size, num_patches, embed_dim)
        
        return x



class PositionalEmbedding(nn.Module):
    """
    Adds positional embeddings to patch embeddings.
    
    Args:
        num_patches: Number of patches
        embed_dim: Embedding dimension
        dropout: Dropout rate
        use_cls_token: Whether to use class token for classification
    """
    def __init__(
        self, 
        num_patches: int, 
        embed_dim: int, 
        dropout: float = 0.1,
        use_cls_token: bool = True
    ):
        super().__init__()
        
        self.num_patches = num_patches
        self.embed_dim = embed_dim
        self.use_cls_token = use_cls_token
        
        # Class token if used
        if self.use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            num_positions = num_patches + 1
        else:
            num_positions = num_patches
        
        # Positional embeddings
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_positions, embed_dim))
        
        # Dropout layer
        self.dropout = nn.Dropout(p=dropout)
        
        # Initialize parameters
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights."""
        if self.use_cls_token:
            nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embedding, std=0.02)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Patch embeddings of shape (batch_size, num_patches, embed_dim)
            
        Returns:
            Patch embeddings with positional information and class token (if used)
        """
        batch_size = x.shape[0]
        
        # Add class token if used
        if self.use_cls_token:
            # Expand class token to batch size
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)
        
        # Add positional embedding
        x = x + self.pos_embedding
        
        # Apply dropout
        x = self.dropout(x)
        
        return x