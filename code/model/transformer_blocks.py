"""
Transformer blocks for Vision Transformer.
"""
#transformer_blocks.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .attention import MultiHeadAttention


class MLP(nn.Module):
    """
    MLP module for Transformer blocks.
    
    Args:
        dim: Input dimension
        hidden_dim: Hidden dimension
        dropout: Dropout rate
    """
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dropout: float = 0.0
    ):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor
        """
        return self.net(x)


class TransformerBlock(nn.Module):
    """
    Transformer encoder block with pre-norm architecture.
    
    Args:
        dim: Input dimension
        num_heads: Number of attention heads
        mlp_dim: MLP hidden dimension
        dropout: Dropout rate
        attention_dropout: Dropout rate for attention weights
    """
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_dim: int,
        dropout: float = 0.0,
        attention_dropout: float = 0.0
    ):
        super().__init__()
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        
        # Multi-head attention
        self.attention = MultiHeadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            attention_dropout=attention_dropout
        )
        
        # MLP block
        self.mlp = MLP(
            dim=dim,
            hidden_dim=mlp_dim,
            dropout=dropout
        )
        
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor
            mask: Optional attention mask
            
        Returns:
            Output tensor
        """
        # Attention block with residual connection
        attn_output = self.attention(self.norm1(x), mask)
        x = x + attn_output
        
        # MLP block with residual connection
        mlp_output = self.mlp(self.norm2(x))
        x = x + mlp_output
        
        return x


class TransformerEncoder(nn.Module):
    """
    Transformer encoder consisting of multiple transformer blocks.
    
    Args:
        dim: Input dimension
        depth: Number of transformer blocks
        num_heads: Number of attention heads
        mlp_dim: MLP hidden dimension
        dropout: Dropout rate
        attention_dropout: Dropout rate for attention weights
    """
    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        mlp_dim: int,
        dropout: float = 0.0,
        attention_dropout: float = 0.0
    ):
        super().__init__()
        
        # Create transformer blocks
        self.layers = nn.ModuleList([
            TransformerBlock(
                dim=dim,
                num_heads=num_heads,
                mlp_dim=mlp_dim,
                dropout=dropout,
                attention_dropout=attention_dropout
            )
            for _ in range(depth)
        ])
        
        # Final layer normalization
        self.norm = nn.LayerNorm(dim)
        
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor
            mask: Optional attention mask
            
        Returns:
            Output tensor
        """
        # Apply transformer blocks
        for layer in self.layers:
            x = layer(x, mask)
        
        # Apply final normalization
        x = self.norm(x)
        
        return x


class ViTClassifier(nn.Module):
    """
    Final classification head for Vision Transformer.
    
    Args:
        in_features: Input dimension
        num_classes: Number of classes
        use_cls_token: Whether to use class token for classification
    """
    def __init__(
        self,
        in_features: int,
        num_classes: int,
        use_cls_token: bool = True
    ):
        super().__init__()
        
        self.use_cls_token = use_cls_token
        
        if not use_cls_token:
            # If not using class token, apply global average pooling
            self.pool = nn.Identity()  # Will use mean in forward
        else:
            # If using class token, just extract it
            self.pool = nn.Identity()
        
        # Classification head
        self.head = nn.Linear(in_features, num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim)
              If use_cls_token is True, assumes the first token is the class token
              
        Returns:
            Class logits of shape (batch_size, num_classes)
        """
        if self.use_cls_token:
            # Extract class token
            x = x[:, 0]
        else:
            # Apply global average pooling over token dimension
            x = torch.mean(x, dim=1)
        
        # Apply classification head
        x = self.head(x)
        
        return x