"""
Multi-head self-attention mechanism for Vision Transformer.
"""
#attention.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class MultiHeadAttention(nn.Module):
    """
    Multi-head self-attention mechanism.
    
    Args:
        embed_dim: Embedding dimension
        num_heads: Number of attention heads
        dropout: Dropout rate
        attention_dropout: Dropout rate for attention weights
    """
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
    ):
        super().__init__()
        
        assert embed_dim % num_heads == 0, "Embedding dimension must be divisible by number of heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5  # Scale factor for attention
        
        # Linear projections for queries, keys, values
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        
        # Output projection
        self.proj = nn.Linear(embed_dim, embed_dim)
        
        # Dropout layers
        self.attn_dropout = nn.Dropout(attention_dropout)
        self.proj_dropout = nn.Dropout(dropout)
        
    def forward(
        self, 
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim)
            mask: Optional attention mask
            
        Returns:
            Output tensor of shape (batch_size, seq_len, embed_dim)
        """
        batch_size, seq_len, _ = x.shape
        
        # Linear projection and reshape for multi-head attention
        qkv = self.qkv(x)  # (batch_size, seq_len, 3 * embed_dim)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch_size, num_heads, seq_len, head_dim)
        
        # Split into queries, keys, values
        q, k, v = qkv[0], qkv[1], qkv[2]  # Each of shape (batch_size, num_heads, seq_len, head_dim)
        
        # Compute attention scores
        attn = torch.matmul(q, k.transpose(-2, -1))  # (batch_size, num_heads, seq_len, seq_len)
        attn = attn * self.scale  # Scale attention scores
        
        # Apply attention mask if provided
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float('-inf'))
        
        # Apply softmax and dropout
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)
        
        # Apply attention weights to values
        out = torch.matmul(attn, v)  # (batch_size, num_heads, seq_len, head_dim)
        
        # Reshape back to original dimensions
        out = out.permute(0, 2, 1, 3)  # (batch_size, seq_len, num_heads, head_dim)
        out = out.reshape(batch_size, seq_len, self.embed_dim)  # (batch_size, seq_len, embed_dim)
        
        # Final linear projection and dropout
        out = self.proj(out)
        out = self.proj_dropout(out)
        
        return out


class AttentionWithOutputs(nn.Module):
    """
    Multi-head self-attention mechanism that also returns attention weights.
    Useful for visualization and analysis.
    
    Args:
        embed_dim: Embedding dimension
        num_heads: Number of attention heads
        dropout: Dropout rate
        attention_dropout: Dropout rate for attention weights
    """
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
    ):
        super().__init__()
        
        self.attention = MultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            attention_dropout=attention_dropout
        )
        
    def forward(
        self, 
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> tuple:
        """
        Forward pass that also returns attention weights.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim)
            mask: Optional attention mask
            
        Returns:
            Tuple of (output tensor, attention weights)
        """
        batch_size, seq_len, _ = x.shape
        
        # Get qkv projections
        qkv = self.attention.qkv(x)  # (batch_size, seq_len, 3 * embed_dim)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.attention.num_heads, self.attention.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch_size, num_heads, seq_len, head_dim)
        
        # Split into queries, keys, values
        q, k, v = qkv[0], qkv[1], qkv[2]  # Each of shape (batch_size, num_heads, seq_len, head_dim)
        
        # Compute attention scores
        attn = torch.matmul(q, k.transpose(-2, -1))  # (batch_size, num_heads, seq_len, seq_len)
        attn = attn * self.attention.scale  # Scale attention scores
        
        # Apply attention mask if provided
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float('-inf'))
        
        # Apply softmax to get attention weights
        attn_weights = F.softmax(attn, dim=-1)
        
        # Apply dropout to attention weights for forward pass
        attn_for_output = self.attention.attn_dropout(attn_weights)
        
        # Apply attention weights to values
        out = torch.matmul(attn_for_output, v)  # (batch_size, num_heads, seq_len, head_dim)
        
        # Reshape back to original dimensions
        out = out.permute(0, 2, 1, 3)  # (batch_size, seq_len, num_heads, head_dim)
        out = out.reshape(batch_size, seq_len, self.attention.embed_dim)  # (batch_size, seq_len, embed_dim)
        
        # Final linear projection and dropout
        out = self.attention.proj(out)
        out = self.attention.proj_dropout(out)
        
        return out, attn_weights