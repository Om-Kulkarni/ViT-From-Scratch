import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    """Multi-Head Self-Attention module.

    Args:
        embed_dims (int): Embedding dimension. Defaults to 128.
        num_heads (int): Number of attention heads. Defaults to 4.
    """

    def __init__(self, embed_dims: int = 128, num_heads: int = 4):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_heads = num_heads

        assert (
            embed_dims % num_heads == 0
        ), "Embedding dimension must be divisible by number of heads"

        self.head_dim = embed_dims // num_heads

        self.qkv_proj = nn.Linear(embed_dims, embed_dims * 3)
        self.out_proj = nn.Linear(embed_dims, embed_dims)

    def forward(self, x: torch.Tensor, return_attention: bool = False) -> torch.Tensor:
        """Forward pass of MultiHeadAttention.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, embed_dims).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, seq_len, embed_dims).
        """
        batch_size, seq_len, _ = x.shape

        qkv = self.qkv_proj(x)

        # [B, N, 3*E] -> [B, N, 3, H, D] -> [3, B, H, N, D]
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)

        q, k, v = qkv[0], qkv[1], qkv[2]

        # [B, H, N, D] * [B, H, D, N] -> [B, H, N, N]
        attn_scores = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim**0.5)
        attn_weights = attn_scores.softmax(dim=-1)

        # [B, H, N, N] * [B, H, N, D] -> [B, H, N, D]
        attn_output = torch.matmul(attn_weights, v)

        # [B, H, N, D] -> [B, N, H, D] -> [B, N, E]
        attn_output = attn_output.permute(0, 2, 1, 3)
        attn_output = attn_output.reshape(batch_size, seq_len, self.embed_dims)

        output = self.out_proj(attn_output)
        if return_attention:
            return output, attn_weights

        return output
