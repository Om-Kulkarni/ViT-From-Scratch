import torch
from torch import nn
from src.components.attention import MultiHeadAttention
from src.components.mlp import MLP


class EncoderBlock(nn.Module):
    """Transformer Encoder Block.

    Args:
        embed_dim (int): Embedding dimension. Defaults to 128.
        num_heads (int): Number of attention heads. Defaults to 4.
        mlp_ratio (int): Ratio of MLP hidden dimension to embedding dimension. Defaults to 4.
        dropout (float): Dropout rate. Defaults to 0.1.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.msa = MultiHeadAttention(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_ratio, dropout)

    def forward(self, x: torch.Tensor, return_attention: bool = False) -> torch.Tensor:
        """Forward pass of EncoderBlock.

        Args:
            x (torch.Tensor): Input tensor.
            return_attention (bool): Whether to return attention weights. Defaults to False.

        Returns:
            torch.Tensor: Output tensor.
        """
        if return_attention:
            norm1_x = self.norm1(x)
            attn_output, attn_weights = self.msa(norm1_x, return_attention=True)
            x = x + attn_output
            x = x + self.mlp(self.norm2(x))
            return x, attn_weights

        x = x + self.msa(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x
