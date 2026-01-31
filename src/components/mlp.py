import torch
from torch import nn


class MLP(nn.Module):
    """Multi-Layer Perceptron.

    Args:
        embed_dim (int): Embedding dimension. Defaults to 128.
        mlp_ratio (int): Ratio of hidden dimension to embedding dimension. Defaults to 4.
        dropout (float): Dropout rate. Defaults to 0.1.
    """

    def __init__(self, embed_dim: int = 128, mlp_ratio: int = 4, dropout: float = 0.1):
        super().__init__()
        hidden_dim = embed_dim * mlp_ratio
        self.layers = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of MLP.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor.
        """
        return self.layers(x)
