import torch
from torch import nn
from src.components.patch_embed import PatchEmbedding
from src.components.block import EncoderBlock


class VisionTransformer(nn.Module):
    """Vision Transformer Model.

    Args:
        img_size (tuple[int, int]): Image size (height, width). Defaults to (64, 64).
        patch_size (int): Patch size. Defaults to 8.
        in_channels (int): Number of input channels. Defaults to 3.
        num_classes (int): Number of classes. Defaults to 43.
        embed_dim (int): Embedding dimension. Defaults to 128.
        depth (int): Number of encoder blocks. Defaults to 6.
        num_heads (int): Number of attention heads. Defaults to 4.
        mlp_ratio (int): Ratio of MLP hidden dimension. Defaults to 4.
        dropout (float): Dropout rate. Defaults to 0.1.
    """

    def __init__(
        self,
        img_size: tuple[int, int] = (64, 64),
        patch_size: int = 8,
        in_channels: int = 3,
        num_classes: int = 43,
        embed_dim: int = 128,
        depth: int = 6,
        num_heads: int = 4,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.patch_embed = PatchEmbedding(in_channels, img_size, patch_size, embed_dim)

        self.encoder = nn.ModuleList(
            [
                EncoderBlock(embed_dim, num_heads, mlp_ratio, dropout)
                for _ in range(depth)
            ]
        )

        self.norm = nn.LayerNorm(embed_dim)

        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of VisionTransformer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Logits.
        """
        x = self.patch_embed(x)

        for layer in self.encoder:
            x = layer(x)

        x = self.norm(x)

        # Extract cls token [B, N, E] -> [B, E]
        cls_token = x[:, 0]

        # Prediction
        logits = self.head(cls_token)
        return logits
