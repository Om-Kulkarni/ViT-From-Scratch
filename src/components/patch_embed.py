import torch
from torch import nn


class PatchEmbedding(nn.Module):
    """Turns a 2D image into 1D sequences of learnable embedding vectors.

    Args:
        in_channels (int): Number of input channels. Defaults to 3.
        img_size (tuple[int, int]): Image size (height, width). Defaults to (64, 64).
        patch_size (int): Size of each patch. Defaults to 8.
        embed_dim (int): Embedding dimension. Defaults to 128.
    """

    def __init__(
        self,
        in_channels: int = 3,
        img_size: tuple[int, int] = (64, 64),
        patch_size: int = 8,
        embed_dim: int = 128,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (img_size[0] // self.patch_size) * (
            img_size[1] // self.patch_size
        )

        self.embedding_layer = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        self.flatten = nn.Flatten(start_dim=2, end_dim=3)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_token = nn.Parameter(torch.randn(1, self.num_patches + 1, embed_dim))
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of PatchEmbedding.

        Args:
            x (torch.Tensor): Input tensor of shape (batch, channels, height, width).

        Returns:
            torch.Tensor: Output tensor of shape (batch, num_patches + 1, embed_dim).
        """
        batch_size = x.shape[0]

        x = self.embedding_layer(x)
        x = self.flatten(x)
        x = x.transpose(1, 2)

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        x = x + self.pos_token
        x = self.dropout(x)
        return x
