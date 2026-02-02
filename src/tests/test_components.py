import torch
import pytest
from src.components.attention import MultiHeadAttention
from src.components.mlp import MLP
from src.components.patch_embed import PatchEmbedding
from src.components.block import EncoderBlock


def test_multi_head_attention():
    """Tests the MultiHeadAttention module.

    Verifies that the output tensor has the correct shape (batch_size, seq_len, embed_dim).
    """
    batch_size = 2
    seq_len = 16
    embed_dim = 64
    num_heads = 4

    mha = MultiHeadAttention(embed_dims=embed_dim, num_heads=num_heads)
    x = torch.randn(batch_size, seq_len, embed_dim)
    output = mha(x)

    assert output.shape == (batch_size, seq_len, embed_dim)


def test_multi_head_attention_invalid_dim():
    """Tests invalid configuration handling in MultiHeadAttention.

    Verifies that an AssertionError is raised when embed_dim is not divisible by num_heads.
    """
    with pytest.raises(AssertionError):
        MultiHeadAttention(embed_dims=64, num_heads=5)  # 64 is not divisible by 5


def test_mlp():
    """Tests the MLP module.

    Verifies that the output tensor has the correct shape (batch_size, seq_len, embed_dim).
    """
    embed_dim = 64
    mlp_ratio = 4
    batch_size = 2
    seq_len = 16

    mlp = MLP(embed_dim=embed_dim, mlp_ratio=mlp_ratio)
    x = torch.randn(batch_size, seq_len, embed_dim)
    output = mlp(x)

    assert output.shape == (batch_size, seq_len, embed_dim)


def test_patch_embedding():
    """Tests the PatchEmbedding module.

    Verifies that the output shape includes the classification token and accurate patch count.
    """
    in_channels = 3
    img_size = (64, 64)
    patch_size = 8
    embed_dim = 64
    batch_size = 2

    patch_embed = PatchEmbedding(
        in_channels=in_channels,
        img_size=img_size,
        patch_size=patch_size,
        embed_dim=embed_dim,
    )

    x = torch.randn(batch_size, in_channels, *img_size)
    output = patch_embed(x)

    num_patches = (img_size[0] // patch_size) * (img_size[1] // patch_size)
    # output shape: (batch, num_patches + 1, embed_dim) due to cls_token
    expected_shape = (batch_size, num_patches + 1, embed_dim)

    assert output.shape == expected_shape


def test_encoder_block():
    """Tests the EncoderBlock module.

    Verifies that the output has the same shape as the input.
    """
    embed_dim = 64
    num_heads = 4
    mlp_ratio = 4
    batch_size = 2
    seq_len = 17  # e.g. 16 patches + 1 cls token

    block = EncoderBlock(embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio)

    x = torch.randn(batch_size, seq_len, embed_dim)
    output = block(x)

    assert output.shape == (batch_size, seq_len, embed_dim)
