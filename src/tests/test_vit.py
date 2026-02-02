import torch
from src.models.vit import VisionTransformer


def test_vision_transformer_output_shape():
    """Tests the VisionTransformer forward pass.

    Verifies that the output tensor has the shape (batch_size, num_classes).
    """
    img_size = (64, 64)
    patch_size = 8
    in_channels = 3
    num_classes = 10
    embed_dim = 64
    depth = 2
    num_heads = 4
    batch_size = 2

    model = VisionTransformer(
        img_size=img_size,
        patch_size=patch_size,
        in_channels=in_channels,
        num_classes=num_classes,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
    )

    x = torch.randn(batch_size, in_channels, *img_size)
    output = model(x)

    assert output.shape == (batch_size, num_classes)


def test_vision_transformer_default_args():
    """Tests VisionTransformer initialization with default arguments.

    Verifies that defaults are valid and the model produces the expected output shape
    (1, 43) for the GTSRB dataset.
    """
    model = VisionTransformer()
    x = torch.randn(1, 3, 64, 64)
    output = model(x)
    assert output.shape == (1, 43)  # Default num_classes is 43 (GTSRB)
