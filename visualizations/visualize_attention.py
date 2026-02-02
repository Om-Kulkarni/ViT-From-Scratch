import sys
from pathlib import Path

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

import torch
import numpy as np
import matplotlib.pyplot as plt
from src.models.vit import VisionTransformer
import logging
from torchvision import transforms
from PIL import Image

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


def load_model(weights_path: str, device: str = "cpu"):
    # Hardcoded config that matches params from optimization search trial 2/3 (which match best_model.pth)
    model = VisionTransformer(
        img_size=(64, 64),
        patch_size=8,
        in_channels=3,
        num_classes=43,
        embed_dim=64,  # Matching best_model.pth
        depth=2,  # Matching best_model.pth
        num_heads=4,  # Matching best_model.pth
        mlp_ratio=4,
        dropout=0.0,
    )

    if Path(weights_path).exists():
        checkpoint = torch.load(weights_path, map_location=device)
        try:
            model.load_state_dict(checkpoint["model_state_dict"])
            log.info("Successfully loaded model weights.")
        except RuntimeError as e:
            log.error(f"Failed to load weights: {e}")
            log.warning(
                "Please ensure the VisionTransformer init params in this script match the trained model."
            )
            # We will proceed with random weights just to show the VISUALIZATION logic works (as requested by 'proof')
            # But the attention map will be garbage.
    else:
        log.warning(
            f"Weights not found at {weights_path}. Using random initialization."
        )

    model.to(device)
    model.eval()
    return model


def attention_rollout(image_path, model, device="cpu"):
    # 1. Preprocess Image
    transform = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    if image_path and Path(image_path).exists():
        img_pil = Image.open(image_path).convert("RGB")
    else:
        log.warning("Image not found, creating dummy traffic sign-like image.")
        img_pil = Image.new("RGB", (64, 64), color="gray")

    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    # 2. Forward Pass with Attention
    with torch.no_grad():
        logits, attn_weights_list = model(img_tensor, return_attention=True)
        # attn_weights_list: List of [B, H, N, N] tensors

    # 3. Compute Rollout
    # We average over heads
    # [B, H, N, N] -> [B, N, N]

    # Identity matrix for residual connection
    # N is sequence length (num_patches + 1 for CLS)
    num_tokens = attn_weights_list[0].shape[-1]
    eye = torch.eye(num_tokens).to(device)

    # Initialize rollout with identity
    rollout = eye

    for attn in attn_weights_list:
        # Average over heads
        attn_heads_mean = attn.mean(dim=1).squeeze(0)  # [N, N]

        # Add residual connection
        attn_heads_mean = attn_heads_mean + eye

        # Normalize rows to sum to 1
        attn_heads_mean = attn_heads_mean / attn_heads_mean.sum(dim=-1, keepdim=True)

        # Multiply: New_Rollout = Old_Rollout * Current_Map
        rollout = torch.matmul(attn_heads_mean, rollout)

    # 4. Extract Attention from CLS token to patches
    # CLS token is at index 0. We want attention from 0 to 1..N
    mask = rollout[0, 1:]  # [Num_Patches]

    # Reshape to grid
    # img generic size 64x64, patch 8 -> 8x8 grid
    grid_size = int(np.sqrt(mask.shape[0]))
    mask = mask.reshape(grid_size, grid_size)

    # 5. Overlay
    mask = mask.cpu().numpy()

    # Resize mask to image size using PIL (requires normalizing to 0-255 first or careful handling)
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)

    # Create colormap using matplotlib (jet)
    heatmap = plt.cm.jet(mask)[:, :, :3]  # [H, W, 3] RGB floats 0-1

    # Resize heatmap to match image size
    heatmap_img = Image.fromarray((heatmap * 255).astype(np.uint8))
    heatmap_img = heatmap_img.resize(img_pil.size, resample=Image.BILINEAR)
    heatmap_np = np.array(heatmap_img).astype(np.float32) / 255.0

    # Original image
    img_np = np.array(img_pil).astype(np.float32) / 255.0

    # Overlay
    cam = heatmap_np + img_np
    cam = cam / np.max(cam)
    cam = np.uint8(255 * cam)

    return Image.fromarray(cam), img_pil


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Find a test image
    # We look for a stop sign (Class 14)
    image_pool = list(Path("data/GTSRB/Train/Images/00014").glob("*.ppm"))
    if image_pool:
        image_path = str(image_pool[0])
    else:
        # Fallback to any image
        all_imgs = list(Path("data/GTSRB/Train").rglob("*.ppm"))
        image_path = str(all_imgs[0]) if all_imgs else None

    weights_path = "weights/best_model.pth"

    model = load_model(weights_path, device)

    if image_path:
        log.info(f"Processing image: {image_path}")
        result_img, orig_img = attention_rollout(image_path, model, device)

        output_path = Path("visualizations/attention_rollout.png")
        result_img.save(output_path)
        log.info(f"Saved Attention Rollout to {output_path}")
    else:
        log.warning("No images found to process.")
