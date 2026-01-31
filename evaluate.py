import hydra
from omegaconf import DictConfig
import torch
import logging
from pathlib import Path
import matplotlib.pyplot as plt

from src.models.vit import VisionTransformer
from src.data.gtsrb_datamodule import GTSRBDataModule
from src.utils.visualization import visualize_predictions

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="configs", config_name="config")
def evaluate(config: DictConfig) -> None:
    """Evaluates the trained model on the validation set.

    Args:
        config (DictConfig): Hydra configuration object.
    """
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")

    # Data
    dm = GTSRBDataModule(config.data)
    dm.prepare_data()
    _, val_loader = dm.get_dataloaders(batch_size=config.batch_size)

    # Model
    model = VisionTransformer(
        img_size=tuple(config.model.img_size),
        patch_size=config.model.patch_size,
        in_channels=config.model.in_channels,
        num_classes=config.model.num_classes,
        embed_dim=config.model.embed_dim,
        depth=config.model.depth,
        num_heads=config.model.num_heads,
        mlp_ratio=config.model.mlp_ratio,
        dropout=config.model.dropout,
    ).to(device)

    # Load Checkpoint
    checkpoint_path = getattr(config, "checkpoint_path", "weights/best_model.pth")
    checkpoint_path = Path(checkpoint_path)

    if checkpoint_path.exists():
        log.info(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        log.warning(
            f"Checkpoint {checkpoint_path} not found! Using initialized weights."
        )

    model.eval()

    # Get class names
    # ImageFolder.classes gives valid class names
    class_names = val_loader.dataset.dataset.classes

    # Create visualizations directory
    viz_dir = Path("visualizations")
    viz_dir.mkdir(parents=True, exist_ok=True)
    save_path = viz_dir / "predictions.png"

    # Visualization
    visualize_predictions(
        model,
        val_loader,
        device,
        class_names,
        config.data.mean,
        config.data.std,
        num_samples=36,
        save_path=str(save_path),
    )


if __name__ == "__main__":
    evaluate()
