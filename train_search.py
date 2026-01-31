import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import wandb
from tqdm import tqdm
import logging
from pathlib import Path
from typing import Tuple

from src.models.vit import VisionTransformer
from src.data.gtsrb_datamodule import GTSRBDataModule
from src.utils.edge_utils import measure_latency

log = logging.getLogger(__name__)


def train(config: DictConfig) -> Tuple[float, float]:
    """Trains the model and returns accuracy and latency.

    Args:
        config (DictConfig): Hydra configuration.

    Returns:
        Tuple[float, float]: (Final Validation Accuracy, Inference Latency ms)
    """
    # Setup WandB
    wandb.init(
        project=config.project_name,
        group="pareto_search",
        config=OmegaConf.to_container(config, resolve=True),
        reinit=True,
        mode="disabled" if config.get("disable_wandb", False) else "online",
    )

    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")

    # Data
    dm = GTSRBDataModule(config.data)
    dm.prepare_data()
    train_loader, val_loader = dm.get_dataloaders(batch_size=config.batch_size)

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

    # Training Setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=0.01
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs)

    # Train Loop
    log.info(f"Starting training for {config.epochs} epochs...")
    for epoch in range(config.epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        # Tqdm for intra-epoch progress
        progress_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{config.epochs}",
            leave=False,
            dynamic_ncols=True,
        )
        for images, labels in progress_bar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            progress_bar.set_postfix(
                {"loss": f"{loss.item():.4f}", "acc": f"{100 * correct / total:.2f}%"}
            )

        train_acc = 100 * correct / total

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_acc = 100 * val_correct / val_total
        scheduler.step()

        log.info(
            f"Epoch {epoch+1}/{config.epochs} complete. Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%"
        )

        # Log to wandb
        wandb.log(
            {
                "epoch": epoch + 1,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )

    # Final Metrics Calculation
    final_val_acc = val_acc

    # Latency Measurement (Batch Size 1)
    dummy_input = torch.randn(
        1, config.model.in_channels, config.model.img_size[0], config.model.img_size[1]
    ).to(device)

    latency_ms = measure_latency(model, dummy_input)

    log.info(f"Final Val Acc: {final_val_acc:.2f}%, Latency: {latency_ms:.4f} ms")

    wandb.finish()

    # Return both metrics for Multi-Objective Optuna
    return final_val_acc, latency_ms


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(config: DictConfig) -> Tuple[float, float]:
    """Entry point for hyperparameter search.

    Args:
        config (DictConfig): Hydra configuration.

    Returns:
        Tuple[float, float]: (Final Validation Accuracy, Inference Latency ms)
    """
    return train(config)


if __name__ == "__main__":
    main()
