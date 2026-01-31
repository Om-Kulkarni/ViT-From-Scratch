import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import wandb
from tqdm import tqdm
import os
import logging
from pathlib import Path

from src.models.vit import VisionTransformer
from src.data.gtsrb_datamodule import GTSRBDataModule

log = logging.getLogger(__name__)


def train(config: DictConfig) -> None:
    """Trains the Vision Transformer model on GTSRB dataset.

    Args:
        config (DictConfig): Hydra configuration object containing model, data, and training parameters.
    """
    # Setup WandB
    wandb.init(
        project=config.project_name,
        name=config.run_name,
        config=OmegaConf.to_container(config, resolve=True),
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

    best_val_acc = 0.0

    wandb.watch(model, criterion, log="all", log_freq=10)

    for epoch in range(config.epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.epochs}")

        for images, labels in progress_bar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()

            # Gradient Clipping
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            progress_bar.set_postfix(
                {"loss": loss.item(), "acc": 100 * correct / total}
            )

        train_acc = 100 * correct / total
        avg_train_loss = train_loss / len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_acc = 100 * val_correct / val_total
        avg_val_loss = val_loss / len(val_loader)

        scheduler.step()

        log.info(
            f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%, Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%"
        )

        wandb.log(
            {
                "train_loss": avg_train_loss,
                "train_acc": train_acc,
                "val_loss": avg_val_loss,
                "val_acc": val_acc,
                "lr": optimizer.param_groups[0]["lr"],
                "epoch": epoch + 1,
            }
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

            # Create weights directory
            weights_dir = Path("weights")
            weights_dir.mkdir(parents=True, exist_ok=True)

            save_path = weights_dir / "best_model.pth"

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "config": OmegaConf.to_container(config, resolve=True),
                },
                save_path,
            )
            wandb.save(str(save_path))
            log.info(f"Saved new best model with Acc: {val_acc:.2f}% to {save_path}")

    wandb.finish()


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(config: DictConfig) -> None:
    """Entry point for training.

    Args:
        config (DictConfig): Hydra configuration object.
    """
    train(config)


if __name__ == "__main__":
    main()
