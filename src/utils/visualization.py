import torch
import matplotlib.pyplot as plt
import numpy as np


def visualize_predictions(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    class_names: list[str],
    mean: list[float],
    std: list[float],
    num_samples: int = 36,
) -> None:
    """Visualizes predictions on a grid.

    Args:
        model (torch.nn.Module): Trained model.
        loader (torch.utils.data.DataLoader): DataLoader to sample from.
        device (torch.device): Device to run predictions on.
        class_names (list[str]): List of class names.
        mean (list[float]): Normalization mean.
        std (list[float]): Normalization std.
        num_samples (int): Number of samples to visualize. Defaults to 36.
    """
    model.eval()
    sample_images = []
    sample_labels = []

    for images, labels in loader:
        for i in range(len(images)):
            if len(sample_images) < num_samples:
                sample_images.append(images[i])
                sample_labels.append(labels[i])
            else:
                break
        if len(sample_images) == num_samples:
            break

    images_to_predict = torch.stack(sample_images).to(device)
    labels_true = torch.tensor(sample_labels).to(device)

    with torch.no_grad():
        logits = model(images_to_predict)
        predictions = torch.argmax(logits, dim=1)

    mean_t = torch.tensor(mean).to(device)
    std_t = torch.tensor(std).to(device)

    rows = int(np.sqrt(num_samples))
    cols = int(np.ceil(num_samples / rows))

    plt.figure(figsize=(15, 15))
    for i in range(num_samples):
        plt.subplot(rows, cols, i + 1)

        img = images_to_predict[i].permute(1, 2, 0) * std_t + mean_t
        img = torch.clamp(img, 0, 1).cpu().numpy()

        plt.imshow(img)

        true_label = class_names[labels_true[i].item()]
        pred_label = class_names[predictions[i].item()]

        color = "green" if pred_label == true_label else "red"
        plt.title(f"T: {true_label}\nP: {pred_label}", color=color, fontsize=10)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig("predictions.png")
    print("Saved visualization to predictions.png")
    plt.close()
