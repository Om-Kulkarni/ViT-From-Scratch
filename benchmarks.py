import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
import os
import io
import json
from pathlib import Path
from typing import Tuple, Dict, Any
import logging

try:
    from rich.console import Console
    from rich.table import Table

    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

try:
    import onnxruntime as ort

    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

from src.models.vit import VisionTransformer
from src.data.gtsrb_datamodule import GTSRBDataModule
from src.utils.edge_utils import (
    measure_latency,
    quantize_to_fp16,
    quantize_to_int8,
    export_to_onnx,
    quantize_onnx_model,
)

log = logging.getLogger(__name__)


def get_model_size_mb(model: nn.Module) -> float:
    """Calculates model size in MB."""
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    size_bytes = buffer.getbuffer().nbytes
    return size_bytes / (1024 * 1024)


def measure_throughput_accuracy(
    model: Any, dataloader: DataLoader, device: torch.device, is_onnx: bool = False
) -> Tuple[float, float, float]:
    """Measures accuracy and throughput on the dataset.

    Args:
        model (Any): PyTorch model or ONNX session.
        dataloader (DataLoader): Validation dataloader.
        device (torch.device): Device to run inference on.
        is_onnx (bool, optional): Whether the model is an ONNX session. Defaults to False.

    Returns:
        Tuple[float, float, float]: Accuracy (%), Throughput (samples/s), Avg Latency (ms).
    """
    correct = 0
    total = 0
    start_time = time.perf_counter()

    if is_onnx:
        input_name = model.get_inputs()[0].name
        label_name = model.get_outputs()[0].name  # Assuming 1 output

        for images, labels in dataloader:
            # ONNX Runtime expects numpy
            img_np = images.numpy()

            # Run inference
            outputs = model.run(None, {input_name: img_np})
            logits = outputs[0]

            predictions = logits.argmax(axis=1)
            correct += (predictions == labels.numpy()).sum()
            total += labels.size(0)

    else:
        model.eval()
        with torch.no_grad():
            for images, labels in dataloader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

    end_time = time.perf_counter()
    total_time = end_time - start_time

    acc = 100 * correct / total
    throughput = total / total_time
    avg_latency = (total_time / total) * 1000  # ms

    return acc, throughput, avg_latency


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(config: DictConfig) -> None:
    """Runs benchmarking (FP32, FP16, INT8, ONNX) for the Vision Transformer.

    Args:
        config (DictConfig): Hydra configuration object.
    """
    # 1. Load Model (FP32)
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")

    # Load best weights if available, otherwise initialized
    weights_path = Path("weights/best_model.pth")
    checkpoint = None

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
    )

    if weights_path.exists():
        log.info(f"Loading weights from {weights_path}")
        checkpoint = torch.load(weights_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        log.warning(
            "No trained weights found at weights/best_model.pth. Using random init."
        )

    model.to(device)

    # 2. Prepare Data (Use Val set as Test set proxy)
    dm = GTSRBDataModule(config.data)
    dm.prepare_data()
    _, test_loader = dm.get_dataloaders(batch_size=config.batch_size)

    # Dummy input for latency / export
    dummy_input = torch.randn(
        1, config.model.in_channels, config.model.img_size[0], config.model.img_size[1]
    ).to(device)

    # 3. Variants
    variants = []

    # --- FP32 ---
    log.info("Benchmarking FP32...")
    fp32_size = get_model_size_mb(model)
    fp32_lat = measure_latency(model, dummy_input)
    fp32_acc, fp32_thru, _ = measure_throughput_accuracy(model, test_loader, device)
    variants.append(
        {
            "Name": "FP32",
            "Size (MB)": fp32_size,
            "Accuracy (%)": fp32_acc,
            "Latency (ms)": fp32_lat,
            "Throughput (samp/s)": fp32_thru,
        }
    )

    # --- FP16 ---
    log.info("Benchmarking FP16...")
    model_fp16 = quantize_to_fp16(
        VisionTransformer(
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
    )  # Create fresh copy
    if checkpoint:
        model_fp16.load_state_dict(checkpoint["model_state_dict"])
        model_fp16.half()  # Convert

    fp16_input = dummy_input.half()
    try:
        fp16_size = get_model_size_mb(model_fp16)
        fp16_lat = measure_latency(model_fp16, fp16_input)

        # Accuracy for FP16 requires casting inputs
        model_fp16.eval()
        correct = 0
        total = 0
        start = time.perf_counter()
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device).half()
                labels = labels.to(device)
                outputs = model_fp16(images)
                _, predicted = torch.max(outputs.data, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
        end = time.perf_counter()
        fp16_acc = 100 * correct / total
        fp16_thru = total / (end - start)

        variants.append(
            {
                "Name": "FP16",
                "Size (MB)": fp16_size,
                "Accuracy (%)": fp16_acc,
                "Latency (ms)": fp16_lat,
                "Throughput (samp/s)": fp16_thru,
            }
        )
    except Exception as e:
        log.error(f"FP16 Benchmarking failed: {e}")

    # --- INT8 ---
    log.info("Benchmarking INT8 (Dynamic)...")
    model_int8 = VisionTransformer(
        img_size=tuple(config.model.img_size),
        patch_size=config.model.patch_size,
        in_channels=config.model.in_channels,
        num_classes=config.model.num_classes,
        embed_dim=config.model.embed_dim,
        depth=config.model.depth,
        num_heads=config.model.num_heads,
        mlp_ratio=config.model.mlp_ratio,
        dropout=config.model.dropout,
    )
    if checkpoint:
        model_int8.load_state_dict(checkpoint["model_state_dict"])

    # Move measurement to CPU
    int8_device = torch.device("cpu")
    input_int8 = dummy_input.to(int8_device)

    int8_size = get_model_size_mb(model_int8)
    int8_lat = measure_latency(model_int8, input_int8)

    # Run acc/thru on CPU
    try:
        int8_acc, int8_thru, _ = measure_throughput_accuracy(
            model_int8, test_loader, int8_device
        )
        variants.append(
            {
                "Name": "INT8 (Dyn)",
                "Size (MB)": int8_size,
                "Accuracy (%)": int8_acc,
                "Latency (ms)": int8_lat,
                "Throughput (samp/s)": int8_thru,
            }
        )
    except Exception as e:
        log.error(f"INT8 Benchmarking failed: {e}")

    # --- ONNX ---
    log.info("Benchmarking ONNX...")
    onnx_path = "weights/model.onnx"
    export_to_onnx(model, dummy_input, onnx_path)

    if ONNX_AVAILABLE:
        onnx_size = os.path.getsize(onnx_path) / (1024 * 1024)

        # Create session
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if torch.cuda.is_available()
            else ["CPUExecutionProvider"]
        )
        ort_sess = ort.InferenceSession(onnx_path, providers=providers)

        # Latency (Batch 1)
        input_name = ort_sess.get_inputs()[0].name
        dummy_np = dummy_input.cpu().float().numpy()

        # Warmup
        for _ in range(10):
            ort_sess.run(None, {input_name: dummy_np})

        start = time.perf_counter()
        for _ in range(100):
            ort_sess.run(None, {input_name: dummy_np})
        end = time.perf_counter()
        onnx_lat = ((end - start) / 100) * 1000

        # Acc / Thru
        onnx_acc, onnx_thru, _ = measure_throughput_accuracy(
            ort_sess, test_loader, torch.device("cpu"), is_onnx=True
        )

        variants.append(
            {
                "Name": "ONNX",
                "Size (MB)": onnx_size,
                "Accuracy (%)": onnx_acc,
                "Latency (ms)": onnx_lat,
                "Throughput (samp/s)": onnx_thru,
            }
        )

        # --- INT8 ONNX ---
        # Reuse existing ONNX runtime check logic implicitly or create new block

    if ONNX_AVAILABLE:
        log.info("Benchmarking INT8 ONNX...")
        onnx_int8_path = "weights/model_int8.onnx"
        if quantize_onnx_model(onnx_path, onnx_int8_path):
            onnx_int8_size = os.path.getsize(onnx_int8_path) / (1024 * 1024)

            # Create session
            ort_sess_int8 = ort.InferenceSession(onnx_int8_path, providers=providers)
            # Latency (Batch 1)
            # Warmup
            for _ in range(10):
                ort_sess_int8.run(None, {input_name: dummy_np})

            start = time.perf_counter()
            for _ in range(100):
                ort_sess_int8.run(None, {input_name: dummy_np})
            end = time.perf_counter()
            onnx_int8_lat = ((end - start) / 100) * 1000

            # Acc / Thru
            onnx_int8_acc, onnx_int8_thru, _ = measure_throughput_accuracy(
                ort_sess_int8, test_loader, torch.device("cpu"), is_onnx=True
            )

            variants.append(
                {
                    "Name": "INT8 ONNX",
                    "Size (MB)": onnx_int8_size,
                    "Accuracy (%)": onnx_int8_acc,
                    "Latency (ms)": onnx_int8_lat,
                    "Throughput (samp/s)": onnx_int8_thru,
                }
            )
        else:
            log.warning("Skipping INT8 ONNX benchmark.")
    else:
        log.warning("ONNX Runtime not available. Skipping ONNX benchmark.")

    # 4. Print Table
    if RICH_AVAILABLE:
        console = Console()
        table = Table(title="Edge Deployment Benchmarks")

        table.add_column("Model Variant", style="cyan", no_wrap=True)
        table.add_column("Size (MB)", justify="right", style="magenta")
        table.add_column("Accuracy (%)", justify="right", style="green")
        table.add_column("Latency (ms)", justify="right", style="yellow")
        table.add_column("Throughput (samp/s)", justify="right", style="blue")

        for v in variants:
            table.add_row(
                v["Name"],
                f"{v['Size (MB)']:.2f}",
                f"{v['Accuracy (%)']:.2f}",
                f"{v['Latency (ms)']:.4f}",
                f"{v['Throughput (samp/s)']:.2f}",
            )

        console.print(table)
    else:
        print(
            "Model Variant | Size (MB) | Accuracy (%) | Latency (ms) | Throughput (samp/s)"
        )
        for v in variants:
            print(
                f"{v['Name']} | {v['Size (MB)']:.2f} | {v['Accuracy (%)']:.2f} | {v['Latency (ms)']:.4f} | {v['Throughput (samp/s)']:.2f}"
            )

    # Save to JSON for visualization
    output_dir = Path("visualizations")
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "benchmark_results.json", "w") as f:
        json.dump(variants, f, indent=4)
    log.info(f"Benchmark results saved to {output_dir / 'benchmark_results.json'}")


if __name__ == "__main__":
    main()
