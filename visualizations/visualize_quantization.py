import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


def load_benchmarks(json_path: str):
    if not Path(json_path).exists():
        log.error(f"{json_path} does not exist. Run benchmarks.py first.")
        return []

    with open(json_path, "r") as f:
        data = json.load(f)
    return data


def plot_quantization_impact(data):
    if not data:
        return

    # Filter for relevant variants if needed, or take all
    # Expected: FP32, FP16, INT8 (Dyn), ONNX

    names = [d["Name"] for d in data]
    latencies = [d["Latency (ms)"] for d in data]
    sizes = [d["Size (MB)"] for d in data]

    x = np.arange(len(names))
    width = 0.35  # width of bars

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Bar 1: Latency (Left Axis)
    ax1.set_xlabel("Model Variant")
    ax1.set_ylabel("Latency (ms) [Lower is better]", color="tab:blue")
    rects1 = ax1.bar(
        x - width / 2, latencies, width, label="Latency", color="tab:blue", alpha=0.7
    )
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    # Bar 2: Size (Right Axis)
    ax2 = ax1.twinx()  # instantiate a second axes that shares the same x-axis
    ax2.set_ylabel("Model Size (MB) [Lower is better]", color="tab:orange")
    rects2 = ax2.bar(
        x + width / 2, sizes, width, label="Size", color="tab:orange", alpha=0.7
    )
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    # Add labels
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)

    # Legend
    # Combine legends from both axes
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        ncol=2,
    )

    plt.title("Quantization Impact: Latency vs. Model Size")
    plt.tight_layout()

    output_path = Path("visualizations/quantization_impact.png")
    plt.savefig(output_path, dpi=300)
    log.info(f"Saved Quantization Plot to {output_path}")


if __name__ == "__main__":
    benchmark_file = "visualizations/benchmark_results.json"
    data = load_benchmarks(benchmark_file)
    plot_quantization_impact(data)
