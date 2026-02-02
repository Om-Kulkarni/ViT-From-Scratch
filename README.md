# ViT-From-Scratch: Multi-Objective ViT for Edge Deployment

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Hydra](https://img.shields.io/badge/Config-Hydra-89b8cd)
![Optuna](https://img.shields.io/badge/Opt-Optuna-blue)
![ONNX](https://img.shields.io/badge/Edge-ONNX-lightgrey)

A production-grade implementation of **Vision Transformer (ViT)** from scratch on the GTSRB dataset, featuring **Multi-Objective Neural Architecture Search (NAS)** to balance Accuracy vs. Latency for edge deployment.

## 🚀 Key Features
*   **ViT From Scratch**: Clean, modular implementation of Vision Transformer `src/models/vit.py`.
*   **Pareto Optimization**: Uses **Optuna (NSGA-II/TPE)** to find architectures that maximize Accuracy while minimizing Latency.
*   **Edge Benchmarking**: Automated pipeline to compare **FP32, FP16, INT8, and ONNX** runtimes.
*   **Production Checkpoints**: Hydra-based configuration management and WandB logging.

---

## 🛠️ Installation

This project uses `uv` for dependency management, but supports standard pip as well.

```bash
# Clone the repository
git clone https://github.com/your-username/ViT-From-Scratch.git
cd ViT-From-Scratch

# Install dependencies
uv sync
# OR
pip install -r requirements.txt
```

**Key Dependencies:**
*   `torch`, `torchvision`
*   `hydra-core`, `hydra-optuna-sweeper`
*   `wandb`
*   `onnx`, `onnxruntime`, `onnxscript`
*   `rich`

---

## 🏃 Usage

### 1. Standard Training
Train the default ViT model (Depth 6, Heads 4):
```bash
uv run python train.py
```

### 2. Multi-Objective Search (NAS)
Find the best model architecture by balancing **Val Accuracy** and **Inference Latency**.
```bash
uv run python train_search.py +experiment=pareto_search
```
*   **Objectives**: Maximize Accuracy, Minimize Latency.
*   **Search Space**: Depth {2,4,6}, Embed Dim {64,128}, Heads {2,4}, Patch Size {4,8}.
*   **Output**: Logs the Pareto Frontier (e.g., "Depth 2, Embed 64 is 3x faster than baseline").

### 3. Edge Benchmarking
After training (or finding) a model, benchmark it across different formats to see the edge performance gains.
```bash
# Example: Benchmark the "Edge Optimized" tiny model
uv run python benchmarks.py model.depth=2 model.embed_dim=64 model.num_heads=4
```

**Sample Output:**
| Variant | Size (MB) | Accuracy (%) | Latency (ms) | Speedup |
| :--- | :--- | :--- | :--- | :--- |
| **FP32** | 0.47 | 99.44 | 0.35 | 1.0x |
| **ONNX** | **0.10** | **99.44** | **0.26** | **1.35x** |

---

## 📂 Project Structure

```text
├── configs/                # Hydra configurations
│   ├── config.yaml         # Main config (training defaults)
│   ├── experiment/         # Search experiments (pareto_search.yaml)
│   ├── model/              # Model structure configs
├── src/
│   ├── components/         # ViT blocks (PatchEmbed, Attention, etc.)
│   ├── data/               # GTSRB Datamodules
│   ├── models/             # VisionTransformer assembly
│   └── utils/              # Edge utils (quantization, ONNX export)
├── train.py                # Standard training script
├── train_search.py         # Search/Optimization script
├── benchmarks.py           # Deployment benchmarking dashboard
└── README.md
```

## 📊 Results
Using this pipeline, we successfully compressed the baseline ViT by **4.7x** (0.47MB -> 0.10MB) and achieved **0.26ms latency** on edge hardware without losing accuracy (>99.4%).

---

## 🧪 Testing

To ensure the reliability of the codebase, a comprehensive suite of unit tests is provided.

### Running Tests

You can run the full test suite using `uv` and `pytest`:

```bash
uv run python -m pytest src/tests
```

### Test Coverage
- **Components**: `Attention`, `MLP`, `PatchEmbed`, `Block`.
- **Models**: `VisionTransformer` (Output shapes, Defaults).
- **Data**: `GTSRBDataModule` (Mocked downloads, Dataloaders).
- **Utils**: `Latency`, `Quantization` (FP16, INT8), `ONNX Export`.
