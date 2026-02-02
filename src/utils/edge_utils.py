import time
import torch
import torch.nn as nn
import torch.quantization
import numpy as np
from pathlib import Path
from typing import Union, Tuple
import logging

try:
    from onnxruntime.quantization import quantize_dynamic, QuantType

    ONNX_QUANT_AVAILABLE = True
except ImportError:
    ONNX_QUANT_AVAILABLE = False

log = logging.getLogger(__name__)


def measure_latency(
    model: nn.Module, input_tensor: torch.Tensor, warmups: int = 10, reps: int = 100
) -> float:
    """Measures the inference latency of a model.

    Args:
        model (nn.Module): The model to benchmark.
        input_tensor (torch.Tensor): Input tensor for the model.
        warmups (int, optional): Number of warmup iterations. Defaults to 10.
        reps (int, optional): Number of measurement repetitions. Defaults to 100.

    Returns:
        float: Mean latency in milliseconds.
    """
    model.eval()
    device = input_tensor.device

    # Warmup
    with torch.no_grad():
        for _ in range(warmups):
            _ = model(input_tensor)

    # Synchronization for CUDA
    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.no_grad():
        for _ in range(reps):
            _ = model(input_tensor)

    if device.type == "cuda":
        torch.cuda.synchronize()

    end_time = time.perf_counter()

    avg_time_seconds = (end_time - start_time) / reps
    return avg_time_seconds * 1000  # Convert to ms


def quantize_to_fp16(model: nn.Module) -> nn.Module:
    """Converts the model to FP16 (Half Precision).

    Args:
        model (nn.Module): The model to convert.

    Returns:
        nn.Module: The converted model in FP16.
    """
    # Note: This is an in-place operation usually, but we return for clarity.
    # To avoid modifying the original if needed, caller should deepcopy.
    return model.half()


def quantize_to_int8(model: nn.Module) -> nn.Module:
    """Converts the model to INT8 using dynamic quantization for Linear layers.

    Args:
        model (nn.Module): The model to convert.

    Returns:
        nn.Module: The quantized model.
    """
    # We must ensure model is on CPU for dynamic quantization in PyTorch usually
    # as of many versions, though GPU quantized kernels exist.
    # Standard dynamic quantization is often CPU based.
    # We will assume CPU for compatibility/simplicity unless specified otherwise.
    model.cpu()

    quantized_model = torch.quantization.quantize_dynamic(
        model, {nn.Linear}, dtype=torch.qint8  # Specify layers to quantize
    )
    return quantized_model


def export_to_onnx(
    model: nn.Module,
    input_tensor: torch.Tensor,
    file_path: Union[str, Path],
    opset_version: int = 12,
) -> None:
    """Exports the model to ONNX format.

    Args:
        model (nn.Module): The model to export.
        input_tensor (torch.Tensor): Example input tensor.
        file_path (Union[str, Path]): Path to save the ONNX model.
        opset_version (int, optional): ONNX opset version. Defaults to 12.
    """
    model.eval()
    # Ensure input and model are on the same device (CPU preferred for export stability)
    model.cpu()
    input_tensor = input_tensor.cpu()

    output_path = Path(file_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        input_tensor,
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )


def quantize_onnx_model(
    onnx_path: Union[str, Path], output_path: Union[str, Path]
) -> bool:
    """Quantizes an ONNX model to INT8 (Dynamic).

    Args:
        onnx_path (Union[str, Path]): Path to correct ONNX model.
        output_path (Union[str, Path]): Path to save quantized model.

    Returns:
        bool: True if successful, False otherwise.
    """
    if not ONNX_QUANT_AVAILABLE:
        log.warning(
            "ONNX Quantization not available (onnxruntime not installed or missing quantization)."
        )
        return False

    try:
        quantize_dynamic(
            model_input=str(onnx_path),
            model_output=str(output_path),
            weight_type=QuantType.QUInt8,
        )
        return True
    except Exception as e:
        log.error(f"ONNX Quantization failed: {e}")
        return False
