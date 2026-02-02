import torch
from torch import nn
import pytest
from src.utils.edge_utils import (
    measure_latency,
    quantize_to_fp16,
    quantize_to_int8,
    export_to_onnx,
)


class SimpleModel(nn.Module):
    """A simple linear model for testing purposes."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 2)

    def forward(self, x):
        return self.fc(x)


def test_measure_latency():
    """Tests the measure_latency utility function.

    Verifies that the function returns a positive float value for latency.
    """
    model = SimpleModel()
    x = torch.randn(1, 10)
    latency = measure_latency(model, x, warmups=2, reps=5)
    assert isinstance(latency, float)
    assert latency > 0


def test_quantize_to_fp16():
    """Tests variable precision quantization (FP16).

    Verifies that the model is converted to a module with FP16 parameters.
    """
    model = SimpleModel()
    assert next(model.parameters()).dtype == torch.float32

    quantized_model = quantize_to_fp16(model)

    assert isinstance(quantized_model, nn.Module)
    assert next(quantized_model.parameters()).dtype == torch.float16


def test_quantize_to_int8():
    """Tests dynamic INT8 quantization.

    Verifies that the quantized model is a valid module and can perform inference.
    """
    model = SimpleModel()
    quantized_model = quantize_to_int8(model)
    assert isinstance(quantized_model, nn.Module)

    x = torch.randn(1, 10)
    output = quantized_model(x)
    assert output.shape == (1, 2)


def test_export_to_onnx(tmp_path):
    """Tests ONNX export functionality.

    Verifies that an ONNX model file is created at the specified path.
    """
    model = SimpleModel()
    x = torch.randn(1, 10)
    save_path = tmp_path / "test_model.onnx"

    export_to_onnx(model, x, save_path)

    assert save_path.exists()
