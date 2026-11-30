"""Export the CounterStrafePolicy CNN encoder for normalized 720p RGB input.

The output intentionally contains only the convolutional encoder and its
AdaptiveAvgPool2d((2, 3)) equivalent. Input resizing/normalization, the GRU, and
the policy heads are not part of this graph.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from counterstrafe_policy import CounterStrafePolicy  # noqa: E402


INPUT_SHAPE = (1, 3, 720, 1280)
OUTPUT_SHAPE = (1, 288)
DEFAULT_CHECKPOINT = ROOT / "work/cs16/aim-hall-head-1000/checkpoint-01387.pt"
DEFAULT_OUTPUT = ROOT / "work/cs16/aim-hall-head-1000/export/cnn-encoder-720.onnx"


class CnnEncoder720(nn.Module):
    """CNN encoder with fixed pooling matching PyTorch adaptive pooling."""

    def __init__(self, policy: CounterStrafePolicy) -> None:
        super().__init__()
        self.convolutions = nn.Sequential(*(policy.encoder[index] for index in range(6)))
        # The convolutions map 720x1280 to 90x160. The original adaptive
        # windows start at rows 0, 45 and at columns 0, 53, 106. Each window
        # has size 45x54, including the original one-column overlaps.
        self.pool = nn.AvgPool2d(kernel_size=(45, 54), stride=(45, 53))

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.pool(self.convolutions(rgb)).flatten(start_dim=1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export the checkpoint's CNN encoder to fixed-shape FP32 ONNX."
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
        help=f"CounterStrafePolicy checkpoint (default: {DEFAULT_CHECKPOINT})",
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help=f"ONNX output path (default: {DEFAULT_OUTPUT})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError(f"Expected a training checkpoint with state_dict: {checkpoint_path}")

    policy = CounterStrafePolicy(
        device="cpu", action_values=tuple(checkpoint.get("action_values", (-1, 0, 1)))
    )
    policy.load_state_dict(checkpoint["state_dict"], strict=True)
    policy.eval()
    model = CnnEncoder720(policy).eval()

    # Deterministic normalized FP32 RGB input, already at export dimensions.
    generator = torch.Generator(device="cpu").manual_seed(7201280)
    sample = torch.rand(INPUT_SHAPE, generator=generator, dtype=torch.float32)
    with torch.no_grad():
        expected = policy.encoder(sample)
        actual = model(sample)
    if tuple(expected.shape) != OUTPUT_SHAPE or tuple(actual.shape) != OUTPUT_SHAPE:
        raise RuntimeError(
            f"Unexpected PyTorch feature shapes: reference={tuple(expected.shape)}, "
            f"export={tuple(actual.shape)}, expected={OUTPUT_SHAPE}"
        )
    max_abs_error = float((expected - actual).abs().max().item())
    if not torch.allclose(expected, actual, rtol=1e-5, atol=1e-6):
        raise RuntimeError(f"Static pooling differs from PyTorch encoder (max abs error {max_abs_error:.3g})")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        sample,
        str(output_path),
        input_names=["rgb"],
        output_names=["features"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    import onnx

    graph = onnx.load(str(output_path))
    onnx.checker.check_model(graph)
    graph = onnx.shape_inference.infer_shapes(graph)
    input_dims = tuple(dim.dim_value for dim in graph.graph.input[0].type.tensor_type.shape.dim)
    output_dims = tuple(dim.dim_value for dim in graph.graph.output[0].type.tensor_type.shape.dim)
    if input_dims != INPUT_SHAPE or output_dims != OUTPUT_SHAPE:
        raise RuntimeError(f"Unexpected ONNX shapes: input={input_dims}, output={output_dims}")
    resize_nodes = [node.name or node.op_type for node in graph.graph.node if node.op_type == "Resize"]
    if resize_nodes:
        raise RuntimeError(f"Unexpected Resize nodes in fixed-resolution encoder: {resize_nodes}")

    print(f"Checkpoint: {checkpoint_path}")
    print(f"ONNX: {output_path}")
    print(f"Input: rgb {INPUT_SHAPE} FP32 (pre-normalized)")
    print(f"Output: features {OUTPUT_SHAPE} FP32")
    print(f"Opset: {graph.opset_import[0].version}; nodes: {len(graph.graph.node)}; Resize: 0")
    print(f"PyTorch reference max absolute error: {max_abs_error:.9g}")
    print("ONNX checker and inferred-shape validation: passed")


if __name__ == "__main__":
    main()
