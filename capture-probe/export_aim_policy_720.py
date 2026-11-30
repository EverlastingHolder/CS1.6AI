"""Export the checkpoint's 720p CNN, one-step GRU, and actor to ONNX."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from counterstrafe_policy import CounterStrafePolicy  # noqa: E402
from export_cnn_720 import CnnEncoder720, INPUT_SHAPE  # noqa: E402


ACTION_COUNT = 9
HIDDEN_SIZE = 128
FEATURE_SIZE = 288
PREVIOUS_ACTION_SIZE = 8
OUTPUT_PATH = ROOT / "work/cs16/aim-hall-head-1000/export/aim-policy-720.onnx"
CHECKPOINT_PATH = ROOT / "work/cs16/aim-hall-head-1000/checkpoint-01387.pt"


class AimPolicy720(nn.Module):
    """Single recurrent policy step with explicit action and hidden state."""

    def __init__(self, policy: CounterStrafePolicy) -> None:
        super().__init__()
        if len(policy.action_values) != ACTION_COUNT:
            raise ValueError(
                f"Checkpoint has {len(policy.action_values)} actions, expected {ACTION_COUNT}"
            )
        if policy.recurrent.num_layers != 1 or policy.recurrent.bidirectional:
            raise ValueError("Expected a single-layer unidirectional GRU")
        self.cnn = CnnEncoder720(policy)
        self.previous_action_weight = nn.Parameter(
            policy.previous_action_embedding.weight.detach().clone()
        )
        self.weight_ih = nn.Parameter(policy.recurrent.weight_ih_l0.detach().clone())
        self.weight_hh = nn.Parameter(policy.recurrent.weight_hh_l0.detach().clone())
        self.bias_ih = nn.Parameter(policy.recurrent.bias_ih_l0.detach().clone())
        self.bias_hh = nn.Parameter(policy.recurrent.bias_hh_l0.detach().clone())
        self.actor_weight = nn.Parameter(policy.actor.weight.detach().clone())
        self.actor_bias = nn.Parameter(policy.actor.bias.detach().clone())

    def forward(
        self,
        rgb: torch.Tensor,
        previous_action: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        visual = self.cnn(rgb)
        action_embedding = F.linear(previous_action, self.previous_action_weight.t())
        inputs = torch.cat((visual, action_embedding), dim=1)

        input_gates = F.linear(inputs, self.weight_ih, self.bias_ih)
        hidden_gates = F.linear(hidden, self.weight_hh, self.bias_hh)
        input_reset, input_update, input_new = input_gates.split(HIDDEN_SIZE, dim=1)
        hidden_reset, hidden_update, hidden_new = hidden_gates.split(HIDDEN_SIZE, dim=1)

        reset_gate = torch.sigmoid(input_reset + hidden_reset)
        update_gate = torch.sigmoid(input_update + hidden_update)
        new_gate = torch.tanh(input_new + reset_gate * hidden_new)
        next_hidden = (1.0 - update_gate) * new_gate + update_gate * hidden
        logits = F.linear(next_hidden, self.actor_weight, self.actor_bias)
        return logits, next_hidden


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export the checkpoint's full 720p CNN+GRU actor to fixed-shape ONNX."
    )
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    return parser.parse_args()


def _validate_recurrence(policy: CounterStrafePolicy, model: AimPolicy720) -> float:
    generator = torch.Generator(device="cpu").manual_seed(1387)
    frames = torch.rand((4, *INPUT_SHAPE[1:]), generator=generator)
    hidden_reference = policy.initial_state()
    hidden_export = torch.zeros((1, HIDDEN_SIZE), dtype=torch.float32)
    previous_index = 0
    max_error = 0.0

    with torch.no_grad():
        for frame in frames:
            cnn_features = policy.encoder(frame.unsqueeze(0))
            previous_index_tensor = torch.tensor([previous_index], dtype=torch.long)
            action_features = policy.previous_action_embedding(previous_index_tensor)
            recurrent_input = torch.cat((cnn_features, action_features), dim=1).unsqueeze(0)
            reference_sequence, hidden_reference = policy.recurrent(
                recurrent_input, hidden_reference
            )
            reference_logits = policy.actor(reference_sequence)
            previous_action = F.one_hot(
                torch.tensor([previous_index]), num_classes=ACTION_COUNT
            ).to(dtype=torch.float32)
            logits, hidden_export = model(
                frame.unsqueeze(0), previous_action, hidden_export
            )
            expected_logits = reference_logits[0, 0]
            expected_hidden = hidden_reference[0, 0]
            actual_logits = logits[0]
            actual_hidden = hidden_export[0]
            max_error = max(
                max_error,
                float((expected_logits - actual_logits).abs().max().item()),
                float((expected_hidden - actual_hidden).abs().max().item()),
            )
            if not torch.allclose(expected_logits, actual_logits, rtol=1e-5, atol=1e-6):
                raise RuntimeError("Exported actor logits differ from the checkpoint policy")
            if not torch.allclose(expected_hidden, actual_hidden, rtol=1e-5, atol=1e-6):
                raise RuntimeError("Exported GRU state differs from the checkpoint policy")
            previous_index = int(expected_logits.argmax().item())
    return max_error


def _validate_graph(path: Path) -> None:
    import onnx

    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    graph = onnx.shape_inference.infer_shapes(graph)
    input_shapes = {
        value.name: tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim)
        for value in graph.graph.input
    }
    output_shapes = {
        value.name: tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim)
        for value in graph.graph.output
    }
    expected_inputs = {
        "rgb": INPUT_SHAPE,
        "previous_action": (1, ACTION_COUNT),
        "hidden": (1, HIDDEN_SIZE),
    }
    expected_outputs = {
        "logits": (1, ACTION_COUNT),
        "next_hidden": (1, HIDDEN_SIZE),
    }
    if input_shapes != expected_inputs or output_shapes != expected_outputs:
        raise RuntimeError(
            f"Unexpected ONNX signatures: inputs={input_shapes}, outputs={output_shapes}"
        )
    if any(node.op_type in ("GRU", "RNN", "LSTM") for node in graph.graph.node):
        raise RuntimeError("Expected GRU gates to be exported as primitive tensor operations")


def main() -> None:
    args = parse_args()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError(f"Expected a training checkpoint with state_dict: {checkpoint_path}")
    action_values = tuple(checkpoint.get("action_values", ()))
    if action_values != tuple(range(ACTION_COUNT)):
        raise ValueError(f"Rust action indices require checkpoint action_values 0..8, got {action_values}")
    policy = CounterStrafePolicy(device="cpu", action_values=action_values)
    policy.load_state_dict(checkpoint["state_dict"], strict=True)
    policy.eval()
    model = AimPolicy720(policy).eval()

    error = _validate_recurrence(policy, model)
    sample_rgb = torch.rand(INPUT_SHAPE, generator=torch.Generator().manual_seed(7201280))
    sample_action = torch.zeros((1, ACTION_COUNT), dtype=torch.float32)
    sample_action[0, 0] = 1.0
    sample_hidden = torch.zeros((1, HIDDEN_SIZE), dtype=torch.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (sample_rgb, sample_action, sample_hidden),
        str(output_path),
        input_names=["rgb", "previous_action", "hidden"],
        output_names=["logits", "next_hidden"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    _validate_graph(output_path)

    import onnx

    graph = onnx.load(str(output_path))
    print(f"Checkpoint: {checkpoint_path}")
    print(f"ONNX: {output_path}")
    print("Inputs: rgb [1,3,720,1280], previous_action [1,9], hidden [1,128]")
    print("Outputs: logits [1,9], next_hidden [1,128]")
    print(f"Opset: {graph.opset_import[0].version}; nodes: {len(graph.graph.node)}")
    print(f"PyTorch recurrent-chain maximum absolute error: {error:.9g}")
    print("ONNX checker, inferred-shape validation, and primitive-GRU validation: passed")


if __name__ == "__main__":
    main()
