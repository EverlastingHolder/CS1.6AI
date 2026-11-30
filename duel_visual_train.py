"""Export, score and update the screen-based trigger policy for local duels."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np


FEATURE_COUNT = 6
INITIAL_WEIGHTS = (0.75, -2.0, -2.0, 0.0, 0.0, 0.0)
DISCOUNT = 0.95


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_weights(path: Path | None) -> np.ndarray:
    values = read_json(path)["weights"] if path else INITIAL_WEIGHTS
    weights = np.asarray(values, dtype=np.float32)
    if weights.shape != (FEATURE_COUNT,) or not np.isfinite(weights).all():
        raise ValueError("Expected six finite fire policy weights")
    return weights


def export(args: argparse.Namespace) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    if args.detector.resolve() == args.output.resolve():
        raise ValueError("Use a separate path for the model with a learned fire policy")
    model = onnx.load(args.detector)
    graph = model.graph
    outputs = {output.name: output for output in graph.output}
    if ("detection" not in outputs or not outputs.keys() <= {
            "detection", "cover_scores", "aim_point", "visibility_scores"}
            or len(outputs) != len(graph.output) or len(graph.input) != 1):
        raise ValueError("Expected compact detection with optional cover, aim and visibility outputs")
    if [d.dim_value for d in outputs["detection"].type.tensor_type.shape.dim] != [1, 6]:
        raise ValueError("Expected compact detection shape [1, 6]")
    shape = [dimension.dim_value for dimension in graph.input[0].type.tensor_type.shape.dim]
    if len(shape) != 4 or shape[:2] != [1, 3] or min(shape[2:]) < 4 or any(v % 4 for v in shape[2:]):
        raise ValueError("Expected fixed model input [1, 3, H, W] with stride four")
    height, width = (value // 4 for value in shape[2:])
    constants = {
        "fire_w": np.array([width], dtype=np.float32),
        "fire_h": np.array([height], dtype=np.float32),
        "fire_center": np.array([0.5], dtype=np.float32),
        "fire_size_min": np.array(-12.0, dtype=np.float32),
        "fire_size_max": np.array(0.0, dtype=np.float32),
        "fire_bias": np.ones((1, 1), dtype=np.float32),
        "fire_weights": load_weights(args.weights).reshape(FEATURE_COUNT, 1),
    }
    for name, value in constants.items():
        graph.initializer.append(numpy_helper.from_array(value, name))

    def node(op: str, output: str, *inputs: str, **attrs) -> None:
        graph.node.append(helper.make_node(op, list(inputs), [output], name=output, **attrs))

    parts = ("index", "score", "offset_x", "offset_y", "log_width", "log_height")
    for channel, name in enumerate(parts):
        index = f"fire_{name}_column"
        graph.initializer.append(numpy_helper.from_array(np.array([channel], dtype=np.int64), index))
        node("Gather", f"fire_{name}", "detection", index, axis=1)
    node("Div", "fire_row_fraction", "fire_index", "fire_w")
    node("Floor", "fire_row", "fire_row_fraction")
    node("Mul", "fire_row_start", "fire_row", "fire_w")
    node("Sub", "fire_column", "fire_index", "fire_row_start")
    for axis, cell, extent in (("x", "fire_column", "fire_w"), ("y", "fire_row", "fire_h")):
        node("Sigmoid", f"fire_offset_{axis}_unit", f"fire_offset_{axis}")
        node("Add", f"fire_cell_{axis}", cell, f"fire_offset_{axis}_unit")
        node("Div", f"fire_unit_{axis}", f"fire_cell_{axis}", extent)
        node("Sub", f"fire_delta_{axis}", f"fire_unit_{axis}", "fire_center")
        node("Abs", f"fire_error_{axis}", f"fire_delta_{axis}")
    for dimension in ("width", "height"):
        node("Clip", f"fire_clip_{dimension}", f"fire_log_{dimension}", "fire_size_min", "fire_size_max")
        node("Exp", f"fire_{dimension}", f"fire_clip_{dimension}")
    node("Sigmoid", "fire_confidence", "fire_score")
    node("Concat", "fire_features", "fire_bias", "fire_error_x", "fire_error_y",
         "fire_width", "fire_height", "fire_confidence", axis=1)
    node("MatMul", "fire_logit", "fire_features", "fire_weights")
    graph.output.extend([
        helper.make_tensor_value_info("fire_features", TensorProto.FLOAT, [1, FEATURE_COUNT]),
        helper.make_tensor_value_info("fire_logit", TensorProto.FLOAT, [1, 1]),
    ])
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, args.output)
    print(json.dumps({"model": str(args.output), "weights": load_weights(args.weights).tolist()}))


def score(args: argparse.Namespace) -> None:
    from duel_visual_reward import build_rewarded_decisions

    report = read_json(args.report)
    unmatched_taps = [] if args.skip_unmatched_taps else None
    rows = build_rewarded_decisions(report, args.server_log, unmatched_taps=unmatched_taps)
    summary = {
        "rounds_played": report["rounds"],
        "rounds_with_scored_decisions": len({row["round"] for row in rows}),
        "decisions": len(rows),
        "shots": sum(row["shoot"] for row in rows),
        "hits": sum(row["hit"] is True for row in rows),
    }
    if unmatched_taps is not None:
        summary["excluded_rounds"] = unmatched_taps
    write_json(args.output, {"summary": summary, "decisions": rows})
    print(json.dumps(summary))


def discounted_returns(rows: list[dict]) -> np.ndarray:
    result = np.empty(len(rows), dtype=np.float32)
    running = 0.0
    round_id = None
    for index in reversed(range(len(rows))):
        row = rows[index]
        if row["round"] != round_id:
            running = 0.0
            round_id = row["round"]
        running = float(row["reward"]) + DISCOUNT * running
        result[index] = running
    return result


def weighted_loss(logits: np.ndarray, shots: np.ndarray, returns: np.ndarray) -> float:
    return float(np.mean(returns * (np.logaddexp(0.0, logits) - shots * logits)))


def update(args: argparse.Namespace) -> None:
    import torch
    import torch_directml

    rows = read_json(args.rollout)["decisions"]
    weights = load_weights(args.weights)
    if not rows or not any(row["shoot"] and row["hit"] is not None for row in rows):
        raise ValueError("The GPU update requires at least one server-confirmed shot")
    features = np.asarray([row["features"] for row in rows], dtype=np.float32)
    shots = np.asarray([row["shoot"] for row in rows], dtype=np.float32)
    returns = discounted_returns(rows)
    if (features.shape != (len(rows), FEATURE_COUNT)
            or not np.isfinite(features).all() or not np.isfinite(returns).all()):
        raise ValueError("Rollout has invalid policy features or returns")
    logits = features @ weights
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0)))
    if not np.allclose(probabilities, [row["probability"] for row in rows], rtol=1e-5, atol=2e-6):
        raise ValueError("Rollout probabilities do not match the supplied weights")
    if not ((0 < probabilities) & (probabilities < 1)).all():
        raise ValueError("Policy probabilities must support both actions in every training state")

    device = torch_directml.device(args.adapter)
    adapter_name = torch_directml.device_name(args.adapter).rstrip("\x00")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*(fall back|falling back|fallback).*")
        gpu_features = torch.tensor(features, device=device)
        gpu_weights = torch.tensor(weights[:, None], device=device, requires_grad=True)
        gpu_shots = torch.tensor(shots[:, None], device=device)
        gpu_returns = torch.tensor(returns[:, None], device=device)
        started = perf_counter()
        gpu_probabilities = torch.sigmoid(gpu_features @ gpu_weights)
        log_policy = gpu_shots * gpu_probabilities.log() + (1.0 - gpu_shots) * (1.0 - gpu_probabilities).log()
        loss = -(gpu_returns * log_policy).mean()
        loss.backward()
        with torch.no_grad():
            gpu_updated = gpu_weights - args.learning_rate * gpu_weights.grad
        if any(tensor.device != device for tensor in (gpu_weights, loss, gpu_weights.grad, gpu_updated)):
            raise RuntimeError("The update produced a tensor outside the DirectML device")
        updated = gpu_updated.detach().cpu().numpy().reshape(-1)
        update_ms = (perf_counter() - started) * 1000.0
    if updated.shape != weights.shape or not np.isfinite(updated).all():
        raise RuntimeError("GPU update returned invalid weights")

    # Check the GPU result against the analytic gradient on identical data.
    expected = weights + (args.learning_rate / len(rows)) * (features.T @ ((shots - probabilities) * returns))
    if not np.allclose(updated, expected, rtol=2e-5, atol=2e-6):
        raise RuntimeError("GPU update disagrees with the reference gradient")
    change = float(np.linalg.norm(updated - weights))
    before = weighted_loss(logits, shots, returns)
    after = weighted_loss(features @ updated, shots, returns)
    if change == 0.0 or after >= before:
        raise RuntimeError("The policy weights did not improve the rollout objective")
    summary = {
        "provider": "torch-directml", "adapter": adapter_name, "device": str(device),
        "cpu_fallback_detected": False,
        "weights": updated.tolist(), "weights_before": weights.tolist(),
        "decision_count": len(rows), "shots": int(shots.sum()), "discount": DISCOUNT,
        "learning_rate": args.learning_rate, "weight_change_l2": change,
        "rollout_loss_before": before, "rollout_loss_after": after,
        "update_wall_ms": update_ms,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "weights.json", summary)
    print(json.dumps(summary))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    exporter = commands.add_parser("export")
    exporter.add_argument("detector", type=Path)
    exporter.add_argument("output", type=Path)
    exporter.add_argument("--weights", type=Path)
    exporter.set_defaults(handler=export)
    scorer = commands.add_parser("score")
    scorer.add_argument("report", type=Path)
    scorer.add_argument("server_log", type=Path)
    scorer.add_argument("output", type=Path)
    scorer.add_argument("--skip-unmatched-taps", action="store_true",
                        help="Exclude whole rounds when tap requests and physical shot counts disagree")
    scorer.set_defaults(handler=score)
    trainer = commands.add_parser("update")
    trainer.add_argument("rollout", type=Path)
    trainer.add_argument("output", type=Path)
    trainer.add_argument("--weights", type=Path)
    trainer.add_argument("--adapter", type=int, default=0)
    trainer.add_argument("--learning-rate", type=float, default=0.2)
    trainer.set_defaults(handler=update)
    args = parser.parse_args()
    if args.command == "update" and (not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("--learning-rate must be finite and positive")
    args.handler(args)


if __name__ == "__main__":
    main()
