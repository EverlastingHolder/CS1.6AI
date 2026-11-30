"""Fine-tune a native visual policy whose outputs own movement, aim and attack."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from duel_pov_train import FRAME_HEIGHT, FRAME_WIDTH, _PovPolicy, _cpu_batch, _read_shard, _training_paths
from duel_visual_reward import build_rewarded_decisions


MASK = (2098, 39, 2184, 94)
SIZE = (1, 3, FRAME_HEIGHT, FRAME_WIDTH)
ROOT = Path(__file__).resolve().parent
FIRE_RUN = ROOT / "work/ppo/visual-live-fire-20261127-080403"


class TriggerHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(6, 12), nn.Tanh(), nn.Linear(12, 1))

    def forward(self, screen):
        _, x, y, width, height, confidence = screen.split(1, dim=1)
        return self.layers(torch.cat((
            x * 12, y * 12, width * 25, height * 12, confidence,
            x / (width + .006),
        ), dim=1))


class AimCalibration(nn.Module):
    """Learn angular corrections from signed native detector coordinates."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(2))
        self.vertical_offset = nn.Parameter(torch.zeros(1))

    def forward(self, signed_screen):
        x, y, height, confidence = signed_screen.split(1, dim=1)
        trust = ((confidence - .16) / .16).clamp(0, 1)
        yaw = 100 * x * self.scale[0]
        pitch = 80 * y * self.scale[1] + 35 * height * self.vertical_offset
        return trust * torch.cat((yaw, pitch), dim=1)


class ActionHead(nn.Module):
    def __init__(self, motion, trigger, aim_calibration=None):
        super().__init__()
        self.motion = motion
        self.trigger = trigger
        self.aim_calibration = aim_calibration
        rows = torch.zeros(1, 1, FRAME_HEIGHT, 1)
        columns = torch.zeros(1, 1, 1, FRAME_WIDTH)
        x1, y1, x2, y2 = MASK
        rows[:, :, y1:y2] = 1
        columns[:, :, :, x1:x2] = 1
        self.register_buffer("mask_rows", rows, persistent=False)
        self.register_buffer("mask_columns", columns, persistent=False)

    def forward(self, pixels, screen, signed_screen=None):
        motion, aim = self.motion(pixels * (1 - self.mask_rows * self.mask_columns))
        yaw_pitch = aim * aim.new_tensor([-1., 1.])
        if self.aim_calibration is not None:
            yaw_pitch = yaw_pitch + self.aim_calibration(signed_screen)
        return torch.cat((motion.flatten(1), yaw_pitch, self.trigger(screen)), dim=1)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return Path(path).read_text(encoding="utf-8-sig")


def verified_shots(split):
    port = {"train": 29113, "check-before": 29115}[split]
    report = json.loads(read_json(FIRE_RUN / split / "report.json"))
    journal = FIRE_RUN / f"server-{split}/game-{port}/stdout.txt"
    excluded = []
    rows = build_rewarded_decisions(report, journal, unmatched_taps=excluded)
    return [
        (r["features"], int(r["hit"]), r["scenario"]) for r in rows if r.get("shoot") and r["hit"] is not None
    ], set(report["scenarios"]), excluded


def direct_step(parameters, lr):
    # The small prediction heads use straightforward GPU gradient steps.
    with torch.no_grad():
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.sub_(lr * parameter.grad)


def fit_trigger(device, negatives_path, seed, crosshair_path=None):
    train, train_scenarios, excluded = verified_shots("train")
    check, check_scenarios, check_excluded = verified_shots("check-before")
    if not train or not check or train_scenarios & check_scenarios:
        raise ValueError("Need disjoint server-verified training and evaluation windows")
    negative_rows = json.loads(read_json(negatives_path))
    negatives = [list(row["features"]) for row in negative_rows if row["split"] == "train"]
    if not negatives:
        raise ValueError("Need confirmed false candidates from prepared native frames")
    crosshair = json.loads(read_json(crosshair_path)) if crosshair_path is not None else []
    visual_train = [(r["features"], r["aimed"], r["scenario"]) for r in crosshair if r["split"] == "train"]
    visual_check = [(r["features"], r["aimed"], r["scenario"]) for r in crosshair if r["split"] == "test"]
    if {row[2] for row in visual_train} & {row[2] for row in visual_check}:
        raise ValueError("Crosshair train/check starts overlap")
    if crosshair_path is not None and (not visual_train or not visual_check):
        raise ValueError("Need crosshair labels in both splits")
    low_confidence = ([1.] + [0.] * 5, 0, "synthetic")
    examples = train + [(f, 0, "false_candidate") for f in negatives] + [low_confidence] + visual_train
    features = torch.as_tensor([f for f, _, _ in examples], dtype=torch.float32)
    targets = torch.as_tensor([[y] for _, y, _ in examples], dtype=torch.float32)
    if torch.any(~torch.isfinite(features)) or features.shape[1:] != (6,):
        raise ValueError("Invalid compact native fire features")
    weights = torch.as_tensor(
        [5. if y else 1. for _, y, _ in train] + [.65] * len(negatives) + [3.]
        + [3. if y else 1. for _, y, _ in visual_train], dtype=torch.float32
    ).unsqueeze(1)
    torch.manual_seed(seed)
    model = TriggerHead().to(device)
    features = features.to(device)
    for _ in range(180 if visual_train else 90):
        out = model(features).cpu()
        loss = (F.binary_cross_entropy_with_logits(out, targets, reduction="none") * weights).sum() / weights.sum()
        model.zero_grad(set_to_none=True)
        loss.backward()
        direct_step(model.parameters(), .12)

    def metrics(rows):
        x = torch.as_tensor([f for f, _, _ in rows], dtype=torch.float32, device=device)
        with torch.no_grad():
            predicted = (model(x).cpu().numpy().reshape(-1) > 0)
        y = np.array([y for _, y, _ in rows], dtype=bool)
        return {"examples": len(rows), "hits": int(y.sum()), "would_press": int(predicted.sum()),
                "pressed_hit_examples": int((predicted & y).sum()),
                "pressed_miss_examples": int((predicted & ~y).sum())}

    negatives_check = [(row["features"], 0, row["scenario"]) for row in negative_rows if row["split"] == "check"]
    report = {"train": metrics(train), "check": metrics(check), "train_false_candidates": len(negatives),
              "check_false_candidates": metrics(negatives_check) if negatives_check else None,
              "check_low_confidence": metrics([low_confidence]),
              "train_scenarios": sorted(train_scenarios), "check_scenarios": sorted(check_scenarios),
              "unmatched_rounds_train": excluded, "unmatched_rounds_check": check_excluded,
              "labels": "historical tap outcomes, verified false candidates and optional visual crosshair labels",
              "final_train_loss": float(loss.detach())}
    if visual_train:
        report["visual_crosshair"] = {"train": metrics(visual_train), "check": metrics(visual_check),
                                      "manifest_sha256": digest(crosshair_path),
                                      "positive": "Gunner pixels at the native screen center"}
    return model, report


def archive_batch(rows, mirror):
    frames = []
    moves, angles = [], []
    for row in rows:
        raw = np.fromfile(row["file"], dtype=np.uint8)
        if raw.size != FRAME_WIDTH * FRAME_HEIGHT * 4:
            raise ValueError(f"Expected full native BGRA frame in {row['file']}")
        frames.append(raw.reshape(FRAME_HEIGHT, FRAME_WIDTH, 4)[..., [2, 1, 0]])
        moves.append(row["movement"])
        # Dataset reports yaw-right. The initialized POV checkpoint uses yaw-left.
        angles.append([-row["aim"][0], row["aim"][1]])
    return prepare_batch(np.asarray(frames), np.asarray(moves), np.asarray(angles), mirror)


def prepare_batch(frames, movement, aim, mirror):
    x = _cpu_batch(frames, np.arange(len(frames)), MASK)
    if mirror:
        x = x.flip(-1)
        movement, aim = movement.copy(), aim.copy()
        movement[:, 1] = 2 - movement[:, 1]
        aim[:, 0] *= -1
    return x, torch.as_tensor(movement, dtype=torch.int64), torch.as_tensor(aim, dtype=torch.float32)


def demo_batches(paths, size, rng=None):
    for path in paths:
        frames, movement, aim = _read_shard(path)
        idx = np.arange(len(frames)) if rng is None else rng.permutation(len(frames))
        for start in range(0, len(idx), size):
            group = idx[start:start + size]
            yield prepare_batch(frames[group], movement[group], aim[group],
                                rng is not None and rng.integers(2) == 1)


def evaluate(model, batches, device):
    total = 0
    right_all = right_correct = 0
    valid = np.zeros(2, dtype=np.int64)
    mae = np.zeros(2)
    with torch.no_grad():
        for x, movement, aim in batches:
            logits, turn = model(x.to(device))
            action = logits.cpu().argmax(dim=2)
            valid += (action == movement).sum(0).numpy()
            error = turn.cpu() - aim
            mae += error.abs().sum(0).numpy()
            total += len(x)
            right = movement[:, 1] == 2
            right_all += int(right.sum())
            right_correct += int((right & (action[:, 1] == 2)).sum())
    if not total:
        raise ValueError("Validation split is empty")
    return {"frames": total, "movement_accuracy": (valid / total).tolist(),
            "aim_mae_degrees": (mae / total).tolist(), "right_correct": right_correct, "right_labels": right_all}


def lateral_class_weights(movements):
    counts = np.bincount(movements, minlength=3)
    weights = np.minimum(2.5, np.sqrt(counts.max() / counts.clip(min=1)))
    return torch.tensor(weights / np.average(weights, weights=counts), dtype=torch.float32)


def fit(args):
    import torch_directml

    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch_directml.device(0)
    train, train_players = _training_paths(args.train)
    check, check_players = _training_paths([args.validation])
    if train_players & check_players:
        raise ValueError("Demo train/check players overlap")
    metadata = json.loads(read_json(args.arena))
    arena_train = [r for r in metadata["rows"] if r["split"] == "train"]
    arena_check = [r for r in metadata["rows"] if r["split"] == "eval"]
    train_starts = {r["scenario"].split(":")[-1] for r in arena_train}
    check_starts = {r["scenario"].split(":")[-1] for r in arena_check}
    if not train_starts or not check_starts or train_starts & check_starts:
        raise ValueError("Arena scenarios must be disjoint across train/check")

    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    model = _PovPolicy()
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    # Adapt the shared representation and both command outputs with the initialized native visual trunk.
    model.features.requires_grad_(False)
    params = list(p for p in model.parameters() if p.requires_grad)
    size = args.batch_size
    lateral_by_shard = [_read_shard(path)[1][:, 1] for path in train]
    demo_lateral = np.concatenate(lateral_by_shard)
    demo_weights = lateral_class_weights(np.concatenate((demo_lateral, 2 - demo_lateral)))
    arena_weights = lateral_class_weights([r["movement"][1] for r in arena_train])
    demo_batch_count = sum((len(labels) + size - 1) // size for labels in lateral_by_shard)
    arena_batch_count = (len(arena_train) + size - 1) // size

    def arena_batches(records):
        for start in range(0, len(records), size):
            yield archive_batch(records[start:start + size], False)

    def snapshots():
        return {"markeloff": evaluate(model, demo_batches(check, size), device),
                "arena": evaluate(model, arena_batches(arena_check), device)}

    before = snapshots()
    print(json.dumps({"event": "baseline", **before}), flush=True)
    trigger, trigger_report = fit_trigger(device, args.negatives, args.seed, args.crosshair)
    epochs = []
    for epoch in range(args.epochs):
        values = []
        demos = iter(demo_batches(train, size, rng))
        archive = iter(arena_batches([arena_train[i] for i in rng.permutation(len(arena_train))]))
        schedule = rng.permutation([0] * demo_batch_count + [1] * arena_batch_count)
        for source in schedule:
            batches, lateral_weights = ((demos, demo_weights), (archive, arena_weights))[source]
            x, movement, aim = next(batches)
            logits, turn = model(x.to(device))
            logits, turn = logits.cpu(), turn.cpu()
            forward_loss = F.cross_entropy(logits[:, 0], movement[:, 0])
            lateral_loss = F.cross_entropy(logits[:, 1], movement[:, 1], reduction="none")
            movement_loss = (forward_loss + (lateral_loss * lateral_weights[movement[:, 1]]).mean()) / 2
            aim_loss = F.smooth_l1_loss(turn / 6, aim.clamp(-35, 35) / 6)
            loss = movement_loss + 1.5 * aim_loss
            model.zero_grad(set_to_none=True)
            loss.backward()
            direct_step(params, .002)
            values.append(float(loss.detach()))
        epochs.append({"epoch": epoch + 1, "batches": len(values), "mean_loss": float(np.mean(values))})
        print(json.dumps({"event": "epoch", **epochs[-1]}), flush=True)
    after = snapshots()
    args.output.mkdir(parents=True, exist_ok=True)
    policy = {"motion": model.cpu().state_dict(), "trigger": trigger.cpu().state_dict(),
              "input_shape": SIZE, "aim_horizon_ms": 100}
    torch.save(policy, args.output / "policy.pt")
    report = {"device": torch_directml.device_name(0).rstrip("\0"), "seed": args.seed,
              "initial_checkpoint": {"path": str(args.checkpoint), "sha256": digest(args.checkpoint)},
              "arena_labels_sha256": digest(args.arena), "hidden_features_sha256": digest(args.negatives),
              "train_demo_players": sorted(train_players), "check_demo_players": sorted(check_players),
              "train_arena_scenarios": sorted(train_starts), "check_arena_scenarios": sorted(check_starts),
              "arena_train_frames": len(arena_train), "native_input": SIZE,
              "lateral_class_weights": {"demo": demo_weights.tolist(), "arena": arena_weights.tolist()},
              "learning": {"gpu": "forward, gradient and update", "cpu": "loss and archival data preparation"},
              "before": before, "after": after, "trigger": trigger_report, "epochs": epochs}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"event": "finished", "after": after, "trigger": trigger_report}), flush=True)


def refit_trigger(args):
    import torch_directml

    if (args.output / "policy.pt").resolve() == args.weights.resolve():
        raise ValueError("Save the refitted trigger in a separate checkpoint directory")
    torch.set_num_threads(3)
    weights = torch.load(args.weights, weights_only=True, map_location="cpu")
    device = torch_directml.device(0)
    trigger, report = fit_trigger(device, args.negatives, args.seed, args.crosshair)
    weights["trigger"] = trigger.cpu().state_dict()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(weights, args.output / "policy.pt")
    result = {"source": {"path": str(args.weights), "sha256": digest(args.weights)}, "trigger": report}
    (args.output / "trigger-report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


def export(args):
    import onnx
    from onnx import compose, helper

    weights = torch.load(args.weights, weights_only=True, map_location="cpu")
    motion, trigger = _PovPolicy(), TriggerHead()
    motion.load_state_dict(weights["motion"])
    trigger.load_state_dict(weights["trigger"])
    calibration = None
    inputs = (torch.zeros(SIZE), torch.zeros(1, 6))
    input_names = ["pixels", "screen"]
    if "aim_calibration" in weights:
        calibration = AimCalibration()
        calibration.load_state_dict(weights["aim_calibration"])
        inputs += (torch.zeros(1, 4),)
        input_names.append("signed_screen")
    args.output.mkdir(parents=True, exist_ok=True)
    branch = args.output / "action-branch.onnx"
    torch.set_num_threads(4)
    torch.onnx.export(ActionHead(motion, trigger, calibration).eval(), inputs, branch,
                      input_names=input_names, output_names=["policy_action"],
                      opset_version=17, dynamo=False)
    head = compose.add_prefix(onnx.load(branch), "unified/")
    base = onnx.load(args.detector)
    if len(base.graph.input) != 1 or "fire_features" not in {o.name for o in base.graph.output}:
        raise ValueError("Expected a native detector with fire_features output")
    source_input = base.graph.input[0].type.tensor_type
    if source_input.elem_type != onnx.TensorProto.FLOAT or tuple(d.dim_value for d in source_input.shape.dim) != SIZE:
        raise ValueError("Detector input must be FP32 native RGB 2560×1440")
    names = {"unified/pixels": base.graph.input[0].name,
             "unified/screen": "fire_features", "unified/policy_action": "policy_action"}
    if calibration is not None:
        signed_features = ["fire_delta_x", "fire_delta_y", "fire_height", "fire_confidence"]
        available = {value for node in base.graph.node for value in node.output}
        if not set(signed_features) <= available:
            raise ValueError("Aim calibration requires the signed native detector coordinates")
        base.graph.node.append(helper.make_node("Concat", signed_features, ["unified_aim_screen"], axis=1))
        names["unified/signed_screen"] = "unified_aim_screen"
    for node in head.graph.node:
        for sequence in (node.input, node.output):
            for index, name in enumerate(sequence):
                sequence[index] = names.get(name, name)
    base.graph.node.extend(head.graph.node)
    base.graph.initializer.extend(head.graph.initializer)
    base.graph.output.append(helper.make_tensor_value_info("policy_action", onnx.TensorProto.FLOAT, [1, 9]))
    base.ir_version = max(head.ir_version, base.ir_version)
    onnx.checker.check_model(base, full_check=True)
    onnx.save(base, args.output / "unified-native.onnx")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("fit")
    train.add_argument("--train", nargs="+", type=Path, required=True)
    for name in ("validation", "arena", "negatives", "checkpoint", "output"):
        train.add_argument("--" + name, type=Path, required=True)
    train.add_argument("--seed", type=int, default=739)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--epochs", type=int, default=2)
    train.add_argument("--crosshair", type=Path)
    train.set_defaults(handler=fit)
    trigger = modes.add_parser("refit-trigger")
    for name in ("weights", "negatives", "crosshair", "output"):
        trigger.add_argument("--" + name, type=Path, required=True)
    trigger.add_argument("--seed", type=int, default=739)
    trigger.set_defaults(handler=refit_trigger)
    graph = modes.add_parser("export")
    for name in ("weights", "detector", "output"):
        graph.add_argument("--" + name, type=Path, required=True)
    graph.set_defaults(handler=export)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
