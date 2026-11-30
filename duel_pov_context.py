"""Train a visual history model for short-horizon movement and gaze."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from duel_pov_context_data import prepare_episode
from duel_pov_train import (
    FRAME_HEIGHT, FRAME_WIDTH, MODEL_VERSION, _PovPolicy, _capture_players, _cpu_batch,
    _device, _paths, _read_shard,
)


FEATURES = 96
OUTCOME_FEATURES = ("forward_units", "right_units", "yaw_degrees", "pitch_degrees")
OUTCOME_SCALE = (24.0, 24.0, 12.0, 8.0)
CONTEXT_VERSION = 1


class ContextPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.outcome = nn.Sequential(
            nn.Linear(FEATURES * 2 + 1, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, len(OUTCOME_FEATURES)),
        )
        # The residual action head uses the forecast. A zero initialization
        # reproduces the underlying single-frame policy before any updates.
        self.action = nn.Linear(len(OUTCOME_FEATURES), 8, bias=False)
        nn.init.zeros_(self.action.weight)

    def forward(self, current, history, dt, movement, aim, use_history: bool):
        change = (current - history) * (0.2 / dt) if use_history else torch.zeros_like(current)
        outcome = self.outcome(torch.cat((current, change, dt / 0.2 - 1), dim=-1))
        residual = self.action(outcome)
        return movement + residual[:, :6].reshape(-1, 2, 3), aim + 5 * residual[:, 6:], outcome


def episodes(pairs: list[list[Path]]) -> list[tuple[str, list[Path], Path]]:
    result = []
    used: set[Path] = set()
    for directory, labels in pairs:
        shards = _paths(directory)
        for player in sorted(_capture_players(directory, shards)):
            paths = [path for path in shards if path.stem.rsplit("-", 1)[0].casefold() == player]
            metadata = sorted(labels.glob(f"{player}_*.labels.json"))
            if len(metadata) != 1:
                raise ValueError(f"{player}: expected one label file in {labels}")
            resolved = {path.resolve() for path in paths}
            if used & resolved:
                raise ValueError(f"{player}: duplicate visual shards in {directory}")
            used.update(resolved)
            result.append((player, paths, metadata[0]))
    return result


@torch.no_grad()
def encode_episode(policy, device, batch_size, mask, paths, samples):
    current, previous = samples["current"], samples["previous"]
    needed = np.unique(np.concatenate((current, previous)))
    size = int(needed[-1]) + 1
    features = np.zeros((size, FEATURES), dtype=np.float32)
    logits = np.zeros((size, 2, 3), dtype=np.float32)
    aim = np.zeros((size, 2), dtype=np.float32)
    target_movement, target_aim = [], []
    offset = 0
    for path in paths:
        frames, movement, target = _read_shard(path)
        end = offset + len(frames)
        target_movement.append(movement)
        target_aim.append(target)
        selected = needed[(needed >= offset) & (needed < end)]
        for first in range(0, len(selected), batch_size):
            index = selected[first:first + batch_size]
            image = _cpu_batch(frames, index - offset, mask).to(device)
            embedding = policy.shared(policy.features(image))
            features[index] = embedding.cpu().numpy()
            logits[index] = policy.movement(embedding).reshape(-1, 2, 3).cpu().numpy()
            aim[index] = policy.aim(embedding).cpu().numpy()
        offset = end
    if size > offset:
        raise ValueError("Context episode indexes exceed captured frames")
    return {
        "current": features[current], "history": features[previous],
        "dt": samples["dt"].astype(np.float32).reshape(-1, 1),
        "movement": logits[current], "aim": aim[current],
        "target_movement": np.concatenate(target_movement)[current],
        "target_aim": np.concatenate(target_aim)[current],
        "outcome": samples["outcome"],
    }


def load_split(spec, policy, device, batch_size, mask, horizon):
    chunks, report = [], []
    for player, paths, metadata in spec:
        samples = prepare_episode(paths, metadata, horizon)
        count = len(samples["current"])
        if not count:
            raise ValueError(f"{metadata}: no continuous attack-free visual pairs")
        chunks.append(encode_episode(policy, device, batch_size, mask, paths, samples))
        times = samples["demo_time_s"]
        row = {"player": player, "labels": str(metadata), "visual_pairs": count,
               "source_time_s": [float(times.min()), float(times.max())]}
        report.append(row)
        print(json.dumps({"event": "encoded", **row}), flush=True)
    tensors = {key: torch.from_numpy(np.concatenate([chunk[key] for chunk in chunks]))
               for key in chunks[0]}
    return tensors, report


def predict(model, rows, use_history):
    return model(rows["current"], rows["history"], rows["dt"], rows["movement"], rows["aim"],
                 use_history)


def fit(rows, use_history, epochs, seed):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = ContextPolicy()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    target_scale = torch.tensor(OUTCOME_SCALE)
    trace = []
    for _ in range(epochs):
        mean_losses = 0.0
        for index in torch.randperm(len(rows["dt"]), generator=generator).split(32):
            batch = {key: value[index] for key, value in rows.items()}
            move, aim, outcome = predict(model, batch, use_history)
            action_loss = F.cross_entropy(move.reshape(-1, 3), batch["target_movement"].reshape(-1))
            aim_loss = F.smooth_l1_loss(aim / 5, batch["target_aim"] / 5)
            outcome_loss = F.smooth_l1_loss(outcome, batch["outcome"] / target_scale)
            loss = action_loss + aim_loss + outcome_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            mean_losses += loss.item() * len(index)
        trace.append(mean_losses / len(rows["dt"]))
    return model.eval(), trace


@torch.inference_mode()
def metrics(rows, movement, aim, outcome):
    cls = movement.argmax(-1).numpy()
    expected = rows["target_movement"].numpy()
    errors = (aim - rows["target_aim"]).abs()
    visible_turn = rows["target_aim"][:, 0].abs() >= 1.5
    cm = np.zeros((3, 3), dtype=np.int64)
    np.add.at(cm, (expected[:, 1], cls[:, 1]), 1)
    trajectory_err = (outcome - rows["outcome"]).abs().mean(0)
    return {
        "pairs": len(cls),
        "forward_accuracy": float(np.mean(cls[:, 0] == expected[:, 0])),
        "side_accuracy": float(np.mean(cls[:, 1] == expected[:, 1])),
        "side_confusion_left_idle_right": cm.tolist(),
        "aim_mae_degrees": dict(zip(("yaw", "pitch"), errors.mean(0).tolist(), strict=True)),
        "active_yaw_count": int(visible_turn.sum()),
        "active_yaw_mae_degrees": float(errors[visible_turn, 0].mean()) if visible_turn.any() else None,
        "outcome_mae": dict(zip(OUTCOME_FEATURES, trajectory_err.tolist(), strict=True)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs=2, action="append", required=True,
                        metavar=("CAPTURES", "LABELS"))
    parser.add_argument("--validation", type=Path, nargs=2, action="append", required=True,
                        metavar=("CAPTURES", "LABELS"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "directml", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--horizon", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=37)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.epochs <= 0 or not 0.1 <= args.horizon <= 1:
        parser.error("Positive batch size and epochs, horizon between 0.1 and 1 second")

    torch.set_num_threads(4)
    started = time.perf_counter()
    train_spec, validation_spec = episodes(args.train), episodes(args.validation)
    train_players = {player for player, _, _ in train_spec}
    val_players = {player for player, _, _ in validation_spec}
    if train_players & val_players:
        raise ValueError("Train and validation must have disjoint players")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (checkpoint["model_version"] != MODEL_VERSION or
            checkpoint["input_shape"] != [1, 3, FRAME_HEIGHT, FRAME_WIDTH]):
        raise ValueError("Expected a native POV checkpoint")
    mask = checkpoint["mask_box_native_pixels"]
    policy = _PovPolicy()
    policy.load_state_dict(checkpoint["state_dict"], strict=True)
    device, device_name = _device(args.device, 0)
    policy = policy.eval().to(device)
    print(json.dumps({"event": "start", "encoder": device_name, "head": "cpu"}), flush=True)
    train, train_report = load_split(train_spec, policy, device, args.batch_size, mask, args.horizon)
    validation, validation_report = load_split(
        validation_spec, policy, device, args.batch_size, mask, args.horizon)
    report = {
        "encoder": device_name, "head_device": "cpu", "source_checkpoint": str(args.checkpoint),
        "input_shape": [2, 3, FRAME_HEIGHT, FRAME_WIDTH], "shooting_output": False,
        "outcome_horizon_s": args.horizon, "train": train_report, "validation": validation_report,
        "baseline": metrics(validation, validation["movement"], validation["aim"],
                            torch.zeros_like(validation["outcome"])),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for name, use_history in (("single_frame_context", False), ("temporal_context", True)):
        model, trace = fit(train, use_history, args.epochs, args.seed)
        with torch.inference_mode():
            movement, aim, outcome = predict(model, validation, use_history)
        report[name] = metrics(validation, movement, aim, outcome * torch.tensor(OUTCOME_SCALE))
        report[name]["training_loss"] = trace
        if use_history:
            torch.save({
                "version": CONTEXT_VERSION, "frame_shape": [3, FRAME_HEIGHT, FRAME_WIDTH],
                "mask_box_native_pixels": mask, "outcome_scale": OUTCOME_SCALE,
                "outcome_fields": OUTCOME_FEATURES, "outcome_horizon_s": args.horizon,
                "pov_state": checkpoint["state_dict"], "context_state": model.state_dict(),
            }, args.output / "temporal_context.pt")
    report["elapsed_seconds"] = time.perf_counter() - started
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"event": "complete", "report": str(args.output / "report.json")}), flush=True)


if __name__ == "__main__":
    main()
