"""Learn an opening movement policy from recorded human duels on aim_ak-colt."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from random_duel_starts import ARENA_CENTER


STEP_SECONDS = 0.1
FEATURE_COUNT = 9
MODEL_VERSION = 1
MAP_SCALE = 1200.0
ACTION_NAMES = ("stop", "inward", "outward", "left", "right")


def heading_toward_center(start: tuple[float, float]) -> float:
    return math.degrees(math.atan2(ARENA_CENTER[1] - start[1], ARENA_CENTER[0] - start[0]))


def basis(angle: float) -> tuple[float, float]:
    return math.cos(math.radians(angle)), math.sin(math.radians(angle))


def features(start, position, velocity, elapsed) -> list[float]:
    ux, uy = basis(heading_toward_center(start))
    dx, dy = position[0] - start[0], position[1] - start[1]
    vx, vy = velocity
    return [
        (start[0] - ARENA_CENTER[0]) / MAP_SCALE,
        (start[1] - ARENA_CENTER[1]) / MAP_SCALE,
        ux, uy,
        (dx * ux + dy * uy) / 400.0,
        (dy * ux - dx * uy) / 400.0,
        (vx * ux + vy * uy) / 250.0,
        (vy * ux - vx * uy) / 250.0,
        elapsed / 2.0,
    ]


def action_from_local(forward: float, side: float) -> int:
    if abs(forward) >= abs(side):
        return 1 if forward >= 0 else 2
    return 3 if side < 0 else 4


def to_camera_action(action: int, inward_yaw: float, camera_yaw: float) -> int:
    if action == 0:
        return 0
    direction = inward_yaw + (0.0, 180.0, 90.0, -90.0)[action - 1]
    relative = math.radians(direction - camera_yaw)
    return action_from_local(math.cos(relative), -math.sin(relative))


def make_network() -> nn.Module:
    return nn.Sequential(nn.Linear(FEATURE_COUNT, 32), nn.Tanh(), nn.Linear(32, len(ACTION_NAMES)))


def load_rounds(actions_path: Path, match_path: Path, duration: float) -> dict[tuple[str, int], tuple[str, list]]:
    match = json.loads(match_path.read_text(encoding="utf-8"))
    eligible = {(row["session"], row["round"]): row["scenario"] for row in match["rounds"]}
    rows = defaultdict(list)
    starts = {}
    with actions_path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            key = row["session"], row["round"]
            if key not in eligible or row["movement_input"] is None:
                continue
            if row["scenario"] != eligible[key]:
                raise ValueError(f"Scenario differs from the match summary in {key}")
            starts.setdefault(key, row["position"][:2])
            if 0.05 <= row["game_time_seconds"] < duration:
                rows[key].append(row)

    prepared = {}
    for key, sequence in rows.items():
        start = starts[key]
        ux, uy = basis(heading_toward_center(start))
        bins = defaultdict(list)
        for row in sequence:
            bins[int((row["game_time_seconds"] + 1e-9) / STEP_SECONDS)].append(row)
        samples = []
        for index, commands in sorted(bins.items()):
            first = commands[0]
            wx = wy = duration_ms = 0.0
            for row in commands:
                cx, cy = basis(row["aim_yaw"])
                movement = row["movement_input"]
                weight = max(1, row["command_duration_ms"])
                wx += weight * (movement["forward"] * cx + movement["side"] * cy)
                wy += weight * (movement["forward"] * cy - movement["side"] * cx)
                duration_ms += weight
            label = 0
            if math.hypot(wx, wy) / duration_ms >= 30.0:
                label = action_from_local(wx * ux + wy * uy, wx * uy - wy * ux)
            sample = features(start, first["position"][:2], first["velocity"][:2], index * STEP_SECONDS)
            samples.append((sample, label))
        if samples:
            prepared[key] = eligible[key], samples
    return prepared


def fit(args: argparse.Namespace) -> None:
    rounds = load_rounds(args.actions, args.match, args.duration)
    scenarios = sorted({scenario for scenario, _ in rounds.values()})
    if len(scenarios) < 5:
        raise ValueError("At least five recorded scenarios are required to split training and held-out rounds")
    rng = np.random.default_rng(args.seed)
    heldout = set(rng.permutation(scenarios)[:max(1, len(scenarios) // 5)].tolist())
    splits = ({key: data for key, data in rounds.items() if data[0] not in heldout},
              {key: data for key, data in rounds.items() if data[0] in heldout})
    tensors = []
    for split in splits:
        samples = [sample for _, series in split.values() for sample in series]
        x = torch.tensor([r[0] for r in samples], dtype=torch.float32)
        y = torch.tensor([r[1] for r in samples], dtype=torch.int64)
        tensors.append((x, y))

    torch.manual_seed(args.seed)
    model = make_network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss()
    train_x, train_y = tensors[0]
    for _ in range(args.epochs):
        for indices in torch.randperm(len(train_y)).split(64):
            loss = loss_fn(model(train_x[indices]), train_y[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    report = {"duration_seconds": args.duration, "step_seconds": STEP_SECONDS, "seed": args.seed,
              "epochs": args.epochs, "actions": ACTION_NAMES, "source": str(args.actions.resolve()),
              "match_summary": str(args.match.resolve()), "source_sha256": hashlib.sha256(args.actions.read_bytes()).hexdigest(),
              "match_summary_sha256": hashlib.sha256(args.match.read_bytes()).hexdigest()}
    with torch.inference_mode():
        most_common = int(torch.bincount(train_y).argmax())
        for name, split, (x, y) in zip(("training", "heldout"), splits, tensors):
            logits = model(x)
            report[name] = {
                "rounds": len(split), "scenarios": sorted({scenario for scenario, _ in split.values()}),
                "round_ids": [f"{session}:{round_id}" for session, round_id in split],
                "samples": len(y), "class_counts": dict(Counter(ACTION_NAMES[action] for action in y.tolist())),
                "accuracy": float((logits.argmax(dim=1) == y).float().mean()),
                "majority_accuracy": float((y == most_common).float().mean()),
                "loss": float(loss_fn(logits, y)),
            }
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save({"version": MODEL_VERSION, "duration": args.duration, "weights": model.state_dict()}, args.output / "opening.pt")
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {key: report[name][key] for key in ("rounds", "samples", "accuracy", "majority_accuracy")}
                      for name in ("training", "heldout")}))


class OpeningPolicy:
    def __init__(self, model: Path) -> None:
        data = torch.load(model, map_location="cpu", weights_only=True)
        if data["version"] != MODEL_VERSION:
            raise ValueError("Incompatible opening movement model")
        self.duration = float(data["duration"])
        self.model = make_network().eval()
        self.model.load_state_dict(data["weights"])

    def choose(self, start, position, velocity, elapsed, camera_yaw, confidence) -> int | None:
        observation = torch.tensor(features(start, position, velocity, elapsed), dtype=torch.float32)
        with torch.inference_mode():
            probability, action = self.model(observation).softmax(dim=0).max(dim=0)
        if float(probability) < confidence:
            return None
        return to_camera_action(int(action), heading_toward_center(start), camera_yaw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actions", type=Path)
    parser.add_argument("match", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--duration", type=float, default=1.5)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0.1 <= args.duration <= 2.0 or args.epochs < 1:
        parser.error("expected a duration from 0.1 to 2 seconds and positive epochs")
    torch.set_num_threads(1)
    fit(args)


if __name__ == "__main__":
    main()
