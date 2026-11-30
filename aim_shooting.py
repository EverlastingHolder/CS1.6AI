"""Train and evaluate a single-shot policy on the local aim_ak-colt server."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from stable_baselines3 import PPO
import torch
from torch import nn

from duel_bridge import (
    AIM_MAX_PITCH_MICRODEGREES,
    AIM_MAX_YAW_MICRODEGREES,
    DuelBridge,
    State,
)
from duel_env import DuelEnv


FEATURE_COUNT = 10
FEATURE_VERSION = 1
REPLAY_STEP_LIMIT = 500
HEAD_SHOT_MAX_DISTANCE = 900.0


def signed_angle(degrees: float) -> float:
    return (degrees + 180.0) % 360.0 - 180.0


@dataclass(frozen=True)
class Turn:
    yaw: float
    pitch: float

    def command(self, fire: bool, *, movement: int | None = None) -> str:
        yaw = round(np.clip(self.yaw * 1_000_000, -AIM_MAX_YAW_MICRODEGREES, AIM_MAX_YAW_MICRODEGREES))
        pitch = round(np.clip(self.pitch * 1_000_000, -AIM_MAX_PITCH_MICRODEGREES, AIM_MAX_PITCH_MICRODEGREES))
        if movement is not None:
            return f"aimm_{yaw}_{pitch}_{int(fire)}_{movement}"
        return f"aims_{yaw}_{pitch}_{int(fire)}"


@dataclass(frozen=True)
class ShotContext:
    state: State
    previous: State
    age: float

    def toward_target(self, lateral_offset: float, below_eyes: float) -> Turn:
        distance = max(self.state.opponent_distance, 1.0)
        return Turn(
            float(np.clip(self.state.opponent_yaw + math.degrees(math.atan2(lateral_offset, distance)), -15.0, 15.0)),
            float(np.clip(self.state.shooting.opponent_head_pitch + math.degrees(math.atan2(below_eyes, distance)), -5.0, 5.0)),
        )

    def features(self, turn: Turn) -> list[float]:
        state = self.state
        distance = state.opponent_distance
        yaw_error = state.opponent_yaw - turn.yaw
        pitch_error = turn.pitch - state.shooting.opponent_head_pitch
        turn_to_target = 0.0
        depth_change = 0.0
        if self.previous.opponent_visible:
            turn_to_target = signed_angle(
                state.yaw + state.opponent_yaw - self.previous.yaw - self.previous.opponent_yaw
            )
            depth_change = distance - self.previous.opponent_distance
        return [
            distance / 1200.0,
            math.sin(math.radians(yaw_error)) * distance / 24.0,
            math.sin(math.radians(pitch_error)) * distance / 24.0,
            yaw_error / 15.0,
            pitch_error / 5.0,
            math.sin(math.radians(turn_to_target)) * distance / 24.0,
            depth_change / 24.0,
            float(bool(state.aim_on_opponent)),
            float(state.shooting.shots_fired == 0),
            min(self.age, 1.0),
        ]


def make_network() -> nn.Module:
    return nn.Sequential(nn.Linear(FEATURE_COUNT, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 1))


def make_head_network() -> nn.Module:
    return nn.Sequential(nn.Linear(FEATURE_COUNT, 16), nn.Tanh(), nn.Linear(16, 1))


def fit(args: argparse.Namespace) -> None:
    rows = []
    for path in args.datasets:
        with path.open(encoding="utf-8") as source:
            rows.extend(json.loads(line) for line in source)
    features = torch.tensor([row["features"] for row in rows], dtype=torch.float32)
    labels = torch.tensor([row["hit"] for row in rows], dtype=torch.float32)
    if features.ndim != 2 or features.shape[1] != FEATURE_COUNT or labels.unique().numel() != 2:
        raise ValueError("Training requires both actual hits and actual misses with the current feature format")

    torch.manual_seed(args.seed)
    model = make_network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss_function = nn.BCEWithLogitsLoss()
    for _ in range(args.epochs):
        for indices in torch.randperm(len(rows)).split(128):
            loss = loss_function(model(features[indices]).flatten(), labels[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        train_loss = float(loss_function(model(features).flatten(), labels))
    args.model.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"feature_version": FEATURE_VERSION, "weights": model.state_dict()}, args.model)
    print(json.dumps({"shots": len(rows), "hits": int(labels.sum()), "training_loss": train_loss, "model": str(args.model)}))


def fit_head(args: argparse.Namespace) -> None:
    rows = []
    for path in args.datasets:
        with path.open(encoding="utf-8") as source:
            rows.extend(json.loads(line) for line in source)
    if any("head_hit" not in row for row in rows):
        raise ValueError("Head training requires actual head_hit labels on every recorded shot")
    features = torch.tensor([row["features"] for row in rows], dtype=torch.float32)
    labels = torch.tensor([row["head_hit"] for row in rows], dtype=torch.float32)
    if features.ndim != 2 or features.shape[1] != FEATURE_COUNT or labels.unique().numel() != 2:
        raise ValueError("Head training requires both actual head hits and other shots with the current feature format")
    positives = int(labels.sum())
    negatives = len(rows) - positives
    positive_weight = negatives / positives

    torch.manual_seed(args.seed)
    model = make_head_network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight, dtype=torch.float32))
    for _ in range(args.epochs):
        for indices in torch.randperm(len(rows)).split(128):
            loss = loss_function(model(features[indices]).flatten(), labels[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        train_loss = float(loss_function(model(features).flatten(), labels))
    args.model.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "feature_version": FEATURE_VERSION,
        "target": "head_hit",
        "weights": model.state_dict(),
        "rank_calibration": {
            "positive_weight": positive_weight,
            "method": "subtract_log_positive_weight_from_weighted_logit",
        },
        "training": {"shots": len(rows), "head_hits": positives, "epochs": args.epochs},
    }, args.model)
    print(json.dumps({
        "shots": len(rows), "head_hits": positives, "positive_weight": positive_weight,
        "weighted_training_loss": train_loss, "model": str(args.model),
    }))


class ShootingPolicy:
    def __init__(self, args: argparse.Namespace) -> None:
        self.aim = PPO.load(args.aim_model, device="cpu")
        self.rng = np.random.default_rng(args.seed)
        self.min_gap = args.min_gap
        self.threshold = args.threshold
        self.mode = args.command
        self.scorer = None
        self.head_scorer = None
        self.head_positive_weight = 1.0
        self.head_min_probability = getattr(args, "head_min_probability", 0.05)
        self.last_head_probability = None
        if args.model is not None:
            data = torch.load(args.model, map_location="cpu", weights_only=True)
            if data["feature_version"] != FEATURE_VERSION:
                raise ValueError("Shooting model uses a different observation format")
            self.scorer = make_network().eval()
            self.scorer.load_state_dict(data["weights"])
        head_model = getattr(args, "head_model", None)
        if head_model is not None:
            if self.scorer is None:
                raise ValueError("--head-model requires --model so the existing hit-probability gate remains active")
            data = torch.load(head_model, map_location="cpu", weights_only=True)
            if data["feature_version"] != FEATURE_VERSION or data.get("target") != "head_hit":
                raise ValueError("Head model uses a different target or observation format")
            self.head_scorer = make_head_network().eval()
            self.head_scorer.load_state_dict(data["weights"])
            self.head_positive_weight = float(data["rank_calibration"]["positive_weight"])

    def aim_turn(self, state: State) -> Turn:
        observation = DuelEnv._observation(state, head_observation=True)
        aim, _ = self.aim.predict(observation, deterministic=True)
        return Turn(float(aim[0] * 15.0), float(aim[1] * 5.0))

    def decide(self, context: ShotContext) -> tuple[Turn, bool, list[float] | None, float | None]:
        self.last_head_probability = None
        state = context.state
        if not state.opponent_visible:
            return self.aim_turn(state), False, None, None

        center = context.toward_target(0.0, 18.0)
        if state.clip == 0 or context.age < self.min_gap:
            return center, False, None, None

        if self.mode == "collect":
            turn = context.toward_target(self.rng.uniform(-23.0, 23.0), self.rng.uniform(-6.0, 39.0))
            features = context.features(turn)
            if abs(features[1]) <= 1.4 and -0.8 <= features[2] <= 2.0:
                return turn, True, features, None
            return center, False, None, None

        if self.scorer is None:
            features = context.features(center)
            fire = abs(features[1]) <= 0.25 and abs(features[2] - 0.75) <= 0.25
            return center, fire, features, None

        candidates = [context.toward_target(lateral, height) for lateral in (0.0, -5.0, 5.0)
                      for height in (18.0, 12.0, 24.0, 6.0, 30.0)]
        features = [context.features(turn) for turn in candidates]
        with torch.inference_mode():
            probabilities = self.scorer(torch.tensor(features, dtype=torch.float32)).flatten().sigmoid().tolist()
        # Keep the original torso candidates inside their measured feature range.
        for index, sample in enumerate(features):
            if abs(sample[1]) > 0.75 or not 0.05 <= sample[2] <= 1.55:
                probabilities[index] = 0.0
        best = max(range(len(probabilities)), key=probabilities.__getitem__)
        probability = probabilities[best]
        selected = (candidates[best], features[best]) if probability >= self.threshold else None

        if self.head_scorer is not None and state.opponent_distance <= HEAD_SHOT_MAX_DISTANCE:
            head_candidates = [context.toward_target(lateral, height) for lateral in (0.0, -2.5, 2.5)
                               for height in (-3.0, -4.0, -5.0, -6.0)]
            head_features = [context.features(turn) for turn in head_candidates]
            with torch.inference_mode():
                hit_probabilities = self.scorer(torch.tensor(head_features, dtype=torch.float32)).flatten().sigmoid().tolist()
                weighted_logits = self.head_scorer(torch.tensor(head_features, dtype=torch.float32)).flatten()
                head_probabilities = (weighted_logits - math.log(self.head_positive_weight)).sigmoid().tolist()

            admitted = []
            for index, sample in enumerate(head_features):
                # This narrow band contains the observed head hits. The hit model still
                # gates every added candidate with the same threshold as torso shots.
                if abs(sample[1]) > 0.75 or not -0.27 <= sample[2] <= -0.05:
                    continue
                if hit_probabilities[index] >= self.threshold:
                    admitted.append(index)

            if admitted:
                head_best = max(admitted, key=head_probabilities.__getitem__)
                self.last_head_probability = head_probabilities[head_best]
                if self.last_head_probability >= self.head_min_probability:
                    selected = (head_candidates[head_best], head_features[head_best])
                    probability = hit_probabilities[head_best]

        if selected is not None:
            turn, sample = selected
            return turn, True, sample, probability
        return center, False, None, probability


def play_round(bridge: DuelBridge, policy: ShootingPolicy, scenario: str, trace) -> dict:
    state = bridge.reset(scenario)
    if state.shooting is None or state.damage_dealt is None:
        raise RuntimeError("The bridge did not report shooting telemetry at reset")
    previous = state
    last_shot = -math.inf
    first_hit = None
    attempts = 0
    emitted = 0
    while state.outcome == "ongoing" and state.step_index < REPLAY_STEP_LIMIT:
        turn, fire, features, probability = policy.decide(ShotContext(state, previous, state.elapsed - last_shot))
        current = bridge.step(turn.command(fire))
        if current.shooting is None or current.damage_dealt is None:
            raise RuntimeError(f"Missing shooting telemetry in {current.round_id}:{current.step_index}")
        attempts += int(fire)
        shots = current.shooting.shots_fired - state.shooting.shots_fired
        hits = current.shooting.shots_hit - state.shooting.shots_hit
        if shots not in (0, int(fire)) or not 0 <= hits <= shots:
            raise RuntimeError(f"Unexpected shot counter change in {current.round_id}:{current.step_index}")
        if shots:
            last_shot = current.elapsed
            emitted += shots
            if hits and first_hit is None:
                first_hit = current.elapsed
            row = {
                "round": current.round_id,
                "scenario": scenario,
                "step": current.step_index,
                "elapsed": current.elapsed,
                "features": features,
                "probability": probability,
                "hit": hits,
                "head_hit": current.shooting.head_hits - state.shooting.head_hits,
                "damage": current.damage_dealt - state.damage_dealt,
                "clip_before": state.clip,
                "clip_after": current.clip,
            }
            if policy.last_head_probability is not None:
                row["head_probability"] = policy.last_head_probability
            trace.write(json.dumps(row) + "\n")
        previous, state = state, current
    if state.outcome == "ongoing":
        raise RuntimeError(f"Round {state.round_id} exceeded the replay limit")
    if emitted != state.shooting.shots_fired:
        raise RuntimeError(f"Not all shots were recorded in round {state.round_id}")
    if state.agent_killed_allen is None:
        raise RuntimeError(f"Missing kill attribution in round {state.round_id}")
    return {
        "scenario": scenario,
        "round": state.round_id,
        "outcome": state.outcome,
        "agent_killed_allen": state.agent_killed_allen,
        "elapsed": state.elapsed,
        "attempts": attempts,
        "shots": state.shooting.shots_fired,
        "hits": state.shooting.shots_hit,
        "head_hits": state.shooting.head_hits,
        "first_hit": first_hit,
        "damage": state.damage_dealt,
    }


def run(args: argparse.Namespace) -> None:
    policy = ShootingPolicy(args)
    args.output.mkdir(parents=True, exist_ok=False)
    rounds = []
    with DuelBridge(port=args.port) as bridge, (args.output / "shots.jsonl").open("w", encoding="utf-8", buffering=1) as trace:
        bridge.ping()
        for _ in range(args.repeats):
            for scenario in args.scenarios:
                row = play_round(bridge, policy, scenario, trace)
                rounds.append(row)
                print(json.dumps(row), flush=True)
    shots = sum(row["shots"] for row in rounds)
    hits = sum(row["hits"] for row in rounds)
    kill_times = [row["elapsed"] for row in rounds if row["agent_killed_allen"]]
    summary = {
        "mode": args.command,
        "aim_model": str(args.aim_model.resolve()),
        "model": str(args.model.resolve()) if args.model else None,
        "head_model": str(args.head_model.resolve()) if getattr(args, "head_model", None) else None,
        "head_min_probability": getattr(args, "head_min_probability", None),
        "min_gap": args.min_gap,
        "threshold": args.threshold,
        "seed": args.seed,
        "rounds": len(rounds),
        "rounds_with_shots": sum(row["shots"] > 0 for row in rounds),
        "rounds_with_hits": sum(row["hits"] > 0 for row in rounds),
        "wins": sum(row["outcome"] == "win" for row in rounds),
        "confirmed_kills": len(kill_times),
        "kill_rate": len(kill_times) / len(rounds),
        "median_kill_time": median(kill_times) if kill_times else None,
        "shots": shots,
        "hits": hits,
        "accuracy": hits / shots if shots else None,
    }
    (args.output / "report.json").write_text(json.dumps({**summary, "results": rounds}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit", help="Learn hit probabilities from recorded actual shots")
    train.add_argument("model", type=Path)
    train.add_argument("datasets", type=Path, nargs="+")
    train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--seed", type=int, default=42)
    train.set_defaults(handler=fit)
    train_head = commands.add_parser("fit-head", help="Rank head-hit candidates from recorded actual head hits")
    train_head.add_argument("model", type=Path)
    train_head.add_argument("datasets", type=Path, nargs="+")
    train_head.add_argument("--epochs", type=int, default=75)
    train_head.add_argument("--seed", type=int, default=42)
    train_head.set_defaults(handler=fit_head)
    for name in ("collect", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("output", type=Path)
        command.add_argument("--aim-model", type=Path, required=True)
        if name == "evaluate":
            command.add_argument("--model", type=Path, help="Use a trained shooting policy; omit for the geometric baseline")
            command.add_argument("--head-model", type=Path, help="Prioritize measured head-hit candidates after the hit-probability gate")
            command.add_argument("--head-min-probability", type=float, default=0.05)
        else:
            command.set_defaults(model=None)
        command.add_argument("--port", type=int, required=True)
        command.add_argument("--scenarios", nargs="+", default=["aim01"])
        command.add_argument("--repeats", type=int, default=1)
        command.add_argument("--min-gap", type=float, default=0.35)
        command.add_argument("--threshold", type=float, default=0.90)
        command.add_argument("--seed", type=int, default=42)
        command.set_defaults(handler=run)
    args = parser.parse_args()
    if args.command in ("fit", "fit-head") and args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.command in ("collect", "evaluate") and (
        args.repeats < 1 or not 0 < args.threshold <= 1 or not math.isfinite(args.min_gap) or args.min_gap < 0.0
    ):
        parser.error("expected positive repeats, threshold from 0 to 1, and a nonnegative shot interval")
    if args.command == "evaluate" and (
        not 0.0 <= args.head_min_probability <= 1.0 or not math.isfinite(args.head_min_probability)
    ):
        parser.error("--head-min-probability must be from 0 to 1")
    if args.command == "evaluate" and args.head_model is not None and args.model is None:
        parser.error("--head-model requires --model")
    torch.set_num_threads(1)
    args.handler(args)


if __name__ == "__main__":
    main()
