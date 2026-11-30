"""Train movement in the local aim_ak-colt duel while reusing the shooting policy."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
import torch

from aim_shooting import REPLAY_STEP_LIMIT, ShotContext, ShootingPolicy, Turn, signed_angle
from duel_bridge import AIM_MAX_YAW_MICRODEGREES, DuelBridge, State
from duel_opening import OpeningPolicy, to_camera_action
from random_duel_starts import ARENA_CENTER


MAX_SETTLED_SPEED = 25.0
MOVEMENTS = ("stop", "forward", "backward", "left", "right")
SIGNIFICANT_DISPLACEMENT = 32.0
LOOK_AROUND_DEGREES = 60.0
LOOK_AROUND_PERIOD = 2.6
KEEP_LAST_BEARING_SECONDS = 0.25
KILL_REWARD = 2.5
DEATH_PENALTY = 2.5
TIMEOUT_PENALTY = 1.0


def planar_position(state: State) -> tuple[float, float]:
    return state.x, state.y


class MovementDuel(gym.Env):
    def __init__(self, args: argparse.Namespace, trace=None) -> None:
        self.shooting = ShootingPolicy(args)
        opening = getattr(args, "opening_model", None)
        self.opening = OpeningPolicy(opening) if opening is not None else None
        self.opening_confidence = getattr(args, "opening_confidence", 0.4)
        self.opening_hidden_only = getattr(args, "opening_hidden_only", False)
        self.combat_control = getattr(args, "combat_control", False)
        self.bridge = getattr(args, "bridge_factory", DuelBridge)(port=args.port)
        self.scenarios = args.scenarios
        self.trace = trace
        self.action_space = gym.spaces.Discrete(len(MOVEMENTS))
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(16,), dtype=np.float32)
        self.state: State | None = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        scenario = options["scenario_id"] if options else str(self.np_random.choice(self.scenarios))
        state = self.bridge.reset(scenario)
        self.require_telemetry(state)
        self.state = self.previous = self.start = state
        dx, dy = ARENA_CENTER[0] - state.x, ARENA_CENTER[1] - state.y
        self.inward_heading = math.degrees(math.atan2(dy, dx))
        self.inward_vector = (math.cos(math.radians(self.inward_heading)), math.sin(math.radians(self.inward_heading)))
        self.last_shot = -math.inf
        self.last_sight = None
        self.first_hit = None
        self.first_visible = 0.0 if state.opponent_visible else None
        self.first_shot = None
        self.first_attack_request = None
        self.hidden_yaw_left = 0.0
        self.hidden_yaw_right = 0.0
        self.visible_moves_after_two_hits = 0
        self.engagement_stops = 0
        self.position_path = 0.0
        self.path_with_input = 0.0
        self.max_displacement = 0.0
        self.moves = Counter()
        self.stops_for_shots = 0
        self.recorded_shots = 0
        self.recorded_hits = 0
        self.opening_steps = 0
        self.opening_changes = 0
        if state.opponent_visible:
            self.last_sight = (state.elapsed, state.yaw + state.opponent_yaw)
        return self.observation(), {}

    @staticmethod
    def require_telemetry(state: State) -> None:
        if state.shooting is None or state.damage_dealt is None or state.agent_killed_allen is None:
            raise RuntimeError(f"Missing duel telemetry in {state.round_id}:{state.step_index}")

    def velocity(self) -> tuple[float, float]:
        time_step = max(self.state.elapsed - self.previous.elapsed, 0.001)
        return ((self.state.x - self.previous.x) / time_step, (self.state.y - self.previous.y) / time_step)

    def observation(self) -> np.ndarray:
        state = self.state
        ux, uy = self.inward_vector
        dx, dy = state.x - ARENA_CENTER[0], state.y - ARENA_CENTER[1]
        vx, vy = self.velocity()
        angle = math.radians(signed_angle(state.yaw - self.inward_heading))
        return np.clip(np.asarray([
            (dx * ux + dy * uy) / 1200.0,
            (dy * ux - dx * uy) / 1200.0,
            (vx * ux + vy * uy) / 250.0,
            (vy * ux - vx * uy) / 250.0,
            math.sin(angle),
            math.cos(angle),
            state.pitch / 90.0,
            state.health / 100.0,
            state.clip / 30.0,
            float(state.opponent_visible),
            state.opponent_yaw / 180.0,
            state.opponent_distance / 1600.0,
            state.shooting.opponent_head_pitch / 90.0,
            float(bool(state.aim_on_opponent)),
            state.damage_dealt / 100.0,
            min(1.0, state.elapsed - self.last_shot),
        ], dtype=np.float32), -1.0, 1.0)

    def search_turn(self, state: State, fallback: Turn) -> Turn:
        if self.last_sight is not None and state.elapsed - self.last_sight[0] <= 0.75:
            # Give the last visible bearing a chance when Allen crosses cover or the screen edge.
            bearing = self.last_sight[1]
        elif self.last_sight is None and math.dist(planar_position(state), ARENA_CENTER) > 200.0:
            dx, dy = ARENA_CENTER[0] - state.x, ARENA_CENTER[1] - state.y
            bearing = math.degrees(math.atan2(dy, dx))
        else:
            return fallback
        return Turn(signed_angle(bearing - state.yaw), -state.pitch)

    def look_around(self, state: State) -> tuple[Turn, float]:
        dx, dy = ARENA_CENTER[0] - state.x, ARENA_CENTER[1] - state.y
        navigation = math.degrees(math.atan2(dy, dx)) if math.hypot(dx, dy) > 200 else self.inward_heading
        if self.last_sight is None:
            anchor, scan_time = navigation, state.elapsed
        else:
            anchor = self.last_sight[1]
            scan_time = max(0.0, state.elapsed - self.last_sight[0] - KEEP_LAST_BEARING_SECONDS)
        if scan_time < LOOK_AROUND_PERIOD:
            bearing = anchor + LOOK_AROUND_DEGREES * math.sin(math.tau * scan_time / LOOK_AROUND_PERIOD)
        else:
            # After one sweep, also check the angles outside the forward arc.
            bearing = anchor + 95.0 * (scan_time - LOOK_AROUND_PERIOD)
        return Turn(signed_angle(bearing - state.yaw), -state.pitch), navigation

    def step(self, action):
        state = self.state
        if state is None or state.outcome != "ongoing":
            raise RuntimeError("Reset the movement duel before stepping")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid movement: {action!r}")
        move = int(action)
        turn, fire, features, probability = self.shooting.decide(
            ShotContext(state, self.previous, state.elapsed - self.last_shot)
        )
        max_turn = AIM_MAX_YAW_MICRODEGREES / 1_000_000.0
        if not state.opponent_visible:
            if self.combat_control:
                turn, navigation = self.look_around(state)
                camera_yaw = state.yaw + max(-max_turn, min(max_turn, turn.yaw))
                move = to_camera_action(move, navigation, camera_yaw)
            else:
                turn = self.search_turn(state, turn)
        keep_engaged = state.opponent_visible or (
            self.last_sight is not None and self.recorded_shots > 0
            and state.elapsed - self.last_sight[0] <= KEEP_LAST_BEARING_SECONDS
        )
        if fire:
            move = 0
            if math.hypot(*self.velocity()) > MAX_SETTLED_SPEED:
                self.stops_for_shots += 1
                fire = False
        elif self.combat_control and keep_engaged:
            self.engagement_stops += move != 0
            move = 0
        elif (self.opening is not None and self.first_hit is None and state.elapsed < self.opening.duration
              and (not self.opening_hidden_only or not state.opponent_visible)):
            camera_yaw = state.yaw + max(-max_turn, min(max_turn, turn.yaw))
            suggestion = self.opening.choose(
                planar_position(self.start), planar_position(state), self.velocity(), state.elapsed,
                camera_yaw, self.opening_confidence,
            )
            if suggestion is not None:
                self.opening_steps += 1
                self.opening_changes += suggestion != move
                move = suggestion
        if fire and self.first_attack_request is None:
            self.first_attack_request = state.elapsed
        if move and state.opponent_visible and self.recorded_hits >= 2:
            self.visible_moves_after_two_hits += 1
        current = self.bridge.step(turn.command(fire, movement=move))
        self.require_telemetry(current)
        self.moves[MOVEMENTS[move]] += 1
        distance_step = math.dist(planar_position(state), planar_position(current))
        self.position_path += distance_step
        if move:
            self.path_with_input += distance_step
        self.max_displacement = max(self.max_displacement, math.dist(planar_position(self.start), planar_position(current)))
        if current.opponent_visible:
            self.last_sight = (current.elapsed, current.yaw + current.opponent_yaw)
            if self.first_visible is None:
                self.first_visible = current.elapsed
        if not state.opponent_visible:
            yaw_delta = signed_angle(current.yaw - state.yaw)
            self.hidden_yaw_left += max(0.0, yaw_delta)
            self.hidden_yaw_right += max(0.0, -yaw_delta)

        shots = current.shooting.shots_fired - state.shooting.shots_fired
        hits = current.shooting.shots_hit - state.shooting.shots_hit
        damage = current.damage_dealt - state.damage_dealt
        if shots not in (0, int(fire)) or not 0 <= hits <= shots or damage < 0:
            raise RuntimeError(f"Invalid shooting counters in {current.round_id}:{current.step_index}")
        if shots:
            self.last_shot = current.elapsed
            if self.first_shot is None:
                self.first_shot = current.elapsed
            self.recorded_shots += shots
            self.recorded_hits += hits
            if hits and self.first_hit is None:
                self.first_hit = current.elapsed
            if self.trace is not None:
                self.trace.write(json.dumps({
                    "round": current.round_id,
                    "scenario": current.scenario_id,
                    "step": current.step_index,
                    "elapsed": current.elapsed,
                    "features": features,
                    "probability": probability,
                    "hit": hits,
                    "head_hit": current.shooting.head_hits - state.shooting.head_hits,
                    "damage": damage,
                    "clip_before": state.clip,
                    "clip_after": current.clip,
                    "speed_before": math.hypot(*self.velocity()),
                    "position": planar_position(state),
                }) + "\n")

        old_distance = max(0.0, math.dist(planar_position(state), ARENA_CENTER) - 256.0)
        new_distance = max(0.0, math.dist(planar_position(current), ARENA_CENTER) - 256.0)
        reward = 0.01 * damage - 0.006 * max(0, state.health - current.health) - 0.3 * (shots - hits) - 0.002
        reward += 0.0015 * (old_distance - new_distance)
        done = current.outcome != "ongoing"
        info = {}
        if done:
            outcome_reward = (
                KILL_REWARD * current.agent_killed_allen
                - DEATH_PENALTY * (current.outcome in {"loss", "draw"})
                - TIMEOUT_PENALTY * (current.outcome == "timeout")
            )
            reward += outcome_reward
            if (self.recorded_shots, self.recorded_hits) != (current.shooting.shots_fired, current.shooting.shots_hit):
                raise RuntimeError(f"Unaccounted shots in round {current.round_id}")
        elif current.step_index >= REPLAY_STEP_LIMIT:
            raise RuntimeError(f"Round {current.round_id} exceeded the replay limit")

        self.previous, self.state = state, current
        if done:
            info = self.round_info()
            info["outcome_reward"] = outcome_reward
        return self.observation(), reward, done, False, info

    def round_info(self) -> dict:
        state = self.state
        return {
            "round": state.round_id,
            "scenario": state.scenario_id,
            "outcome": state.outcome,
            "agent_killed_allen": state.agent_killed_allen,
            "elapsed": state.elapsed,
            "damage": state.damage_dealt,
            "shots": state.shooting.shots_fired,
            "hits": state.shooting.shots_hit,
            "head_hits": state.shooting.head_hits,
            "first_hit": self.first_hit,
            "first_visible": self.first_visible,
            "first_shot": self.first_shot,
            "first_attack_request": self.first_attack_request,
            "hidden_yaw_left": self.hidden_yaw_left,
            "hidden_yaw_right": self.hidden_yaw_right,
            "visible_moves_after_two_hits": self.visible_moves_after_two_hits,
            "engagement_stops": self.engagement_stops,
            "start_position": (self.start.x, self.start.y, self.start.z),
            "start_yaw": self.start.yaw,
            "final_position": (state.x, state.y, state.z),
            "path_length": self.position_path,
            "path_with_movement_input": self.path_with_input,
            "max_displacement": self.max_displacement,
            "movement_steps": dict(self.moves),
            "stops_for_shots": self.stops_for_shots,
            "opening_steps": self.opening_steps,
            "opening_changes": self.opening_changes,
        }

    def close(self) -> None:
        self.bridge.close()


def train(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=False)
    env = Monitor(MovementDuel(args), str(args.output / "episodes.monitor.csv"),
                  info_keywords=("outcome", "outcome_reward"))
    checkpoints = []
    try:
        env.unwrapped.bridge.ping()
        model = PPO("MlpPolicy", env, device="cpu", seed=args.seed, n_steps=512, batch_size=64,
                    n_epochs=5, gamma=0.995, ent_coef=0.01, policy_kwargs={"net_arch": [32, 32]})
        for _ in range(args.checkpoints):
            model.learn(args.steps_per_checkpoint, reset_num_timesteps=False)
            path = args.output / f"checkpoint-{model.num_timesteps}.zip"
            model.save(path)
            checkpoints.append(path.name)
            print(path, flush=True)
    finally:
        env.close()
    save_report(args, {"checkpoints": checkpoints})


def save_report(args: argparse.Namespace, report: dict) -> None:
    settings = {
        "aim_model": str(args.aim_model.resolve()),
        "shooting_model": str(args.model.resolve()),
        "scenarios": args.scenarios,
        "seed": args.seed,
        "min_gap": args.min_gap,
        "threshold": args.threshold,
        "combat_control": args.combat_control,
        "head_model": str(args.head_model.resolve()) if args.head_model else None,
        "outcome_rewards": {"kill": KILL_REWARD, "death": -DEATH_PENALTY, "timeout": -TIMEOUT_PENALTY},
    }
    (args.output / "report.json").write_text(json.dumps({**settings, **report}, indent=2) + "\n", encoding="utf-8")


def evaluate(args: argparse.Namespace) -> None:
    model = PPO.load(args.movement_model, device="cpu") if args.movement_model else None
    args.output.mkdir(parents=True, exist_ok=False)
    rounds = []
    with (args.output / "shots.jsonl").open("w", encoding="utf-8", buffering=1) as trace:
        env = MovementDuel(args, trace=trace)
        try:
            env.bridge.ping()
            for _ in range(args.repeats):
                for scenario in args.scenarios:
                    observation, _ = env.reset(options={"scenario_id": scenario})
                    done = False
                    while not done:
                        if model is None:
                            action = 0 if env.state.opponent_visible else 1
                        else:
                            action, _ = model.predict(observation, deterministic=True)
                        observation, _, done, _, info = env.step(action)
                    rounds.append(info)
                    print(json.dumps(info), flush=True)
        finally:
            env.close()

    shots = sum(row["shots"] for row in rounds)
    hits = sum(row["hits"] for row in rounds)
    kills = sum(row["agent_killed_allen"] for row in rounds)
    displaced = [
        row for row in rounds if row["max_displacement"] >= SIGNIFICANT_DISPLACEMENT
        and row["path_with_movement_input"] >= SIGNIFICANT_DISPLACEMENT
    ]
    summary = {
        "movement_model": str(args.movement_model.resolve()) if args.movement_model else None,
        "opening_model": str(args.opening_model.resolve()) if args.opening_model else None,
        "opening_confidence": args.opening_confidence,
        "opening_hidden_only": args.opening_hidden_only,
        "rounds": len(rounds),
        "rounds_with_shots": sum(row["shots"] > 0 for row in rounds),
        "rounds_with_hits": sum(row["hits"] > 0 for row in rounds),
        "rounds_with_movement": len(displaced),
        "kills_after_movement": sum(row["agent_killed_allen"] for row in displaced),
        "confirmed_kills": kills,
        "kill_rate": kills / len(rounds),
        "median_kill_time": float(np.median([row["elapsed"] for row in rounds if row["agent_killed_allen"]])) if kills else None,
        "mean_displacement": sum(row["max_displacement"] for row in rounds) / len(rounds),
        "wins": sum(row["outcome"] == "win" for row in rounds),
        "shots": shots,
        "hits": hits,
        "accuracy": hits / shots if shots else None,
    }
    save_report(args, {**summary, "results": rounds})
    print(json.dumps(summary), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--checkpoints", type=int, default=4)
    training.add_argument("--steps-per-checkpoint", type=int, default=8192)
    training.set_defaults(handler=train)
    testing = commands.add_parser("evaluate")
    testing.add_argument("--movement-model", type=Path)
    testing.add_argument("--opening-model", type=Path)
    testing.add_argument("--opening-confidence", type=float, default=0.4)
    testing.add_argument("--opening-hidden-only", action="store_true")
    testing.add_argument("--repeats", type=int, default=1)
    testing.set_defaults(handler=evaluate)
    for command in (training, testing):
        command.add_argument("output", type=Path)
        command.add_argument("--combat-control", action="store_true")
        command.add_argument("--head-model", type=Path)
        command.add_argument("--aim-model", type=Path, required=True)
        command.add_argument("--shooting-model", dest="model", type=Path, required=True)
        command.add_argument("--scenarios", nargs="+", required=True)
        command.add_argument("--port", type=int, required=True)
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--threshold", type=float, default=0.95)
        command.add_argument("--min-gap", type=float, default=0.35)
    args = parser.parse_args()
    if not 0 < args.threshold <= 1 or not math.isfinite(args.min_gap) or args.min_gap < 0.0:
        parser.error("expected a shot threshold from 0 to 1 and a nonnegative shot interval")
    if args.command == "train" and (args.checkpoints < 1 or args.steps_per_checkpoint < 512 or args.steps_per_checkpoint % 512):
        parser.error("training requires positive checkpoints and steps per checkpoint divisible by 512")
    if args.command == "evaluate" and (args.repeats < 1 or not 0 <= args.opening_confidence <= 1):
        parser.error("repeats must be positive and opening confidence must be from 0 to 1")
    torch.set_num_threads(1)
    args.handler(args)


if __name__ == "__main__":
    main()
