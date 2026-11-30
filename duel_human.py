"""Continue learning movement in real-time rounds against a human on the local server."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.logger import configure
import torch

from duel_bridge import BridgeDisconnected, BridgeTimeout, ServerError
from duel_movement import MovementDuel


WAIT_ERRORS = frozenset({
    "opponent_waiting", "opponent_ambiguous", "opponent_disconnected", "opponent_team_changed", "opponent_changed",
    "invalid_roster", "reset_required", "round_start_timeout", "spawn_failed",
})


@dataclass(frozen=True)
class Transition:
    observation: np.ndarray
    action: np.ndarray
    reward: float
    value: torch.Tensor
    log_probability: torch.Tensor


def collect_round(env: MovementDuel, model: PPO, scenario: str) -> tuple[list[Transition], dict]:
    observation, _ = env.reset(options={"scenario_id": scenario})
    model.policy.set_training_mode(False)
    transitions = []
    while True:
        with torch.no_grad():
            action, value, log_probability = model.policy(model.policy.obs_to_tensor(observation)[0])
        next_observation, reward, done, truncated, info = env.step(int(action.item()))
        if truncated:
            raise RuntimeError("Human duel returned an unexpected truncated transition")
        transitions.append(Transition(observation, action.cpu().numpy(), reward, value, log_probability))
        if done:
            info["agent_killed_opponent"] = info.pop("agent_killed_allen")
            return transitions, info
        observation = next_observation


def update_model(model: PPO, completed: list[list[Transition]], output: Path) -> int:
    length = sum(len(round_data) for round_data in completed)
    rollout = RolloutBuffer(
        length, model.observation_space, model.action_space, device=model.device,
        gamma=model.gamma, gae_lambda=model.gae_lambda, n_envs=1,
    )
    for round_data in completed:
        for index, entry in enumerate(round_data):
            rollout.add(
                entry.observation, entry.action, np.array([entry.reward], dtype=np.float32),
                np.array([index == 0], dtype=np.float32), entry.value, entry.log_probability,
            )
    rollout.compute_returns_and_advantage(last_values=torch.zeros(1), dones=np.array([True]))
    model.rollout_buffer = rollout
    model.num_timesteps += length
    model.train()
    model.logger.dump(step=model.num_timesteps)
    pending = output / "latest-pending.zip"
    model.save(pending)
    pending.replace(output / "latest.zip")
    return length


def log_event(log, event: str, **fields) -> None:
    log.write(json.dumps({"event": event, "time_unix": time.time(), **fields}) + "\n")


def train(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "events.jsonl").open("w", encoding="utf-8", buffering=1) as events:
        env = MovementDuel(args)
        logger = None
        try:
            model = PPO.load(
                args.movement_model, env=env, device="cpu", seed=args.seed,
                learning_rate=1e-4, n_epochs=3, batch_size=32, target_kl=0.02,
            )
            logger = configure(str(args.output), format_strings=["csv"])
            model.set_logger(logger)
            env.bridge.ping()
            log_event(events, "ready", source_model=str(args.movement_model.resolve()), bridge_port=args.port)
            rng = np.random.default_rng(args.seed)
            completed: list[list[Transition]] = []
            pending_steps = updates = played = 0
            last_wait_code = None
            scenario = str(rng.choice(args.scenarios))
            while not args.stop_file.exists():
                try:
                    transitions, info = collect_round(env, model, scenario)
                except (BridgeDisconnected, BridgeTimeout, ServerError) as exc:
                    code = exc.code if isinstance(exc, ServerError) else type(exc).__name__
                    if isinstance(exc, ServerError) and code not in WAIT_ERRORS:
                        raise
                    if code != last_wait_code:
                        log_event(events, "wait", reason=code, scenario=scenario)
                        last_wait_code = code
                    time.sleep(0.75)
                    continue
                last_wait_code = None
                played += 1
                log_event(events, "round", **info)
                completed.append(transitions)
                pending_steps += len(transitions)
                if pending_steps >= args.steps_per_update:
                    learned = update_model(model, completed, args.output)
                    updates += 1
                    log_event(events, "update", update=updates, rounds=len(completed), steps=learned,
                              model_total_steps=model.num_timesteps)
                    completed.clear()
                    pending_steps = 0
                scenario = str(rng.choice(args.scenarios))

            if completed:
                learned = update_model(model, completed, args.output)
                updates += 1
                log_event(events, "update", update=updates, rounds=len(completed), steps=learned,
                          model_total_steps=model.num_timesteps)
            log_event(events, "stopped", completed_rounds=played, updates=updates)
        finally:
            env.close()
            if logger is not None:
                logger.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--aim-model", type=Path, required=True)
    parser.add_argument("--shooting-model", dest="model", type=Path, required=True)
    parser.add_argument("--movement-model", type=Path, required=True)
    parser.add_argument("--scenarios", nargs="+", required=True)
    parser.add_argument("--stop-file", type=Path, required=True)
    parser.add_argument("--steps-per-update", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--min-gap", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.set_defaults(command="evaluate")
    args = parser.parse_args()
    if args.steps_per_update < 2 or not 0 < args.threshold <= 1 or not math.isfinite(args.min_gap) or args.min_gap < 0:
        parser.error("expected at least two steps per update, a valid shot threshold and a nonnegative shot interval")
    torch.set_num_threads(1)
    train(args)


if __name__ == "__main__":
    main()
