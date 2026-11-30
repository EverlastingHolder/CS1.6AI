"""Train and reload a short PPO run on the local CS 1.6 duel server."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
import torch

from duel_env import DuelEnv


SEED = 42
ROLLOUT_STEPS = 128
TOTAL_STEPS = 2 * ROLLOUT_STEPS
REPLAY_SCENARIO = "train01"
MAX_REPLAY_STEPS = 320


def write_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def train(run_dir: Path) -> dict:
    run_dir.mkdir(parents=True)
    with DuelEnv() as duel, Monitor(
        duel,
        filename=str(run_dir / "episodes.monitor.csv"),
        info_keywords=("scenario_id", "outcome", "elapsed"),
    ) as env:
        model = PPO(
            "MlpPolicy", env, device="cpu", seed=SEED, n_steps=ROLLOUT_STEPS, batch_size=64
        )
        model.save(run_dir / "initial.zip")

        started = perf_counter()
        model.learn(total_timesteps=TOTAL_STEPS)
        seconds = perf_counter() - started
        model.save(run_dir / "smoke.zip")
        report = {
            "seed": SEED,
            "rollout_steps": ROLLOUT_STEPS,
            "steps": model.num_timesteps,
            "seconds": seconds,
            "steps_per_second": model.num_timesteps / seconds,
        }

    write_report(run_dir / "training.json", report)
    return report


def play_duel(model: PPO, env: DuelEnv, scenario_id: str, *, deterministic: bool) -> dict:
    observation, _ = env.reset(options={"scenario_id": scenario_id})
    for _ in range(MAX_REPLAY_STEPS):
        action, _ = model.predict(observation, deterministic=deterministic)
        action_values = np.asarray(action)
        env_action = action_values.item() if action_values.size == 1 else action_values
        observation, reward, terminated, truncated, info = env.step(env_action)
        if terminated or truncated:
            return {
                **info,
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
            }
    raise RuntimeError(f"Duel did not finish within {MAX_REPLAY_STEPS} steps")


def replay(run_dir: Path) -> dict:
    model = PPO.load(run_dir / "smoke.zip", device="cpu")
    with DuelEnv() as env:
        report = play_duel(model, env, REPLAY_SCENARIO, deterministic=True)
        write_report(run_dir / "replay.json", report)
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "replay"))
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()

    # The small MLP runs alongside a single real-time game environment.
    torch.set_num_threads(1)
    command = train if args.command == "train" else replay
    print(json.dumps(command(args.run_dir), indent=2))


if __name__ == "__main__":
    main()
