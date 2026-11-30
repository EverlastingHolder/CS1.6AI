"""Train PPO checkpoints and compare them on held-out CS 1.6 duel scenarios."""

import argparse
from collections.abc import Sequence
from contextlib import contextmanager
from functools import partial
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnv
import torch

from duel_bridge import SHOOTING_COUNTERS, DuelBridge
from duel_env import (
    AIM_CONTACT_REWARDS, AIM_ERROR_LIMIT_DEGREES, AIM_HEAD_COUNTERS, AIM_HEAD_REWARDS, AIM_PRECISION_REWARDS,
    AIM_TRACKING_COUNTERS, AIM_TRACKING_REWARDS,
    DAMAGE_REWARD_PER_HP,
    EXCESS_SPRAY_MISS_PENALTY, HEAD_AIM_REWARD,
    HEAD_HIT_REWARD, MAX_AIM_POTENTIAL, MISS_PENALTY, WIN_HIT_EFFICIENCY_REWARD,
    DuelEnv, TRAIN_SCENARIOS, validate_scenario_id,
)
from ppo_block_actor import BlockMonitor
from ppo_smoke import ROLLOUT_STEPS, SEED, play_duel, write_report


CHECK_SCENARIOS = ("check01", "check02")
OUTCOMES = ("win", "loss", "draw", "timeout")
CHECKPOINTS = 4
STEPS_PER_CHECKPOINT = 512
DUELS_PER_SCENARIO = 10
EVALUATION_SEED = 43
DEFAULT_BRIDGE_PORT = 27016
MONITOR_FIELDS = ("scenario_id", "outcome", "elapsed", "damage_dealt", "damage_taken")


class TimedPPO(PPO):
    optimization_seconds = 0.0

    def train(self) -> None:
        started = perf_counter()
        super().train()
        self.optimization_seconds += perf_counter() - started


class CompletedRoundCounter(BaseCallback):
    """Count completed duel episodes from the vector environment's done flags."""

    def __init__(self):
        super().__init__()
        self.rounds_completed = 0

    def _on_step(self) -> bool:
        self.rounds_completed += int(np.count_nonzero(self.locals["dones"]))
        return True


class BlockPPO(TimedPPO):
    def collect_rollouts(
        self, env: VecEnv, callback: BaseCallback, rollout_buffer: RolloutBuffer, n_rollout_steps: int,
    ) -> bool:
        self.policy.set_training_mode(False)
        rollout_buffer.reset()
        callback.on_rollout_start()

        # env_method sends the command to every subprocess before receiving any result.
        weights = {name: value.detach().cpu().numpy() for name, value in self.policy.state_dict().items()}
        blocks = env.env_method("collect_block", weights, n_rollout_steps, self.gamma)

        # RolloutBuffer computes returns along the time axis for each environment separately.
        observations = np.stack([block.observations for block in blocks], axis=1)
        sampled_actions = np.stack([block.actions for block in blocks], axis=1)
        batch_rewards = np.stack([block.rewards for block in blocks], axis=1)
        episode_starts = np.stack([block.episode_starts for block in blocks], axis=1)
        episode_ends = np.stack([block.dones for block in blocks], axis=1)
        batch_values = torch.from_numpy(np.stack([block.values for block in blocks], axis=1))
        batch_log_probs = torch.from_numpy(np.stack([block.log_probs for block in blocks], axis=1))
        last_observations = np.stack([block.last_observation for block in blocks])

        for step in range(n_rollout_steps):
            actions = sampled_actions[step]
            rewards = batch_rewards[step]
            dones = episode_ends[step]
            infos = [block.infos[step] for block in blocks]
            new_obs = observations[step + 1] if step + 1 < n_rollout_steps else last_observations
            self.num_timesteps += env.num_envs
            callback.update_locals(locals())
            if not callback.on_step():
                return False
            self._update_info_buffer(infos, dones)
            rollout_buffer.add(
                observations[step], actions.reshape(-1, rollout_buffer.action_dim), rewards, episode_starts[step],
                batch_values[step], batch_log_probs[step],
            )
            self._last_obs = new_obs
            self._last_episode_starts = dones

        last_values = torch.tensor([block.last_value for block in blocks], dtype=torch.float32)
        rollout_buffer.compute_returns_and_advantage(last_values=last_values, dones=episode_ends[-1])
        callback.update_locals(locals())
        callback.on_rollout_end()
        return True


def connected_duel(port: int, **options) -> DuelEnv:
    if port == DEFAULT_BRIDGE_PORT:
        return DuelEnv(**options)
    return DuelEnv(bridge=DuelBridge(port=port), **options)


def monitored_duel(
    port: int, log_path: Path, damage_rewards: bool, actor_seed: int | None = None,
    *, marksmanship_rewards: bool = False, kill_only_rewards: bool = False,
    aim_practice_rewards: bool = False, aim_tracking_rewards: bool = False, aim_precision: bool = False,
    aim_contact_only: bool = False, aim_head_bonus: bool = False, aim_axes: bool = False,
    aim_continuous: bool = False,
    aim_hold_penalty: float = 0.0,
    scenario_id: str | None = None,
) -> Monitor:
    duel = connected_duel(
        port, damage_rewards=damage_rewards, marksmanship_rewards=marksmanship_rewards,
        kill_only_rewards=kill_only_rewards, aim_practice_rewards=aim_practice_rewards,
        aim_tracking_rewards=aim_tracking_rewards, aim_precision=aim_precision,
        aim_contact_only=aim_contact_only, aim_head_bonus=aim_head_bonus, aim_axes=aim_axes,
        aim_continuous=aim_continuous, aim_hold_penalty=aim_hold_penalty,
        default_scenario_id=scenario_id,
    )
    fields = MONITOR_FIELDS
    if marksmanship_rewards or kill_only_rewards or aim_practice_rewards or aim_tracking_rewards:
        fields += SHOOTING_COUNTERS
    if aim_tracking_rewards:
        fields += AIM_HEAD_COUNTERS if aim_head_bonus else AIM_TRACKING_COUNTERS
    try:
        if actor_seed is None:
            return Monitor(duel, filename=str(log_path), info_keywords=fields)
        return BlockMonitor(duel, filename=str(log_path), info_keywords=fields, actor_seed=actor_seed)
    except BaseException:
        duel.close()
        raise


@contextmanager
def training_environment(
    run_dir: Path, ports: Sequence[int], damage_rewards: bool, block_rollouts: bool,
    marksmanship_rewards: bool, kill_only_rewards: bool, aim_practice_rewards: bool,
    aim_tracking_rewards: bool, aim_precision: bool, scenario_id: str | None, *, aim_contact_only: bool = False,
    aim_head_bonus: bool = False, aim_axes: bool = False, aim_continuous: bool = False,
    aim_hold_penalty: float = 0.0,
):
    make_monitor = partial(
        monitored_duel, damage_rewards=damage_rewards, marksmanship_rewards=marksmanship_rewards,
        kill_only_rewards=kill_only_rewards, aim_practice_rewards=aim_practice_rewards,
        aim_tracking_rewards=aim_tracking_rewards, aim_precision=aim_precision,
        aim_contact_only=aim_contact_only, aim_head_bonus=aim_head_bonus, aim_axes=aim_axes,
        aim_continuous=aim_continuous, aim_hold_penalty=aim_hold_penalty,
        scenario_id=scenario_id,
    )
    if len(ports) == 1 and not block_rollouts:
        with make_monitor(ports[0], run_dir / "episodes.monitor.csv") as env:
            yield env
        return

    workers = []
    for index, port in enumerate(ports):
        filename = "episodes.monitor.csv" if len(ports) == 1 else f"episodes-{port}.monitor.csv"
        actor_seed = SEED + index if block_rollouts else None
        workers.append(partial(make_monitor, port, run_dir / filename, actor_seed=actor_seed))
    env = SubprocVecEnv(workers, start_method="spawn")
    try:
        yield env
    except BaseException:
        # A failed step can leave a mix of consumed replies and pending workers.
        # In that case SubprocVecEnv.close() would try to receive those replies again.
        for process in env.processes:
            if process.is_alive():
                process.terminate()
        for process in env.processes:
            process.join()
        for remote in env.remotes:
            remote.close()
        raise
    else:
        env.close()


def train(
    run_dir: Path, *, checkpoints: int = CHECKPOINTS, steps_per_checkpoint: int = STEPS_PER_CHECKPOINT,
    damage_rewards: bool = False, marksmanship_rewards: bool = False,
    kill_only_rewards: bool = False, aim_practice_rewards: bool = False,
    aim_tracking_rewards: bool = False, aim_precision: bool = False,
    aim_contact_only: bool = False, aim_head_bonus: bool = False, aim_axes: bool = False,
    aim_continuous: bool = False, aim_hold_penalty: float = 0.0,
    scenario_id: str | None = None,
    bridge_ports: Sequence[int] = (DEFAULT_BRIDGE_PORT,),
    rollout_steps: int = ROLLOUT_STEPS, block_rollouts: bool = False,
    duration_seconds: float | None = None,
    rounds: int | None = None,
    ent_coef: float = 0.0,
    resume_from: Path | None = None,
) -> dict:
    if aim_head_bonus and not aim_contact_only:
        raise ValueError("aim_head_bonus requires aim_contact_only")
    if aim_contact_only and not aim_precision:
        raise ValueError("aim_contact_only requires aim_precision")
    if aim_precision and not aim_tracking_rewards:
        raise ValueError("aim_precision requires aim_tracking_rewards")
    if aim_axes and not aim_precision:
        raise ValueError("aim_axes requires aim_precision")
    if aim_continuous and not aim_precision:
        raise ValueError("aim_continuous requires aim_precision")
    if not math.isfinite(aim_hold_penalty) or not 0.0 <= aim_hold_penalty <= 0.5:
        raise ValueError("aim_hold_penalty must be finite and between 0 and 0.5")
    if aim_hold_penalty and not aim_continuous:
        raise ValueError("aim_hold_penalty requires aim_continuous")
    if aim_axes and aim_continuous:
        raise ValueError("aim_axes and aim_continuous are mutually exclusive")
    if aim_tracking_rewards and (damage_rewards or marksmanship_rewards or kill_only_rewards or aim_practice_rewards):
        raise ValueError("aim tracking rewards cannot be combined with other reward modes")
    if checkpoints < 1:
        raise ValueError("checkpoints must be positive")
    if not bridge_ports or not all(1 <= port <= 65535 for port in bridge_ports):
        raise ValueError("at least one bridge port in 1..65535 is required")
    if len(set(bridge_ports)) != len(bridge_ports):
        raise ValueError("bridge ports must be distinct")
    rollout_size = rollout_steps * len(bridge_ports)
    if rollout_steps < 1 or rollout_size < 64 or rollout_size % 64:
        raise ValueError("total rollout size must be a positive multiple of the minibatch size (64)")
    if steps_per_checkpoint < rollout_size or steps_per_checkpoint % rollout_size:
        raise ValueError(f"steps per checkpoint must be a positive multiple of {rollout_size}")
    if duration_seconds is not None and (not math.isfinite(duration_seconds) or duration_seconds <= 0):
        raise ValueError("duration must be a positive finite number of seconds")
    if rounds is not None and (not isinstance(rounds, int) or isinstance(rounds, bool) or rounds < 1):
        raise ValueError("rounds must be a positive integer")
    if rounds is not None and duration_seconds is not None:
        raise ValueError("rounds and duration_seconds are mutually exclusive")
    if not math.isfinite(ent_coef) or ent_coef < 0:
        raise ValueError("entropy coefficient must be finite and nonnegative")
    validate_scenario_id(scenario_id, field_name="scenario")
    if resume_from is not None:
        resume_from = resume_from.resolve(strict=True)
        if not resume_from.is_file():
            raise ValueError("resume checkpoint must be a file")

    run_dir.mkdir(parents=True)
    saved_checkpoints = []
    gamma = 1.0 if kill_only_rewards or aim_practice_rewards or aim_tracking_rewards else 0.99
    with training_environment(
        run_dir, bridge_ports, damage_rewards, block_rollouts, marksmanship_rewards,
        kill_only_rewards, aim_practice_rewards, aim_tracking_rewards, aim_precision, scenario_id,
        aim_contact_only=aim_contact_only, aim_head_bonus=aim_head_bonus, aim_axes=aim_axes,
        aim_continuous=aim_continuous, aim_hold_penalty=aim_hold_penalty,
    ) as env:
        model_class = BlockPPO if block_rollouts else TimedPPO
        model_options = dict(
            env=env, device="cpu", seed=SEED, n_steps=rollout_steps, batch_size=64,
            gamma=gamma, ent_coef=ent_coef,
        )
        if resume_from is None:
            model = model_class("MlpPolicy", **model_options)
        else:
            model = model_class.load(resume_from, **model_options)
        model.optimization_seconds = 0.0
        start_steps = model.num_timesteps
        initial = {"file": "initial.zip", "steps": start_steps}
        model.save(run_dir / initial["file"])

        started = perf_counter()
        round_counter = CompletedRoundCounter() if rounds is not None else None
        learn_steps = rollout_size if rounds is not None or duration_seconds is not None else steps_per_checkpoint
        while True:
            # Keeping the counters also keeps the in-progress training episode.
            model.learn(total_timesteps=learn_steps, reset_num_timesteps=False, callback=round_counter)
            steps = model.num_timesteps
            steps_trained = steps - start_steps
            if rounds is not None:
                finished = round_counter.rounds_completed >= rounds
            elif duration_seconds is None:
                finished = steps_trained >= checkpoints * steps_per_checkpoint
            else:
                finished = perf_counter() - started >= duration_seconds
            if finished or steps_trained % steps_per_checkpoint == 0:
                filename = f"checkpoint-{steps}.zip"
                model.save(run_dir / filename)
                saved_checkpoints.append({"file": filename, "steps": steps})
                print(f"Saved {filename} ({steps} steps)", file=sys.stderr, flush=True)
            if finished:
                break
        seconds = perf_counter() - started

    reward_mode = "outcome"
    if marksmanship_rewards:
        reward_mode = "marksmanship"
    elif damage_rewards:
        reward_mode = "damage"
    if kill_only_rewards:
        reward_mode = "kill_only" if reward_mode == "outcome" else f"kill_only_{reward_mode}"
    if aim_tracking_rewards:
        reward_mode = "aim_tracking"

    report = {
        "seed": SEED,
        "train_scenarios": [scenario_id] if scenario_id else list(TRAIN_SCENARIOS),
        "scenario_id": scenario_id,
        "bridge_ports": list(bridge_ports),
        "collection_mode": "block" if block_rollouts else "step",
        "rollout_steps": rollout_steps,
        "rollout_size": rollout_size,
        "gamma": gamma,
        "ent_coef": ent_coef,
        "steps_per_checkpoint": steps_per_checkpoint,
        "steps": steps,
        "steps_trained": steps_trained,
        "seconds": seconds,
        "steps_per_second": steps_trained / seconds,
        "optimization_seconds": model.optimization_seconds,
        "reward_mode": reward_mode,
        "aim_precision": aim_precision,
        "aim_axes": aim_axes,
        "aim_continuous": aim_continuous,
        "aim_hold_penalty": aim_hold_penalty,
        "aim_contact_only": aim_contact_only,
        "aim_head_bonus": aim_head_bonus,
        "damage_reward_per_hp": DAMAGE_REWARD_PER_HP if damage_rewards or marksmanship_rewards else 0.0,
        "initial": initial,
        "checkpoints": saved_checkpoints,
    }
    if resume_from is not None:
        report["resume_from"] = str(resume_from)
    if duration_seconds is not None:
        report["duration_seconds"] = duration_seconds
    if rounds is not None:
        report["rounds_requested"] = rounds
        report["rounds_trained"] = round_counter.rounds_completed
    if marksmanship_rewards:
        report["marksmanship_rewards"] = {
            "head_aimed_shot": HEAD_AIM_REWARD,
            "head_hit": HEAD_HIT_REWARD,
            "excess_spray_miss": -EXCESS_SPRAY_MISS_PENALTY,
            "win_hit_efficiency_numerator": WIN_HIT_EFFICIENCY_REWARD,
        }
    if aim_practice_rewards:
        report["aim_practice_rewards"] = {
            "miss_penalty": MISS_PENALTY,
            "max_aim_potential": MAX_AIM_POTENTIAL,
            "aim_error_limit_degrees": AIM_ERROR_LIMIT_DEGREES,
        }
    if aim_tracking_rewards:
        rewards = AIM_PRECISION_REWARDS if aim_precision else AIM_TRACKING_REWARDS
        if aim_contact_only:
            rewards = AIM_CONTACT_REWARDS
        if aim_head_bonus:
            rewards = AIM_HEAD_REWARDS
        report["aim_tracking_rewards"] = rewards.copy()
    write_report(run_dir / "training.json", report)
    return report


def evaluate(
    run_dir: Path, *, duels_per_scenario: int = DUELS_PER_SCENARIO, bridge_port: int = DEFAULT_BRIDGE_PORT,
) -> dict:
    if duels_per_scenario < 1:
        raise ValueError("duels per scenario must be positive")

    training = json.loads((run_dir / "training.json").read_text(encoding="utf-8"))
    reward_mode = training.get("reward_mode")
    aim_tracking = reward_mode == "aim_tracking"
    aim_head_bonus = bool(training.get("aim_head_bonus", False))
    aim_counters = AIM_HEAD_COUNTERS if aim_head_bonus else AIM_TRACKING_COUNTERS
    scenario_id = training.get("scenario_id")
    evaluation_scenarios = (scenario_id,) if scenario_id else CHECK_SCENARIOS
    schedule = evaluation_scenarios * duels_per_scenario
    models = []
    duels = []
    with connected_duel(
        bridge_port,
        marksmanship_controls=reward_mode == "marksmanship" or bool(training.get("aim_practice_rewards")),
        kill_only_rewards=reward_mode in {"kill_only", "kill_only_damage", "kill_only_marksmanship"},
        aim_tracking_rewards=aim_tracking, aim_precision=bool(training.get("aim_precision", False)),
        aim_axes=bool(training.get("aim_axes", False)),
        aim_continuous=bool(training.get("aim_continuous", False)),
        aim_hold_penalty=float(training.get("aim_hold_penalty", 0.0)),
        aim_contact_only=bool(training.get("aim_contact_only", False)),
        aim_head_bonus=aim_head_bonus,
    ) as env:
        for checkpoint in (training["initial"], *training["checkpoints"]):
            filename = checkpoint["file"]
            model = PPO.load(run_dir / filename, device="cpu")
            if model.num_timesteps != checkpoint["steps"]:
                raise ValueError(f"Training step count differs from the report for {filename}")

            by_scenario = {scenario: dict.fromkeys(OUTCOMES, 0) for scenario in evaluation_scenarios}
            aim_counts = dict.fromkeys(aim_counters, 0) if aim_tracking else {}
            for attempt, scenario in enumerate(schedule, start=1):
                # Use identical action-sampling seeds per attempt across models.
                seed = EVALUATION_SEED + attempt - 1
                torch.manual_seed(seed)
                duel = play_duel(model, env, scenario, deterministic=False)
                by_scenario[scenario][duel["outcome"]] += 1
                for field in aim_counts:
                    aim_counts[field] += duel[field]
                duels.append({"file": filename, "attempt": attempt, "seed": seed, **duel})

            counts = {outcome: sum(row[outcome] for row in by_scenario.values()) for outcome in OUTCOMES}
            wins = counts["win"]
            result = {
                **checkpoint, "win_rate": wins / len(schedule), "outcomes": counts, "by_scenario": by_scenario,
            }
            if aim_tracking:
                samples = aim_counts["aim_tracking_steps"]
                contact = aim_counts["aim_on_opponent_steps"]
                result.update(
                    aim_counts,
                    aim_on_opponent_rate=contact / samples if samples else 0.0,
                    aim_visible_rate=aim_counts["aim_visible_steps"] / samples if samples else 0.0,
                )
                detail = f"{contact}/{samples} steps on target"
                if aim_head_bonus:
                    head_contact = aim_counts["aim_on_head_steps"]
                    result["aim_on_head_rate"] = head_contact / samples if samples else 0.0
                    detail = f"{head_contact}/{samples} steps on head"
            else:
                detail = f"{wins}/{len(schedule)} wins"
            models.append(result)
            print(f"Checked {filename} ({detail})", file=sys.stderr, flush=True)

    # The initial model is a comparison baseline. Earlier checkpoints win ties.
    selection_metric = "aim_on_opponent_rate" if aim_tracking else "win_rate"
    if aim_head_bonus:
        selection_metric = "aim_on_head_rate"
    selected = max(models[1:], key=lambda row: (row[selection_metric], -row["steps"]))
    selected_fields = ("file", "steps", "win_rate")
    if aim_tracking:
        selected_fields += ("aim_on_opponent_rate", "aim_visible_rate")
    if aim_head_bonus:
        selected_fields += ("aim_on_head_rate",)
    report = {
        "duels_per_scenario": duels_per_scenario,
        "schedule": list(schedule),
        "deterministic": False,
        "models": models,
        "duels": duels,
        "selected": {field: selected[field] for field in selected_fields},
    }
    write_report(run_dir / "evaluation.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("run_dir", type=Path)
    training.add_argument("--checkpoints", type=int, default=CHECKPOINTS)
    training.add_argument("--steps-per-checkpoint", type=int, default=STEPS_PER_CHECKPOINT)
    budget = training.add_mutually_exclusive_group()
    budget.add_argument("--duration-seconds", type=float, help="wall-clock training limit instead of a checkpoint count")
    budget.add_argument("--rounds", type=int, help="stop after at least this many completed duels")
    training.add_argument("--ent-coef", type=float, default=0.0, help="PPO policy entropy coefficient")
    training.add_argument("--bridge-ports", type=int, nargs="+", default=[DEFAULT_BRIDGE_PORT])
    training.add_argument("--rollout-steps", type=int, default=ROLLOUT_STEPS, help="steps per environment per PPO update")
    training.add_argument("--block-rollouts", action="store_true", help="collect a whole rollout in each worker")
    training.add_argument("--damage-rewards", action="store_true", help="reward dealt damage and penalize taken damage")
    training.add_argument("--marksmanship-rewards", action="store_true", help="reward damage, head aim and shooting efficiency")
    training.add_argument(
        "--aim-practice-rewards", action="store_true", help="reward improved aim and penalize each missed shot",
    )
    training.add_argument(
        "--aim-tracking-rewards", action="store_true", help="score only whether the crosshair is on a visible opponent",
    )
    training.add_argument(
        "--aim-precision", action="store_true",
        help="use fine aim controls and observations for aim tracking",
    )
    training.add_argument("--aim-axes", action="store_true", help="control yaw and pitch with independent axes")
    training.add_argument("--aim-continuous", action="store_true", help="control yaw and pitch with continuous values")
    training.add_argument(
        "--aim-hold-penalty", type=float, default=0.0,
        help="penalty for holding a zero continuous-aim action (0..0.5)",
    )
    training.add_argument("--scenario", help="use one fixed server scenario for training and evaluation")
    training.add_argument("--aim-contact-only", action="store_true", help="require exact crosshair contact for positive rewards")
    training.add_argument("--aim-head-bonus", action="store_true", help="score +2 while the crosshair is on the head")
    training.add_argument("--resume-from", type=Path, help="continue training a compatible PPO checkpoint")
    training.add_argument(
        "--kill-only-rewards", action="store_true",
        help="score a confirmed win as +1 and all other duel outcomes as -1",
    )
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("run_dir", type=Path)
    evaluation.add_argument("--duels-per-scenario", type=int, default=DUELS_PER_SCENARIO)
    evaluation.add_argument("--bridge-port", type=int, default=DEFAULT_BRIDGE_PORT)
    args = parser.parse_args()

    torch.set_num_threads(1)
    if args.command == "train":
        report = train(
            args.run_dir, checkpoints=args.checkpoints, steps_per_checkpoint=args.steps_per_checkpoint,
            damage_rewards=args.damage_rewards, bridge_ports=args.bridge_ports, rollout_steps=args.rollout_steps,
            block_rollouts=args.block_rollouts, marksmanship_rewards=args.marksmanship_rewards,
            kill_only_rewards=args.kill_only_rewards,
            aim_practice_rewards=args.aim_practice_rewards,
            aim_tracking_rewards=args.aim_tracking_rewards,
            aim_precision=args.aim_precision,
            aim_axes=args.aim_axes,
            aim_continuous=args.aim_continuous,
            aim_hold_penalty=args.aim_hold_penalty,
            aim_contact_only=args.aim_contact_only,
            aim_head_bonus=args.aim_head_bonus,
            scenario_id=args.scenario,
            duration_seconds=args.duration_seconds,
            rounds=args.rounds,
            ent_coef=args.ent_coef,
            resume_from=args.resume_from,
        )
    else:
        report = evaluate(args.run_dir, duels_per_scenario=args.duels_per_scenario, bridge_port=args.bridge_port)["selected"]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
