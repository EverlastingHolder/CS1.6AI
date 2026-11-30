"""Train a camera-only CNN+GRU policy against a stationary bot in the hall."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image

from counterstrafe_train import Bridge
from duel_vision_window import GameWindow


ACTIONS = tuple(range(9))
HEAD_ACTIONS = (0, 3, 4)  # Hold, look up, look down.
TRAIN_STARTS = tuple(range(1, 9))
EVALUATION_STARTS = tuple(range(9, 13))
# Match the four off-target starts from the original mouse-command audit.
OFFSET_EVALUATION_ANGLES = {9: (8, -14), 10: (-14, 10), 11: (18, -5), 12: (-10, 15)}
HIT_GROUPS = {"legs": (6, 7), "body": (2, 3), "head": (1,)}
HIT_WEIGHTS = (1, 2, 3)
ATTEMPT_MS = 3200
HEAD_HOLD_BONUS_MS = 500


@dataclass(frozen=True)
class AimState:
    ms: int
    yaw: float
    pitch: float
    hitgroup: int
    legs_ms: int
    body_ms: int
    head_ms: int
    head_streak_ms: int = 0
    longest_head_ms: int = 0

    @property
    def weighted_ms(self) -> int:
        return sum(weight * duration for weight, duration in zip(HIT_WEIGHTS, self.hold_ms))

    @property
    def hold_ms(self) -> tuple[int, int, int]:
        return self.legs_ms, self.body_ms, self.head_ms


class AimBridge(Bridge):
    def state(self, command: str) -> AimState:
        fields = self.request(command)
        if len(fields) not in (8, 10) or fields[0] != "STATE":
            raise RuntimeError(f"Unexpected reply to {command}: {fields}")
        _, elapsed, yaw, pitch, *contact = fields
        state = AimState(int(elapsed), float(yaw), float(pitch), *map(int, contact))
        if (not math.isfinite(state.yaw) or not math.isfinite(state.pitch)
                or state.ms < 0 or not 0 <= state.hitgroup <= 10
                or min(state.hold_ms) < 0 or sum(state.hold_ms) > state.ms
                or not 0 <= state.head_streak_ms <= state.longest_head_ms <= state.head_ms):
            raise RuntimeError(f"Invalid aim telemetry: {state}")
        return state


def aim_frame(rgb: np.ndarray) -> np.ndarray:
    """Preserve more detail near the center of the aim camera."""
    height, width = rgb.shape[:2]
    y, x = height // 5, width // 5
    center = rgb[y:height - y, x:width - x]
    return np.array(Image.fromarray(center).resize((160, 90), Image.Resampling.BILINEAR))


def head_angle_error(state: AimState, target_pitch: float) -> float:
    yaw, pitch, target = map(math.radians, (state.yaw, state.pitch, target_pitch))
    cosine = math.cos(yaw) * math.cos(pitch) * math.cos(target) + math.sin(pitch) * math.sin(target)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


class AimExercise:
    def __init__(self, bridge: AimBridge, game: GameWindow, *, seed: int, training: bool,
                 head_pitches: dict[int, float] | None = None, random_aim: bool = False):
        self.bridge = bridge
        self.game = game
        self.training = training
        self.head_pitches = head_pitches
        self.random_aim = random_aim
        self.actions = HEAD_ACTIONS if head_pitches is not None and not random_aim else ACTIONS
        self.rng = random.Random(seed)
        self.starts: list[int] = []
        self.index = 0

    def capture(self) -> np.ndarray:
        return aim_frame(self.game.frame())

    def reset(self) -> np.ndarray:
        if self.training:
            if not self.starts:
                self.starts = list(TRAIN_STARTS)
                self.rng.shuffle(self.starts)
            self.scenario = self.starts.pop()
        else:
            self.scenario = EVALUATION_STARTS[self.index % len(EVALUATION_STARTS)]
        self.index += 1
        reset_command = "HEADRESET" if self.head_pitches is not None else "RESET"
        command = f"{reset_command} {self.scenario}"
        if self.random_aim:
            if self.training:
                yaw = self.rng.choice((-1, 1)) * self.rng.uniform(5, 14)
                pitch = self.rng.uniform(-10, 10)
            else:
                yaw, pitch = OFFSET_EVALUATION_ANGLES[self.scenario]
            command += f" {yaw:.3f} {pitch:.3f}"
        self.state = self.bridge.state(command)
        if self.state.ms != 0 or any(self.state.hold_ms):
            raise RuntimeError(f"Aim reset retained elapsed time or score: {self.state}")
        if self.random_aim:
            if self.state.hitgroup or abs(self.state.yaw - yaw) > .002 or abs(self.state.pitch - pitch) > .002:
                raise RuntimeError(f"Scenario {self.scenario} failed the off-target reset: {self.state}")
            self.start_yaw, self.start_pitch = self.state.yaw, self.state.pitch
        elif self.state.hitgroup not in HIT_GROUPS["body"]:
            raise RuntimeError(f"Scenario {self.scenario} did not start on the torso: {self.state}")
        if self.head_pitches is not None:
            self.head_pitch = self.head_pitches[self.scenario]
            self.best_head_error = self.head_error()
            self.start_head_error = self.best_head_error
            self.head_progress_scale = max(1.0, self.best_head_error)
        self.last_action = None
        self.first_contact_ms = None
        self.first_head_ms = None
        self.steps = 0
        # Let the client draw the new placement and angle before the first observation.
        time.sleep(.06)
        return self.capture()

    def head_error(self) -> float:
        if self.random_aim:
            return head_angle_error(self.state, self.head_pitch)
        return abs(self.state.pitch - self.head_pitch)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        if action not in self.actions:
            raise ValueError(f"Unsupported aim action {action}")
        previous = self.state
        if self.last_action != action:
            self.bridge.state(f"STEP {action}")
            self.last_action = action
        # Keep the rendering interval out of the server-side hit-group score.
        rgb = self.game.frame()
        self.state = self.bridge.state("SAMPLE")
        frame = aim_frame(rgb)
        if (not previous.ms <= self.state.ms <= previous.ms + 350
                or any(now < earlier for now, earlier in zip(self.state.hold_ms, previous.hold_ms))):
            raise RuntimeError(f"Nonmonotonic or delayed aim sample: {previous} -> {self.state}")
        self.steps += 1
        if self.first_contact_ms is None and (self.state.hitgroup in range(1, 8) or any(self.state.hold_ms)):
            self.first_contact_ms = self.state.ms
        if self.first_head_ms is None and self.state.head_ms > 0:
            self.first_head_ms = self.state.ms
        reward = (self.state.weighted_ms - previous.weighted_ms) / 1000.0
        if self.head_pitches is not None:
            # Only a new closest angle pays progress, even if the policy oscillates.
            best_error = min(self.head_error(), self.best_head_error)
            reward = 3.0 * (self.state.head_ms - previous.head_ms) / 1000.0
            reward += 0.6 * (self.best_head_error - best_error) / self.head_progress_scale
            self.best_head_error = best_error
            if previous.longest_head_ms < HEAD_HOLD_BONUS_MS <= self.state.longest_head_ms:
                reward += 1.0
        if self.state.ms < ATTEMPT_MS:
            return frame, reward, False, {}
        if self.last_action != 0:
            self.bridge.state("STEP 0")
        info = {
            "scenario": self.scenario,
            "episode_ms": self.state.ms,
            "steps": self.steps,
            "first_contact_ms": self.first_contact_ms,
            "first_head_ms": self.first_head_ms,
            "legs_ms": self.state.legs_ms,
            "body_ms": self.state.body_ms,
            "head_ms": self.state.head_ms,
            "longest_head_ms": self.state.longest_head_ms,
            "score": self.state.weighted_ms / 1000.0,
        }
        if self.random_aim:
            info.update(start_yaw=self.start_yaw, start_pitch=self.start_pitch,
                        start_head_error_deg=self.start_head_error,
                        closest_head_error_deg=self.best_head_error)
        return frame, reward, True, info


def preflight(bridge: AimBridge, game: GameWindow, output: Path) -> None:
    starts = {}
    for scenario in (*TRAIN_STARTS, *EVALUATION_STARTS):
        state = bridge.state(f"RESET {scenario}")
        if state.hitgroup not in HIT_GROUPS["body"]:
            raise RuntimeError(f"Scenario {scenario} did not start on the torso: {state}")
        starts[scenario] = {"yaw": state.yaw, "pitch": state.pitch, "hitgroup": state.hitgroup}
    (output / "starting-contact.json").write_text(json.dumps(starts, indent=2) + "\n", encoding="utf-8")
    print(f"All {len(starts)} training and evaluation layouts start on the torso", flush=True)
    bridge.state("RESET 0")
    matches = {part: [] for part in HIT_GROUPS}
    for quarter_degree in range(-20, 53, 2):
        pitch = quarter_degree / 4
        state = bridge.state(f"AIM 0 {pitch:.2f}")
        for part, groups in HIT_GROUPS.items():
            if state.hitgroup in groups:
                matches[part].append(pitch)
    if not all(matches.values()):
        raise RuntimeError(f"Could not find target hit groups at calibration start: {matches}")

    reports = {}
    for part, pitches in matches.items():
        initial = bridge.state("RESET 0")
        pitch = pitches[len(pitches) // 2]
        bridge.state(f"AIM 0 {pitch:.2f}")
        time.sleep(.20)
        state = bridge.state("SAMPLE")
        if state.hitgroup not in HIT_GROUPS[part] or state.ms < 120:
            raise RuntimeError(f"Wrong hit group or incomplete hold for {part}: {state}")
        slot = tuple(HIT_GROUPS).index(part)
        if state.hold_ms[slot] < state.ms * .85:
            raise RuntimeError(f"Hit-group hold times did not match {part}: {state}")
        reports[part] = {
            "pitch": pitch, "hitgroup": state.hitgroup, "elapsed_ms": state.ms,
            "hold_ms": dict(zip(HIT_GROUPS, state.hold_ms)),
            "score": (state.weighted_ms - initial.weighted_ms) / 1000.0,
        }
        Image.fromarray(aim_frame(game.frame())).save(output / f"aim-{part}.png")
    bridge.state("RESET 0")
    turn_start = bridge.state("STEP 2")
    time.sleep(.10)
    turn_end = bridge.state("SAMPLE")
    if not -15 < turn_end.yaw - turn_start.yaw < -2:
        raise RuntimeError(f"Turning action did not move the camera: {turn_start} -> {turn_end}")
    bridge.state("STEP 0")
    (output / "preflight.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    print(f"Verified legs, body, head, and mouse-only turn: {reports}", flush=True)


def head_preflight(bridge: AimBridge, output: Path) -> dict[int, float]:
    pitches = {}
    for scenario in (0, *TRAIN_STARTS, *EVALUATION_STARTS):
        initial = bridge.state(f"HEADRESET {scenario}")
        if initial.hitgroup not in HIT_GROUPS["body"]:
            raise RuntimeError(f"Head drill scenario {scenario} did not start on the torso: {initial}")
        hits = []
        for quarter_degree in range(-24, 13):
            pitch = quarter_degree / 4
            if bridge.state(f"AIM {initial.yaw:.4f} {pitch:.2f}").hitgroup == 1:
                hits.append(pitch)
        if not hits:
            raise RuntimeError(f"No head angle found in scenario {scenario}")
        pitches[scenario] = (hits[0] + hits[-1]) / 2

    initial = bridge.state("HEADRESET 0")
    bridge.state("STEP 3")
    time.sleep(.10)
    turned = bridge.state("STEP 0")
    if not -3.5 < turned.pitch - initial.pitch < -0.6:
        raise RuntimeError(f"Unexpected head drill mouse step: {initial} -> {turned}")
    initial = bridge.state("HEADRESET 0")
    bridge.state(f"AIM {initial.yaw:.4f} {pitches[0]:.3f}")
    time.sleep(.58)
    held = bridge.state("SAMPLE")
    if held.hitgroup != 1 or held.head_streak_ms < HEAD_HOLD_BONUS_MS:
        raise RuntimeError(f"Continuous head hold was not recorded: {held}")
    bridge.state("HEADRESET 0")
    (output / "head-preflight.json").write_text(
        json.dumps({"head_pitches": pitches, "pitch_step": turned.pitch - initial.pitch,
                    "verified_hold_ms": held.head_streak_ms}, indent=2) + "\n", encoding="utf-8")
    print(f"Verified head calibration on {len(pitches) - 1} layouts and {held.head_streak_ms} ms hold",
          flush=True)
    return pitches


def save_results(path: Path, results: list[dict]) -> None:
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--window", type=int, required=True)
    parser.add_argument("--port", type=int, default=27034)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--updates", type=int, default=6)
    parser.add_argument("--episodes-per-update", type=int, default=8)
    parser.add_argument("--evaluate", type=int, default=8)
    parser.add_argument("--resume-from", type=Path, help="continue from a full aim checkpoint")
    parser.add_argument("--checkpoint-every", type=int, help="save a checkpoint every N PPO updates")
    parser.add_argument("--head-drill", action="store_true", help="train torso-to-head aim and hold")
    parser.add_argument("--random-aim", action="store_true", help="start with the crosshair off the bot")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.random_aim and not args.head_drill:
        parser.error("--random-aim requires --head-drill")
    if args.resume_from is not None and not args.resume_from.is_file():
        parser.error("--resume-from must point to an existing checkpoint")
    if args.checkpoint_every is not None and args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.verify_only and (args.output / "progress.jsonl").exists():
        parser.error("use an empty output directory for a training run")
    with AimBridge(args.port, timeout=30) as bridge:
        bridge.wait_for_player(30)
        with GameWindow(args.window, args.pid, "dxgi") as game:
            game.require_focus()
            preflight(bridge, game, args.output)
            head_pitches = head_preflight(bridge, args.output) if args.head_drill else None
            if args.verify_only:
                return

            import torch
            from counterstrafe_policy import CounterStrafePolicy, evaluate, load_policy, train

            allowed_actions = HEAD_ACTIONS if args.head_drill and not args.random_aim else None

            def evaluation_env():
                return AimExercise(bridge, game, seed=args.seed, training=False,
                                   head_pitches=head_pitches, random_aim=args.random_aim)

            if args.evaluate:
                torch.set_num_threads(2)
                torch.manual_seed(args.seed)
                initial = (load_policy(args.resume_from) if args.resume_from is not None
                           else CounterStrafePolicy(action_values=ACTIONS))
                if initial.action_values != ACTIONS:
                    raise RuntimeError("Resume checkpoint uses the wrong action space")
                save_results(args.output / "evaluation-initial.json",
                             evaluate(initial, evaluation_env(), args.evaluate,
                                      allowed_actions=allowed_actions))
                print("Initial policy evaluation complete", flush=True)

            env = AimExercise(bridge, game, seed=args.seed, training=True, head_pitches=head_pitches,
                              random_aim=args.random_aim)
            policy = train(env, args.output, seed=args.seed, updates=args.updates,
                           episodes_per_update=args.episodes_per_update,
                           action_hold_ms=30, action_values=ACTIONS, resume_from=args.resume_from,
                           checkpoint_every=args.checkpoint_every, allowed_actions=allowed_actions,
                           sampling_temperature=4.0 if args.head_drill else 1.0,
                           reset_optimizer=args.head_drill)
            if args.evaluate:
                save_results(args.output / "evaluation.json",
                             evaluate(policy, evaluation_env(), args.evaluate,
                                      allowed_actions=allowed_actions))
                print("Trained policy evaluation complete", flush=True)


if __name__ == "__main__":
    main()
