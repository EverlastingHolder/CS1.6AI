"""Train a recurrent visual movement policy on the local CS 1.6 drill."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import socket
import time

import numpy as np
from PIL import Image

from duel_vision_window import GameWindow


WIDTH, HEIGHT = 160, 90
LOW_SPEED = 5.0
STOP_HOLD_MS = 100
MIN_CUE_SPEED = 170.0
ACCELERATION_BONUS = 2.0
FAILURE_PENALTY = 4.0
REVERSE_LIMIT = 8.0
CUE_DELAY_RANGE_MS = (1800, 2200)
STOP_HORIZON_MS = 2000
NO_CUE_HORIZON_MS = CUE_DELAY_RANGE_MS[1] + STOP_HORIZON_MS
NO_CUE_MIN_MOVING_MS = NO_CUE_HORIZON_MS - 700
EVALUATION_DELAYS_MS = (1810, 2080, 2160, -1, 1950, 2190, -1, 2025)
GOAL_SPEED = 250.0


@dataclass(frozen=True)
class State:
    ms: int
    x: float
    y: float
    vx: float
    vy: float
    signal: bool
    grounded: bool
    signal_ms: int
    applied_ms: int
    min_projection: float

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)


class Bridge:
    def __init__(self, port: int, timeout: float = 120.0):
        self.socket = None
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", port))
            listener.listen(1)
            listener.settimeout(timeout)
            print(f"Waiting for CS bridge on port {port}", flush=True)
            self.socket, _ = listener.accept()
        self.socket.settimeout(6)
        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.stream = self.socket.makefile("rb")
        try:
            if self.receive() != ["READY"]:
                raise RuntimeError("Unexpected CS bridge greeting")
        except BaseException:
            self.close()
            raise

    def receive(self) -> list[str]:
        line = self.stream.readline(256)
        if not line.endswith(b"\n"):
            raise RuntimeError("CS bridge closed or sent an incomplete reply")
        fields = line.decode("ascii").split()
        if not fields or fields[0] == "ERROR":
            raise RuntimeError(f"CS bridge error: {fields}")
        return fields

    def request(self, command: str) -> list[str]:
        self.socket.sendall((command + "\n").encode("ascii"))
        return self.receive()

    def state(self, command: str) -> State:
        fields = self.request(command)
        if len(fields) != 11 or fields[0] != "STATE":
            raise RuntimeError(f"Unexpected reply to {command}: {fields}")
        _, ms, x, y, vx, vy, signal, grounded, signal_ms, applied_ms, min_projection = fields
        values = tuple(map(float, (x, y, vx, vy, min_projection)))
        if not all(map(math.isfinite, values)) or signal not in ("0", "1") or grounded not in ("0", "1"):
            raise RuntimeError(f"Invalid movement state: {fields}")
        return State(int(ms), *values[:4], signal == "1", grounded == "1",
                     int(signal_ms), int(applied_ms), values[4])

    def wait_for_player(self, timeout: float) -> None:
        print("Waiting for the CS player to enter the training room", flush=True)
        deadline = time.monotonic() + timeout if timeout else math.inf
        while time.monotonic() < deadline:
            status = self.request("STATUS")
            if status == ["STATUS", "1"]:
                return
            if status != ["STATUS", "0"]:
                raise RuntimeError(f"Unexpected server status: {status}")
            time.sleep(.35)
        raise TimeoutError("No live player joined the training server")

    def close(self) -> None:
        self.stream.close()
        self.socket.close()

    def __enter__(self) -> Bridge:
        return self

    def __exit__(self, *_):
        self.close()


def signal_pixels(observation: np.ndarray) -> int:
    # Used for frame synchronization and auditing, never returned to the policy.
    region = observation[12:53, 12:148].astype(np.int16)
    red, green, blue = region.transpose(2, 0, 1)
    return int(((red >= 90) & (red >= green + 55) & (red >= blue + 55)).sum())


class Exercise:
    def __init__(self, bridge: Bridge, game: GameWindow, output: Path, *,
                 direction: int, seed: int, training: bool = True):
        self.bridge, self.game, self.output = bridge, game, output
        self.direction = direction
        self.unit = (math.sqrt(.5), -math.sqrt(.5)) if direction else (0.0, -1.0)
        self.training = training
        self.rng = random.Random(seed)
        self.index = 0
        self.saved_on = False

    @staticmethod
    def resize(rgb: np.ndarray) -> np.ndarray:
        return np.array(Image.fromarray(rgb).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR))

    def reset_frame(self) -> np.ndarray:
        deadline = time.perf_counter() + .65
        while True:
            frame = self.resize(self.game.frame())
            if signal_pixels(frame) < 20:
                return frame
            if time.perf_counter() >= deadline:
                raise RuntimeError("Signal stayed visible after reset")

    def reset(self, delay_ms: int | None = None) -> np.ndarray:
        self.index += 1
        if delay_ms is None:
            if self.training:
                delay_ms = -1 if self.index % 8 == 0 else self.rng.randint(*CUE_DELAY_RANGE_MS)
            else:
                delay_ms = EVALUATION_DELAYS_MS[(self.index - 1) % len(EVALUATION_DELAYS_MS)]
        self.delay_ms = delay_ms
        self.state = self.bridge.state(f"RESET {self.direction} {delay_ms}")
        if self.state.ms != 0 or self.state.signal or self.state.speed > 2 or not self.state.grounded:
            raise RuntimeError(f"Reset did not leave the player grounded and stationary: {self.state}")
        self.cue = None
        self.first_brake = None
        self.peak_reverse = 0.0
        self.pre_cue_reverse = 0.0
        self.low_since = None
        self.stable_at = None
        self.distance = 0.0
        self.signal_frame_ns = None
        self.signal_sample_uncertainty_ms = None
        self.first_brake_applied_ms = None
        self.step_intervals = []
        self.last_applied_ms = -1
        self.applied_action = None
        self.action_switches = 0
        self.accelerated = False
        self.run_up_ms = 0
        self.best_cue_speed = None
        frame = self.reset_frame()
        if self.index == 1 and self.training:
            Image.fromarray(frame).save(self.output / "observation-off.png")
        return frame

    def projection(self, state: State) -> float:
        return state.vx * self.unit[0] + state.vy * self.unit[1]

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        if action not in (-1, 0, 1):
            raise ValueError(f"Unsupported movement action {action}")
        previous = self.state
        cue_before_step = self.cue
        action_changed = action != self.applied_action
        if action_changed:
            applied = self.bridge.state(f"STEP {action}")
            if applied.applied_ms < self.last_applied_ms or applied.applied_ms < 0:
                raise RuntimeError(f"Invalid action acknowledgement: {applied}")
            self.last_applied_ms = applied.applied_ms
            self.action_switches += self.applied_action is not None
            self.applied_action = action

        # DXGI supplies the next rendered frame while the server keeps moving.
        # Sample server time before resizing the frame or running inference.
        rgb = self.game.frame()
        captured_ns = time.perf_counter_ns()
        state = self.bridge.state("SAMPLE")
        capture_to_sample_ms = (time.perf_counter_ns() - captured_ns) / 1e6
        frame = self.resize(rgb)
        visible = signal_pixels(frame) >= 20
        self.state = state
        interval = state.ms - previous.ms
        if not 0 < interval <= 350 or not state.grounded:
            raise RuntimeError(f"Invalid continuous step from {previous} to {state}")
        self.step_intervals.append(interval)
        forward = self.projection(state)
        if visible and not state.signal:
            raise RuntimeError(f"Red signal in image while server signal is off: {state}")
        if self.cue is None and state.signal:
            if visible:
                self.cue = state
                self.signal_frame_ns = captured_ns
                self.signal_sample_uncertainty_ms = round(capture_to_sample_ms, 2)
                if self.training and not self.saved_on:
                    Image.fromarray(frame).save(self.output / "observation-on.png")
                    self.saved_on = True
            elif state.ms - state.signal_ms >= 260:
                Image.fromarray(frame).save(self.output / "signal-mismatch.png")
                raise RuntimeError(f"Server signal did not reach the captured view: {state}")
        backwards = max(0.0, -state.min_projection, -forward)
        time_scale = interval / 40.0

        if cue_before_step is None:
            self.pre_cue_reverse = max(self.pre_cue_reverse, backwards)
            reward = -.04 * max(0.0, 1.0 - forward / MIN_CUE_SPEED) * time_scale
            if forward >= MIN_CUE_SPEED:
                self.run_up_ms += interval
                if not self.accelerated:
                    self.accelerated = True
                    reward += ACCELERATION_BONUS
            if self.cue is not None:
                if forward >= MIN_CUE_SPEED and self.pre_cue_reverse <= REVERSE_LIMIT:
                    self.best_cue_speed = state.speed
                elif self.accelerated:
                    # An early stop or a reverse before the cue forfeits the run-up bonus.
                    reward -= ACCELERATION_BONUS
            if self.cue is None and self.delay_ms >= 0 and state.ms > self.delay_ms + 600:
                raise RuntimeError(f"Scheduled signal was never observed: {state}")
            if self.delay_ms < 0 and state.ms >= NO_CUE_HORIZON_MS:
                info = self.metrics("no_signal")
                return frame, reward if info["success"] else reward - FAILURE_PENALTY, True, info
            return frame, reward, False, {}

        if action_changed and action != 1 and self.first_brake is None:
            self.first_brake = max(0, self.last_applied_ms - self.cue.ms)
            self.first_brake_applied_ms = self.last_applied_ms
        first_reverse = backwards > REVERSE_LIMIT >= self.peak_reverse
        self.peak_reverse = max(self.peak_reverse, backwards)
        self.distance += math.hypot(state.x - previous.x, state.y - previous.y)
        if state.speed <= LOW_SPEED:
            if self.low_since is None:
                self.low_since = state.ms
            if state.ms - self.low_since >= STOP_HOLD_MS:
                self.stable_at = self.low_since - self.cue.ms
        else:
            self.low_since = self.stable_at = None

        reward = (-.04 - .75 * backwards / GOAL_SPEED) * time_scale
        reward -= .004 * math.hypot(state.x - previous.x, state.y - previous.y)
        reward -= .75 * max(0.0, state.speed - previous.speed - 2.0) / GOAL_SPEED
        if first_reverse:
            reward -= .50
        if self.best_cue_speed is not None and self.peak_reverse <= REVERSE_LIMIT:
            speed = max(LOW_SPEED, state.speed)
            if speed < self.best_cue_speed:
                reward += 1.25 * (self.best_cue_speed - speed) / GOAL_SPEED
                self.best_cue_speed = speed
        if state.ms - self.cue.ms < STOP_HORIZON_MS:
            return frame, reward, False, {}
        info = self.metrics("signal")
        stop_bonus = 2.0 + 8.0 * (1.0 - self.stable_at / STOP_HORIZON_MS) if info["success"] else 0.0
        info["stop_bonus"] = stop_bonus
        return frame, reward + (stop_bonus if info["success"] else -FAILURE_PENALTY), True, info

    def metrics(self, outcome: str) -> dict:
        valid_stop = (
            self.best_cue_speed is not None and self.stable_at is not None
            and self.state.speed <= LOW_SPEED and self.peak_reverse <= REVERSE_LIMIT
            and self.pre_cue_reverse <= REVERSE_LIMIT
        )
        keep_moving = (
            outcome == "no_signal" and self.run_up_ms >= NO_CUE_MIN_MOVING_MS
            and self.projection(self.state) >= MIN_CUE_SPEED
            and self.pre_cue_reverse <= REVERSE_LIMIT
        )
        return {
            "outcome": outcome, "success": bool(valid_stop or keep_moving),
            "episode_ms": self.state.ms,
            "post_cue_ms": self.state.ms - self.cue.ms if self.cue else None,
            "signal_seen": self.cue is not None, "delay_ms": self.delay_ms,
            "accelerated": self.accelerated,
            "run_up_ms": self.run_up_ms,
            "qualified_cue": self.best_cue_speed is not None,
            "cue_speed": self.cue.speed if self.cue else None,
            "server_signal_ms": self.cue.signal_ms if self.cue else None,
            "signal_observed_ms": self.cue.ms if self.cue else None,
            "signal_frame_qpc_ns": self.signal_frame_ns,
            "capture_to_sample_reply_ms": self.signal_sample_uncertainty_ms,
            "first_brake_applied_ms": self.first_brake_applied_ms,
            "reaction_ms": self.first_brake,
            "median_step_ms": float(np.median(self.step_intervals)),
            "observations": len(self.step_intervals),
            "action_switches": self.action_switches,
            "stop_ms": self.stable_at if valid_stop else None,
            "brake_path": round(self.distance, 3),
            "max_reverse_speed": round(self.peak_reverse, 3),
            "max_pre_cue_reverse_speed": round(self.pre_cue_reverse, 3),
            "final_speed": round(self.state.speed, 3),
        }


def preflight(env: Exercise) -> None:
    """Check game pixels, matched resets, genuine acceleration and braking."""
    checks = []
    for duration in (2000, -1):
        env.reset(duration)
        end = False
        held_motion = None
        while not end:
            _, _, end, result = env.step(0 if env.cue else 1)
            if duration < 0 and held_motion is None and env.state.speed >= 240:
                start = env.state
                time.sleep(.13)
                after = env.bridge.state("SAMPLE")
                elapsed = after.ms - start.ms
                distance = math.hypot(after.x - start.x, after.y - start.y)
                if elapsed < 100 or distance < .20 * elapsed or after.speed < 220:
                    raise RuntimeError(f"Movement paused without a STEP request: {start=} {after=}")
                held_motion = {"elapsed_ms": elapsed, "distance": round(distance, 3),
                               "speed_before": start.speed, "speed_after": after.speed}
        if not result["success"] or (duration < 0 and held_motion is None):
            raise RuntimeError(f"Scripted preflight failed: {result}")
        if duration >= 0:
            expected = duration <= result["server_signal_ms"] <= duration + 60
            if not expected or result["post_cue_ms"] < STOP_HORIZON_MS:
                raise RuntimeError(f"Incorrect cue timing: {result}")
        elif result["episode_ms"] < NO_CUE_HORIZON_MS:
            raise RuntimeError(f"No-signal attempt ended too early: {result}")
        if held_motion:
            result["held_motion"] = held_motion
        checks.append(result)
    (env.output / "preflight.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(f"Verified game signal and control: {checks}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--window", type=int, required=True)
    parser.add_argument("--port", type=int, default=27032)
    parser.add_argument("--wait-for-player", type=float, default=300,
                        help="seconds to wait for the game client (0 waits indefinitely)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--direction", choices=("side", "diagonal"), default="side")
    parser.add_argument("--updates", type=int, default=8)
    parser.add_argument("--resume-from", type=Path, help="PPO checkpoint from a previous run")
    parser.add_argument("--episodes-per-update", type=int, default=6)
    parser.add_argument("--action-hold-ms", type=int, default=90,
                        help="minimum time between sampled training actions; 0 samples each observation")
    parser.add_argument("--evaluate", type=int, default=8)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--capture", choices=("dxgi", "mss"), default="dxgi")
    args = parser.parse_args()
    if args.action_hold_ms < 0:
        parser.error("--action-hold-ms cannot be negative")
    if args.wait_for_player < 0:
        parser.error("--wait-for-player cannot be negative")
    if args.resume_from is not None and not args.resume_from.is_file():
        parser.error("--resume-from must point to an existing checkpoint")
    if args.resume_from is not None and (args.output / "progress.jsonl").exists():
        parser.error("use a new --output directory when resuming")
    args.output.mkdir(parents=True, exist_ok=True)
    with Bridge(args.port, timeout=150) as bridge:
        bridge.wait_for_player(args.wait_for_player)
        game = GameWindow(args.window, args.pid, args.capture)
        try:
            game.require_focus()
            direction = int(args.direction == "diagonal")
            preflight(Exercise(bridge, game, args.output, direction=direction, seed=args.seed))
            if not args.verify_only:
                from counterstrafe_policy import evaluate, train

                env = Exercise(bridge, game, args.output, direction=direction, seed=args.seed)
                policy = train(env, args.output, seed=args.seed, updates=args.updates,
                               episodes_per_update=args.episodes_per_update, resume_from=args.resume_from,
                               action_hold_ms=args.action_hold_ms)
                check_env = Exercise(bridge, game, args.output, direction=direction,
                                     seed=args.seed + 1, training=False)
                if args.evaluate:
                    checks = evaluate(policy, check_env, args.evaluate)
                    (args.output / "evaluation.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
                    print(f"Evaluation complete: {args.output / 'evaluation.json'}", flush=True)
        finally:
            game.close()


if __name__ == "__main__":
    main()
