"""Train an aim policy on 720p frames or frozen CNN features from the backbuffer."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import socket
import subprocess
import time

import numpy as np
import torch

from aim_hall_train import (
    ATTEMPT_MS,
    HEAD_ACTIONS,
    HEAD_HOLD_BONUS_MS,
    TRAIN_STARTS,
    AimState,
    head_preflight,
)
from counterstrafe_policy import CounterStrafePolicy, evaluate, train


FEATURE_COUNT = 288
FRAME_SHAPE = (720, 1280, 4)
FRAME_BYTES = math.prod(FRAME_SHAPE)
EVALUATION_STARTS = (9, 10, 11, 12)


class RuntimeBridge:
    """Line based connection to the Rust backbuffer and aim-hall bridge."""

    def __init__(self, stream: socket.socket, *, frame_mode: bool):
        self.stream = stream
        self.frame_mode = frame_mode
        self.reader = stream.makefile("rb")

    def request(self, command: str) -> dict:
        self.stream.sendall((command + "\n").encode("utf-8"))
        line = self.reader.readline()
        if not line:
            raise RuntimeError(f"backbuffer runtime closed while handling {command!r}")
        response = json.loads(line)
        if not isinstance(response, dict):
            raise RuntimeError(f"invalid runtime reply to {command!r}")
        if "error" in response:
            raise RuntimeError(f"backbuffer runtime error: {response['error']}")
        return response

    def state(self, command: str) -> AimState:
        response = self.request("STATE " + command)
        values = response.get("state")
        if not isinstance(values, dict):
            raise RuntimeError(f"runtime did not return state for {command!r}")
        return self._parse_state(values)

    def first_observation(self) -> np.ndarray:
        return self._read_observation(self.request("FRAME"))

    def _read_observation(self, response: dict) -> np.ndarray:
        if not self.frame_mode:
            return self._parse_features(response)
        if response.get("frame_bytes") != FRAME_BYTES:
            raise RuntimeError(f"expected a {FRAME_BYTES}-byte BGRA frame")
        frame = np.empty(FRAME_SHAPE, dtype=np.uint8)
        remaining = memoryview(frame).cast("B")
        while remaining:
            count = self.reader.readinto(remaining)
            if not count:
                raise RuntimeError("backbuffer runtime closed partway through a frame")
            remaining = remaining[count:]
        return frame

    def advance(self, action: int) -> tuple[AimState, np.ndarray | None]:
        response = self.request(f"STEP {action}")
        values = response.get("state")
        if not isinstance(values, dict):
            raise RuntimeError("runtime did not return telemetry after a step")
        state = self._parse_state(values)
        no_observation = (
            response.get("frame_bytes") == 0 if self.frame_mode
            else response.get("features") is None
        )
        if no_observation != (state.ms >= ATTEMPT_MS):
            raise RuntimeError("runtime observation does not match the episode boundary")
        return state, None if no_observation else self._read_observation(response)

    @staticmethod
    def _parse_state(values: dict) -> AimState:
        state = AimState(
            ms=int(values["ms"]), yaw=float(values["yaw"]), pitch=float(values["pitch"]),
            hitgroup=int(values["hitgroup"]), legs_ms=int(values["legs_ms"]),
            body_ms=int(values["body_ms"]), head_ms=int(values["head_ms"]),
            head_streak_ms=int(values["head_streak_ms"]),
            longest_head_ms=int(values["longest_head_ms"]),
        )
        if (not math.isfinite(state.yaw) or not math.isfinite(state.pitch)
                or state.ms < 0 or not 0 <= state.hitgroup <= 10
                or min(state.hold_ms) < 0 or sum(state.hold_ms) > state.ms
                or not 0 <= state.head_streak_ms <= state.longest_head_ms <= state.head_ms):
            raise RuntimeError(f"invalid aim telemetry from runtime: {state}")
        return state

    @staticmethod
    def _parse_features(response: dict) -> np.ndarray:
        values = response.get("features")
        if values is None:
            raise RuntimeError("runtime returned no CNN features for a live frame")
        features = np.asarray(values, dtype=np.float32)
        if features.shape != (FEATURE_COUNT,) or not np.isfinite(features).all():
            raise RuntimeError(f"invalid CNN feature vector shape or values: {features.shape}")
        return features


class BackbufferAimExercise:
    def __init__(
        self,
        bridge: RuntimeBridge,
        head_pitches: dict[int, float],
        scenarios=TRAIN_STARTS,
        *,
        seed: int = 61,
        shuffle: bool = True,
    ):
        self.bridge = bridge
        self.frame_mode = bridge.frame_mode
        self.feature_mode = not self.frame_mode
        self.head_pitches = head_pitches
        self.scenarios = tuple(scenarios)
        self.rng = random.Random(seed)
        self.shuffle = shuffle
        self.pending_scenarios = []

    def reset(self) -> np.ndarray:
        if not self.pending_scenarios:
            self.pending_scenarios = list(self.scenarios)
            if self.shuffle:
                self.rng.shuffle(self.pending_scenarios)
        scenario = self.pending_scenarios.pop()
        self.state = self.bridge.state(f"HEADRESET {scenario}")
        if self.state.ms != 0 or any(self.state.hold_ms):
            raise RuntimeError(f"aim reset retained elapsed time or score: {self.state}")
        if self.state.hitgroup not in (2, 3):
            raise RuntimeError(f"scenario {scenario} did not start on the torso: {self.state}")
        self.scenario = scenario
        self.first_head_ms = None
        self.head_pitch = self.head_pitches[scenario]
        self.best_head_error = abs(self.state.pitch - self.head_pitch)
        self.head_progress_scale = max(1.0, self.best_head_error)
        time.sleep(0.06)
        return self.bridge.first_observation()

    def step(self, action: int) -> tuple[np.ndarray | None, float, bool, dict]:
        previous = self.state
        state, observation = self.bridge.advance(action)
        if not previous.ms <= state.ms <= previous.ms + 350:
            raise RuntimeError(f"nonmonotonic or delayed aim sample: {previous} -> {state}")
        if any(now < earlier for now, earlier in zip(state.hold_ms, previous.hold_ms)):
            raise RuntimeError(f"hit-group score decreased: {previous} -> {state}")
        self.state = state
        if self.first_head_ms is None and state.head_ms > 0:
            self.first_head_ms = state.ms

        reward = 3.0 * (state.head_ms - previous.head_ms) / 1000.0
        best_error = min(abs(state.pitch - self.head_pitch), self.best_head_error)
        reward += 0.6 * (self.best_head_error - best_error) / self.head_progress_scale
        self.best_head_error = best_error
        if previous.longest_head_ms < HEAD_HOLD_BONUS_MS <= state.longest_head_ms:
            reward += 1.0

        done = state.ms >= ATTEMPT_MS
        info = {}
        if done:
            info = {
                "scenario": self.scenario,
                "episode_ms": state.ms,
                "first_head_ms": self.first_head_ms,
                "legs_ms": state.legs_ms,
                "body_ms": state.body_ms,
                "head_ms": state.head_ms,
                "longest_head_ms": state.longest_head_ms,
                "score": state.weighted_ms / 1000.0,
                "closest_head_error_deg": self.best_head_error,
            }
        return observation, reward, done, info


def evaluate_scenarios(policy, bridge, head_pitches, count: int, seed: int) -> list[dict]:
    if count == 0:
        return []
    env = BackbufferAimExercise(
        bridge, head_pitches, EVALUATION_STARTS, seed=seed, shuffle=False
    )
    return evaluate(policy, env, count, allowed_actions=HEAD_ACTIONS)


def _serve(args) -> None:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "progress.jsonl").exists():
        raise ValueError("use a fresh output directory for this PPO run")
    if not args.resume_from.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {args.resume_from}")
    benchmark = args.runtime / "backbuffer-bench32.exe"
    required = [benchmark, args.game]
    if not args.frames:
        required.append(args.runtime / "aim-cnn-720.onnx")
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"required runtime file does not exist: {path}")

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    encoder_device = None
    if args.frames:
        import torch_directml

        encoder_device = torch_directml.device(0)
        adapter = torch_directml.device_name(0).rstrip("\x00")
        print(f"Training from 720p BGRA8 frames with CNN on {adapter} and GRU on CPU", flush=True)
    initial_policy = CounterStrafePolicy("cpu", action_values=tuple(range(9)), encoder_device=encoder_device)
    checkpoint = torch.load(args.resume_from, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError(f"expected an aim checkpoint with state_dict: {args.resume_from}")
    if tuple(checkpoint.get("action_values", ())) != tuple(range(9)):
        raise ValueError("checkpoint must use the nine-action aim policy")
    initial_policy.load_state_dict(checkpoint["state_dict"], strict=True)

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(0.5)
    port = listener.getsockname()[1]

    scratch = args.runtime / "temp"
    scratch.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["CS16_PPO_PORT"] = str(port)
    environment["CS16_PPO_FRAMES"] = "1" if args.frames else "0"
    environment["TEMP"] = str(scratch)
    environment["TMP"] = str(scratch)
    stdout = (output / "runtime-stdout.txt").open("w", encoding="utf-8")
    stderr = (output / "runtime-stderr.txt").open("w", encoding="utf-8")
    process = None
    stream = None
    bridge = None
    return_code = None
    try:
        process = subprocess.Popen(
            [str(benchmark), str(args.game.resolve()), "--aim-ppo"],
            cwd=args.runtime,
            env=environment,
            stdout=stdout,
            stderr=stderr,
        )
        deadline = time.monotonic() + 180
        while stream is None:
            if process.poll() is not None:
                raise RuntimeError(
                    f"backbuffer runtime exited during startup with code {process.returncode}; "
                    f"see {output / 'runtime-stderr.txt'}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out waiting for the backbuffer runtime connection")
            try:
                stream, _ = listener.accept()
            except socket.timeout:
                continue

        stream.settimeout(180)
        stream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        bridge = RuntimeBridge(stream, frame_mode=args.frames)
        greeting = bridge.reader.readline()
        if not greeting or not json.loads(greeting).get("ready"):
            raise RuntimeError("backbuffer runtime did not report ready")

        head_pitches = head_preflight(bridge, output)
        initial = evaluate_scenarios(initial_policy, bridge, head_pitches, args.evaluate, args.seed)
        (output / "evaluation-initial.json").write_text(
            json.dumps(initial, indent=2) + "\n", encoding="utf-8"
        )
        print("Initial policy evaluation complete", flush=True)

        env = BackbufferAimExercise(bridge, head_pitches, seed=args.seed)
        policy = train(
            env,
            output,
            seed=args.seed,
            updates=args.updates,
            episodes_per_update=args.episodes_per_update,
            resume_from=args.resume_from,
            checkpoint_every=args.checkpoint_every,
            action_hold_ms=30,
            action_values=tuple(range(9)),
            allowed_actions=HEAD_ACTIONS,
            sampling_temperature=4.0,
            encoder_device=encoder_device,
            reset_optimizer=args.frames and not checkpoint.get("backbuffer_frames", False),
            frozen_encoder=not args.frames,
        )
        final = evaluate_scenarios(policy, bridge, head_pitches, args.evaluate, args.seed)
        (output / "evaluation.json").write_text(
            json.dumps(final, indent=2) + "\n", encoding="utf-8"
        )
        print("Final policy evaluation complete", flush=True)

        stream.sendall(b"QUIT\n")
        bridge.reader.close()
        stream.shutdown(socket.SHUT_RDWR)
        stream.close()
        stream = None
        return_code = process.wait(timeout=90)
        if return_code != 0:
            raise RuntimeError(
                f"backbuffer runtime exited with code {return_code}; "
                f"see {output / 'runtime-stderr.txt'}"
            )
    finally:
        if stream is not None:
            if bridge is not None:
                bridge.reader.close()
            try:
                stream.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            stream.close()
        listener.close()
        stdout.close()
        stderr.close()
        if process is not None and process.poll() is None:
            try:
                process.wait(timeout=25)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--game", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=Path(__file__).resolve().parent / "work/cs16/aim-hall-head-1000/checkpoint-01387.pt",
    )
    parser.add_argument("--updates", type=int, default=6)
    parser.add_argument("--episodes-per-update", type=int, default=8)
    parser.add_argument("--evaluate", type=int, default=8)
    parser.add_argument("--frames", action="store_true", help="train the CNN from 720p BGRA8 frames")
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--seed", type=int, default=61)
    args = parser.parse_args()
    if args.updates < 1 or args.episodes_per_update < 1 or args.evaluate < 0:
        parser.error("updates and episodes-per-update must be positive and evaluate non-negative")
    if args.checkpoint_every is not None and args.checkpoint_every < 1:
        parser.error("checkpoint-every must be positive")
    args.runtime = args.runtime.resolve()
    args.resume_from = args.resume_from.resolve()
    args.game = args.game.resolve()
    _serve(args)


if __name__ == "__main__":
    main()
