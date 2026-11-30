"""Train the visual aim and pursuit controller without shooting in a local CS session."""

from __future__ import annotations

import argparse
from contextlib import suppress
from dataclasses import dataclass
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np

from duel_bridge import DuelBridge, State
from duel_vision import open_game, read_runtime, rust_command, send_runtime


BASELINE = {"aim_gain": 0.70, "vertical_bias": 0.0, "lead": 0.10, "scan_speed": 90.0}
LOWER = (0.20, -0.40, 0.0, 45.0)
UPPER = (0.90, 0.40, 0.25, 160.0)
SEARCH_SCALE = (0.18, 0.19, 0.10, 31.0)


@dataclass
class Trial:
    samples: int = 0
    visible: int = 0
    on_target: int = 0
    screen_score: float = 0.0
    first_sight_s: float | None = None
    hidden_since: float | None = None
    longest_hidden_s: float = 0.0
    reacquired_s: tuple[float, ...] = ()
    position: tuple[float, float] | None = None
    path_units: float = 0.0

    def observe(self, state: State) -> None:
        if state.aim_on_opponent is None or state.aim_screen_distance is None:
            raise RuntimeError("Server must supply aim contact and screen distance")
        if state.shooting is None or state.shooting.shots_fired or state.clip != 30:
            raise RuntimeError(f"Zero-shot drill lost its ammo invariant in round {state.round_id}")
        point = (state.x, state.y)
        if self.position is not None:
            self.path_units += math.dist(point, self.position)
        self.position = point
        if state.step_index == 0:
            if state.opponent_visible:
                self.first_sight_s = state.elapsed
            else:
                self.hidden_since = state.elapsed
            return

        self.samples += 1
        self.visible += state.opponent_visible
        self.on_target += state.aim_on_opponent
        if state.opponent_visible:
            self.screen_score += math.exp(-4.0 * state.aim_screen_distance)
            if self.first_sight_s is None:
                self.first_sight_s = state.elapsed
                self.longest_hidden_s = state.elapsed
            elif self.hidden_since is not None:
                gap = state.elapsed - self.hidden_since
                self.reacquired_s += (gap,)
                self.longest_hidden_s = max(self.longest_hidden_s, gap)
            self.hidden_since = None
        elif self.hidden_since is None:
            self.hidden_since = state.elapsed

    def result(self, state: State) -> dict:
        if state.elapsed <= 0 or not self.samples:
            raise RuntimeError(f"No usable samples in round {state.round_id}")
        longest = state.elapsed if self.first_sight_s is None else self.longest_hidden_s
        if self.hidden_since is not None:
            longest = max(longest, state.elapsed - self.hidden_since)
        visible_rate = self.visible / self.samples
        aim_rate = self.on_target / self.samples
        score = (0.60 * aim_rate + 0.25 * visible_rate
                 + 0.15 * self.screen_score / self.samples
                 - 0.10 * longest / state.elapsed)
        return {
            "round": state.round_id, "scenario": state.scenario_id, "elapsed_s": state.elapsed,
            "samples": self.samples, "visible": self.visible, "on_target": self.on_target,
            "first_sight_s": self.first_sight_s, "longest_hidden_s": longest,
            "reacquired_s": self.reacquired_s, "path_units": self.path_units,
            "shots": state.shooting.shots_fired, "outcome": state.outcome, "score": score,
        }


def play(runtime, bridge: DuelBridge, scenario: str, provider: str, capture_api: str | None = None) -> dict:
    trial = Trial()
    trial.observe(bridge.reset(scenario))
    send_runtime(runtime, "play")
    while True:
        state = bridge.step("wait")
        trial.observe(state)
        if state.outcome != "ongoing":
            break
    send_runtime(runtime, "stop")
    metrics = read_runtime(runtime, "round")
    if (metrics["fire_requests"] or not metrics["frames"] or metrics.get("provider") != provider
            or metrics["frames_in_vram"] is not (provider == "DirectML")):
        raise RuntimeError(f"Rust did not perform a zero-shot {provider} rollout in round {state.round_id}")
    if capture_api is not None and metrics.get("capture_api") != capture_api:
        raise RuntimeError(f"Rust did not use {capture_api} capture in round {state.round_id}")
    if state.outcome != "timeout":
        raise RuntimeError(f"Tracking trial ended before its time limit: {state.outcome}")
    if trial.path_units < 20.0:
        raise RuntimeError(f"Agent movement was not verified in round {state.round_id}")
    return {
        **trial.result(state), "frames": metrics["frames"], "frame_seconds": metrics["elapsed_s"],
        "mouse_commands": metrics["mouse_command_count"],
    }


def summarize(rows: list[dict]) -> dict:
    samples = sum(row["samples"] for row in rows)
    visible = sum(row["visible"] for row in rows)
    on_target = sum(row["on_target"] for row in rows)
    gaps = [gap for row in rows for gap in row["reacquired_s"]]
    return {
        "rounds": len(rows), "samples": samples, "visible": visible, "on_target": on_target,
        "visible_fraction": visible / samples, "aim_fraction": on_target / samples,
        "aim_when_visible": on_target / visible if visible else None,
        "rounds_with_contact": sum(row["first_sight_s"] is not None for row in rows),
        "reacquisitions": len(gaps),
        "median_reacquisition_s": float(np.median(gaps)) if gaps else None,
        "mean_longest_hidden_s": float(np.mean([row["longest_hidden_s"] for row in rows])),
        "fresh_fps": sum(row["frames"] for row in rows) / sum(row["frame_seconds"] for row in rows),
        "min_path_units": min(row["path_units"] for row in rows),
        "shots": sum(row["shots"] for row in rows),
        "score": float(np.mean([row["score"] for row in rows])),
    }


def write_checkpoint(path: Path, result: dict) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def model_setup(args: argparse.Namespace) -> dict:
    files = {}
    for key in ("model", "runtime", "ort_dll"):
        path = getattr(args, key).resolve()
        with path.open("rb") as source:
            files[key] = {"path": str(path), "sha256": file_digest(source, "sha256").hexdigest()}
    result = {
        "files": files, "port": args.port, "train_starts": args.scenarios, "check_starts": args.check,
        "seed": args.seed, "candidates": args.candidates, "generations": args.generations,
        "confidence": args.confidence, "min_width": args.min_width, "mouse_yaw": args.mouse_yaw,
        "mouse_pitch": args.mouse_pitch, "focal": args.focal, "adapter": args.adapter,
    }
    if getattr(args, "cpu_inference", False):
        result["provider"] = "CPU"
    if getattr(args, "gdi_capture", False):
        result["capture_api"] = "GDI BitBlt"
    return result


def train(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=args.resume)
    setup = args.output / "setup.json"
    logfile = args.output / "rounds.jsonl"
    run_settings = model_setup(args)
    completed = {}
    round_ids = set()
    if args.resume:
        if json.loads(setup.read_text(encoding="utf-8")) != run_settings:
            raise RuntimeError("Training settings differ from the original run")
        if (args.output / "comparison.json").exists():
            raise RuntimeError("This training run is already complete")
        lines = logfile.read_text(encoding="utf-8").splitlines() if logfile.is_file() else []
        for line in lines:
            row = json.loads(line)
            if row["round"] in round_ids:
                raise RuntimeError("The training log contains duplicate round IDs")
            round_ids.add(row["round"])
            completed.setdefault(row["candidate"], []).append(row)
    else:
        write_checkpoint(setup, run_settings)
    initial = args.output / "initial.json"
    write_checkpoint(initial, BASELINE)
    args.aim_pursuit = initial
    provider = "CPU" if args.cpu_inference else "DirectML"
    capture_api = "GDI BitBlt" if args.gdi_capture else None
    command = rust_command(args)
    environment = os.environ.copy()
    environment["PATH"] = str(args.ort_dll.resolve().parent) + os.pathsep + environment.get("PATH", "")
    rng = np.random.default_rng(args.seed)
    with (open_game(args), DuelBridge(port=args.port) as bridge,
          (args.output / "runtime-stderr.txt").open("a", encoding="utf-8") as errors,
          logfile.open("a", encoding="utf-8", buffering=1) as log):
        bridge.ping()
        runtime = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                                   text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW,
                                   env=environment)
        try:
            ready = read_runtime(runtime, "ready")
            if (not ready.get("aim_pursuit") or ready.get("provider") != provider
                    or ready.get("frames_in_vram") is not args.gpu_frames or ready.get("learn_fire")):
                raise RuntimeError(f"Rust did not enable the {provider} aim-only controller")

            def evaluate(label: str, values: dict, scenarios: list[str]) -> dict:
                rows = completed.pop(label, [])
                if [row["scenario"] for row in rows] != scenarios[:len(rows)] or any(
                    row["policy"] != values for row in rows
                ):
                    raise RuntimeError(f"Saved rounds do not match the trial {label}")
                remaining = scenarios[len(rows):]
                if remaining:
                    send_runtime(runtime, "config " + json.dumps(values))
                    configured = read_runtime(runtime, "configured")["aim_pursuit"]
                    if any(not math.isclose(values[key], configured[key], rel_tol=1e-7, abs_tol=1e-6)
                           for key in values):
                        raise RuntimeError("Rust controller loaded different weights")
                for scenario in remaining:
                    row = play(runtime, bridge, scenario, provider, capture_api)
                    if row["round"] in round_ids:
                        raise RuntimeError("Continue with the original running server to preserve round IDs")
                    round_ids.add(row["round"])
                    row.update(candidate=label, policy=values)
                    rows.append(row)
                    print(json.dumps(row, allow_nan=False), file=log, flush=True)
                result = {"candidate": label, "policy": values, **summarize(rows)}
                print(json.dumps(result, allow_nan=False), flush=True)
                return result

            winner = evaluate("train-initial", BASELINE, args.scenarios)
            write_checkpoint(args.output / "controller.json", winner["policy"])
            write_checkpoint(args.output / "training-best.json", winner)
            for generation in range(args.generations):
                # Score the same starts for every policy in the generation.
                center = np.asarray([winner["policy"][key] for key in BASELINE])
                perturbations = rng.normal(size=(args.candidates, len(BASELINE)))
                scale = np.asarray(SEARCH_SCALE) * (0.65 ** generation)
                for index, noise in enumerate(perturbations, start=1):
                    proposal = np.clip(center + noise * scale, LOWER, UPPER)
                    values = dict(zip(BASELINE, proposal.tolist(), strict=True))
                    candidate = evaluate(f"train-{generation + 1}-{index}", values, args.scenarios)
                    if candidate["score"] > winner["score"]:
                        winner = candidate
                        write_checkpoint(args.output / "controller.json", winner["policy"])
                        write_checkpoint(args.output / "training-best.json", winner)
            initial_check = evaluate("check-initial", BASELINE, args.check)
            trained_check = evaluate("check-trained", winner["policy"], args.check)
            if completed:
                raise RuntimeError("Unrecognized trials in the saved run")
            send_runtime(runtime, "quit")
            if runtime.wait(timeout=10) != 0:
                raise RuntimeError("Rust visual controller exited with an error")
        finally:
            if runtime.poll() is None:
                with suppress(OSError):
                    runtime.stdin.close()
                try:
                    runtime.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    runtime.terminate()
                    runtime.wait(timeout=5)
            runtime.stdout.close()
            with suppress(OSError):
                runtime.stdin.close()

    write_checkpoint(args.output / "comparison.json", {
        "command": command, "seed": args.seed, "train_starts": args.scenarios, "check_starts": args.check,
        "candidates": args.candidates, "generations": args.generations,
        "provider": provider, "capture_api": capture_api, "frames_in_vram": args.gpu_frames,
        "winner": winner, "baseline": initial_check, "trained": trained_check,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for option in ("--runtime", "--ort-dll", "--model"):
        parser.add_argument(option, type=Path, required=True)
    for option in ("--window", "--pid", "--port"):
        parser.add_argument(option, type=int, required=True)
    parser.add_argument("--scenarios", nargs="+", required=True)
    parser.add_argument("--check", nargs="+", required=True)
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--generations", type=int, default=2)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run on the same server")
    parser.add_argument("--cpu-inference", action="store_true", help="Opt into CPU inference for a VM pilot")
    parser.add_argument("--gdi-capture", action="store_true", help="Use GDI for VM window capture with CPU inference")
    parser.add_argument("--adapter", type=int, default=0)
    parser.add_argument("--confidence", type=float, default=0.52)
    parser.add_argument("--min-width", type=float, default=0.008)
    parser.add_argument("--mouse-yaw", type=float, default=0.01276)
    parser.add_argument("--mouse-pitch", type=float, default=0.01276)
    parser.add_argument("--focal", type=float, default=2 / 3)
    parser.set_defaults(learn_fire=False, no_input_delays=True,
                        horizontal_gate=0.24, vertical_gate=0.28)
    args = parser.parse_args()
    if args.gdi_capture and not args.cpu_inference:
        parser.error("--gdi-capture requires --cpu-inference")
    args.gpu_frames = not args.cpu_inference
    if set(args.scenarios) & set(args.check):
        parser.error("Training and validation starts must be disjoint")
    if min(args.candidates, args.generations) < 1:
        parser.error("Positive candidate and generation counts are required")
    train(args)


if __name__ == "__main__":
    main()
