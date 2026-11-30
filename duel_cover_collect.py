"""Collect native frames paired with conservative left/right BSP clearances."""

from __future__ import annotations

import argparse
from collections import Counter
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np

from duel_bridge import DuelBridge, State
from duel_cover_geometry import MAX_CLEARANCE, StandingHull
from duel_record import read_event, read_frame
from duel_vision_window import GameWindow


ROUND_SECONDS = 6.0
MOVE_KEYS = {"forward": 0x11, "left": 0x1E, "right": 0x20}
YAW_KEYS = {"turn_left": 0xE04B, "turn_right": 0xE04D}
MAX_POSE_DRIFT = 6.0
MAX_ANGLE_DRIFT = 0.15
MAX_LABEL_DRIFT = 4.0


def qpc() -> int:
    ticks = ctypes.c_longlong()
    if not ctypes.windll.kernel32.QueryPerformanceCounter(ctypes.byref(ticks)):
        raise OSError("QueryPerformanceCounter failed")
    return ticks.value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def validate_state(state: State) -> None:
    if state.shooting is None:
        raise RuntimeError(f"Bridge omits shooting telemetry in round {state.round_id}; cannot verify no-fire.")
    if state.clip != 30 or state.shooting.shots_fired != 0:
        raise RuntimeError(f"A shot or unexpected ammunition change was recorded in round {state.round_id}.")
    if not all(math.isfinite(v) for v in (state.x, state.y, state.z, state.yaw)):
        raise RuntimeError(f"Bridge returned an invalid own-player pose in round {state.round_id}.")


def verify_no_shot(log: Path, round_id: str) -> None:
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise RuntimeError(f"Cannot verify no-fire in server log {log}: {exc}") from exc
    shots = []
    sights = []
    for line in lines:
        event, _, payload = line.partition(" ")
        if event not in {"BRIDGE_DUEL_SHOT", "BRIDGE_DUEL_SIGHT"}:
            continue
        fields = dict(token.split("=", 1) for token in payload.split() if "=" in token)
        if fields.get("round") != round_id:
            continue
        if event == "BRIDGE_DUEL_SHOT":
            shots.append(fields)
        else:
            sights.append(fields)
    if shots or not sights or any(state["allen_clip"] != "30" for state in sights):
        raise RuntimeError(f"Server log could not confirm zero shots by both participants in round {round_id}.")


def _draw_move(rng: np.random.Generator) -> str | None:
    # A short, varied tap each sample; waiting also lets the frame set contain
    # held-angle observations with different movement histories.
    choice = int(rng.integers(0, 10))
    return None if choice < 2 else ("forward", "left", "right")[(choice - 2) % 3]


def collect_round(args, game: GameWindow, bridge: DuelBridge, recorder,
                  hull: StandingHull, scenario: str, rng: np.random.Generator,
                  previous_present: int) -> tuple[dict, int, dict]:
    game.release()
    state = bridge.reset(scenario)
    validate_state(state)
    round_id = state.round_id
    spawn_yaw = state.yaw
    frames: list[np.ndarray] = []
    clearances: list[tuple[float, float]] = []
    poses: list[tuple[float, float, float, float]] = []
    present_times: list[int] = []
    brackets: list[tuple[int, int]] = []
    pose_drifts: list[float] = []
    angle_drifts: list[float] = []
    label_drifts: list[float] = []
    rejected: Counter[str] = Counter()
    maximum_pose_drift = 0.0
    actions: Counter[str] = Counter()
    turns: Counter[str] = Counter()

    try:
        while state.elapsed < ROUND_SECONDS:
            action = _draw_move(rng)
            turn = ("turn_left", None, "turn_right")[int(rng.integers(0, 3))]
            keys = [bindings[name] for name, bindings in ((action, MOVE_KEYS), (turn, YAW_KEYS))
                    if name is not None]
            for key in keys:
                game.key(key, True)
            moved = bridge.step("wait")
            for key in keys:
                game.key(key, False)
            validate_state(moved)
            if moved.outcome != "ongoing":
                state = moved
                break
            state = bridge.step("wait")  # settle after releasing W/A/D
            validate_state(state)
            if action is not None and state.outcome == "ongoing":
                state = bridge.step("wait")
            validate_state(state)
            if state.outcome != "ongoing":
                break
            if state.elapsed > ROUND_SECONDS + 1e-6:
                break
            before = state
            lower_qpc = qpc()
            while True:
                frame, previous_present = read_frame(recorder, args, previous_present)
                if previous_present >= lower_qpc:
                    break
            state = bridge.step("wait")
            upper_qpc = qpc()
            validate_state(state)
            if frame.shape != (args.height, args.width, 3) or frame.dtype != np.uint8:
                raise RuntimeError("Rust recorder returned a frame with an unexpected shape or dtype.")
            if not lower_qpc <= previous_present <= upper_qpc:
                raise RuntimeError("The present timestamp is outside the pose bracket")
            first_pose = (before.x, before.y, before.z, before.yaw)
            second_pose = (state.x, state.y, state.z, state.yaw)
            pose_drift = math.dist(first_pose[:3], second_pose[:3])
            maximum_pose_drift = max(maximum_pose_drift, pose_drift)
            yaw_drift = abs((state.yaw - before.yaw + 180) % 360 - 180)
            pitch_drift = abs(state.pitch - before.pitch)
            angle_drift = max(yaw_drift, pitch_drift)
            first_label = hull.clearance(*first_pose)
            second_label = hull.clearance(*second_pose)
            label_drift = max(abs(a - b) for a, b in zip(first_label, second_label, strict=True))
            failed_limits = {
                "position": pose_drift > MAX_POSE_DRIFT,
                "view": angle_drift > MAX_ANGLE_DRIFT,
                "clearance": label_drift > MAX_LABEL_DRIFT,
            }
            if any(failed_limits.values()):
                rejected.update(reason for reason, failed in failed_limits.items() if failed)
                rejected["total"] += 1
                continue
            frames.append(frame)
            clearances.append(tuple(value / MAX_CLEARANCE for value in first_label))
            poses.append(first_pose)
            present_times.append(previous_present)
            brackets.append((lower_qpc, upper_qpc))
            pose_drifts.append(pose_drift)
            angle_drifts.append(angle_drift)
            label_drifts.append(label_drift)
            actions[action or "wait"] += 1
            turns[turn or "straight"] += 1
    finally:
        game.release()

    if state.elapsed < ROUND_SECONDS - 0.21:
        raise RuntimeError(f"Scenario {scenario} ended after {state.elapsed:.2f}s; expected a six-second live round.")
    if not frames:
        raise RuntimeError(
            f"Scenario {scenario} produced no usable native frames: "
            f"failed limits {dict(rejected)}, max displacement {maximum_pose_drift:.2f} units."
        )
    verify_no_shot(args.server_log, round_id)
    return ({
        "frames": np.stack(frames).astype(np.uint8, copy=False),
        "clearance": np.asarray(clearances, dtype=np.float32),
        "poses": np.asarray(poses, dtype=np.float32),
        "present_times": np.asarray(present_times, dtype=np.int64),
        "pose_brackets_qpc": np.asarray(brackets, dtype=np.int64),
        "pose_drift_units": np.asarray(pose_drifts, dtype=np.float32),
        "angle_drift_degrees": np.asarray(angle_drifts, dtype=np.float32),
        "clearance_drift_units": np.asarray(label_drifts, dtype=np.float32),
    }, previous_present, {
        "round": round_id,
        "scenario": scenario,
        "elapsed_s": state.elapsed,
        "frames": len(frames),
        "shots": 0,
        "native_size": [args.width, args.height],
        "clearance_units": MAX_CLEARANCE,
        "actions": dict(actions),
        "turns": dict(turns),
        "largest_yaw_change_from_spawn": max(abs((pose[3] - spawn_yaw + 180) % 360 - 180)
                                             for pose in poses),
        "first_present_qpc": present_times[0],
        "last_present_qpc": present_times[-1],
        "unstable_frames": rejected["total"],
        "rejected_by_limit": dict(rejected),
        "largest_pose_drift_units": max(pose_drifts),
        "largest_clearance_drift_units": max(label_drifts),
    })


def _verified_archive(archive: Path, meta: dict, scenario: str, split: str,
                      width: int, height: int) -> bool:
    if not archive.is_file() or not isinstance(meta, dict):
        return False
    if meta.get("sha256") != sha256(archive) or meta.get("split") != split:
        return False
    try:
        with np.load(archive, allow_pickle=False) as data:
            frames, labels = data["frames"], data["clearance"]
            poses, times = data["poses"], data["present_times"]
            brackets = data["pose_brackets_qpc"]
            drifts = (data["pose_drift_units"], data["angle_drift_degrees"], data["clearance_drift_units"])
            n = len(frames)
            return bool(
                n > 0 and frames.dtype == np.uint8 and frames.shape == (n, height, width, 3)
                and labels.dtype == np.float32 and labels.shape == (n, 2)
                and np.isfinite(labels).all() and (labels >= 0).all() and (labels <= 1).all()
                and poses.dtype == np.float32 and poses.shape == (n, 4) and np.isfinite(poses).all()
                and times.dtype == np.int64 and times.shape == (n,)
                and brackets.dtype == np.int64 and brackets.shape == (n, 2)
                and np.all((brackets[:, 0] <= times) & (times <= brackets[:, 1]))
                and all(v.shape == (n,) and np.all((0 <= v) & (v <= limit))
                        for v, limit in zip(drifts, (MAX_POSE_DRIFT, MAX_ANGLE_DRIFT, MAX_LABEL_DRIFT),
                                            strict=True))
                and np.all(np.diff(times) > 0) and meta.get("scenario") == scenario
                and meta.get("frames") == n and meta.get("shots") == 0
            )
    except (OSError, KeyError, ValueError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--bsp", type=Path, default=Path(__file__).resolve().parent / "work/cs16/server/cstrike/maps/aim_ak-colt.bsp")
    parser.add_argument("--server-log", required=True, type=Path)
    parser.add_argument("--train-scenarios", required=True, nargs="+", help="scenario IDs for the training split")
    parser.add_argument("--test-scenarios", required=True, nargs="+", help="held-out scenario IDs for evaluation")
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--window", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--width", type=int, default=2560)
    parser.add_argument("--height", type=int, default=1440)
    parser.add_argument("--seed", type=int, default=1225)
    parser.add_argument("--resume", action="store_true", help="skip shards verified by the manifest")
    args = parser.parse_args()

    train, test = args.train_scenarios, args.test_scenarios
    scenarios = [(name, "train") for name in train] + [(name, "test") for name in test]
    names = [name for name, _ in scenarios]
    if len(set(names)) != len(names):
        parser.error("scenario IDs must be unique across train and test")
    if len(names) > 100:
        parser.error("at most 100 scenarios are allowed by the bridge")
    if min(args.pid, args.window, args.width, args.height) <= 0 or not 0 <= args.port <= 65535:
        parser.error("pid, window and dimensions must be positive and port must be 0..65535")
    if (args.width, args.height) != (2560, 1440):
        parser.error("this experiment keeps native frames at exactly 2560x1440")
    if not args.runtime.is_file() or not args.server_log.is_file() or not args.bsp.is_file():
        parser.error("runtime, server log and BSP paths must exist")
    for name in names:
        try:
            # Same conservative identifier contract used by DuelBridge.reset.
            if not 1 <= len(name) <= 31 or not name.isascii() or not all(c.isalnum() or c in "_-" for c in name):
                raise ValueError
        except (TypeError, ValueError):
            parser.error(f"invalid bridge scenario id: {name!r}")

    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    configuration = {
        "version": 3,
        "width": args.width,
        "height": args.height,
        "seconds": ROUND_SECONDS,
        "clearance_units": MAX_CLEARANCE,
        "train_scenarios": train,
        "test_scenarios": test,
        "seed": args.seed,
        "movement_settle_steps": 2,
        "view_input": "left_and_right_arrows",
        "bsp_sha256": sha256(args.bsp),
        "runtime_sha256": sha256(args.runtime),
    }
    if manifest_path.exists():
        if not args.resume:
            parser.error(f"{manifest_path} exists; pass --resume to continue this dataset")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("configuration") != configuration:
            parser.error("existing manifest does not match scenarios, seed, frame size, BSP or runtime")
    else:
        if args.resume and any(args.output.iterdir()):
            parser.error("cannot resume: output contains data but no manifest to verify it")
        manifest = {"configuration": configuration, "scenarios": {}}
        atomic_json(manifest_path, manifest)

    pending_scenarios = []
    for scenario, split in scenarios:
        archive = args.output / split / f"{scenario}.npz"
        meta = manifest["scenarios"].get(scenario)
        if args.resume and _verified_archive(archive, meta, scenario, split, args.width, args.height):
            print(json.dumps({"scenario": scenario, "split": split, "status": "verified-skip"}), flush=True)
            continue
        if archive.exists() and not args.resume:
            parser.error(f"{archive} already exists; use a new output folder or --resume")
        # An incomplete archive is never trusted or overwritten during resume.
        if archive.exists() and args.resume:
            parser.error(f"existing archive for {scenario} failed manifest/shape verification")
        pending_scenarios.append((scenario, split))

    if not pending_scenarios:
        return

    hull = StandingHull.from_bsp(args.bsp)
    (args.output / "train").mkdir(exist_ok=True)
    (args.output / "test").mkdir(exist_ok=True)
    last_present = 0
    errors_path = args.output / "recorder-stderr.txt"
    with GameWindow(args.window, args.pid, "input") as game:
        # Do not steal focus. Every key/mouse call and capture verifies the game
        # remains the foreground window and raises a direct error if not.
        game.require_focus()
        with DuelBridge(port=args.port) as bridge, errors_path.open("ab") as errors:
            bridge.ping()
            with subprocess.Popen(
                [str(args.runtime.resolve()), "record", "--window", str(args.window), "--pid", str(args.pid)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ) as recorder:
                ready = read_event(recorder, "ready")
                if ready.get("pixel_format") != "RGB8" or ready.get("backend") != "DXGI Desktop Duplication":
                    raise RuntimeError("Rust recorder did not provide DXGI RGB8 frames.")
                for scenario, split in pending_scenarios:
                    scenario_seed = np.random.SeedSequence(
                        [args.seed, *scenario.encode("ascii"), 1 if split == "test" else 0]
                    )
                    data, last_present, row = collect_round(
                        args, game, bridge, recorder, hull, scenario,
                        np.random.default_rng(scenario_seed), last_present,
                    )
                    archive = args.output / split / f"{scenario}.npz"
                    pending = archive.with_suffix(".pending")
                    with pending.open("wb") as stream:
                        np.savez(stream, **data)
                    pending.replace(archive)
                    manifest["scenarios"][scenario] = {
                        **row, "split": split, "sha256": sha256(archive),
                    }
                    atomic_json(manifest_path, manifest)
                    print(json.dumps({"scenario": scenario, "split": split, "status": "saved", **row}), flush=True)
                recorder.stdin.write(b"quit\n")
                recorder.stdin.flush()
                try:
                    status = recorder.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    recorder.kill()
                    raise RuntimeError("Rust recorder did not stop after quit.")
                if status != 0:
                    raise RuntimeError("Rust recorder exited with an error; see recorder-stderr.txt")


if __name__ == "__main__":
    main()
