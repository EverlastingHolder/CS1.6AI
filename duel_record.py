"""Collect native Rust frames and compare two labels on those exact pixels."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from duel_bridge import DuelBridge
from duel_vision import FORWARD, label_target, open_game
from duel_vision_labels import PersonSegmenter, refine_frame_targets


def read_event(proc, expected):
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("Rust recorder ended early. See recorder-stderr.txt.")
    info = json.loads(line)
    if info["event"] != expected:
        raise RuntimeError(f"Expected {expected} from Rust recorder, got {info['event']}.")
    return info


def read_frame(proc, args, previous):
    proc.stdin.write(b"frame\n")
    proc.stdin.flush()
    meta = read_event(proc, "frame")
    if (meta["width"], meta["height"]) != (args.width, args.height):
        raise RuntimeError(f"Unexpected native dimensions: {meta['width']}x{meta['height']}")
    count = args.width * args.height * 3
    if meta["bytes"] != count or meta["present_time"] <= previous:
        raise RuntimeError("Rust returned an invalid or repeated native frame")
    raw = proc.stdout.read(count)
    if len(raw) != count:
        raise RuntimeError("Truncated native frame from Rust recorder")
    return np.frombuffer(raw, dtype=np.uint8).reshape(args.height, args.width, 3), meta["present_time"]


def verify_round(server_log, round_id, kept_steps):
    positions = {}
    gunner = False
    for line in server_log.read_text(encoding="utf-8", errors="replace").splitlines():
        event, _, payload = line.partition(" ")
        if event not in {"BRIDGE_DUEL_OPPONENT", "BRIDGE_DUEL_MOVE", "BRIDGE_DUEL_SIGHT", "BRIDGE_DUEL_SHOT"}:
            continue
        fields = dict(token.split("=", 1) for token in payload.split() if "=" in token)
        if fields["round"] != round_id:
            continue
        if event == "BRIDGE_DUEL_SHOT" or fields.get("allen_clip", "30") != "30":
            raise RuntimeError(f"A shot was recorded in round {round_id}")
        if event == "BRIDGE_DUEL_OPPONENT":
            gunner = fields["name"] == "Gunner" and fields["difficulty"] == "3"
            continue
        key = "agent_pos" if event == "BRIDGE_DUEL_MOVE" else "allen_pos"
        positions.setdefault(int(fields["step"]), {})[key] = tuple(map(float, fields[key].split(",")[:2]))
    if not gunner:
        raise RuntimeError(f"Gunner Expert was not verified in round {round_id}")
    keys = ("agent_pos", "allen_pos")
    return np.asarray([
        [math.dist(positions[step - 1][key], positions[step][key]) for key in keys]
        for step in kept_steps
    ], dtype=np.float32)


def collect_round(args, game, bridge, proc, scenario, rng, previous):
    game.release()
    state = bridge.reset(scenario)
    round_id = state.round_id
    frames, server_boxes, steps, presents, turns, angles = [], [], [], [], [], []
    holding = None
    game.key(FORWARD, True)
    for index in range(args.samples):
        side = 0x1E if index // 8 % 2 == 0 else 0x20
        if holding != side:
            if holding is not None:
                game.key(holding, False)
            game.key(side, True)
            holding = side
        turn_key = None
        if index % 5 == 0:
            bias = -state.opponent_yaw if state.opponent_visible else 0.0
            turn_key = 0xE04D if bias + rng.uniform(-24, 24) > 0 else 0xE04B
            game.key(turn_key, True)
        state = bridge.step("wait")
        if turn_key is not None:
            game.key(turn_key, False)
        if state.shooting is None or state.shooting.shots_fired or state.clip != 30:
            raise RuntimeError(f"A shot was recorded in round {round_id}")
        if state.outcome != "ongoing":
            break
        frame, previous = read_frame(proc, args, previous)
        frames.append(frame)
        server_boxes.append(label_target(state, frame, args.focal))
        steps.append(state.step_index)
        presents.append(previous)
        turns.append(turn_key is not None)
        angles.append((state.yaw, state.pitch))
    game.release()
    if not frames:
        raise RuntimeError(f"No frames captured at {scenario}")
    distances = verify_round(args.server_log, round_id, steps)
    keep = (distances > 1.0).all(axis=1)
    if not keep.any():
        raise RuntimeError(f"No simultaneous movement at {scenario}")
    view_angles = np.asarray(angles, dtype=np.float32)
    yaw_changes = (np.diff(view_angles[keep, 0]) + 180.0) % 360.0 - 180.0
    if not (np.abs(yaw_changes) > 1.0).any():
        raise RuntimeError(f"No camera turn was verified at {scenario}")
    return {
        "frames": np.stack([frame for frame, kept in zip(frames, keep, strict=True) if kept]),
        "server_targets": np.asarray(server_boxes, dtype=np.float32)[keep],
        "steps": np.asarray(steps, dtype=np.int32)[keep],
        "present_times": np.asarray(presents, dtype=np.int64)[keep],
        "turn_requested": np.asarray(turns, dtype=bool)[keep],
        "view_angles": view_angles[keep],
        "motion_xy": distances[keep],
        "round_id": round_id,
    }, previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--server-log", required=True, type=Path)
    parser.add_argument("--person-model", type=Path, help="Use PPHumanSeg on native-frame crops before GrabCut")
    parser.add_argument("--scenarios", required=True, nargs="+")
    for name in ("pid", "window", "port"):
        parser.add_argument("--" + name, required=True, type=int)
    parser.add_argument("--width", type=int, default=2560)
    parser.add_argument("--height", type=int, default=1440)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1225)
    args = parser.parse_args()
    if min(args.width, args.height, args.samples) <= 0:
        parser.error("capture dimensions and sample count must be positive")
    args.focal = 2 / 3
    args.capture = "input"
    segmenter = PersonSegmenter(args.person_model) if args.person_model is not None else None
    args.output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    last_present = 0
    with (open_game(args) as game, DuelBridge(port=args.port) as bridge,
          (args.output / "recorder-stderr.txt").open("wb") as errors,
          subprocess.Popen(
              [str(args.runtime.resolve()), "record", "--window", str(args.window), "--pid", str(args.pid)],
              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
              creationflags=subprocess.CREATE_NO_WINDOW,
          ) as proc):
        bridge.ping()
        ready = read_event(proc, "ready")
        if ready["pixel_format"] != "RGB8" or ready["backend"] != "DXGI Desktop Duplication":
            raise RuntimeError("Unexpected Rust recorder backend")
        for scenario in args.scenarios:
            data, last_present = collect_round(args, game, bridge, proc, scenario, rng, last_present)
            data["frame_targets"], methods = refine_frame_targets(data["frames"], data["server_targets"], segmenter)
            if segmenter is not None:
                data["frame_target_methods"] = methods
            shard = args.output / f"{scenario}.npz"
            partial = shard.with_suffix(".pending")
            with partial.open("wb") as output:
                np.savez(output, **data)
            partial.replace(shard)
            print(json.dumps({
                "scenario": scenario, "round": data["round_id"], "frames": len(data["frames"]),
                "candidates": int(np.count_nonzero(methods != "")), "shots": 0,
                "native_size": [args.width, args.height],
                "first_present": int(data["present_times"][0]),
                "last_present": int(data["present_times"][-1]),
            }), flush=True)
        proc.stdin.write(b"quit\n")
        proc.stdin.flush()
        try:
            status = proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise
        if status != 0:
            raise RuntimeError("Rust recorder reported an error")


if __name__ == "__main__":
    main()
