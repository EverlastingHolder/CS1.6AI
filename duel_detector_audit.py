"""Audit native Rust detector candidates against server visibility during no-fire duels."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
from pathlib import Path
import time

import duel_tactical as tactical
from duel_pursuit import write_checkpoint


DEFAULT_POLICY = Path("work/ppo/tactical-cover-confirm-20261126-225636/live/selected-policy.json")
MAX_POSE_DELTA = 32.0
MAX_ANGLE_DELTA = 12.0
MAX_DISTANCE_DELTA = 100.0


def qpc() -> int:
    value = ctypes.c_longlong()
    if not ctypes.windll.kernel32.QueryPerformanceCounter(ctypes.byref(value)):
        raise OSError("QueryPerformanceCounter failed")
    return value.value


class TimedBridge:
    """Keep the QPC interval around each synchronous server observation."""

    def __init__(self, bridge):
        self.bridge = bridge
        self.receipts = []

    def reset(self, scenario):
        before = qpc()
        state = self.bridge.reset(scenario)
        after = qpc()
        self.receipts.append({"before_qpc": before, "after_qpc": after, "state": state})
        return state

    def step(self, action):
        before = qpc()
        state = self.bridge.step(action)
        after = qpc()
        self.receipts.append({"before_qpc": before, "after_qpc": after, "state": state})
        return state


def angle_delta(a: float, b: float) -> float:
    return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)


def stable_pair(a, b) -> bool:
    return (math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)) <= MAX_POSE_DELTA
            and angle_delta(a.yaw, b.yaw) <= MAX_ANGLE_DELTA
            and angle_delta(a.pitch, b.pitch) <= MAX_ANGLE_DELTA
            and angle_delta(a.opponent_yaw, b.opponent_yaw) <= MAX_ANGLE_DELTA
            and abs(a.opponent_distance - b.opponent_distance) <= MAX_DISTANCE_DELTA)


def read_trace(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def classify_trace(trace: list[dict], receipts: list[dict], pixel_root: Path, review_limit: int):
    visible_fn = visible_total = hidden_fp = hidden_total = ambiguous = unmatched = 0
    sampled = []
    sampled_per_label = {}
    receipt_rows = sorted(receipts, key=lambda row: (row["before_qpc"], row["after_qpc"]))
    points = [(item["after_qpc"], item["state"]) for item in receipt_rows]

    for frame in trace:
        try:
            stamp = int(frame["present_time"])
            width, height = int(frame["width"]), int(frame["height"])
            index = int(frame["frame_index"])
        except (KeyError, TypeError, ValueError):
            unmatched += 1
            continue
        prior = next((i for i in range(len(points) - 1, -1, -1) if points[i][0] <= stamp), None)
        if prior is None or prior + 1 >= len(points):
            unmatched += 1
            continue
        t0, a = points[prior]
        t1, b = points[prior + 1]
        if t1 <= t0 or not (receipt_rows[prior]["before_qpc"] <= stamp <= receipt_rows[prior + 1]["after_qpc"]):
            unmatched += 1
            continue
        accepted = bool(frame.get("accepted", False))
        is_stable = stable_pair(a, b)
        if a.opponent_visible != b.opponent_visible or not is_stable:
            label = "ambiguous"
            ambiguous += 1
        elif a.opponent_visible:
            visible_total += 1
            if not accepted:
                label = "stable_visible_false_negative"
                visible_fn += 1
            else:
                label = "agreement"
        else:
            hidden_total += 1
            if accepted:
                label = "stable_hidden_candidate_positive"
                hidden_fp += 1
            else:
                label = "agreement"

        if label != "agreement" and sampled_per_label.get(label, 0) < review_limit:
            detection = frame.get("detection")
            pixel = frame.get("pixel_file")
            if pixel:
                pixel_path = (pixel_root / pixel).resolve()
                try:
                    pixel_rel = str(pixel_path.relative_to(pixel_root.resolve()))
                except ValueError:
                    raise ValueError(f"Pixel path escapes trace directory: {pixel}")
                if pixel_path.is_file():
                    sampled.append({
                        "label": label, "frame_index": index, "present_time": stamp,
                        "time_s": frame.get("time_s"), "width": width, "height": height,
                        "detection": detection, "accepted": accepted,
                        "classification_basis": "accepted threshold decision; raw geometry retained as contrast evidence",
                        "visible": bool(a.opponent_visible), "pixel_file": pixel_rel,
                        "bracket": {
                            "receipt_qpc": [t0, t1], "gap_ms": (t1 - t0) * 1000 / qpc_frequency(),
                            "before": state_axes(a), "after": state_axes(b),
                        },
                    })
                    sampled_per_label[label] = sampled_per_label.get(label, 0) + 1
    return {"trace_frames": len(trace), "stable_visible_frames": visible_total,
            "stable_visible_false_negatives": visible_fn, "stable_hidden_frames": hidden_total,
            "stable_hidden_candidate_positives": hidden_fp, "ambiguous": ambiguous,
            "unmatched": unmatched, "review_pixels": sampled}


_QPC_FREQUENCY = None


def qpc_frequency() -> int:
    global _QPC_FREQUENCY
    if _QPC_FREQUENCY is None:
        value = ctypes.c_longlong()
        if not ctypes.windll.kernel32.QueryPerformanceFrequency(ctypes.byref(value)):
            raise OSError("QueryPerformanceFrequency failed")
        _QPC_FREQUENCY = value.value
    return _QPC_FREQUENCY


def state_axes(state) -> dict:
    return {"x": state.x, "y": state.y, "z": state.z, "yaw": state.yaw,
            "pitch": state.pitch, "visible": state.opponent_visible,
            "opponent_yaw": state.opponent_yaw, "distance": state.opponent_distance}


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    args.trace_native = args.output / "frames"
    args.trace_native.mkdir()
    args.adapter = 0
    args.capture = "input"
    args.gpu_frames = True
    args.learn_fire = False
    args.no_input_delays = True
    args.aim_pursuit = None
    args.expect_cover_head = True
    args.min_width = 0.008
    args.horizontal_gate = 0.24
    args.vertical_gate = 0.28
    args.mouse_yaw = args.mouse_pitch = 0.01276
    args.focal = 2 / 3
    if not args.scenarios:
        raise ValueError("At least one scenario is required")
    policy = json.loads(args.policy.read_text(encoding="utf-8"))
    write_checkpoint(args.output / "fallback.json", policy)
    report = {"policy": str(args.policy.resolve()), "scenarios": {},
              "native_size": [2560, 1440], "shots": 0,
              "labeling_note": "Server state is bracketed by host QPC receipts; stable mismatches are candidate errors only. The receipt bracket may suggest alignment, but sampled pixels determine whether the target was visually detectable. Ambiguous transitions are excluded."}

    round_rows = []
    with (tactical.open_game(args), tactical.DuelBridge(port=args.port) as bridge):
        bridge.ping()
        with tactical.runtime_for(args, "tactical") as runtime:
            for repeat in range(args.repeats):
                for scenario in args.scenarios:
                    timed = TimedBridge(bridge)
                    row = tactical.play(runtime, timed, scenario, policy)
                    if row["shots"] != 0 or row["frame_seconds"] <= 0:
                        raise RuntimeError("Expected a positive-duration zero-fire round")
                    trace_path = Path(row["frame_trace"])
                    if not trace_path.is_absolute():
                        raise RuntimeError("Rust frame_trace must be an absolute path")
                    audit = classify_trace(read_trace(trace_path), timed.receipts, trace_path.parent,
                                            args.review_limit)
                    receipt_file = trace_path.parent / "server-receipts.json"
                    write_checkpoint(receipt_file, {
                        "round": row["round"], "scenario": scenario,
                        "receipts": [{
                            "before_qpc": item["before_qpc"], "after_qpc": item["after_qpc"],
                            "step_index": item["state"].step_index,
                            "elapsed_s": item["state"].elapsed,
                            "state": state_axes(item["state"]),
                        } for item in timed.receipts],
                    })
                    key = f"{repeat}:{scenario}"
                    report["scenarios"][key] = {
                        "scenario": scenario, "repeat": repeat, "round": row["round"],
                        "frame_trace": str(trace_path), "server_receipts": str(receipt_file),
                        "elapsed_s": row["frame_seconds"], "frames": row["frames"],
                        "server_samples": len(timed.receipts), "shots": row["shots"],
                        "path_units": row["path_units"], "movement_observed": row["path_units"] >= 20,
                        **audit,
                    }
                    round_rows.append(row)
                    print(json.dumps({"scenario": scenario, "repeat": repeat,
                                      **{k: v for k, v in audit.items() if k != "review_pixels"}},
                                     allow_nan=False), flush=True)

    all_rounds = list(report["scenarios"].values())
    report["summary"] = {
        "rounds": len(all_rounds), "shots": sum(row["shots"] for row in all_rounds),
        "rounds_with_movement": sum(row["movement_observed"] for row in all_rounds),
        "trace_frames": sum(row["trace_frames"] for row in all_rounds),
        "stable_visible_frames": sum(row["stable_visible_frames"] for row in all_rounds),
        "stable_visible_false_negatives": sum(row["stable_visible_false_negatives"] for row in all_rounds),
        "stable_hidden_frames": sum(row["stable_hidden_frames"] for row in all_rounds),
        "stable_hidden_candidate_positives": sum(row["stable_hidden_candidate_positives"] for row in all_rounds),
        "ambiguous": sum(row["ambiguous"] for row in all_rounds),
        "unmatched": sum(row["unmatched"] for row in all_rounds),
    }
    report["server_audit"] = tactical.verify_server(args.server_log, round_rows)
    write_checkpoint(args.output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ort-dll", type=Path, required=True)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--window", type=int, required=True)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--scenarios", nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--review-limit", type=int, default=16)
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    if args.repeats < 1 or args.review_limit < 0 or len(set(args.scenarios)) != len(args.scenarios):
        parser.error("repeats must be positive, review limit non-negative and scenarios unique")
    run(args)


if __name__ == "__main__":
    main()
