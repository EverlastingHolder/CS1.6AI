"""Build compact metadata for native-resolution, frame-driven arena learning.

This does not copy pixels. Rows point at the original DXGI BGRA frames and
keep the source of each action label explicit. Run from the repository root:
    python duel_unified_data.py work/ppo/unified-arena-data.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
SOURCES = (
    ("contact", Path("work/ppo/tactical-contact-frame-audit-20261127-045224/live/report.json")),
    ("native", Path("work/ppo/tactical-native-audit-20261126-233324/data/report.json")),
)
YAW_DEG_PER_COUNT = 0.012768
PITCH_DEG_PER_COUNT = 0.01274
MAX_YAW_PER_100MS = 30.0
MAX_PITCH_PER_100MS = 15.0
MAX_ROWS = 280
TRAIN_ROWS = 200


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def local_path(value: str) -> Path:
    # Windows reports may serialize extended-length paths.
    value = value.removeprefix("\\\\?\\")
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def report_runs(kind: str, report: dict[str, Any]) -> list[dict[str, Any]]:
    if kind == "contact":
        rounds = report.get("rounds", [])
    else:
        rounds = list(report.get("scenarios", {}).values())
    return [r for r in rounds if r.get("frame_trace") and r.get("server_receipts", r.get("receipt_file"))]


def bracket(frame: dict[str, Any], receipts: list[dict[str, Any]]) -> tuple[bool | None, str]:
    """Associate only adjacent, stable QPC states with the rendered frame."""
    try:
        stamp = int(frame["present_time"])
    except (KeyError, TypeError, ValueError):
        return None, "missing_qpc"
    rows = sorted(receipts, key=lambda r: int(r.get("after_qpc", 0)))
    prior = next((i for i in range(len(rows) - 1, -1, -1)
                  if int(rows[i].get("after_qpc", 0)) <= stamp), None)
    if prior is None or prior + 1 >= len(rows):
        return None, "unbracketed"
    left, right = rows[prior], rows[prior + 1]
    t0, t1 = int(left["after_qpc"]), int(right["after_qpc"])
    if t1 <= t0 or t1 - t0 > 1_400_000 or not (
        int(left.get("before_qpc", t0)) <= stamp <= int(right.get("after_qpc", t1))
    ):
        return None, "wide_or_invalid_bracket"
    a, b = left.get("state", {}), right.get("state", {})
    if a.get("visible") != b.get("visible"):
        return None, "visibility_changed"
    try:
        pose_delta = math.dist(tuple(float(a[k]) for k in ("x", "y", "z")),
                               tuple(float(b[k]) for k in ("x", "y", "z")))
        angle_delta = lambda x, y: abs((float(x) - float(y) + 180.0) % 360.0 - 180.0)
        stable = (pose_delta <= 32.0 and angle_delta(a["yaw"], b["yaw"]) <= 12.0
                  and angle_delta(a["pitch"], b["pitch"]) <= 12.0
                  and angle_delta(a["opponent_yaw"], b["opponent_yaw"]) <= 12.0
                  and abs(float(a["distance"]) - float(b["distance"])) <= 100.0)
    except (KeyError, TypeError, ValueError):
        return None, "incomplete_pose"
    if not stable:
        return None, "unstable_pose"
    return bool(a["visible"]), "stable_server_bracket"


def movement_label(action: dict[str, Any]) -> list[int]:
    # [back/idle/forward, left/idle/right], independent of server identity.
    forward = 2 if action.get("forward") else 1
    strafe = int(action.get("strafe", 0))
    lateral = 0 if strafe < 0 else 2 if strafe > 0 else 1
    return [forward, lateral]


def make_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    calibration = load_json(ROOT / "work/ppo/tactical-detector-hard-cases-20261126-234954/mouse-calibration.json")
    yaw_scale = float(calibration["mouse_yaw"])
    pitch_scale = float(calibration["mouse_pitch"])
    candidates: list[dict[str, Any]] = []
    source_counts = {}
    for kind, report_path in SOURCES:
        report = load_json(ROOT / report_path)
        for run in report_runs(kind, report):
            scenario = str(run.get("scenario", "unknown"))
            # Evaluation scenarios do not share starts with the imitation split.
            split = "eval" if kind == "native" and ("check" in scenario or scenario.startswith("random")) else "train"
            trace_path = local_path(run["frame_trace"])
            receipt_path = local_path(run.get("server_receipts", run.get("receipt_file")))
            if not trace_path.is_file() or not receipt_path.is_file():
                continue
            receipts_doc = load_json(receipt_path)
            receipts = receipts_doc.get("receipts", []) if isinstance(receipts_doc, dict) else receipts_doc
            frames = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            previous_time = None
            for frame in frames:
                now = float(frame["time_s"])
                dt = now - previous_time if previous_time is not None else .01
                previous_time = now
                pixel_name = frame.get("pixel_file")
                if not pixel_name or int(frame.get("width", 0)) != 2560 or int(frame.get("height", 0)) != 1440:
                    continue
                pixel = (trace_path.parent / pixel_name).resolve()
                if not pixel.is_file() or pixel.stat().st_size != 2560 * 1440 * 4:
                    continue
                try:
                    action = frame["action"]
                    dx, dy = float(action["x"]), float(action["y"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not 0.004 <= dt <= 0.35:
                    continue
                # Convert the archived applied client input to degrees / 100 ms.
                # Clamp pathological accumulated deltas while retaining provenance.
                yaw = max(-MAX_YAW_PER_100MS, min(MAX_YAW_PER_100MS, dx * yaw_scale * 0.1 / dt))
                pitch = max(-MAX_PITCH_PER_100MS, min(MAX_PITCH_PER_100MS, dy * pitch_scale * 0.1 / dt))
                visible, visibility_quality = bracket(frame, receipts)
                candidates.append({
                    "file": pixel.relative_to(ROOT).as_posix(),
                    "scenario": f"{kind}:{scenario}",
                    "round": str(run.get("round", "")),
                    "index": int(frame.get("frame_index", -1)),
                    "split": split,
                    "movement": movement_label(action),
                    "aim": [round(yaw, 4), round(pitch, 4)],
                    "fire_clear_negative": False,
                    "visible": visible,
                    "quality": {
                        "frame": "native_2560x1440_bgra",
                        "visibility": visibility_quality,
                        "movement_label": "archived_applied_action",
                        "aim_label": "archived_mouse_input_normalized_to_100ms",
                    },
                })
            source_counts[f"{kind}:{scenario}:{run.get('round', '')}"] = sum(
                1 for row in candidates if row["scenario"] == f"{kind}:{scenario}" and row["round"] == str(run.get("round", "")))

    # Spread samples across whole rounds, then keep scenarios disjoint by split.
    selected = []
    for split in ("train", "eval"):
        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in candidates:
            if row["split"] == split:
                groups.setdefault((row["scenario"], row["round"]), []).append(row)
        budget = TRAIN_ROWS if split == "train" else MAX_ROWS - TRAIN_ROWS
        keys = sorted(groups)
        per_group = max(1, budget // max(1, len(keys)))
        for key in keys:
            group = groups[key]
            take = min(per_group, len(group))
            if take < len(group):
                indexes = [round(i * (len(group) - 1) / max(1, take - 1)) for i in range(take)]
                selected.extend(group[i] for i in sorted(set(indexes)))
            else:
                selected.extend(group)
        # Fill a sparse split without changing its disjoint scenario membership.
        if len(selected) < (TRAIN_ROWS if split == "train" else MAX_ROWS):
            target = TRAIN_ROWS if split == "train" else MAX_ROWS
            pool = [r for r in candidates if r["split"] == split and r not in selected]
            stride = max(1, len(pool) // max(1, target - len(selected)))
            selected.extend(pool[::stride][:target - len(selected)])
    return selected[:MAX_ROWS], {"raw_usable_native_frames": len(candidates), "by_round": source_counts,
                                "calibration": {"yaw_deg_per_count": yaw_scale, "pitch_deg_per_count": pitch_scale}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows, source_summary = make_rows()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scenarios = {split: sorted({r["scenario"] for r in rows if r["split"] == split}) for split in ("train", "eval")}
    payload = {
        "schema": "duel-unified-frame-metadata-v1",
        "resolution": [2560, 1440],
        "action_contract": {
            "movement": ["forward: 0=back, 1=idle, 2=forward", "lateral: 0=left, 1=idle, 2=right"],
            "aim": ["yaw-right degrees per 100ms", "pitch-down degrees per 100ms"],
            "fire_clear_negative": "false for all rows; detector/server-only evidence is insufficient to certify visually absent targets",
        },
        "provenance": {
            "movement": "observed archived applied client command; imitation target, not an optimal action",
            "aim": "observed archived mouse input scaled with calibrated degrees/count and frame interval; behavior cloning target, not a target-error oracle",
            "visibility": "QPC-bracketed adjacent server poses; null when bracket is wide, unstable, incomplete, or changes visibility",
            "identity": "opponent identifiers, positions, and server bearings are excluded from rows and inputs",
            "split": "whole scenario families separated; native *_check and random scenarios are held out",
        },
        "scenarios": scenarios,
        "summary": {"rows": len(rows), "train": sum(r["split"] == "train" for r in rows),
                    "eval": sum(r["split"] == "eval" for r in rows),
                    "visibility_known": sum(r["visible"] is not None for r in rows),
                    "visible": sum(r["visible"] is True for r in rows),
                    "hidden_server_bracket": sum(r["visible"] is False for r in rows),
                    "fire_clear_negatives": 0, **source_summary},
        "rows": rows,
    }
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
