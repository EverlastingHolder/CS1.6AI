"""Paired no-fire A/B evaluation of detector continuation and target recovery."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import file_digest
import json
import math
from pathlib import Path
import statistics

import duel_tactical as tactical
from duel_aim_response_eval import schedule
from duel_pursuit import write_checkpoint
from duel_tactical_ablation import _paired_effect


BASELINE_PATH = Path("work/ppo/tactical-cover-confirm-20261126-225636/live/selected-policy.json")
BASELINE_EXPECTED = {
    "explore": False, "seed": 1, "choices": [None] * 7, "aim_mode": "direct",
    "aim_choices": [None] * 7, "lateral_first": True, "cover_confirm_frames": 3,
}


def _hash(path: Path) -> dict:
    path = path.resolve()
    with path.open("rb") as stream:
        return {"path": str(path), "sha256": file_digest(stream, "sha256").hexdigest()}


def _recovery_events(rows: list[dict]) -> dict:
    statuses: Counter = Counter()
    windows: Counter = Counter()
    gaps = []
    reasons: Counter = Counter()
    bases: Counter = Counter()
    starts_with_bearing = 0
    events = 0
    for row in rows:
        for decision in row["decisions"]:
            event = decision.get("target_recovery")
            if event is None:
                continue
            events += 1
            status = str(event.get("status", "missing"))
            statuses[status] += 1
            if isinstance(event.get("window_ms"), (int, float)):
                windows[str(event["window_ms"])] += 1
            gap = event.get("gap_seconds")
            if isinstance(gap, (int, float)) and math.isfinite(gap):
                gaps.append(float(gap))
            if decision.get("reason"):
                reasons[str(decision["reason"])] += 1
            basis = decision.get("aim_point", {}).get("basis")
            if basis:
                bases[str(basis)] += 1
            if status == "started" and basis == "last_observed_bearing":
                starts_with_bearing += 1
    return {
        "events": events, "statuses": dict(sorted(statuses.items())),
        "windows_ms": dict(sorted(windows.items())),
        "mean_reported_gap_seconds": statistics.mean(gaps) if gaps else None,
        "movement_reasons": dict(sorted(reasons.items())),
        "aim_bases": dict(sorted(bases.items())),
        "started_using_last_observed_bearing": starts_with_bearing,
    }


def _enrich(row: dict, arm: str, repeat: int, scenario: str, selected: dict) -> dict:
    if row["shots"] != 0 or row["outcome"] != "timeout":
        raise RuntimeError("Each comparison round must complete with zero shots")
    row.update(
        phase=arm, arm=arm, repeat=repeat, scenario=scenario, policy=selected,
        visible_fraction=row["visible"] / row["samples"] if row["samples"] else 0.0,
        aim_fraction=row["on_target"] / row["samples"] if row["samples"] else 0.0,
        aim_when_visible=row["on_target"] / row["visible"] if row["visible"] else None,
        first_sight_or_timeout_s=(row["elapsed_s"] if row["first_sight_s"] is None
                                  else row["first_sight_s"]),
        first_confirmed_reacquisition_gap_s=(row["reacquired_s"][0] if row["reacquired_s"] else None),
    )
    return row


def _validate_recovery(rows: list[dict], arm: str, recovery_ms: int) -> dict:
    trace = _recovery_events(rows)
    if arm == "baseline":
        if trace["events"]:
            raise RuntimeError("Baseline unexpectedly reported target-recovery events")
    else:
        if trace["statuses"].get("started", 0) == 0:
            raise RuntimeError("Treatment never entered target recovery")
        if trace["started_using_last_observed_bearing"] == 0:
            raise RuntimeError("Recovery start lacked last-observed-bearing aim evidence")
        if set(trace["windows_ms"]) != {str(recovery_ms)}:
            raise RuntimeError("Treatment recovery trace did not match configured window")
        if not trace["movement_reasons"]:
            raise RuntimeError("Treatment recovery trace lacked movement reason evidence")
    return trace


def _continuation_frames(rows: list[dict], arm: str, *, validate: bool = True) -> dict:
    per_round = []
    total = 0
    for row in rows:
        count = row.get("detector_continuation_frames")
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise RuntimeError("Rust round report is missing detector_continuation_frames")
        per_round.append({"scenario": row["scenario"], "repeat": row["repeat"], "frames": count})
        total += count
    if validate and arm == "baseline" and total:
        raise RuntimeError("Baseline unexpectedly used detector continuation frames")
    if validate and arm == "continuation" and total == 0:
        raise RuntimeError("Treatment never exercised detector continuation")
    return {"frames": total, "rounds_with_continuation": sum(item["frames"] > 0 for item in per_round),
            "rounds": len(per_round), "per_round": per_round}


def run(args: argparse.Namespace) -> dict:
    baseline_path = args.baseline_policy.resolve()
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if baseline != BASELINE_EXPECTED:
        raise ValueError(f"Baseline policy differs from the preserved cover-confirm checkpoint: {baseline_path}")
    if not args.heldout or len(set(args.heldout)) != len(args.heldout):
        raise ValueError("Provide unique held-out starts")
    for path in (args.runtime, args.model, args.ort_dll, args.server_log):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.expect_cover_head = True

    recovery_mode = args.recovery_ms is not None
    if recovery_mode:
        treatment = {**baseline, "recent_loss_recovery_ms": args.recovery_ms}
        if args.keep_motion:
            treatment["recovery_keep_motion"] = True
        arms = [("baseline", None), ("recovery", args.recovery_ms)]
        treatment_arm = "recovery"
        policy_name = "recovery-policy.json"
    else:
        treatment = {**baseline, "detector_continuation_floor": args.detector_floor}
        arms = [("baseline", None), ("continuation", args.detector_floor)]
        treatment_arm = "continuation"
        policy_name = "continuation-policy.json"
    expected_per_arm = len(args.heldout) * args.repeats
    setup = {
        "heldout": args.heldout, "repeats": args.repeats, "seed": args.seed,
        **({"recovery_ms": args.recovery_ms} if recovery_mode else
           {"detector_continuation_floor": args.detector_floor}),
        "port": args.port, "window": args.window,
        "pid": args.pid, "confidence": args.confidence,
        "server_log": str(args.server_log.resolve()),
        "assets": {key: _hash(path) for key, path in (
            ("runtime", args.runtime), ("model", args.model), ("ort_dll", args.ort_dll),
            ("baseline_policy", baseline_path),
        )},
        "baseline_policy": baseline, "treatment_policy": treatment,
        "capture_size": [2560, 1440], "input_size": [2560, 1440],
        "fire": False, "movement": True,
    }
    args.output.mkdir(parents=True, exist_ok=args.resume)
    setup_path = args.output / "setup.json"
    if setup_path.exists() and json.loads(setup_path.read_text(encoding="utf-8")) != setup:
        raise RuntimeError("Resume requires the same server, starts, settings, assets, and policies")
    write_checkpoint(setup_path, setup)
    write_checkpoint(args.output / "fallback.json", baseline)
    write_checkpoint(args.output / policy_name, treatment)

    journal = args.output / "rounds.jsonl"
    rows = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()] if journal.exists() else []
    keys = {(r["arm"], r["repeat"], r["scenario"]): r["policy"] for r in rows}
    rounds = {r["round"] for r in rows}
    if len(keys) != len(rows) or len(rounds) != len(rows):
        raise RuntimeError("Duplicate keys or server rounds in saved journal")

    def execute(runtime, bridge, log, repeat, scenario, arm, value):
        key = (arm, repeat, scenario)
        policy = baseline if arm == "baseline" else treatment
        if key in keys:
            if keys[key] != policy:
                raise RuntimeError(f"Resume changed policy for {key}")
            return
        row = tactical.play(runtime, bridge, scenario, policy)
        if row["round"] in rounds:
            raise RuntimeError("Resume requires the original server")
        row = _enrich(row, arm, repeat, scenario, policy)
        rows.append(row)
        print(json.dumps(row, allow_nan=False), file=log)
        log.flush()
        keys[key] = policy
        rounds.add(row["round"])
        print(json.dumps({name: row[name] for name in (
            "arm", "repeat", "scenario", "round", "visible", "on_target",
            "first_sight_s", "first_confirmed_reacquisition_gap_s",
            "detector_continuation_frames", "shots",
        )}, allow_nan=False), flush=True)

    schedule_rows = schedule(args.heldout, arms, args.repeats, args.seed, phase="heldout")
    args.adapter = 0
    args.capture = "input"
    args.gpu_frames = True
    args.learn_fire = False
    args.no_input_delays = True
    args.aim_pursuit = None
    args.min_width = 0.008
    args.horizontal_gate = 0.24
    args.vertical_gate = 0.28
    args.mouse_yaw = args.mouse_pitch = 0.01276
    args.focal = 2 / 3
    with (tactical.open_game(args), tactical.DuelBridge(port=args.port) as bridge,
          journal.open("a", encoding="utf-8", buffering=1) as log):
        bridge.ping()
        with tactical.runtime_for(args, "tactical") as runtime:
            for _, repeat, scenario, arm, value in schedule_rows:
                execute(runtime, bridge, log, repeat, scenario, arm, value)

    if len(rows) != expected_per_arm * 2 or any(sum(r["arm"] == arm for r in rows) != expected_per_arm
                                                 for arm, _ in arms):
        raise RuntimeError("Paired held-out evaluation is incomplete")
    traces = ({arm: _validate_recovery([r for r in rows if r["arm"] == arm], arm, args.recovery_ms)
               for arm, _ in arms} if recovery_mode else {})
    continuation = {arm: _continuation_frames([r for r in rows if r["arm"] == arm], arm)
                    for arm, _ in arms} if not recovery_mode else {}
    audit = tactical.verify_server(args.server_log, rows)
    if audit.get("physical_shots") != 0:
        raise RuntimeError("Server audit detected physical shots")

    effects = [_paired_effect(rows, "baseline", treatment_arm, metric) for metric in (
        "first_sight_or_timeout_s", "first_confirmed_reacquisition_gap_s", "aim_fraction",
        "visible_fraction", "aim_when_visible",
    )]
    by_scenario = []
    for scenario in args.heldout:
        for arm, _ in arms:
            selected = [r for r in rows if r["scenario"] == scenario and r["arm"] == arm]
            by_scenario.append({
                "scenario": scenario, "arm": arm, "rounds": len(selected),
                "first_sight_seconds": [r["first_sight_s"] for r in selected],
                "first_confirmed_reacquisition_gaps_seconds": [r["first_confirmed_reacquisition_gap_s"] for r in selected],
                "rounds_without_confirmed_reacquisition": sum(not r["reacquired_s"] for r in selected),
                "visible_fraction": statistics.mean(r["visible_fraction"] for r in selected),
                "aim_fraction": statistics.mean(r["aim_fraction"] for r in selected),
                "aim_when_visible": statistics.mean(r["aim_when_visible"] for r in selected
                                                     if r["aim_when_visible"] is not None)
                    if any(r["aim_when_visible"] is not None for r in selected) else None,
                "target_recovery": _recovery_events(selected),
                **({"detector_continuation": _continuation_frames(selected, arm, validate=False)}
                   if not recovery_mode else {}),
            })
    report = {
        "setup": setup, "rounds": len(rows), "paired_effects": effects,
        "by_arm": {arm: {
            "rounds": expected_per_arm,
            "first_sight_mean_seconds": statistics.mean(r["first_sight_s"] for r in rows
                                                        if r["arm"] == arm and r["first_sight_s"] is not None)
                if any(r["arm"] == arm and r["first_sight_s"] is not None for r in rows) else None,
            "first_sight_missing_rounds": sum(r["arm"] == arm and r["first_sight_s"] is None for r in rows),
            "confirmed_reacquisition_gaps_seconds": [gap for r in rows if r["arm"] == arm
                                                      for gap in r["reacquired_s"]],
            "rounds_with_confirmed_reacquisition": sum(r["arm"] == arm and bool(r["reacquired_s"])
                                                        for r in rows),
            "rounds_without_confirmed_reacquisition": sum(r["arm"] == arm and not r["reacquired_s"]
                                                           for r in rows),
            "visible_fraction": statistics.mean(r["visible_fraction"] for r in rows if r["arm"] == arm),
            "aim_fraction": statistics.mean(r["aim_fraction"] for r in rows if r["arm"] == arm),
            "aim_when_visible": statistics.mean(r["aim_when_visible"] for r in rows
                                                 if r["arm"] == arm and r["aim_when_visible"] is not None)
                if any(r["arm"] == arm and r["aim_when_visible"] is not None for r in rows) else None,
            "target_recovery": traces.get(arm, _recovery_events([r for r in rows if r["arm"] == arm])),
            **({"detector_continuation": continuation[arm]} if not recovery_mode else {}),
            "physical_shots": sum(r["shots"] for r in rows if r["arm"] == arm),
        } for arm, _ in arms},
        "by_scenario": by_scenario, "paired_deltas": effects,
        "server_audit": audit, "physical_shots": sum(r["shots"] for r in rows),
        "contract": {"capture_size": [2560, 1440], "input_size": [2560, 1440],
                     "fire_requests": 0,
                     "both_sides_move": audit.get("both_moving_rounds") == len(rows),
                     "both_moving_rounds": audit.get("both_moving_rounds", 0),
                     "total_rounds": len(rows)},
    }
    write_checkpoint(args.output / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for name in ("runtime", "model", "ort-dll", "server-log"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--baseline-policy", type=Path, default=BASELINE_PATH)
    parser.add_argument("--heldout", nargs="+", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--recovery-ms", type=int,
                        help="window selected from prior training traces; it is not fitted here")
    mode.add_argument("--detector-floor", type=float,
                      help="treatment continuation score floor, leaving base detector confidence unchanged")
    parser.add_argument("--keep-motion", action="store_true",
                        help="continue the last confirmed movement during a brief detector gap")
    for name in ("port", "window", "pid"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=97)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.repeats <= 0 or (args.recovery_ms is not None and args.recovery_ms <= 0):
        parser.error("repeats and recovery-ms must be positive")
    if args.detector_floor is not None and (
        not 0.0 < args.detector_floor < args.confidence <= 1.0 or args.keep_motion
    ):
        parser.error("detector-floor must be positive and below --confidence, and --keep-motion applies only to recovery")
    run(args)


if __name__ == "__main__":
    main()
