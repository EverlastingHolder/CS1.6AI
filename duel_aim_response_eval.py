"""Calibrate per-second visible-target aim response, then verify on held-out no-fire starts."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import random
import statistics

import duel_tactical as tactical
from duel_cover_eval import config as cover_config
from duel_pursuit import summarize, write_checkpoint
from duel_tactical_ablation import _paired_effect


TRAIN_PHASE = "train"
VALIDATION_PHASE = "validation"
CANDIDATE_RATES = (12.0, 24.0)
CANDIDATE_CONFIRM_FRAMES = (3, 5)
YAW_PENALTY_PER_TURN = 0.01


def policy(rate: float | None = None, *, cover_confirm_frames: int | None = None,
           experiment: str = "camera") -> dict:
    selected = cover_config(True)
    if experiment == "cover-confirm":
        selected["aim_mode"] = "direct"
    if rate is not None:
        selected["aim_response_hz"] = rate
    if cover_confirm_frames is not None:
        selected["cover_confirm_frames"] = cover_confirm_frames
    return selected


def _arms(experiment: str) -> list[tuple[str, float | int | None]]:
    if experiment == "cover-confirm":
        return [("baseline", None), *((f"confirm_{frames}_frames", frames)
                                      for frames in CANDIDATE_CONFIRM_FRAMES)]
    return [("baseline", None), ("aim_12_hz", 12.0), ("aim_24_hz", 24.0)]


def _policy_for(experiment: str, value: float | int | None) -> dict:
    return (policy(cover_confirm_frames=value, experiment=experiment)
            if experiment == "cover-confirm" else policy(rate=value))


def _value_field(experiment: str) -> str:
    return "cover_confirm_frames" if experiment == "cover-confirm" else "aim_response_hz"


def _is_cover_start(scenario: str) -> bool:
    return "cover" in scenario.lower()


def _cover_selection_score(rows: list[dict]) -> float:
    """Equal-weight aim hold on all starts and first-contact speed on cover starts."""
    aim_hold = sum(row["aim_fraction"] for row in rows) / len(rows)
    cover_rows = [row for row in rows if _is_cover_start(row["scenario"])]
    if not cover_rows:
        raise ValueError("cover-confirm requires at least one cover-only training start")
    # A timeout earns zero acquisition credit; contact earlier in the six-second
    # round earns proportionally more. The manifest and runtime use six seconds.
    acquisition = sum(
        max(0.0, 1.0 - row["first_sight_or_timeout_s"] / row["elapsed_s"])
        if row["first_sight_s"] is not None else 0.0
        for row in cover_rows
    ) / len(cover_rows)
    return 0.5 * aim_hold + 0.5 * acquisition


def _cover_trace_stats(rows: list[dict]) -> dict:
    statuses: Counter = Counter()
    movement_reasons: Counter = Counter()
    samples = 0
    for row in rows:
        for decision in row["decisions"]:
            confirmation = decision.get("cover_confirmation")
            if confirmation is not None:
                samples += 1
                statuses[confirmation.get("status", "missing")] += 1
            reason = decision.get("reason")
            if reason is not None:
                movement_reasons[str(reason)] += 1
    return {"gate_samples": samples, "gate_statuses": dict(sorted(statuses.items())),
            "movement_reasons": dict(sorted(movement_reasons.items()))}


def _precontact_strafe_reversals(row: dict) -> int:
    contact_at = row["first_sight_s"] if row["first_sight_s"] is not None else row["elapsed_s"]
    sides = [1 if decision["strafe"] > 0 else -1
             for decision in row["decisions"]
             if decision.get("time_s", 0.0) < contact_at and decision.get("strafe", 0) != 0]
    return sum(left != right for left, right in zip(sides, sides[1:]))


def _validate_cover_trace(rows: list[dict], required_frames: int) -> None:
    allowed = {"awaiting", "confirmed", "unconfirmed", "expired"}
    samples = 0
    for row in rows:
        for decision in row["decisions"]:
            confirmation = decision.get("cover_confirmation")
            if confirmation is None:
                continue
            samples += 1
            if confirmation.get("required_frames") != required_frames:
                raise RuntimeError("Cover confirmation trace differs from configured frame gate")
            if confirmation.get("status") not in allowed:
                raise RuntimeError("Unknown cover confirmation status")
            if not isinstance(confirmation.get("observed_frames"), int):
                raise RuntimeError("Cover confirmation trace is missing observed frame count")
    if not samples:
        raise RuntimeError(f"No cover-confirmation gate decisions were traced at {required_frames} frames")


def schedule(scenarios: list[str], arms: list[tuple[str, float | None]], repeats: int,
             seed: int, phase: str) -> list[tuple[str, int, str, str, float | int | None]]:
    rng = random.Random(seed)
    result = []
    original_indexes = {scenario: index for index, scenario in enumerate(scenarios)}
    for repeat in range(repeats):
        starts = list(scenarios)
        rng.shuffle(starts)
        for scenario in starts:
            offset = (repeat + original_indexes[scenario]) % len(arms)
            ordered_arms = arms[offset:] + arms[:offset]
            result.extend((phase, repeat, scenario, name, rate) for name, rate in ordered_arms)
    return result


def selection_score(row: dict) -> float:
    """Prioritize server-confirmed aim, with a deliberately small yaw-motion penalty."""
    aim_fraction = row["on_target"] / row["samples"]
    return aim_fraction - YAW_PENALTY_PER_TURN * row["observed_yaw_travel_degrees"] / 360.0


def _aim_command_stats(rows: list[dict]) -> dict:
    configured_rates = []
    correction_gains = []
    direct_corrections = 0
    for row in rows:
        for decision in row["decisions"]:
            aim_point = decision.get("aim_point", {})
            if aim_point.get("basis") == "screen_normalized":
                direct_corrections += 1
                if isinstance(aim_point.get("response_hz"), (int, float)):
                    configured_rates.append(float(aim_point["response_hz"]))
                if isinstance(aim_point.get("correction_gain"), (int, float)):
                    correction_gains.append(float(aim_point["correction_gain"]))
    return {
        "direct_visible_correction_decisions": direct_corrections,
        "reported_aim_response_hz": dict(sorted(Counter(configured_rates).items())),
        "mean_reported_correction_gain": (
            sum(correction_gains) / len(correction_gains) if correction_gains else None
        ),
    }


def _validate_response_trace(rows: list[dict], rate: float) -> None:
    stats = _aim_command_stats(rows)
    if stats["direct_visible_correction_decisions"] == 0:
        raise RuntimeError(f"No visible-target aim decisions were traced at {rate:g} Hz")
    if set(stats["reported_aim_response_hz"]) != {rate}:
        raise RuntimeError(f"Aim response trace does not match configured {rate:g} Hz")
    gains = [
        decision["aim_point"]["correction_gain"]
        for row in rows for decision in row["decisions"]
        if decision.get("aim_point", {}).get("basis") == "screen_normalized"
        and isinstance(decision.get("aim_point", {}).get("correction_gain"), (int, float))
    ]
    if not gains or not all(0.0 <= gain <= 1.0 for gain in gains) or not any(gain > 0 for gain in gains):
        raise RuntimeError(f"Aim correction trace has no positive effective response at {rate:g} Hz")


def summarize_phase(rows: list[dict]) -> dict:
    value = summarize(rows)
    visible = sum(row["visible"] for row in rows)
    on_target = sum(row["on_target"] for row in rows)
    reversal_count = sum(row.get("observed_visible_yaw_reversals", 0) for row in rows)
    value.update({
        "aimed_samples": on_target,
        "visible_samples": visible,
        "camera_yaw_travel_degrees": sum(
            row["observed_yaw_travel_degrees"] for row in rows
        ),
        "mean_camera_yaw_travel_degrees_per_round": (
            sum(row["observed_yaw_travel_degrees"] for row in rows) / len(rows) if rows else None
        ),
        "visible_camera_yaw_travel_degrees": sum(
            row.get("observed_visible_yaw_travel_degrees", 0.0) for row in rows
        ),
        "visible_yaw_reversals": reversal_count,
        "visible_yaw_reversals_per_100_visible_samples": (
            100.0 * reversal_count / visible if visible else None
        ),
        "head_aligned_samples": (
            sum(row["on_head"] for row in rows) if all(row.get("on_head") is not None for row in rows)
            else None
        ),
        "mouse_interval_median_ms_per_round": [row.get("mouse_interval_median_ms") for row in rows],
        "requested_turn_median_degrees_per_round": [
            row.get("requested_turn_median_degrees") for row in rows
        ],
        "mean_requested_turn_median_degrees": (
            statistics.mean(row["requested_turn_median_degrees"] for row in rows
                            if row.get("requested_turn_median_degrees") is not None)
            if any(row.get("requested_turn_median_degrees") is not None for row in rows) else None
        ),
        **_aim_command_stats(rows),
    })
    return value


def _scoped_rows(rows: list[dict], phase: str, arm: str) -> list[dict]:
    return [row for row in rows if row["phase"] == phase and row["arm"] == arm]


def run(args: argparse.Namespace) -> dict:
    experiment = getattr(args, "experiment", "camera")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    configuration = manifest.get("configuration", {})
    train_starts = configuration.get("train_scenarios", [])
    validation_starts = configuration.get("test_scenarios", [])
    if (configuration.get("width"), configuration.get("height")) != (2560, 1440):
        raise ValueError("The cover dataset must use native 2560x1440 frames")
    if (not args.scenarios or not args.heldout or len(set(args.scenarios)) != len(args.scenarios)
            or len(set(args.heldout)) != len(args.heldout)):
        raise ValueError("Provide unique training starts and unique held-out starts")
    if set(args.scenarios) & set(args.heldout):
        raise ValueError("Training and held-out starts must be disjoint")
    if experiment == "cover-confirm" and (
            not any(_is_cover_start(name) for name in args.scenarios)
            or not any(_is_cover_start(name) for name in args.heldout)):
        raise ValueError("cover-confirm requires cover-only starts in train and held-out splits")
    if not set(args.scenarios) <= set(train_starts) or not set(args.heldout) <= set(validation_starts):
        raise ValueError("Training starts must come from the train split and held-out starts from test")
    for name in args.heldout:
        if manifest.get("scenarios", {}).get(name, {}).get("shots") != 0:
            raise ValueError(f"Held-out dataset round {name} is incomplete or contains shots")

    args.output.mkdir(parents=True, exist_ok=args.resume)
    assets = {}
    for name in ("runtime", "model", "ort_dll", "manifest"):
        path = getattr(args, name).resolve()
        with path.open("rb") as source:
            assets[name] = {"file": str(path), "sha256": file_digest(source, "sha256").hexdigest()}
    arms = _arms(experiment)
    train_schedule = schedule(args.scenarios, arms, repeats=1, seed=args.seed, phase=TRAIN_PHASE)
    setup = {
        "training_starts": args.scenarios,
        "heldout_starts": args.heldout,
        "training_repeats": 1,
        "validation_repeats": args.repeats,
        "candidate_rates_hz": list(CANDIDATE_RATES),
        "selection": {
            "reward": "aim_fraction - 0.01 * camera_yaw_travel_degrees / 360",
            "fit_split_only": True,
        },
        "seed": args.seed,
        "port": args.port,
        "server_log": str(args.server_log.resolve()),
        "confidence": args.confidence,
        "window": args.window,
        "pid": args.pid,
        "assets": assets,
    }
    if experiment == "cover-confirm":
        setup["experiment"] = experiment
        setup["candidate_rates_hz"] = None
        setup["candidate_cover_confirm_frames"] = list(CANDIDATE_CONFIRM_FRAMES)
        setup["selection"] = {
            "reward": "0.5 * mean_aim_fraction_all_starts + 0.5 * mean_cover_acquisition_score",
            "cover_acquisition_score": "mean(1 - first_sight_seconds / elapsed_seconds); timeout=0",
            "cover_start_rule": "scenario name contains 'cover'",
            "fit_split_only": True,
        }
    write_checkpoint(args.output / "fallback.json", _policy_for(experiment, None))
    setup_file = args.output / "setup.json"
    if setup_file.exists() and json.loads(setup_file.read_text(encoding="utf-8")) != setup:
        raise ValueError("Resume requires the same game client, scenarios, rates, settings and asset hashes")
    write_checkpoint(setup_file, setup)
    log_path = args.output / "rounds.jsonl"
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()] if log_path.exists() else []
    keys = {(row["phase"], row["repeat"], row["scenario"], row["arm"]) for row in rows}
    round_ids = {row["round"] for row in rows}
    if len(keys) != len(rows) or len(round_ids) != len(rows):
        raise RuntimeError("Duplicate experiments or server rounds in the journal")

    def execute(runtime, bridge, log, phase: str, repeat: int, scenario: str, arm: str,
                rate: float | int | None, selected_policy: dict) -> None:
        key = (phase, repeat, scenario, arm)
        if key in keys:
            old = next(row for row in rows if (
                row["phase"], row["repeat"], row["scenario"], row["arm"]
            ) == key)
            if old["policy"] != selected_policy:
                raise RuntimeError(f"Resume changed the policy for {key}")
            return
        row = tactical.play(runtime, bridge, scenario, selected_policy)
        if row["round"] in round_ids:
            raise RuntimeError("Resume requires the same original local server")
        if row["shots"] != 0 or row["outcome"] != "timeout":
            raise RuntimeError("The calibration requires a complete six-second zero-shot round")
        row.update(
            phase=phase,
            repeat=repeat,
            scenario=scenario,
            arm=arm,
            **{_value_field(experiment): rate},
            policy=selected_policy,
            visible_fraction=row["visible"] / row["samples"] if row["samples"] else 0.0,
            aim_fraction=row["on_target"] / row["samples"] if row["samples"] else 0.0,
            aim_when_visible=row["on_target"] / row["visible"] if row["visible"] else None,
            first_sight_or_timeout_s=(row["elapsed_s"] if row["first_sight_s"] is None
                                      else row["first_sight_s"]),
            selection_score=(selection_score(row) if experiment == "camera" else None),
        )
        row["first_sight_or_timeout_s"] = (
            row["elapsed_s"] if row["first_sight_s"] is None else row["first_sight_s"])
        if experiment == "cover-confirm":
            row["cover_acquisition_score"] = (
                max(0.0, 1.0 - row["first_sight_or_timeout_s"] / row["elapsed_s"])
                if row["first_sight_s"] is not None else 0.0)
        print(json.dumps(row, allow_nan=False), file=log)
        log.flush()
        rows.append(row)
        keys.add(key)
        round_ids.add(row["round"])
        print(json.dumps({name: row[name] for name in (
            "phase", "repeat", "scenario", "round", _value_field(experiment), "visible",
            "on_target", "first_sight_s", "observed_yaw_travel_degrees",
            "observed_visible_yaw_reversals", "frames",
        )}, allow_nan=False), flush=True)

    # Train candidates on the same starts. Rotating arm order balances the
    # position in each scenario block without using held-out outcomes.
    with (tactical.open_game(args), tactical.DuelBridge(port=args.port) as bridge,
          log_path.open("a", encoding="utf-8", buffering=1) as log):
        bridge.ping()
        with tactical.runtime_for(args, "tactical") as runtime:
            for phase, repeat, scenario, arm, rate in train_schedule:
                execute(runtime, bridge, log, phase, repeat, scenario, arm, rate,
                        _policy_for(experiment, rate))

            train_rows = [row for row in rows if row["phase"] == TRAIN_PHASE]
            if len(train_rows) != len(args.scenarios) * len(arms) or any(
                len(_scoped_rows(rows, TRAIN_PHASE, arm)) != len(args.scenarios)
                for arm, _ in arms
            ):
                raise RuntimeError("Training comparison is incomplete")
            if experiment == "camera":
                candidate_names = [f"aim_{int(rate)}_hz" for rate in CANDIDATE_RATES]
                value_by_name = dict(zip(candidate_names, CANDIDATE_RATES))
                for rate in CANDIDATE_RATES:
                    _validate_response_trace(
                        _scoped_rows(rows, TRAIN_PHASE, f"aim_{int(rate)}_hz"), rate
                    )
                score_means = {
                    name: sum(row["selection_score"] for row in _scoped_rows(rows, TRAIN_PHASE, name))
                    / len(args.scenarios)
                    for name, _ in arms
                }
                training_summary = {
                    name: summarize_phase(_scoped_rows(rows, TRAIN_PHASE, name))
                    for name, _ in arms
                }
                selected_name = max(candidate_names, key=lambda name: score_means[name])
                selected_value = value_by_name[selected_name]
                fit_selection = {
                    "rule": setup["selection"],
                    "training_mean_score": score_means,
                    "selected": selected_name,
                    "selected_aim_response_hz": selected_value,
                    "baseline_scored_better_on_training": score_means["baseline"] > score_means[selected_name],
                }
            else:
                candidate_names = [f"confirm_{frames}_frames" for frames in CANDIDATE_CONFIRM_FRAMES]
                value_by_name = dict(zip(candidate_names, CANDIDATE_CONFIRM_FRAMES))
                training_summary = {
                    name: {**summarize_phase(_scoped_rows(rows, TRAIN_PHASE, name)),
                           "cover_confirmation": _cover_trace_stats(
                               _scoped_rows(rows, TRAIN_PHASE, name))}
                    for name, _ in arms
                }
                for frames in CANDIDATE_CONFIRM_FRAMES:
                    _validate_cover_trace(
                        _scoped_rows(rows, TRAIN_PHASE, f"confirm_{frames}_frames"), frames
                    )
                score_means = {
                    name: _cover_selection_score(_scoped_rows(rows, TRAIN_PHASE, name))
                    for name, _ in arms
                }
                selected_name = max(candidate_names, key=lambda name: score_means[name])
                selected_value = value_by_name[selected_name]
                fit_selection = {
                    "rule": setup["selection"],
                    "training_mean_score": score_means,
                    "selected": selected_name,
                    "selected_cover_confirm_frames": selected_value,
                    "baseline_scored_better_on_training": score_means["baseline"] > score_means[selected_name],
                    "candidate_effects_vs_baseline": [
                        _paired_effect(
                            [{**row, "phase": row["arm"]} for row in train_rows],
                            "baseline", name, "aim_fraction",
                        ) for name in candidate_names
                    ],
                }
            baseline_scored_better = fit_selection["baseline_scored_better_on_training"]
            selected_policy = _policy_for(experiment, selected_value)
            write_checkpoint(args.output / "selected-policy.json", selected_policy)
            fit = {
                **fit_selection,
                "heldout_compares_baseline_with_best_alternative": True,
                **({"candidate_effects_vs_baseline": [
                    _paired_effect(
                        [{**row, "phase": row["arm"]} for row in train_rows],
                        "baseline", f"aim_{int(rate)}_hz", "aim_fraction",
                    )
                    for rate in CANDIDATE_RATES
                ]} if experiment == "camera" else {}),
            }
            write_checkpoint(args.output / "training-selection.json", {
                "phases": training_summary,
                "selection": fit,
            })

            # Only now expose the chosen rate to the disjoint, repeated held-out split.
            validation_arms = [("baseline", None), ("selected", selected_value)]
            validation_schedule = schedule(
                args.heldout, validation_arms, repeats=args.repeats, seed=args.seed + 97,
                phase=VALIDATION_PHASE)
            for _, repeat, scenario, arm, rate in validation_schedule:
                execute(runtime, bridge, log, VALIDATION_PHASE, repeat, scenario, arm, rate,
                        _policy_for(experiment, rate))

    validation_rows = [row for row in rows if row["phase"] == VALIDATION_PHASE]
    expected = len(args.heldout) * args.repeats * 2
    if (len(validation_rows) != expected
            or any(len(_scoped_rows(rows, VALIDATION_PHASE, arm)) != len(args.heldout) * args.repeats
                   for arm in ("baseline", "selected"))):
        raise RuntimeError(f"Expected {expected} held-out rounds, found {len(validation_rows)}")

    selected_label = selected_name
    phases = {
        "baseline": summarize_phase(_scoped_rows(rows, VALIDATION_PHASE, "baseline")),
        selected_label: summarize_phase(_scoped_rows(rows, VALIDATION_PHASE, "selected")),
    }
    if experiment == "cover-confirm":
        phases = {
            "baseline": {
                **phases["baseline"],
                "cover_confirmation": _cover_trace_stats(
                    _scoped_rows(rows, VALIDATION_PHASE, "baseline")),
            },
            selected_label: {
                **phases[selected_label],
                "cover_confirmation": _cover_trace_stats(
                    _scoped_rows(rows, VALIDATION_PHASE, "selected")),
            },
        }
    if experiment == "camera":
        _validate_response_trace(_scoped_rows(rows, VALIDATION_PHASE, "selected"), selected_value)
    else:
        _validate_cover_trace(_scoped_rows(rows, VALIDATION_PHASE, "selected"), selected_value)
    per_scenario = []
    for scenario in args.heldout:
        for arm, name in (("baseline", "baseline"), ("selected", selected_label)):
            selected = [row for row in _scoped_rows(rows, VALIDATION_PHASE, arm)
                        if row["scenario"] == scenario]
            per_scenario.append({
                "scenario": scenario,
                "phase": name,
                "rounds": len(selected),
                "first_contact_seconds": [row["first_sight_or_timeout_s"] for row in selected],
                "visible_fraction": sum(row["visible"] for row in selected)
                    / sum(row["samples"] for row in selected),
                "aim_fraction": sum(row["on_target"] for row in selected)
                    / sum(row["samples"] for row in selected),
                "aimed_samples": sum(row["on_target"] for row in selected),
                "camera_yaw_travel_degrees": [row["observed_yaw_travel_degrees"] for row in selected],
                "visible_camera_yaw_travel_degrees": [
                    row.get("observed_visible_yaw_travel_degrees", 0.0) for row in selected
                ],
                "visible_yaw_reversals": [
                    row.get("observed_visible_yaw_reversals", 0) for row in selected
                ],
                "mouse_interval_median_ms": [row.get("mouse_interval_median_ms") for row in selected],
                "requested_turn_median_degrees": [
                    row.get("requested_turn_median_degrees") for row in selected
                ],
                "head_aligned_samples": (
                    sum(row["on_head"] for row in selected)
                    if all(row.get("on_head") is not None for row in selected) else None
                ),
                "reacquisition_gaps_seconds": [gap for row in selected for gap in row["reacquired_s"]],
                "physical_shots": sum(row["shots"] for row in selected),
            })

    paired_rows = [{**row, "phase": row["arm"]} for row in validation_rows]
    effects = [
        _paired_effect(
            paired_rows,
            "baseline", "selected", metric,
        )
        for metric in ("aim_fraction", "visible_fraction", "first_sight_or_timeout_s",
                       "observed_yaw_travel_degrees", "observed_visible_yaw_travel_degrees",
                       "observed_visible_yaw_reversals")
    ]
    cover_only_rows = [row for row in validation_rows if _is_cover_start(row["scenario"])]
    cover_only_outcomes = {}
    for arm in ("baseline", "selected"):
        selected_cover = [row for row in cover_only_rows if row["arm"] == arm]
        cover_only_outcomes[arm] = {
            "rounds": len(selected_cover),
            "contact_rounds": sum(row["first_sight_s"] is not None for row in selected_cover),
            "no_contact_rounds": sum(row["first_sight_s"] is None for row in selected_cover),
            "contact_or_timeout_seconds": [row["first_sight_or_timeout_s"] for row in selected_cover],
            "visible_yaw_reversals": [
                row.get("observed_visible_yaw_reversals", 0) for row in selected_cover
            ],
            "precontact_strafe_reversals": [
                _precontact_strafe_reversals(row) for row in selected_cover
            ],
        }
    report = {
        "setup": setup,
        "training_selection": fit,
        "validation_phases": phases,
        "validation_paired_effects": effects,
        "validation_by_scenario": per_scenario,
        **({"cover_only_heldout_outcomes": cover_only_outcomes} if experiment == "cover-confirm" else {}),
        "validation_rounds": validation_rows,
        "server_audit": tactical.verify_server(args.server_log, rows),
        "physical_shots": sum(row["shots"] for row in rows),
        "configuration_contract": {
            "capture_size": [2560, 1440],
            "input_size": [2560, 1440],
            "fire_requests": 0,
            "movement_and_cover_choice_unchanged": experiment == "camera",
            "aim_mode": "direct" if experiment == "cover-confirm" else "existing",
            "aim_response_changes_only_visible_target_correction_rate": experiment == "camera",
            "cover_confirm_frames_changes_only_cover_observation_gate": experiment == "cover-confirm",
        },
    }
    write_checkpoint(args.output / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for name in ("runtime", "model", "ort-dll", "server-log", "manifest"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--scenarios", nargs="+", required=True,
                        help="training scenarios from the dataset train split")
    parser.add_argument("--heldout", nargs="+", required=True,
                        help="distinct validation scenarios from the dataset test split")
    for name in ("port", "window", "pid"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--repeats", type=int, default=2,
                        help="paired held-out repeats for the unchanged and selected policies")
    parser.add_argument("--seed", type=int, default=97)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--experiment", choices=("camera", "cover-confirm"), default="camera",
                        help="camera response calibration (default) or cover confirmation frame gate")
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("repeats must be positive")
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
    run(args)


if __name__ == "__main__":
    main()
