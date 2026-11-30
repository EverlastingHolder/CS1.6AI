"""Learn and check short movement choices in native no-fire Counter-Strike duels."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import file_digest
import json
import math
from pathlib import Path
import random
import statistics

import duel_tactical as tactical
from duel_aim_response_eval import schedule
from duel_movement_pulse_fit import ACTION_NAMES, FEATURE_NAMES, INTERVAL_SECONDS, fit
from duel_pursuit import summarize, write_checkpoint
from duel_tactical_ablation import _paired_effect


PULSE_SECONDS = INTERVAL_SECONDS
REACTION_SECONDS = 0.15
OUTCOME_SECONDS = 0.45
RANDOM_PULSE = {"mode": "random", "seconds": PULSE_SECONDS}
ACTION_KEYS = ((True, 0), (False, -1), (False, 1), (False, 0))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def pin(path):
    with path.open("rb") as stream:
        return {"path": str(path.resolve()), "sha256": file_digest(stream, "sha256").hexdigest()}


def movement_outcomes(row):
    """Score every full random pulse on the same time window, even after context changes."""
    decisions = row["decisions"]
    observations = row["timed_observations"]
    outcomes = []
    dropped = Counter()
    pulses = [(i, event) for i, event in enumerate(decisions) if event.get("movement_pulse")]
    if not pulses:
        raise RuntimeError(f"Missing random pulse log in round {row['round']}")
    for number, (index, event) in enumerate(pulses):
        pulse = event["movement_pulse"]
        start = event["time_s"]
        action = pulse["action"]
        if (pulse["mode"] != "random" or pulse["seconds"] != PULSE_SECONDS
                or not pulse["applied"] or action not in range(len(ACTION_KEYS))):
            raise RuntimeError(f"Invalid random pulse in round {row['round']}")
        next_index = pulses[number + 1][0] if number + 1 < len(pulses) else len(decisions)
        if next_index < len(decisions) and decisions[next_index]["time_s"] - start < PULSE_SECONDS - 1e-5:
            raise RuntimeError(f"Overlapping random pulses in round {row['round']}")
        for current in decisions[index:next_index]:
            if (current["forward"], current["strafe"]) != ACTION_KEYS[action]:
                raise RuntimeError(f"Movement changed during random pulse in round {row['round']}")
        end = start + OUTCOME_SECONDS
        if end > observations[-1]["time_s"]:
            dropped["round_ended"] += 1
            continue
        after = [sample for sample in observations if start + REACTION_SECONDS <= sample["time_s"] <= end]
        before = next((sample for sample in reversed(observations) if sample["time_s"] <= start),
                      observations[0])
        if len(after) < 2:
            dropped["too_few_server_samples"] += 1
            continue
        visible = sum(sample["visible"] for sample in after) / len(after)
        aim = sum(sample["on_target"] for sample in after) / len(after)
        angular = sum(math.exp(-4 * sample["aim_screen_distance"]) for sample in after
                      if sample["visible"]) / len(after)
        distance = math.dist(before["xy"], after[-1]["xy"])
        stall = action != 3 and distance < 6
        outcomes.append({
            "scenario": row["scenario"], "round": row["round"], "start_s": start,
            "action": action, "ordinary_action": pulse["ordinary_action"],
            "ordinary_diagonal": pulse["ordinary_diagonal"], "features": pulse["features"],
            "samples": len(after), "visibility": visible, "aim_contact": aim, "alignment": angular,
            "displacement_units": distance, "stall": stall,
            "reward": 0.50 * aim + 0.30 * visible + 0.20 * angular - 0.12 * stall,
        })
    return outcomes, dropped


def score(rows):
    movements = [event["movement_pulse"] for row in rows for event in row["decisions"]
                 if event.get("movement_pulse")]
    tracks = [row["tracking"] for row in rows]
    return {
        **summarize(rows),
        "late_aim_fraction": sum(track["late_on_target"] for track in tracks)
        / sum(track["late_samples"] for track in tracks),
        "median_longest_aim_streak_s": statistics.median(
            track["longest_sampled_aim_streak_s"] for track in tracks),
        "movement_decisions": len(movements),
        "movement_overrides": sum(event["applied"] for event in movements),
        "applied_actions": dict(Counter(ACTION_NAMES[event["action"]] for event in movements if event["applied"])),
    }


def verify_learned_explanations(rows, setting):
    weights = setting["weights"]
    by_scenario = {}
    for row in rows:
        pulses = [event for event in row["decisions"] if event.get("movement_pulse")]
        if not pulses:
            raise RuntimeError(f"Missing learned movement decisions in round {row['round']}")
        for event in pulses:
            pulse = event["movement_pulse"]
            inputs = pulse["features"]
            values = [sum(x * w for x, w in zip(inputs, action_weights, strict=True))
                      for action_weights in weights]
            if any(not math.isclose(x, y, abs_tol=1e-8)
                   for x, y in zip(pulse["values"], values, strict=True)):
                raise RuntimeError(f"Logged movement estimates do not replay in round {row['round']}")
            if not pulse["applied"]:
                continue
            old, new = pulse["ordinary_action"], pulse["action"]
            gain = values[new] - values[old]
            if (pulse["ordinary_diagonal"] or values[new] != max(values)
                    or gain <= setting["minimum_gain"]
                    or (event["forward"], event["strafe"]) != ACTION_KEYS[new]):
                raise RuntimeError(f"Movement action does not match estimates in round {row['round']}")
            products = {name: x * (after - before) for name, x, before, after in zip(
                FEATURE_NAMES, inputs, weights[old], weights[new], strict=True)}
            if row["scenario"] not in by_scenario or gain > by_scenario[row["scenario"]]["gain"]:
                by_scenario[row["scenario"]] = {
                    "round": row["round"], "time_s": event["time_s"],
                    "ordinary_action": ACTION_NAMES[old], "chosen_action": ACTION_NAMES[new],
                    "input_features": dict(zip(FEATURE_NAMES, inputs, strict=True)),
                    "contributions_to_gain": products, "gain": gain, "reason": pulse["reason"],
                    "aim_point": event["aim_point"],
                }
    return by_scenario


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = read(args.baseline_policy)
    if (baseline.get("explore") is not False or baseline.get("aim_mode") != "direct"
            or any(x is not None and x != 0 for x in baseline.get("aim_choices", []))
            or "movement_pulse" in baseline):
        raise ValueError("Use a fixed direct-aim policy as the comparison baseline")
    calibration = read(args.calibration)
    settings = {
        "training_starts": args.train, "heldout_starts": args.heldout,
        "train_repeats": args.train_repeats, "heldout_repeats": args.heldout_repeats,
        "seed": args.seed, "window": args.window, "pid": args.pid, "port": args.port,
        "adapter": args.adapter, "width": 2560, "height": 1440,
        "timing": {"pulse_s": PULSE_SECONDS, "reaction_s": REACTION_SECONDS, "stop_s": OUTCOME_SECONDS},
        "assets": {key: pin(getattr(args, key)) for key in (
            "runtime", "model", "ort_dll", "baseline_policy", "calibration",
        )},
        "server_log": str(args.server_log.resolve()),
    }
    setup = args.output / "setup.json"
    if setup.is_file() and read(setup) != settings:
        raise RuntimeError("Comparison settings changed. Choose a new output directory.")
    write_checkpoint(setup, settings)
    write_checkpoint(args.output / "fallback.json", baseline)
    journal = args.output / "rounds.jsonl"
    rows = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()] if journal.is_file() else []
    keys = {(row["scenario"], row["repeat"], row["phase"]) for row in rows}
    ids = {row["round"] for row in rows}
    if len(keys) != len(rows) or len(ids) != len(rows):
        raise RuntimeError("Duplicate rounds in the journal")
    args.confidence, args.min_width = 0.25, 0.008
    args.horizontal_gate, args.vertical_gate, args.focal = 0.24, 0.28, 2 / 3
    args.mouse_yaw, args.mouse_pitch = calibration["mouse_yaw"], calibration["mouse_pitch"]
    args.gpu_frames, args.learn_fire, args.no_input_delays = True, False, True
    args.capture, args.aim_pursuit, args.expect_cover_head = "input", None, True

    with (tactical.open_game(args), tactical.DuelBridge(port=args.port) as bridge,
          tactical.runtime_for(args, "tactical") as runtime, journal.open("a", encoding="utf-8") as log):
        bridge.ping()

        def play(start, repeat, phase, policy):
            key = (start, repeat, phase)
            if key in keys:
                return
            row = tactical.play(
                runtime, bridge, start, policy, track_after_contact=True,
                include_timed_observations=phase == "train",
            )
            if row["round"] in ids:
                raise RuntimeError("Resume requires the original server process")
            if (row["observed_yaw_travel_degrees"] == 0 and row["mouse_commands"] > 40
                    and any(abs(d["mouse_x"]) >= 10 for d in row["decisions"])):
                raise RuntimeError(f"Mouse input not verified in round {row['round']}")
            row.update(phase=phase, repeat=repeat, aim_fraction=row["on_target"] / row["samples"],
                       visible_fraction=row["visible"] / row["samples"],
                       late_aim_fraction=row["tracking"]["late_on_target"] / row["tracking"]["late_samples"])
            if phase == "train":
                movement_outcomes(row)
            if phase == "baseline" and any(event.get("movement_pulse") for event in row["decisions"]):
                raise RuntimeError("Baseline used fixed movement")
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            rows.append(row)
            ids.add(row["round"])
            keys.add(key)
            print(json.dumps({field: row[field] for field in (
                "phase", "repeat", "scenario", "round", "visible", "on_target",
            )}), flush=True)

        rng = random.Random(args.seed)
        for _, repeat, start, _, _ in schedule(args.train, [("train", None)], args.train_repeats, args.seed, "train"):
            training_policy = {**baseline, "seed": rng.randrange(1, 2**32), "movement_pulse": RANDOM_PULSE}
            play(start, repeat, "train", training_policy)

        transitions = []
        excluded = Counter()
        exploration = [row for row in rows if row["phase"] == "train"]
        for row in exploration:
            measured, dropped = movement_outcomes(row)
            transitions.extend(measured)
            excluded.update(dropped)
        setting, details = fit(transitions)
        learned = {**baseline, "movement_pulse": setting}
        write_checkpoint(args.output / "learned.json", learned)
        write_checkpoint(args.output / "transitions.json", {
            "collected": len(transitions) + sum(excluded.values()), "measured": len(transitions),
            "excluded": dict(excluded), "windows": transitions,
        })
        write_checkpoint(args.output / "fit-report.json", details)
        print(json.dumps({"event": "fitted", "transitions": len(transitions), "excluded": dict(excluded),
                          "action_counts": dict(Counter(row["action"] for row in transitions))}), flush=True)
        policies = {"baseline": baseline, "learned": learned}
        for _, repeat, start, phase, _ in schedule(
            args.heldout, [(key, None) for key in policies], args.heldout_repeats, args.seed + 1, "heldout",
        ):
            play(start, repeat, phase, policies[phase])

    if len(rows) != len(args.train) * args.train_repeats + len(args.heldout) * args.heldout_repeats * 2:
        raise RuntimeError("Missing or extra round data")
    checked = [row for row in rows if row["phase"] in policies]
    learned_rows = [row for row in checked if row["phase"] == "learned"]
    result = {
        "setup": settings, "training": score(exploration),
        "arms": {arm: score([row for row in checked if row["phase"] == arm]) for arm in policies},
        "paired": [_paired_effect(checked, "baseline", "learned", metric) for metric in (
            "aim_fraction", "visible_fraction", "late_aim_fraction", "longest_hidden_s", "first_sight_s",
        )],
        "example_decisions": verify_learned_explanations(learned_rows, setting),
        "server_audit": tactical.verify_server(args.server_log, rows),
    }
    write_checkpoint(args.output / "report.json", result)
    print(json.dumps({key: result[key] for key in ("arms", "server_audit")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "runtime", "model", "ort-dll", "baseline-policy", "calibration", "server-log"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("window", "pid", "port"):
        parser.add_argument("--" + name, required=True, type=int)
    parser.add_argument("--adapter", default=0, type=int)
    parser.add_argument("--train", required=True, nargs="+")
    parser.add_argument("--heldout", required=True, nargs="+")
    parser.add_argument("--train-repeats", default=3, type=int)
    parser.add_argument("--heldout-repeats", default=2, type=int)
    parser.add_argument("--seed", default=923, type=int)
    args = parser.parse_args()
    if (min(args.train_repeats, args.heldout_repeats) < 1 or len(args.train) < 2
            or len(set(args.train + args.heldout)) != len(args.train) + len(args.heldout)):
        parser.error("Use distinct training and heldout starts and positive repeat counts")
    run(args)


if __name__ == "__main__":
    main()
