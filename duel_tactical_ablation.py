"""Factorial no-fire evaluation of tactical movement and aim modes."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import random

import duel_tactical as tactical
from duel_pursuit import write_checkpoint


CONTEXTS = tactical.CONTEXTS
STEP_CHOICES = [None, None, None, 2, None, None, None]
MIN_AIM_SUPPORT = 3
ARMS = (
    ("fallback_direct", "fallback", "direct"),
    ("fallback_lead", "fallback", "lead"),
    ("step_direct", "step", "direct"),
    ("step_lead", "step", "lead"),
)


def policy(choices, aim_mode, seed=1, aim_choices=None):
    """Build the current Rust tactical config while tolerating the old Python helper."""
    result = tactical.config(explore=False, seed=seed, choices=choices)
    result["aim_mode"] = aim_mode
    result["aim_choices"] = aim_choices if aim_choices is not None else [None] * len(CONTEXTS)
    return result


def _decision_evidence(row):
    decisions = {float(item["time_s"]): item for item in row["decisions"]}
    result = []
    for branch in row["evidence"]:
        method = decisions[branch["start_s"]]["aim_method"]
        if method in {"direct", "lead"}:
            result.append({**branch, "aim_method": method})
    return result


def fit_aim(exploration):
    rewards = defaultdict(list)
    for row in exploration:
        for branch in _decision_evidence(row):
            result = (0.60 * branch["on_target_fraction"] + 0.25 * branch["alignment_score"]
                      + 0.15 * branch["visible_fraction"])
            rewards[branch["context"], branch["aim_method"]].append(result)
    selected, details = [], []
    for index, name in enumerate(CONTEXTS):
        direct = rewards[index, "direct"]
        lead = rewards[index, "lead"]
        direct_mean = sum(direct) / len(direct) if direct else None
        lead_mean = sum(lead) / len(lead) if lead else None
        if len(direct) >= MIN_AIM_SUPPORT and len(lead) >= MIN_AIM_SUPPORT:
            # Direct is the deterministic tie break. Both arms are sampled at each
            # visible decision; unseen contexts will naturally retain this default.
            choice = int(lead_mean > direct_mean)
        else:
            choice = None
        selected.append(choice)
        details.append({"context": name, "selected": choice,
                        "direct": {"count": len(direct), "mean_reward": direct_mean},
                        "lead": {"count": len(lead), "mean_reward": lead_mean}})
    return selected, details


def _paired_effect(rows, left, right, metric):
    by_key = {(row["phase"], row["repeat"], row["scenario"]): row for row in rows}
    common = sorted({(repeat, scenario) for phase, repeat, scenario in by_key if phase == left}
                    & {(repeat, scenario) for phase, repeat, scenario in by_key if phase == right})
    comparisons = []
    for repeat, scenario in common:
        baseline = by_key[(left, repeat, scenario)][metric]
        treatment = by_key[(right, repeat, scenario)][metric]
        if baseline is not None and treatment is not None:
            comparisons.append({"repeat": repeat, "scenario": scenario, "delta": treatment - baseline})
    return {"from": left, "to": right, "metric": metric, "pairs": len(comparisons),
            "mean_delta": sum(item["delta"] for item in comparisons) / len(comparisons)
            if comparisons else None, "per_pair": comparisons}


def _hashes(args):
    result = {}
    for key in ("model", "runtime", "ort_dll"):
        path = getattr(args, key).resolve()
        with path.open("rb") as source:
            result[key] = {"path": str(path), "sha256": file_digest(source, "sha256").hexdigest()}
    return result


def _schedule(scenarios, repeats, seed):
    rng = random.Random(seed)
    schedule = []
    for repeat in range(repeats):
        starts = list(scenarios)
        rng.shuffle(starts)
        for scenario in starts:
            schedule.append((repeat, scenario))
    return schedule


def _check(args):
    """Validate the experiment contract without opening the game or starting inference."""
    if set(args.scenarios) & set(args.check) or len(set(args.scenarios + args.check)) != len(args.scenarios + args.check):
        raise ValueError("Training and held-out starts must be unique and disjoint")
    for path in (args.model, args.runtime, args.ort_dll, args.server_log):
        if not path.is_file():
            raise FileNotFoundError(path)
    base = policy([None] * len(CONTEXTS), "direct")
    step = policy(STEP_CHOICES, "lead")
    fitted = policy(STEP_CHOICES, "direct", aim_choices=[0] * len(CONTEXTS))
    if not (len(base["choices"]) == len(step["choices"]) == len(fitted["aim_choices"]) == len(CONTEXTS)):
        raise ValueError("Tactical policy context count does not match the client")
    print(json.dumps({"ready": True, "train_starts": len(args.scenarios),
                      "check_starts": len(args.check), "train_rounds": len(args.scenarios) * args.repeats,
                      "check_rounds": len(args.check) * args.check_repeats * 5,
                      "native_size": [2560, 1440], "fire": False}), flush=True)


def run(args):
    _check(args)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    write_checkpoint(args.output / "fallback.json", policy([None] * len(CONTEXTS), "direct"))
    setup = {"train_starts": args.scenarios, "check_starts": args.check,
             "repeats": args.repeats, "check_repeats": args.check_repeats,
             "seed": args.seed, "port": args.port, "confidence": args.confidence,
             "window": args.window, "pid": args.pid, "files": _hashes(args),
             "server_log": str(args.server_log.resolve()),
             "step_choices": STEP_CHOICES, "min_aim_support": MIN_AIM_SUPPORT}
    setup_path = args.output / "setup.json"
    if setup_path.exists() and json.loads(setup_path.read_text(encoding="utf-8")) != setup:
        raise RuntimeError("Resume requires the same server, starts, settings, EXE, and model hashes")
    write_checkpoint(setup_path, setup)
    journal = args.output / "rounds.jsonl"
    rows = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()] if journal.exists() else []
    recorded = {(row["phase"], row["repeat"], row["scenario"]): row["policy"] for row in rows}
    round_ids = {row["round"] for row in rows}
    if len(recorded) != len(rows) or len(round_ids) != len(rows):
        raise RuntimeError("Duplicate rounds in ablation journal")

    def execute(runtime, bridge, log, phase, repeat, scenario, chosen_policy):
        key = (phase, repeat, scenario)
        if key in recorded:
            if recorded[key] != chosen_policy:
                raise RuntimeError(f"Resume changed the policy for {key}")
            return
        row = tactical.play(runtime, bridge, scenario, chosen_policy)
        if row["round"] in round_ids:
            raise RuntimeError("Resume requires the original server")
        row["visible_fraction"] = row["visible"] / row["samples"] if row["samples"] else 0.0
        row["aim_fraction"] = row["on_target"] / row["samples"] if row["samples"] else 0.0
        row["aim_when_visible"] = row["on_target"] / row["visible"] if row["visible"] else None
        row.update(phase=phase, repeat=repeat, scenario=scenario, policy=chosen_policy)
        print(json.dumps(row, allow_nan=False), file=log)
        log.flush()
        rows.append(row)
        recorded[key] = chosen_policy
        round_ids.add(row["round"])
        print(json.dumps({"phase": phase, "repeat": repeat, "scenario": scenario,
                          "round": row["round"], "visible": row["visible"],
                          "on_target": row["on_target"], "decisions": len(row["decisions"])}), flush=True)

    with (tactical.open_game(args), tactical.DuelBridge(port=args.port) as bridge,
          journal.open("a", encoding="utf-8", buffering=1) as log):
        bridge.ping()
        with tactical.runtime_for(args, "tactical") as runtime:
            for repeat, scenario in _schedule(args.scenarios, args.repeats, args.seed):
                seed = random.Random(f"{args.seed}:{repeat}:{scenario}").randrange(1, 2**32)
                exploratory = policy(STEP_CHOICES, "explore", seed=seed)
                execute(runtime, bridge, log, "explore", repeat, scenario, exploratory)
            exploration = [row for row in rows if row["phase"] == "explore"]
            learned_aim, aim_fit = fit_aim(exploration)
            fitted_policy = policy(STEP_CHOICES, "direct", aim_choices=learned_aim)
            write_checkpoint(args.output / "learned-aim.json", fitted_policy)
            write_checkpoint(args.output / "aim-fit.json", {"contexts": aim_fit})
            check_order = _schedule(args.check, args.check_repeats, args.seed + 17)
            for repeat, scenario in check_order:
                arms = [(name, movement, mode, policy(
                    [None] * len(CONTEXTS) if movement == "fallback" else STEP_CHOICES,
                    mode)) for name, movement, mode in ARMS]
                arms.append(("step_fitted_aim", "step", "direct", fitted_policy))
                # Rotate each paired block so treatment order does not track round order.
                offset = (repeat + args.check.index(scenario)) % len(arms)
                arms = arms[offset:] + arms[:offset]
                for name, movement, mode, chosen_policy in arms:
                    execute(runtime, bridge, log, name, repeat, scenario, chosen_policy)
    phases = [name for name, _, _ in ARMS] + ["step_fitted_aim"]
    summary = {name: tactical.summarize([row for row in rows if row["phase"] == name])
               for name in phases}
    check_rows = [row for row in rows if row["phase"] in phases]
    effects = []
    # Paired contrasts isolate movement, aim mode, and fitted context-dependent aim.
    for metric in ("visible_fraction", "aim_fraction", "aim_when_visible", "score"):
        effects.extend([
            _paired_effect([r for r in check_rows if r["phase"] in {"fallback_direct", "fallback_lead"}],
                           "fallback_direct", "fallback_lead", metric),
            _paired_effect([r for r in check_rows if r["phase"] in {"step_direct", "step_lead"}],
                           "step_direct", "step_lead", metric),
            _paired_effect([r for r in check_rows if r["phase"] in {"fallback_direct", "step_direct"}],
                           "fallback_direct", "step_direct", metric),
            _paired_effect([r for r in check_rows if r["phase"] in {"fallback_lead", "step_lead"}],
                           "fallback_lead", "step_lead", metric),
            _paired_effect([r for r in check_rows if r["phase"] in {"step_direct", "step_fitted_aim"}],
                           "step_direct", "step_fitted_aim", metric),
        ])
    report = {"setup": setup, "phases": summary, "paired_effects": effects,
              "aim_fit": aim_fit, "exploration_rounds": len(exploration),
              "check_rounds": len(check_rows), "server_audit": tactical.verify_server(args.server_log, rows),
              "shots": sum(row["shots"] for row in rows)}
    write_checkpoint(args.output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for option in ("runtime", "model", "ort-dll", "server-log"):
        parser.add_argument("--" + option, type=Path, required=True)
    for option in ("port", "window", "pid"):
        parser.add_argument("--" + option, type=int, required=True)
    parser.add_argument("--scenarios", nargs="+", required=True)
    parser.add_argument("--check", nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--check-repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=67)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--confidence", type=float, default=0.52)
    args = parser.parse_args()
    if args.repeats <= 0 or args.check_repeats <= 0:
        parser.error("repeats must be positive")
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
    if args.check_only:
        _check(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
