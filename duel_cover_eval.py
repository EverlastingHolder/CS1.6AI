"""Compare image-guided peeking with the same tactical controller in local no-fire trials."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import duel_tactical as tactical
from duel_pursuit import write_checkpoint
from duel_tactical_ablation import _paired_effect, policy


def config(assisted):
    choices = [None] * len(tactical.CONTEXTS)
    if not assisted:
        choices[6] = 3
    return {**policy(choices, "direct"), "lateral_first": True}


def run(args):
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    collection = manifest["configuration"]
    starts = collection["test_scenarios"]
    if not starts or set(starts) & set(collection["train_scenarios"]):
        raise ValueError("Expected separate held-out scenarios in the cover dataset")
    if (collection["width"], collection["height"]) != (2560, 1440):
        raise ValueError("Expected a native 2560x1440 cover dataset")
    if any(manifest["scenarios"].get(scenario, {}).get("shots") != 0 for scenario in starts):
        raise ValueError("The held-out capture is incomplete")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    assets = {}
    for name in ("runtime", "model", "ort_dll", "manifest"):
        asset = getattr(args, name).resolve()
        with asset.open("rb") as source:
            assets[name] = {"file": str(asset), "sha256": file_digest(source, "sha256").hexdigest()}
    setup = {"starts": starts, "repeats": args.repeats, "port": args.port,
             "server_log": str(args.server_log.resolve()), "assets": assets,
             "confidence": args.confidence}
    setup_file = args.output / "setup.json"
    if setup_file.exists() and json.loads(setup_file.read_text(encoding="utf-8")) != setup:
        raise ValueError("Resume requires the same setup")
    write_checkpoint(setup_file, setup)
    write_checkpoint(args.output / "fallback.json", config(False))
    write_checkpoint(args.output / "cover-policy.json", config(True))
    log_path = args.output / "rounds.jsonl"
    rows = [json.loads(s) for s in log_path.read_text(encoding="utf-8").splitlines()] if log_path.exists() else []
    recorded = {(r["phase"], r["repeat"], r["scenario"]): r["policy"] for r in rows}
    round_ids = {r["round"] for r in rows}
    if len(recorded) != len(rows) or len(round_ids) != len(rows):
        raise RuntimeError("Duplicate rounds in journal")

    with (tactical.open_game(args), tactical.DuelBridge(port=args.port) as bridge,
          log_path.open("a", encoding="utf-8", buffering=1) as log):
        bridge.ping()
        with tactical.runtime_for(args, "tactical") as runtime:
            for repeat in range(args.repeats):
                for index, scenario in enumerate(starts):
                    order = (True, False) if (repeat + index) % 2 else (False, True)
                    for assisted in order:
                        phase = "image_cover" if assisted else "hold"
                        key = (phase, repeat, scenario)
                        chosen = config(assisted)
                        if key in recorded:
                            if recorded[key] != chosen:
                                raise RuntimeError(f"Resume changed the policy for {key}")
                            continue
                        row = tactical.play(runtime, bridge, scenario, chosen)
                        if row["round"] in round_ids:
                            raise RuntimeError("Resume requires the original server")
                        choices = sum(d["cover_used"] for d in row["decisions"])
                        if not assisted and choices:
                            raise RuntimeError("Baseline unexpectedly used the cover estimate")
                        if not all(d.get("cover_scores") is not None for d in row["decisions"]):
                            raise RuntimeError("Missing live image-based cover predictions")
                        row.update(phase=phase, repeat=repeat, policy=chosen, cover_choices=choices,
                                   visible_fraction=row["visible"] / row["samples"],
                                   aim_fraction=row["on_target"] / row["samples"],
                                   first_sight_or_timeout_s=row["elapsed_s"] if row["first_sight_s"] is None
                                   else row["first_sight_s"])
                        rows.append(row)
                        round_ids.add(row["round"])
                        print(json.dumps(row, allow_nan=False), file=log)
                        print(json.dumps({key: row[key] for key in (
                            "phase", "repeat", "scenario", "round", "visible", "on_target",
                            "first_sight_s", "cover_choices")}), flush=True)

    phases = {}
    for phase in ("hold", "image_cover"):
        trial = [row for row in rows if row["phase"] == phase]
        phases[phase] = {
            **tactical.summarize(trial),
            "cover_choices": sum(row["cover_choices"] for row in trial),
            "rounds_with_observed_yaw_turn": sum(row["observed_yaw_travel_degrees"] >= 1 for row in trial),
            "head_alignment_samples": sum(row["on_head"] for row in trial) if all(
                row["on_head"] is not None for row in trial) else None,
            "cover_choices_by_action": dict(Counter(d["action"] for row in trial for d in row["decisions"]
                                                    if d["cover_used"])),
            "detector_contexts": dict(Counter(d["context_name"] for row in trial for d in row["decisions"]
                                              if d["observation"]["direct_detection"])),
        }
    report = {"setup": setup, "phases": phases, "server_audit": tactical.verify_server(args.server_log, rows),
              "effects": [_paired_effect(rows, "hold", "image_cover", field) for field in
                          ("visible_fraction", "aim_fraction", "first_sight_or_timeout_s")]}
    write_checkpoint(args.output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for name in ("runtime", "model", "ort-dll", "server-log", "manifest"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("port", "window", "pid"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--resume", action="store_true")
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
