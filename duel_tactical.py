"""Learn visual action choices from local no-fire trial outcomes."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager, suppress
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

from duel_bridge import DuelBridge
from duel_pursuit import BASELINE, Trial, summarize, write_checkpoint
from duel_vision import clear_client_movement, open_game, read_runtime, rust_command, send_runtime


CONTEXTS = ("visible_left", "visible_center", "visible_right", "visible_far",
            "last_seen_left", "last_seen_right", "unseen")
ACTIONS_PER_CONTEXT = 4
REACTION_SECONDS = 0.20
BOUNDARY_SECONDS = 0.04


def config(*, explore=False, seed=1, choices=None):
    return {"explore": explore, "seed": seed,
            "choices": choices if choices is not None else [None] * len(CONTEXTS)}


def evidence(samples, decisions, finish, runtime_seconds):
    # Align the runtime's round clock with the observer's monotonic clock. The
    # offset is normally close to zero because both loops run on the same host.
    offset = max(0.0, finish - runtime_seconds)
    if abs(finish - runtime_seconds) > 0.12:
        raise RuntimeError("Client and observer clocks did not align")
    aligned = [(wall - offset, state) for wall, state in samples]
    observations = []
    for index, decision in enumerate(decisions):
        start = float(decision["time_s"])
        stop = float(decisions[index + 1]["time_s"]) if index + 1 < len(decisions) else runtime_seconds
        if not 0 <= start <= stop <= runtime_seconds + 0.01:
            raise RuntimeError("Invalid tactical decision times")
        context, option = decision["context"], decision["action"]
        if not 0 <= context < len(CONTEXTS) or not 0 <= option < ACTIONS_PER_CONTEXT:
            raise RuntimeError("Unknown context or action from tactical client")
        if (decision["context_name"] != CONTEXTS[context] or not decision["reason"]
                or decision["aim_point"]["basis"] not in {
                    "screen_normalized", "hold_fixation", "last_observed_bearing", "search_sector"
                }):
            raise RuntimeError("Missing screen evidence for tactical choice")
        previous = [state for when, state in aligned if when <= start]
        after = [state for when, state in aligned
                 if start + REACTION_SECONDS <= when < stop - BOUNDARY_SECONDS]
        if len(after) < 2:
            continue
        seen = sum(state.opponent_visible for state in after) / len(after)
        centered = sum(state.aim_on_opponent for state in after) / len(after)
        angular = sum(math.exp(-4 * state.aim_screen_distance) for state in after
                      if state.opponent_visible) / len(after)
        initial = previous[-1] if previous else after[0]
        travel = math.hypot(after[-1].x - initial.x, after[-1].y - initial.y)
        attempted_move = decision["forward"] or decision["strafe"] != 0
        possible_stall = attempted_move and travel < 6.0
        score = 0.40 * seen + 0.20 * centered + 0.40 * angular - 0.08 * possible_stall
        observations.append({
            "context": context, "action": option, "start_s": start, "samples": len(after),
            "visible_fraction": seen, "on_target_fraction": centered, "alignment_score": angular,
            "travel_units": travel, "stall": bool(possible_stall), "reward": score,
        })
    return observations


def fit(rollouts):
    returns = defaultdict(list)
    for row in rollouts:
        for branch in row["evidence"]:
            returns[branch["context"], branch["action"]].append(branch["reward"])
    choices, details = [], []
    for c, name in enumerate(CONTEXTS):
        all_returns = [value for a in range(ACTIONS_PER_CONTEXT) for value in returns[c, a]]
        mean = sum(all_returns) / len(all_returns) if all_returns else 0.0
        values = []
        for a in range(ACTIONS_PER_CONTEXT):
            observed = returns[c, a]
            values.append({
                "action": a, "count": len(observed),
                "mean": sum(observed) / len(observed) if observed else None,
                "estimate": (sum(observed) + 2 * mean) / (len(observed) + 2),
            })
        tested = sorted((row for row in values if row["count"] >= 2),
                        key=lambda row: row["estimate"], reverse=True)
        selected = (tested[0]["action"] if len(tested) >= 2
                    and tested[0]["estimate"] > tested[1]["estimate"] else None)
        choices.append(selected)
        details.append({"context": name, "selected": selected, "actions": values})
    return config(choices=choices), details


@contextmanager
def runtime_for(args, controller):
    with open_game(args) as game:
        clear_client_movement(game, enable_mouse_look=True)
    command = rust_command(args)
    if controller == "tactical":
        command.extend(("--tactical", str((args.output / "fallback.json").resolve())))
    environment = os.environ.copy()
    environment["PATH"] = str(args.ort_dll.resolve().parent) + os.pathsep + environment.get("PATH", "")
    with (args.output / f"{controller}-stderr.txt").open("a", encoding="utf-8") as errors:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                                text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW,
                                env=environment)
        try:
            ready = read_runtime(proc, "ready")
            if (ready.get("provider") != "DirectML" or not ready.get("frames_in_vram")
                    or ready.get("learn_fire") or not ready.get(controller if controller == "tactical" else "aim_pursuit")):
                raise RuntimeError(f"Rust did not start the {controller} zero-fire DirectML controller")
            if getattr(args, "expect_cover_head", False) and ready.get("cover_head") is not True:
                raise RuntimeError("Rust did not load the cover scores from the GPU model")
            if getattr(args, "expect_aim_point_head", False) and ready.get("aim_point_head") is not True:
                raise RuntimeError("Rust did not load the visual aim point from the GPU model")
            if getattr(args, "trace_native", None) is not None and ready.get("trace_native") is not True:
                raise RuntimeError("Rust did not enable native-frame tracing")
            yield proc
            send_runtime(proc, "quit")
            if proc.wait(timeout=8):
                raise RuntimeError(f"{controller} client did not exit cleanly")
        finally:
            with suppress(OSError):
                proc.stdin.close()
            if proc.poll() is None:
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=4)
            proc.stdout.close()


def tracking_metrics(states):
    """Measure post-contact tracking and sampled aim streaks on the server clock."""
    first_visible = next((state.elapsed for state in states if state.opponent_visible), None)
    observations = states[1:]
    first_aim = next((state.elapsed for state in observations if state.aim_on_opponent), None)
    late = [state for state in observations if state.elapsed > 2.0]
    follow = ([state for state in observations if first_visible <= state.elapsed <= first_visible + 3.0]
              if first_visible is not None else [])
    streak_start = None
    longest_streak = 0.0
    for state in observations:
        if state.aim_on_opponent:
            if streak_start is None:
                streak_start = state.elapsed
            longest_streak = max(longest_streak, state.elapsed - streak_start)
        else:
            streak_start = None
    return {
        "first_aim_s": first_aim,
        "longest_sampled_aim_streak_s": longest_streak,
        "late_samples": len(late),
        "late_on_target": sum(state.aim_on_opponent for state in late),
        "late_visible": sum(state.opponent_visible for state in late),
        "after_contact_samples": len(follow),
        "after_contact_on_target": sum(state.aim_on_opponent for state in follow),
        "after_contact_visible": sum(state.opponent_visible for state in follow),
    }


def play(runtime, bridge, scenario, policy=None, *, opening_seconds=None,
         track_after_contact=False, include_timed_observations=False, include_signed_aim_errors=False):
    if policy is not None:
        send_runtime(runtime, "tactical-config " + json.dumps(policy))
        if read_runtime(runtime, "configured").get("tactical") != policy:
            raise RuntimeError("Rust reported a different tactical configuration")
    trial = Trial()
    first = bridge.reset(scenario)
    trial.observe(first)
    samples = [(0.0, first)]
    started = time.perf_counter()
    send_runtime(runtime, "play")
    while True:
        state = bridge.step("wait")
        samples.append((time.perf_counter() - started, state))
        trial.observe(state)
        if state.outcome != "ongoing":
            break
    finish = time.perf_counter() - started
    send_runtime(runtime, "stop")
    metrics = read_runtime(runtime, "round")
    if (state.outcome != "timeout" or metrics["fire_requests"] or metrics.get("provider") != "DirectML"
            or metrics["capture_size"] != [2560, 1440] or metrics["input_size"] != [2560, 1440]):
        raise RuntimeError(f"Round {state.round_id} did not meet the no-fire native-camera contract")
    decisions = metrics.get("tactical_decisions", [])
    if policy is not None and (not decisions or metrics.get("tactical") != policy):
        raise RuntimeError(f"No valid tactical trace for round {state.round_id}")
    yaw_travel = 0.0
    visible_yaw_travel = 0.0
    visible_yaw_reversals = 0
    previous_direction = 0
    for (_, a), (_, b) in zip(samples, samples[1:]):
        delta = (b.yaw - a.yaw + 180.0) % 360.0 - 180.0
        yaw_travel += abs(delta)
        if not (a.opponent_visible and b.opponent_visible):
            previous_direction = 0
            continue
        visible_yaw_travel += abs(delta)
        if abs(delta) >= 0.5:
            direction = 1 if delta > 0 else -1
            visible_yaw_reversals += previous_direction == -direction
            previous_direction = direction
    head_samples = [sample.aim_on_head for _, sample in samples[1:]]
    opening = {}
    if opening_seconds is not None:
        opening_states = [sample for _, sample in samples if sample.elapsed <= opening_seconds]
        if len(opening_states) < 2:
            raise RuntimeError(f"Round {state.round_id} has no measurable opening interval")
        opening_trial = Trial()
        for sample in opening_states:
            opening_trial.observe(sample)
        opening = {"opening": {
            **opening_trial.result(opening_states[-1]),
            "visible_at_start": opening_states[0].opponent_visible,
        }}
    timed_observations = {}
    if include_timed_observations or include_signed_aim_errors:
        offset = finish - metrics["elapsed_s"]
        if abs(offset) > 0.12:
            raise RuntimeError("Client and observer clocks did not align")
        timed_observations["observer_clock_offset_s"] = offset
        timed_observations["timed_observations"] = [
            {"time_s": wall - max(0.0, offset), "elapsed_s": sample.elapsed,
             "visible": sample.opponent_visible, "on_target": sample.aim_on_opponent,
             "aim_screen_distance": sample.aim_screen_distance, "xy": (sample.x, sample.y),
             "yaw": sample.yaw,
             **({"pitch": sample.pitch,
                 "target_yaw_error_deg": sample.opponent_yaw if sample.opponent_visible else None,
                 "target_head_pitch_error_deg": sample.shooting.opponent_head_pitch
                 if sample.opponent_visible and sample.shooting else None,
                 "target_distance": sample.opponent_distance if sample.opponent_visible else None}
                if include_signed_aim_errors else {})}
            for wall, sample in samples
        ]
    return {
        **trial.result(state), "frames": metrics["frames"], "frame_seconds": metrics["elapsed_s"],
        **opening,
        **timed_observations,
        **({"tracking": tracking_metrics([sample for _, sample in samples])} if track_after_contact else {}),
        **({"frame_trace": metrics["frame_trace"]} if metrics.get("frame_trace") else {}),
        **({"mouse_timing": metrics["mouse_timing"]} if metrics.get("mouse_timing") else {}),
        "mouse_commands": metrics["mouse_command_count"], "decisions": decisions,
        "detector_continuation_frames": metrics.get("detector_continuation_frames", 0),
        "mouse_interval_median_ms": metrics.get("mouse_interval_median_ms"),
        "requested_turn_median_degrees": metrics.get("requested_turn_median_deg"),
        "observed_yaw_travel_degrees": yaw_travel,
        "observed_visible_yaw_travel_degrees": visible_yaw_travel,
        "observed_visible_yaw_reversals": visible_yaw_reversals,
        "on_head": sum(head_samples) if all(sample is not None for sample in head_samples) else None,
        # Pixel readback is a separate diagnostic path. Its QPC-aligned receipts
        # are evaluated by the capture auditor instead of the reward clock.
        "evidence": evidence(samples, decisions, finish, metrics["elapsed_s"])
                    if decisions and not metrics.get("frame_trace") else [],
    }


def verify_server(path, rounds):
    traces = defaultdict(lambda: defaultdict(list))
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        tag, _, payload = line.partition(" ")
        if tag in {"BRIDGE_DUEL_SIGHT", "BRIDGE_DUEL_SHOT", "BRIDGE_DUEL_RESULT"}:
            fields = dict(word.split("=", 1) for word in payload.split() if "=" in word)
            traces[fields["round"]][tag].append(fields)
    moved, visibility, prevented_opponent_attacks = 0, 0, 0
    for row in rounds:
        observed = traces[row["round"]]
        sights = observed["BRIDGE_DUEL_SIGHT"]
        if (len(sights) != row["samples"] + 1 or len(observed["BRIDGE_DUEL_RESULT"]) != 1
                or observed["BRIDGE_DUEL_SHOT"] or any(s["allen_clip"] != "30" for s in sights)):
            raise RuntimeError(f"Missing or non-zero-shot server trace for round {row['round']}")
        # Pawn's blocked_attacks is g_allenBlockedAttacks, not client input.
        prevented_opponent_attacks += int(sights[-1]["blocked_attacks"])
        positions = {s["allen_pos"] for s in sights}
        moved += len(positions) > 1 and row["path_units"] >= 20
        visibility += sum(int(s["agent"]) for s in sights[1:])
    return {"rounds": len(rounds), "both_moving_rounds": moved, "visible_samples": visibility,
            "prevented_opponent_attacks": prevented_opponent_attacks, "physical_shots": 0}


def run(args):
    args.output.mkdir(parents=True, exist_ok=args.resume)
    fallback = config()
    write_checkpoint(args.output / "fallback.json", fallback)
    saved = args.output / "rounds.jsonl"
    files = {}
    for key in ("model", "runtime", "ort_dll"):
        path = getattr(args, key).resolve()
        with path.open("rb") as binary:
            files[key] = {"path": str(path), "sha256": file_digest(binary, "sha256").hexdigest()}
    settings = {"scenarios": args.scenarios, "check": args.check, "repeats": args.repeats,
                "check_repeats": args.check_repeats, "seed": args.seed, "port": args.port,
                "confidence": args.confidence, "window": args.window, "pid": args.pid, "files": files}
    setup = args.output / "setup.json"
    if setup.exists() and json.loads(setup.read_text(encoding="utf-8")) != settings:
        raise RuntimeError("Cannot resume with different training settings")
    write_checkpoint(setup, settings)
    rows = [json.loads(line) for line in saved.read_text(encoding="utf-8").splitlines()] if saved.exists() else []
    keys = {(row["phase"], row["repeat"], row["scenario"]) for row in rows}
    rounds = {row["round"] for row in rows}
    if len(keys) != len(rows) or len(rounds) != len(rows):
        raise RuntimeError("Duplicate saved rounds")

    def execute(runtime, bridge, log, phase, repeat, scenario, policy=None):
        key = (phase, repeat, scenario)
        if key in keys:
            return
        row = play(runtime, bridge, scenario, policy)
        if row["round"] in rounds:
            raise RuntimeError("Resume with the original server")
        row.update(phase=phase, repeat=repeat, policy=policy)
        print(json.dumps(row, allow_nan=False), file=log)
        rows.append(row)
        keys.add(key)
        rounds.add(row["round"])
        print(json.dumps({"phase": phase, "repeat": repeat, "scenario": scenario, "score": row["score"],
                          "visible": row["visible"], "on_target": row["on_target"],
                          "rewards": len(row["evidence"])}), flush=True)

    with (open_game(args), DuelBridge(port=args.port) as bridge,
          saved.open("a", encoding="utf-8", buffering=1) as log):
        bridge.ping()
        with runtime_for(args, "tactical") as runtime:
            rng = random.Random(args.seed)
            for repeat in range(args.repeats):
                for scenario in args.scenarios:
                    policy = config(explore=True, seed=rng.randrange(1, 2**32))
                    execute(runtime, bridge, log, "explore", repeat, scenario, policy)
            exploration = [row for row in rows if row["phase"] == "explore"]
            learned, values = fit(exploration)
            write_checkpoint(args.output / "learned.json", learned)
            write_checkpoint(args.output / "values.json", {"contexts": values})
            print(json.dumps({"learned": learned["choices"], "exploration_rounds": len(exploration),
                              "labeled_actions": sum(len(row["evidence"]) for row in exploration)}), flush=True)
            for repeat in range(args.check_repeats):
                variants = [("fallback", fallback), ("learned", learned)]
                if repeat % 2:
                    variants.reverse()
                for scenario in args.check:
                    for phase, policy in variants:
                        execute(runtime, bridge, log, phase, repeat, scenario, policy)
        args.aim_pursuit = args.output / "legacy.json"
        write_checkpoint(args.aim_pursuit, BASELINE)
        with runtime_for(args, "legacy") as runtime:
            for repeat in range(args.check_repeats):
                for scenario in args.check:
                    execute(runtime, bridge, log, "legacy", repeat, scenario)

    summary = {phase: summarize([row for row in rows if row["phase"] == phase])
               for phase in ("explore", "fallback", "learned", "legacy")}
    summary["setup"] = settings
    summary["server_audit"] = verify_server(args.server_log, rows)
    summary["choices"] = values
    write_checkpoint(args.output / "report.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for option in ("runtime", "model", "ort-dll", "server-log"):
        parser.add_argument("--" + option, type=Path, required=True)
    for option in ("port", "window", "pid"):
        parser.add_argument("--" + option, type=int, required=True)
    parser.add_argument("--scenarios", nargs="+", required=True)
    parser.add_argument("--check", nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--check-repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=67)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--confidence", type=float, default=0.52)
    args = parser.parse_args()
    if (args.repeats <= 0 or args.check_repeats <= 0 or len(set(args.scenarios + args.check))
            != len(args.scenarios + args.check)):
        parser.error("Positive repeats and unique, disjoint train and check starts are required")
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
    run(args)


if __name__ == "__main__":
    main()
