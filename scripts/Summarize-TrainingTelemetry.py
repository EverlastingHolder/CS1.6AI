"""Validate recorded SNAP versions and compare the same local game checks."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def distribution(values):
    values = sorted(values)
    if not values:
        return {"n": 0}
    return {"n": len(values), "mean": fmean(values),
            **{f"p{p}": values[math.ceil(len(values) * p / 100) - 1] for p in (50, 95, 99)},
            "max": values[-1]}


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def summarize(directory):
    header, *consumer = read_rows(directory / "consumer.jsonl")
    receiver = read_rows(directory / "receiver.jsonl")
    commands = [row for row in consumer if "command" in row]
    assert len(commands) == len(receiver), "consumer/receiver trace length differs"
    hz = header["qpc_hz"]
    assert hz > 0
    ms = lambda ticks: ticks * 1000 / hz
    latencies = defaultdict(list)
    sample_versions = []
    versions, episodes = {}, defaultdict(list)
    states = []
    for c, r in zip(commands, receiver, strict=True):
        assert c["command"] == r["command"] and c["sequence"] == r["sequence"], "trace join mismatch"
        command = c["command"]
        if command.startswith("STEP "):
            latencies["step_round_trip_ms"].append(ms(c["received"] - c["send"]))
        if r["sample"][0]:
            latencies["sample_rtt_ms"].append(ms(r["sample"][1] - r["sample"][0]))
        if command.startswith("STATE HEADRESET") or command.startswith("STATE RESET"):
            latencies["reset_rtt_ms"].append(ms(r["action"][1] - r["action"][0]))
        state = c.get("state")
        if state:
            states.append(state)
        snap = c.get("snapshot")
        if not snap:
            continue
        if r["sample"][0] or command == "STATE SAMPLE":
            sample_versions.append(snap)
        key = (snap["session_id"], snap["episode_id"], snap["snapshot_id"])
        canonical = json.dumps(snap, sort_keys=True)
        assert key not in versions or versions[key] == canonical, "one SNAP key changed content"
        versions[key] = canonical
        episode = (key[0], key[1])
        prior = episodes[episode][-1] if episodes[episode] else None
        assert snap["duration_limit_ms"] == 3200
        assert snap["elapsed_ms"] == state["ms"]
        total = sum(snap[name] for name in ("legs_ms", "body_ms", "head_ms", "miss_ms"))
        assert 0 <= total <= snap["elapsed_ms"]
        assert 0 <= snap["head_streak_ms"] <= snap["longest_head_ms"] <= snap["head_ms"]
        if snap["phase"] == "READY":
            assert snap["elapsed_ms"] == total == 0
        elif snap["phase"] == "RUNNING":
            assert snap["elapsed_ms"] < 3200
        else:
            assert snap["phase"] == "TERMINAL" and snap["elapsed_ms"] >= 3200
        if prior:
            assert snap["snapshot_id"] >= prior["snapshot_id"] and snap["frame_id"] >= prior["frame_id"]
            assert snap["game_time_s"] >= prior["game_time_s"]
            assert snap["mode"] == prior["mode"] and snap["scenario"] == prior["scenario"]
            for name in ("elapsed_ms", "legs_ms", "body_ms", "head_ms", "miss_ms", "longest_head_ms"):
                assert snap[name] >= prior[name], f"{name} regressed"
            if prior["phase"] == "TERMINAL":
                assert snap == prior, "terminal version was republished"
        episodes[episode].append(snap)
    terminal = {key: rows[-1] for key, rows in episodes.items() if rows[-1]["phase"] == "TERMINAL"}
    result = {"directory": str(directory), "protocol":header.get("training_protocol", "legacy"), "commands": len(commands), "snapshots": len(versions),
              "episodes": len(episodes), "terminal_episodes": len(terminal), "invariant_errors": 0,
              "latency": {name: distribution(values) for name, values in latencies.items()},
              "terminal_overshoot_ms": distribution([s["elapsed_ms"] - 3200 for s in terminal.values()]),
              "state_samples": len(states)}
    path = directory / "server-load.json"
    if path.exists():
        result["server_load"] = json.loads(path.read_text(encoding="utf-8-sig"))
        load = result["server_load"]
        load["one_core_cpu_percent"] = load["server_cpu_ms"] * 100 / load["wall_ms"]
    path = directory / "timing_server.csv"
    if path.exists():
        with path.open(encoding="utf-8-sig") as stream:
            server_rows = list(csv.DictReader(stream))
        frames = [float(row["get_gametime_seconds"]) for row in server_rows if row["event"] == "FRAME_ENTER"]
        result["server_frame_ms"] = distribution([(b - a) * 1000 for a, b in zip(frames, frames[1:]) if b > a])
        parsed_samples = [row for row in server_rows if row["event"] == "SAMPLE_PARSED"]
        if sample_versions and len(parsed_samples) == len(sample_versions):
            ages, frame_lags = [], []
            for row, snap in zip(parsed_samples, sample_versions, strict=True):
                # GoldSrc exposes different time projections in StartFrame
                # and PostThink. Their signed delta is not a snapshot age.
                age = (float(row["get_gametime_seconds"]) - snap["game_time_s"]) * 1000
                lag = int(row["server_frame"]) - snap["frame_id"]
                assert lag >= 0, "snapshot frame is ahead of the request frame"
                if snap["phase"] != "TERMINAL":
                    ages.append(age)
                    frame_lags.append(lag)
            result["nonterminal_snapshot_to_sample_game_time_delta_ms"] = distribution(ages)
            result["nonterminal_snapshot_frame_lag_at_parse"] = distribution(frame_lags)
        elif sample_versions:
            result["snapshot_sample_join_unavailable"] = {"sample_events":len(parsed_samples),"snapshots":len(sample_versions)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([summarize(path) for path in args.directories], indent=2))
