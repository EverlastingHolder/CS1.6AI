"""Align visual-policy decisions with authoritative local duel telemetry.

The bridge logs one ``BRIDGE_DUEL_SHOT`` per physical AK shot, in fire order.
It does not log a decision identifier or shot timestamp, so alignment is only
accepted when the report's ordered ``shoot`` decisions exactly match those
physical shots and all round-level telemetry agrees.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any


_EVENTS = {
    "BRIDGE_DUEL_START",
    "BRIDGE_DUEL_OPPONENT",
    "BRIDGE_DUEL_SHOT",
    "BRIDGE_DUEL_RESULT",
    "BRIDGE_DUEL_KILL",
    "BRIDGE_WEAPONS_PREPARED",
    "BRIDGE_DUEL_INVALID",
}
_EVENT_RE = re.compile(r"\b(" + "|".join(sorted(_EVENTS)) + r")\b(?:\s+(.*))?$")
_OUTCOME_REWARD = {"win": 2.5, "loss": -2.5, "timeout": -1.0}


def _fail(round_id: str, message: str) -> None:
    raise ValueError(f"Round {round_id}: {message}")


def _as_round(value: Any, where: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"Invalid round identifier in {where}: {value!r}")
    result = str(value)
    if not result:
        raise ValueError(f"Empty round identifier in {where}")
    return result


def _parse_server_log(path: Path) -> dict[str, dict[str, list[dict[str, str]]]]:
    events: dict[str, dict[str, list[dict[str, str]]]] = {}
    try:
        lines = path.read_bytes().decode("utf-8-sig", errors="replace").splitlines()
    except OSError as exc:
        raise ValueError(f"Cannot read server log {path}: {exc}") from exc

    for line_number, line in enumerate(lines, 1):
        match = _EVENT_RE.search(line.strip())
        if not match:
            continue
        event, payload = match.group(1), match.group(2) or ""
        fields: dict[str, str] = {}
        for item in payload.split():
            if "=" not in item:
                continue
            key, value = item.split("=", 1)
            if key in fields:
                raise ValueError(f"Server log line {line_number}: duplicate field {key!r}")
            fields[key] = value
        if "round" not in fields:
            raise ValueError(f"Server log line {line_number}: {event} has no round field")
        round_id = _as_round(fields["round"], f"server log line {line_number}")
        events.setdefault(round_id, {}).setdefault(event, []).append(fields)
    return events


def _required_int(fields: dict[str, str], key: str, round_id: str) -> int:
    try:
        return int(fields[key])
    except (KeyError, ValueError) as exc:
        _fail(round_id, f"invalid or missing server field {key!r}")
        raise AssertionError from exc  # unreachable; narrows the return type


def _validate_decision(decision: Any, round_id: str, index: int) -> dict[str, Any]:
    where = f"decision {index}"
    if not isinstance(decision, dict):
        _fail(round_id, f"{where} must be an object")
    try:
        decision_id = decision["decision"]
        if isinstance(decision_id, bool) or not isinstance(decision_id, int):
            raise ValueError
        elapsed = float(decision["elapsed_s"])
        features = decision["features"]
        if not isinstance(features, list) or len(features) != 6:
            raise ValueError
        features = [float(value) for value in features]
        probability = float(decision["probability"])
        shoot = decision["shoot"]
        if not isinstance(shoot, bool):
            raise ValueError
        if (not math.isfinite(elapsed) or elapsed < 0
                or not all(math.isfinite(value) for value in features)
                or not math.isfinite(probability) or not 0.0 <= probability <= 1.0):
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        _fail(round_id, f"malformed {where}; expected integer id, nonnegative finite time, "
              "six finite features, boolean shoot, and probability in [0, 1]")
        raise AssertionError from exc
    result = dict(decision)
    result["features"] = features
    result["elapsed_s"] = elapsed
    result["probability"] = probability
    return result


def build_rewarded_decisions(
    report: dict, server_log: Path, *, unmatched_taps: list[dict] | None = None
) -> list[dict]:
    """Return decisions with server-confirmed shot labels and terminal rewards.

    The input must be an evaluate-rust report and the matching local server
    stdout. Any round, scenario, opponent, clip, shot-count, hit-count, kill,
    or outcome mismatch fails closed with ``ValueError``. An optional list
    records entire excluded rounds whose taps could not be aligned.
    """
    if not isinstance(report, dict) or not isinstance(report.get("results"), list):
        raise ValueError("Report must be an evaluate-rust object with a results list")

    submitted: dict[str, dict] = {}
    for row in report["results"]:
        if not isinstance(row, dict):
            raise ValueError("Every report result must be an object")
        round_id = _as_round(row.get("round"), "report")
        if round_id in submitted:
            _fail(round_id, "duplicate round in report")
        submitted[round_id] = row

    events = _parse_server_log(Path(server_log))
    if submitted.keys() != events.keys():
        missing = sorted(submitted.keys() - events.keys())
        extra = sorted(events.keys() - submitted.keys())
        raise ValueError(f"Report/server round set mismatch (missing server={missing}, "
                         f"unreported server={extra})")

    result: list[dict] = []
    for round_id, row in submitted.items():
        observed = events[round_id]
        if observed.get("BRIDGE_DUEL_INVALID"):
            _fail(round_id, "server marked duel invalid")

        opponent = observed.get("BRIDGE_DUEL_OPPONENT", [])
        if opponent != [{"round": round_id, "name": "Gunner", "difficulty": "3"}]:
            _fail(round_id, "expected exactly one Gunner opponent at difficulty 3")
        preparation = observed.get("BRIDGE_WEAPONS_PREPARED", [])
        if (len(preparation) != 1 or any(preparation[0].get(key) != "30"
                                        for key in ("agent_clip", "opponent_clip"))):
            _fail(round_id, "expected one weapon-preparation event with both clips at 30")
        starts = observed.get("BRIDGE_DUEL_START", [])
        ends = observed.get("BRIDGE_DUEL_RESULT", [])
        if (len(starts) != 1 or len(ends) != 1
                or starts[0].get("scenario") != row.get("scenario")
                or ends[0].get("scenario") != row.get("scenario")
                or ends[0].get("outcome") != row.get("outcome")):
            _fail(round_id, "scenario or terminal outcome differs between report and server")

        outcome = row.get("outcome")
        if outcome not in _OUTCOME_REWARD:
            _fail(round_id, f"unsupported terminal outcome {outcome!r}; expected win/loss/timeout")
        kills = observed.get("BRIDGE_DUEL_KILL", [])
        confirmed_kill = row.get("confirmed_kill")
        if not isinstance(confirmed_kill, bool) or bool(kills) != confirmed_kill or len(kills) > 1:
            _fail(round_id, "confirmed_kill differs from server kill telemetry")

        decisions_raw = row.get("decisions")
        if not isinstance(decisions_raw, list):
            _fail(round_id, "missing visual decisions list")
        decisions = [_validate_decision(item, round_id, i)
                     for i, item in enumerate(decisions_raw)]
        ids = [item["decision"] for item in decisions]
        if len(set(ids)) != len(ids) or any(a >= b for a, b in zip(ids, ids[1:])):
            _fail(round_id, "decision identifiers must be unique and increasing")
        times = [item["elapsed_s"] for item in decisions]
        if any(a > b for a, b in zip(times, times[1:])):
            _fail(round_id, "decision elapsed_s values must be chronological")

        shots = observed.get("BRIDGE_DUEL_SHOT", [])
        try:
            expected_shots = int(row["shots"])
            expected_hits = int(row["hits"])
        except (KeyError, TypeError, ValueError) as exc:
            _fail(round_id, "report shots/hits must be integers")
            raise AssertionError from exc
        if expected_shots < 0 or not 0 <= expected_hits <= expected_shots:
            _fail(round_id, "invalid report shot/hit counts")
        if len(shots) != expected_shots:
            _fail(round_id, f"report says {expected_shots} shots, server recorded {len(shots)}")
        if sum(_required_int(shot, "hit", round_id) for shot in shots) != expected_hits:
            _fail(round_id, "server hit count differs from report")
        if any(_required_int(shot, "hit", round_id) not in (0, 1) for shot in shots):
            _fail(round_id, "server shot hit values must be 0 or 1")
        clips = [_required_int(shot, "clip", round_id) for shot in shots]
        if clips != list(range(29, 29 - len(shots), -1)):
            _fail(round_id, "physical shot clip sequence is not the expected descending AK clip")
        if any("step" not in shot for shot in shots):
            _fail(round_id, "server shot is missing its step number")
        server_steps = [_required_int(shot, "step", round_id) for shot in shots]
        if any(step < 0 for step in server_steps) or any(a >= b for a, b in zip(server_steps, server_steps[1:])):
            _fail(round_id, "server shot step numbers are invalid or out of order")

        firing = [item for item in decisions if item["shoot"]]
        if len(firing) != len(shots):
            if unmatched_taps is not None:
                unmatched_taps.append({
                    "round": round_id, "scenario": row["scenario"],
                    "tap_requests": len(firing), "physical_shots": len(shots),
                })
                continue
            _fail(round_id, f"{len(firing)} shoot decisions do not match "
                  f"{len(shots)} physical shots")
        if not decisions:
            # A round without an opportunity supplies no observation-action pair.
            continue
        shot_iter = iter(zip(shots, server_steps))
        for item in decisions:
            hit: bool | None = None
            shot_reward = 0.0
            if item["shoot"]:
                shot, step = next(shot_iter)
                hit = bool(_required_int(shot, "hit", round_id))
                item["server_step"] = step
                shot_reward = 1.0 if hit else -0.15
            item.update({
                "round": row["round"],
                "scenario": row["scenario"],
                "hit": hit,
                "shot_reward": shot_reward,
                "terminal_reward": 0.0,
                "reward": shot_reward,
            })
            result.append(item)

        result[-1]["terminal_reward"] = _OUTCOME_REWARD[outcome]
        result[-1]["reward"] += _OUTCOME_REWARD[outcome]
    return result
