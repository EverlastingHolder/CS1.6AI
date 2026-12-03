"""Check M−1.5.1 diagnostic markers and callback order on a local v2 run."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import fmean
import struct


HEADER = struct.Struct("<8s12IQ")
RECORD = struct.Struct("<4I2q3I4x")
REFDEF, POST_RUN_CMD, PUBLICATION, CREATE_MOVE = 1, 4, 5, 6
MARKER_KEY, MARKER_META, CMD_BEGIN, CMD_END = 9, 10, 11, 12
CMD_STATE, CMD_BUTTONS, SESSION = 13, 14, 16


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stats(values):
    ordered = sorted(values)
    if not ordered:
        return {"n": 0}
    return {
        "n": len(ordered), "mean": fmean(ordered), "max": ordered[-1],
        **{f"p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1] for p in (50, 95, 99)},
    }


def jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file]


def read_native(path, hz):
    with path.open("rb") as file:
        (magic, version, header_size, record_size, capacity, count, reserved, dropped,
         exports, hooks, error, pid, flags, frequency) = HEADER.unpack(file.read(HEADER.size))
        require(magic == b"CS16CTM1" and version == 1 and header_size == HEADER.size
                and record_size == RECORD.size and frequency == hz and not error,
                "unsupported or invalid native trace")
        require(dropped == 0 and reserved == count <= capacity, "lost native records")
        require(hooks & 7 == 7, "missing client timing hooks")
        file.seek(header_size)
        data = file.read(count * record_size)
    require(len(data) == count * record_size, "truncated native trace")
    events = defaultdict(list)
    for committed, kind, thread, event_flags, begin, end, a, b, c in RECORD.iter_unpack(data):
        require(committed == 1 and 0 < begin <= end, "invalid native record")
        events[kind].append((thread, begin, end, event_flags, a, b, c))
    return events, {"pid": pid, "records": count, "capacity": capacity,
                    "flags": flags, "exports": exports, "hooks": hooks, "dropped": dropped}


def input_results(events, shm, ms):
    sessions = {row[4] | row[5] << 32 for row in events[SESSION]}
    require(sessions == {int(shm["session"], 16)}, "native/SHM session mismatch")
    commands = {(row["generation"], row["seq"]): row for row in shm["commands"]}
    require(len(commands) == len(shm["commands"]), "duplicate SHM publication")
    applied = {(row["generation"], row["seq"]): row for row in shm["acks"] if row["flags"] == 1}
    reads = {(row["generation"], row["seq"]): row for row in shm["acks"] if row["flags"] == 8}
    releases = {
        (row["generation"], row["seq"], row["flags"], row["apply_qpc"]): row
        for row in shm["acks"] if row["flags"] in (2, 16, 32) and row["apply_qpc"]
    }
    meta = {row[6]: row for row in events[MARKER_META]}
    require(len(meta) == len(events[MARKER_META]), "repeated marker metadata ID")
    marker_ids = {}
    accepted = set()
    accepted_releases = set()
    diagnostics = Counter()
    for thread, begin, end, marker, seq_lo, seq_hi, gen_lo in events[MARKER_KEY]:
        require(marker and marker not in marker_ids and marker in meta, "invalid marker ID")
        m_thread, m_begin, m_end, flags, gen_hi, mask, _ = meta[marker]
        require((thread, begin, end) == (m_thread, m_begin, m_end), "split marker trace")
        key = (gen_lo | gen_hi << 32, seq_lo | seq_hi << 32)
        marker_ids[marker] = (thread, end, key)
        diagnostics[f"flags_{flags}"] += 1
        ack = applied.get(key)
        if flags == 1 and ack and ack["apply_qpc"] == end:
            require(key in commands and key in reads
                    and commands[key]["mask"] == reads[key]["mask"] == ack["mask"] == mask
                    and reads[key]["read_qpc"] == ack["read_qpc"]
                    and commands[key]["publish_qpc"] == ack["publish_qpc"] <= ack["read_qpc"] <= end,
                    "marker/ACK payload mismatch")
            require(key not in accepted, "publication matched two markers")
            accepted.add(key)
        elif release := releases.get((*key, flags, end)):
            require(key in commands and commands[key]["publish_qpc"] == release["publish_qpc"]
                    <= release["read_qpc"] <= end and release["mask"] == mask == 0,
                    "release marker/ACK payload mismatch")
            accepted_releases.add(marker)
        else:
            diagnostics["without_matching_ack_qpc"] += 1
    require(len(meta) == len(marker_ids), "orphan marker metadata")

    begins = {(row[0], row[3]): row for row in events[CMD_BEGIN]}
    ends = {(row[0], row[3]): row for row in events[CMD_END]}
    require(len(begins) == len(events[CMD_BEGIN]) and len(ends) == len(events[CMD_END]),
            "duplicate cmd_seq")
    states = {(row[0], row[3]): row for row in events[CMD_STATE]}
    buttons = {(row[0], row[4]): row for row in events[CMD_BUTTONS]}
    require(len(states) == len(events[CMD_STATE]) and len(buttons) == len(events[CMD_BUTTONS]),
            "duplicate command state metadata")
    observation = Counter()
    first_observation = {}
    for seq in sorted(begins.keys() | ends.keys()):
        if seq not in begins or seq not in ends:
            observation["unmatched_edge"] += 1
            continue
        thread, start, _, _, before, _, _ = begins[seq]
        _, _, finish, _, after, _, _ = ends[seq]
        require(start <= finish, "callback edges fail ordering")
        require(seq in states and seq in buttons and states[seq][2] == buttons[seq][2] == finish,
                "command state does not match callback end")
        active_valid = (buttons[seq][3] >> 16) & 3 == 3
        if not active_valid:
            observation["inactive_or_invalid"] += 1
            continue
        if before != after:
            observation["marker_changed_in_callback"] += 1
        elif not before:
            observation["no_marker_at_callback"] += 1
        else:
            m_thread, marker_qpc, key = marker_ids[before]
            if m_thread != thread:
                observation["cross_thread_marker"] += 1
                continue
            require(marker_qpc <= start, "marker fails callback ordering")
            if before in accepted_releases:
                observation["matching_release_marker_at_both_edges"] += 1
            elif key in accepted and applied[key]["apply_qpc"] == marker_qpc:
                observation["matching_applied_marker_at_both_edges"] += 1
                first_observation[key] = min(first_observation.get(key, start), start)
            else:
                observation["marker_without_matching_applied"] += 1

    return {
        "session": shm["session"],
        "generations": sorted({key[0] for key in commands}),
        "marker_counts": dict(diagnostics),
        "marker_threads": sorted({row[0] for row in events[MARKER_KEY]}),
        "cmd_threads": sorted({row[0] for row in events[CMD_BEGIN]}),
        "cmd_observations": dict(observation),
        "published": len(commands), "applied": len(applied), "matched_markers": len(accepted),
        "matched_release_markers": len(accepted_releases),
        "publication_without_ack": len(commands.keys() - applied.keys()),
        "applied_without_native_marker": len(applied.keys() - accepted),
        "matched_marker_without_cmd_observation": len(accepted - first_observation.keys()),
        "publish_to_first_observing_cmd_begin_ms": stats([
            ms(qpc - commands[key]["publish_qpc"]) for key, qpc in first_observation.items()
        ]),
        "marker_to_first_observing_cmd_begin_ms": stats([
            ms(qpc - applied[key]["apply_qpc"]) for key, qpc in first_observation.items()
        ]),
    }


def frame_results(events, pairs, shm, ms):
    publications = {row[3]: (row[0], row[2]) for row in events[PUBLICATION]}
    require(len(publications) == len(events[PUBLICATION]), "duplicate frame sequence")
    camera = defaultdict(list)
    post_run = defaultdict(list)
    create_move = defaultdict(list)
    for thread, _, end, flags, *_ in events[REFDEF]:
        if flags & 1:
            camera[thread].append(end)
    for thread, _, end, *_ in events[POST_RUN_CMD]:
        post_run[thread].append(end)
    for thread, _, end, *_ in events[CMD_END] or events[CREATE_MOVE]:
        create_move[thread].append(end)
    for ticks in [*camera.values(), *post_run.values(), *create_move.values()]:
        ticks.sort()

    frames = {}
    delivered = before_request = with_snapshot = 0
    camera_ages = []
    action_frames = Counter()
    command_ticks = [row["publish_qpc"] for row in shm["commands"]] if shm else []
    for consumer, receiver in pairs:
        require(consumer["command"] == receiver["command"]
                and consumer["sequence"] == receiver["sequence"], "consumer/receiver trace mismatch")
        for candidate in receiver["candidates"]:
            key = candidate["sequence"]
            require(key in publications and publications[key][1] == candidate["ready"],
                    "receiver candidate missing exact native publication")
            frames[key] = candidate
        if consumer.get("hip") is None:
            continue
        delivered += 1
        candidate = receiver["candidates"][-1]
        require(candidate["sequence"] == consumer["sequence"]
                and candidate["ready"] == consumer["ready"], "delivered frame key mismatch")
        require(receiver["minimum"] <= consumer["ready"] <= receiver["selected"]
                <= consumer["hip"][-1], "invalid delivered frame timing")
        thread, ready = publications[candidate["sequence"]]
        started = candidate["native"][0]
        nearest = bisect_right(camera.get(thread, ()), started) - 1
        before_request += int(consumer["send"] > started)
        with_snapshot += int(consumer["snapshot"] is not None)
        if nearest >= 0:
            camera_ages.append(ms(started - camera[thread][nearest]))
        first, last = receiver["local_input"]
        if shm and first:
            lo, hi = bisect_left(command_ticks, first), bisect_right(command_ticks, last)
            if hi - lo == 1:
                action_frames["unique_publication_in_receiver_span"] += 1
                publish = command_ticks[lo]
                action_frames["capture_began_before_publish"] += int(started < publish)
                action_frames["approximate_refdef_before_publish"] += int(
                    nearest >= 0 and camera[thread][nearest] < publish
                )
                require(ready >= publish, "fresh frame published before input")
            else:
                action_frames["ambiguous_publication_in_receiver_span"] += 1

    all_refdefs = sorted(tick for ticks in camera.values() for tick in ticks)
    counts = defaultdict(Counter)
    adjacent = other_thread = 0
    for sequence, current in sorted(frames.items()):
        previous = frames.get(sequence - 1)
        if previous is None or previous["swap"] + 1 != current["swap"]:
            continue
        thread, _ = publications[sequence]
        if thread != publications[sequence - 1][0]:
            other_thread += 1
            continue
        adjacent += 1
        for name, ticks in (
            ("all_refdef", all_refdefs),
            ("same_thread_refdef", camera.get(thread, ())),
            ("same_thread_post_run", post_run.get(thread, ())),
            ("same_thread_create_move", create_move.get(thread, ())),
        ):
            lo = bisect_right(ticks, previous["ready"])
            hi = bisect_right(ticks, current["native"][0])
            count = hi - lo
            require(count >= 0, "capture window reversed")
            counts[name][str(count) if count < 2 else "2+"] += 1
    return {
        "native_event_counts": {kind: len(rows) for kind, rows in sorted(events.items())},
        "exact_candidate_publications": len(frames),
        "exact_hip_publications": delivered,
        "capture_began_before_consumer_request": before_request,
        "frames_with_snapshot_but_unknown_render_correspondence": with_snapshot,
        "nearest_same_thread_refdef_age_at_capture_begin_ms": stats(camera_ages),
        "adjacent_swap_windows_same_capture_thread": adjacent,
        "adjacent_swap_windows_capture_thread_changed": other_thread,
        "adjacent_swap_counts": dict(counts),
        "action_frames": dict(action_frames),
    }


def summarize(directory):
    header, *consumer = jsonl(directory / "consumer.jsonl")
    require(header.get("training_protocol") == "2" and header["qpc_hz"] > 0, "expected v2 profile")
    hz = header["qpc_hz"]
    ms = lambda ticks: ticks * 1000 / hz
    events, native = read_native(directory / "timing-client.bin", hz)
    path = directory / "shm-input.json"
    shm = json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else None
    pairs = list(zip((row for row in consumer if "command" in row),
                     jsonl(directory / "receiver.jsonl"), strict=True))
    result = {"native_trace": native, "frames": frame_results(events, pairs, shm, ms)}
    if native["flags"] & 8:
        require(shm is not None, "native marker trace without SHM evidence")
        require(events[MARKER_KEY] and events[CMD_BEGIN] and events[CMD_END], "missing opt-in markers")
        result["input"] = input_results(events, shm, ms)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory), indent=2))
