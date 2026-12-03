"""Join M−1.2 frame and bridge traces and measure control and visual response."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import fmean
import struct


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def require(condition, text):
    if not condition:
        raise ValueError(text)


def stats(values):
    if not values:
        return None
    ordered = sorted(values)
    return {
        "n": len(ordered), "mean": fmean(ordered),
        **{f"p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1] for p in (50, 95, 99)},
        "max": ordered[-1],
    }


WIDTH, HEIGHT = 320, 180
POSITIONS = [
    y * WIDTH + x for y in range(25, 116, 4)
    for x in range(35, 286, 4) if not (120 < x < 200 and y > 55)
]


def motion(reference, image, action):
    """Estimate small background motion in output pixels along the action axis."""
    samples = [(pos, reference[pos]) for pos in POSITIONS]

    def loss(dx, dy):
        offset = dy * WIDTH + dx
        return sum(abs(value - image[pos + offset]) for pos, value in samples)

    yaw = action in (1, 2)
    x_range, y_range = (range(-24, 25), range(-3, 4)) if yaw else (
        range(-3, 4), range(-16, 17))
    zero = loss(0, 0)
    if not zero:
        return 0
    best, _, dx, dy = min(
        (loss(dx, dy), abs(dx) + abs(dy), dx, dy) for dx in x_range for dy in y_range
    )
    return 4 * (dx if yaw else dy) if best <= zero * 0.95 else 0


def directional_results(pairs, ms, observation, change, observation_qpc=None):
    visual_rows = [(c, r) for c, r in pairs if "trial" in c]
    by_trial = defaultdict(list)
    for i, (c, r) in enumerate(visual_rows):
        by_trial[c["trial"]].append((c, r, observation(i, c)))
    cases = {case: {"counts": Counter(), "offsets": Counter(), "from_ack": [], "from_first": [],
                    "ack_to_observation": []}
             for case in ("timing-hold", "timing-reverse", "timing-alternate")}
    for trial in by_trial.values():
        case = trial[0][0]["phase"]
        result = cases[case]
        counts = result["counts"]
        switch_at = 7 if case == "timing-reverse" else 1
        for i, (c, r, image) in enumerate(trial):
            require(c["index"] == i and c["phase"] == case, "visual trial order mismatch")
            if i < switch_at:
                continue
            action = int(c["command"].split()[1])
            reference = trial[0][2] if case == "timing-hold" else trial[i - 1][2]
            direction = change(reference, image, action)
            if i == switch_at or case == "timing-alternate":
                require(r["action"][1] > 0, "expected server STEP acknowledgement")
                counts["first_frames"] += 1
                counts[f"first_{direction}"] += 1
            if case == "timing-alternate":
                continue
            if direction == "expected":
                selected, step, _ = trial[switch_at]
                result["offsets"][i - switch_at + 1] += 1
                result["from_ack"].append(ms(c["ready"], step["action"][1]))
                result["from_first"].append(ms(c["ready"], selected["ready"]))
                if observation_qpc:
                    result["ack_to_observation"].append(ms(observation_qpc(image), step["action"][1]))
                break
        else:
            if case != "timing-alternate":
                counts["without_detection"] += 1
    return {
        case: {"counts": dict(r["counts"]), "first_expected_by_index": dict(sorted(r["offsets"].items())),
               "since_step_ack_ms": stats(r["from_ack"]), "since_first_publication_ms": stats(r["from_first"]),
               "step_ack_to_camera_ms": stats(r["ack_to_observation"])}
        for case, r in cases.items()
    }


def classify(delta, positive):
    if not delta:
        return "no_detection"
    return "expected" if (delta > 0) == positive else "opposite"


def visual_results(pairs, image_bytes, ms):
    image_length = WIDTH * HEIGHT
    require(len(image_bytes) == sum("trial" in c for c, _ in pairs) * image_length,
            "visual trace length mismatch")
    return directional_results(
        pairs, ms,
        lambda i, _: image_bytes[i * image_length:(i + 1) * image_length],
        lambda a, b, action: classify(motion(a, b, action), action in (1, 3)),
    )


def client_results(path, publications, pairs, hz, ms):
    header = struct.Struct("<8s12IQ")
    record = struct.Struct("<4I2q3f")
    with path.open("rb") as stream:
        (magic, version, header_size, record_size, capacity, count, reserved_count,
         dropped, exports, hooks, error, pid, _, frequency) = header.unpack(stream.read(header.size))
        require(magic == b"CS16CTM1" and version == 1 and header_size >= header.size
                and record_size >= record.size and 0 <= count <= reserved_count <= capacity
                and not dropped and frequency == hz, "invalid client trace header")
        require((exports & 7) == 7 and (hooks & 7) == 7 and not error,
                "client trace missing required hooks")
        stream.seek(header_size)
        data = stream.read(count * record_size)
    require(len(data) == count * record_size, "truncated client trace")
    events = Counter()
    covers = {}
    camera = defaultdict(list)
    state = defaultdict(list)
    for offset in range(0, len(data), record_size):
        committed, event, thread, flags, begin, end, pitch, yaw, roll = record.unpack_from(data, offset)
        require(committed and 0 < begin <= end, "invalid client event")
        events[event] += 1
        if event == 5:
            require(flags not in covers, "duplicate client publication")
            covers[flags] = (thread, end)
        elif event == 1 and flags & 1 and all(math.isfinite(a) for a in (pitch, yaw, roll)):
            camera[thread].append((end, (pitch, yaw)))
        elif event == 3:
            state[thread].append(end)
    by_sequence = {}
    camera_age = []
    state_to_camera = []
    for thread in camera:
        camera[thread].sort()
    camera_ticks = {thread: [end for end, _ in rows] for thread, rows in camera.items()}
    for times in state.values():
        times.sort()
    require(all(events[event] > 0 for event in (1, 2, 3, 5)), "client trace missing required events")
    matched_publications = 0
    for f in publications:
        published = covers.get(f["sequence"])
        if published is None:
            continue
        thread, timestamp = published
        require(timestamp == f["ready"], "client publication QPC mismatch")
        matched_publications += 1
        index = bisect_right(camera_ticks.get(thread, []), f["native"][0]) - 1
        if index < 0:
            continue
        at, angles = camera[thread][index]
        by_sequence[f["sequence"]] = (at, angles)
        camera_age.append(ms(f["native"][0], at))
        state_index = bisect_right(state[thread], at) - 1
        if state_index >= 0:
            state_to_camera.append(ms(at, state[thread][state_index]))

    def camera_change(a, b, action):
        if a is None or b is None:
            return "missing_camera"
        axis = 1 if action in (1, 2) else 0
        delta = (b[1][axis] - a[1][axis] + 180) % 360 - 180
        return classify(delta if abs(delta) >= 0.1 else 0, action in (1, 4))

    angle_error = defaultdict(list)
    for c, _ in pairs:
        if "trial" not in c or c["sequence"] not in by_sequence:
            continue
        _, (pitch, yaw) = by_sequence[c["sequence"]]
        for axis, angle in (("pitch", pitch), ("yaw", yaw)):
            delta = (c["state"][axis] - angle + 180) % 360 - 180
            angle_error[axis].append(abs(delta))

    require(len(by_sequence) == len(publications) == matched_publications,
            "missing camera or client publication for a delivered frame")
    return {
        "pid": pid, "exports_mask": exports, "hooks_mask": hooks, "setup_error": error,
        "event_counts": dict(events), "matched_publications": matched_publications,
        "matched_camera_frames": len(by_sequence), "camera_to_capture_begin_ms": stats(camera_age),
        "latest_state_callback_to_camera_ms": stats(state_to_camera),
        "state_callback_intervals_ms": stats([
            ms(b, a) for times in state.values() for a, b in zip(times, times[1:])
        ]),
        "sample_vs_camera_absolute_difference_degrees": {
            axis: stats(values) for axis, values in angle_error.items()
        },
        "camera_direction": directional_results(
            pairs, ms, lambda _, c: by_sequence.get(c["sequence"]), camera_change, lambda event: event[0]
        ) if by_sequence else None,
    }


def server_results(path, pairs, hz, ms):
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_request = defaultdict(dict)
    server_frames = []
    last_applied = None
    for row in rows:
        event = row["event"]
        row["frame"] = int(row["server_frame"])
        row["game"] = float(row["get_gametime_seconds"])
        row["clock"] = int(row["tickcount_raw"])
        if event == "FRAME_ENTER":
            server_frames.append(row)
        elif event == "POSTTHINK_APPLIED":
            last_applied = row
        elif event not in ("INPUT_POLL", "INPUT_READ"):
            if event == "SNAPSHOT":
                row["last_applied"] = last_applied
            by_request[int(row["request_id"])][event] = row
    require(any("DUMP_BEGIN" in r for r in by_request.values()), "incomplete Pawn trace")
    requests = [r for r in by_request.values()
                if r.get("PARSE", {}).get("request_kind") in ("RESET", "STEP", "SAMPLE")]
    spans = []
    for c, r in pairs:
        if r["action"][0] and c["command"] != "STATE TIMINGDUMP":
            name = c["command"].removeprefix("STATE ").split()[0]
            spans.append(("RESET" if name.startswith("HEADRESET") else name, r["action"]))
        if r["sample"][0]:
            spans.append(("SAMPLE", r["sample"]))
    samples = defaultdict(list)
    steps = defaultdict(list)
    mixed_samples = 0
    clock_lower, clock_upper = -math.inf, math.inf
    clock_checks = []
    for request, (kind, (send, received)) in zip(requests, spans, strict=True):
        parsed = request["PARSE"]
        sent = request["SOCKET_WRITE_FULL"]
        require(parsed["request_kind"] == kind and sent["frame"] >= parsed["frame"], "server request join mismatch")
        # tickcount is process-relative and quantized. These raw inequalities
        # merely test whether a unit-slope mapping can fit the request bounds.
        clock_lower = max(clock_lower, send * 1000 / hz - parsed["clock"])
        clock_upper = min(clock_upper, received * 1000 / hz - sent["clock"])
        clock_checks.append((send, parsed["clock"]))
        if kind == "SAMPLE":
            snapshot, serialized = request["SNAPSHOT"], request["SERIALIZED"]
            samples["rtt_ms"].append(ms(received, send))
            samples["parse_to_send_frames"].append(sent["frame"] - parsed["frame"])
            samples["snapshot_to_serialized_clock"].append(serialized["clock"] - snapshot["clock"])
            samples["parse_to_send_clock"].append(sent["clock"] - parsed["clock"])
            last = snapshot["last_applied"]
            if last:
                samples["frames_since_last_postthink"].append(snapshot["frame"] - last["frame"])
                mixed_samples += int(any(snapshot[axis] != last[axis] for axis in ("yaw", "pitch")))
        elif kind == "STEP":
            accepted = request["STEP_ACCEPTED"]
            for event in ("FIRST_INTEGRATE", "CMDSTART", "POSTTHINK_ACK", "SOCKET_WRITE_FULL"):
                if event in request:
                    steps[event].append(request[event]["frame"] - accepted["frame"])
    server_frames = [row for row in server_frames
                     if requests[0]["PARSE"]["frame"] <= row["frame"] <= requests[-1]["SOCKET_WRITE_FULL"]["frame"]]
    frame_deltas = [1000 * (b["game"] - a["game"]) for a, b in zip(server_frames, server_frames[1:])
                    if b["game"] > a["game"]]
    increments = [b["clock"] - a["clock"] for a, b in zip(server_frames, server_frames[1:])
                  if b["clock"] > a["clock"]]
    elapsed_qpc = ms(clock_checks[-1][0], clock_checks[0][0])
    elapsed_clock = clock_checks[-1][1] - clock_checks[0][1]
    return {
        "joined_requests": len(spans), "server_frame_game_ms": stats(frame_deltas),
        "server_frame_clock_raw_positive_steps": stats(increments),
        "clock_offset_raw_bounds_ms": [clock_lower, clock_upper],
        "clock_elapsed_over_qpc_elapsed": elapsed_clock / elapsed_qpc,
        "sample": {key: stats(values) for key, values in samples.items()},
        "sample_view_differs_from_last_postthink": mixed_samples,
        "step_delay_frames_from_accept": {key: stats(values) for key, values in steps.items()},
    }


def server_v2_results(path):
    with path.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    events = Counter(row["event"] for row in rows)
    require(events["DUMP_BEGIN"] and events["SAMPLE_PARSED"], "incomplete v2 server trace")
    frame_times = [
        float(row["get_gametime_seconds"]) for row in rows if row["event"] == "FRAME_ENTER"
    ]
    return {
        "request_join": "unavailable_v2",
        "event_counts": dict(events),
        "server_frame_game_ms": stats([
            (b - a) * 1000 for a, b in zip(frame_times, frame_times[1:]) if b > a
        ]),
    }


def summarize(directory):
    header, *consumer = read_jsonl(directory / "consumer.jsonl")
    pairs = list(zip(consumer, read_jsonl(directory / "receiver.jsonl"), strict=True))
    hz = header["qpc_hz"]
    protocol = header.get("training_protocol", "legacy")
    require(hz > 0, "invalid QPC frequency")
    previous_sequence = 0
    publications = []
    ab = defaultdict(lambda: defaultdict(list))
    selection_counts = defaultdict(Counter)
    block_index = 0
    frame_control_samples = 0
    pending = None

    def ms(end, start):
        return (end - start) * 1000 / hz

    for index, (c, r) in enumerate(pairs):
        require(c["command"] == r["command"] and c["sequence"] == r["sequence"], "trace join mismatch")
        require(c["send"] <= r["rx"] <= r["tx"] <= c["received"] + 1, "request ordering mismatch")
        phase, command = c["phase"], c["command"]
        if command == "STATE HEADRESET 1":
            block_index = 0
        if "hip" not in c:
            if command == "STATE SAMPLE" and phase == "timing-frame-control-sample":
                require(protocol == "2" and c["snapshot"]["phase"] == "RUNNING",
                        "FRAME control sample left Running")
                frame_control_samples += 1
            elif command == "STATE SAMPLE":
                require(phase == "timing-delayed" and pending == index - 1, "orphaned delayed SAMPLE")
                if protocol == "2":
                    require(c["snapshot"]["phase"] == "RUNNING", "delayed SAMPLE block left Running")
                if block_index > 1:
                    previous = pairs[index - 1][0]
                    ab[phase]["complete_iteration_ms"].append(ms(c["parsed"], previous["send"]))
                    ab[phase]["publication_to_sample_return_ms"].append(ms(r["action"][1], previous["ready"]))
                    ab[phase]["sample_rtt_ms"].append(ms(*reversed(r["action"])))
                pending = None
            continue
        require(c["sequence"] > previous_sequence, "frame sequence regressed")
        require(r["minimum"] <= c["ready"] <= r["selected"] <= c["hip"][-1], "frame ordering mismatch")
        previous_sequence = c["sequence"]
        f = r["candidates"][-1]
        require(f["sequence"] == c["sequence"] and f["ready"] == c["ready"], "frame join mismatch")
        publications.append(f)
        if phase not in ("timing-step", "timing-frame", "timing-delayed"):
            continue
        # Some diagnostic builds primed each block with one copied STEP in
        # place of STATE STEP. Keep it outside the 24-frame measurement block.
        if (protocol == "2" and index > 0 and command == "STEP 0"
                and pairs[index - 1][0]["command"] == "STATE HEADRESET 1"):
            require(c["snapshot"]["phase"] == "RUNNING", "priming STEP did not start Running")
            selection_counts[phase]["priming_step_frames"] += 1
            continue
        if protocol == "2":
            if phase == "timing-step":
                require(c["snapshot"]["phase"] == "RUNNING", "STEP block left Running")
            else:
                require(c["snapshot"] is None and r["sample"] == [0, 0],
                        "FRAME unexpectedly sampled state")
        block_index += 1
        if phase == "timing-delayed":
            require(pending is None, "missing delayed SAMPLE")
            pending = index
        if block_index == 1:
            continue
        result = ab[phase]
        result["request_to_hip_ms"].append(ms(c["hip"][-1], c["send"]))
        result["publication_to_hip_ms"].append(ms(c["hip"][-1], c["ready"]))
        result["request_to_publication_ms"].append(ms(c["ready"], c["send"]))
        result["minimum_to_publication_ms"].append(ms(c["ready"], r["minimum"]))
        result["publication_to_selection_ms"].append(ms(r["selected"], c["ready"]))
        counts = selection_counts[phase]
        counts["stale_candidates"] += sum(
            candidate["ready"] < r["minimum"] for candidate in r["candidates"]
        )
        counts["capture_began_before_request"] += int(f["native"][0] < c["send"])
        if phase != "timing-delayed":
            result["complete_iteration_ms"].append(ms(c["hip"][-1], c["send"]))
        if phase == "timing-step":
            require(r["sample"][0] > 0, "missing inline SAMPLE")
            result["sample_rtt_ms"].append(ms(*reversed(r["sample"])))
            result["publication_to_sample_return_ms"].append(ms(r["sample"][1], c["ready"]))
    require(pending is None and len(publications) > 1, "incomplete timing matrix")
    require(frame_control_samples in (0, 6), "incomplete FRAME control samples")
    require(all(len(ab[phase]["request_to_hip_ms"]) == 138 for phase in
                ("timing-step", "timing-frame", "timing-delayed")), "unexpected A/B sample counts")
    first, last = publications[0], publications[-1]
    return {
        "qpc_hz": hz,
        "training_protocol": protocol,
        "frame_control_samples": frame_control_samples,
        "observed_swap_fps": (last["swap"] - first["swap"]) * hz / (last["ready"] - first["ready"]),
        "phase_comparison": {case: {metric: stats(values) for metric, values in result.items()}
                             for case, result in ab.items()},
        "selection_counts": {phase: dict(counts) for phase, counts in selection_counts.items()},
        "visual": visual_results(pairs, memoryview((directory / "telemetry-luma.bin").read_bytes()), ms),
        "client": client_results(directory / "timing-client.bin", publications, pairs, hz, ms),
        "server": (server_v2_results(directory / "timing_server.csv") if protocol == "2"
                   else server_results(directory / "timing_server.csv", pairs, hz, ms)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory), indent=2))
