"""Compare native client input and forced server angles in the local timing matrix."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import runpy
import struct


_TIMING = runpy.run_path(str(Path(__file__).with_name("Summarize-EnvironmentTiming.py")))
require, stats, read_jsonl = (_TIMING[name] for name in ("require", "stats", "read_jsonl"))
LUMA_WIDTH, LUMA_HEIGHT = 320, 180
LUMA_BYTES = LUMA_WIDTH * LUMA_HEIGHT
PATCH = [y * LUMA_WIDTH + x for y in range(34, 108, 6)
         for x in range(47, 274, 6) if not (116 < x < 204 and y > 55)]


def angle_delta(new, old):
    return (new - old + 180) % 360 - 180


def picture_shift(a, b, axis):
    # Find a horizontal or vertical displacement in the static background.
    # Samples are one per four output pixels and exclude the target and HUD.
    samples = [(p, a[p]) for p in PATCH]
    stride = 1 if axis == "yaw" else LUMA_WIDTH
    radius = 34 if axis == "yaw" else 28

    def loss(shift):
        return sum(abs(value - b[pos + stride * shift]) for pos, value in samples)

    zero = loss(0)
    if not zero:
        return 0
    best, _, shift = min((loss(s), abs(s), s) for s in range(-radius, radius + 1))
    return shift * 4 if best < zero * 0.95 else 0


def client_trace(path, hz):
    header, record = struct.Struct("<8s12IQ"), struct.Struct("<4I2q3f")
    with path.open("rb") as stream:
        magic, version, header_size, record_size, capacity, count, next_count, dropped, exports, hooks, error, pid, flags, frequency = header.unpack(stream.read(header.size))
        require(magic == b"CS16CTM1" and version == 1 and header_size >= header.size
                and record_size >= record.size and 0 < count <= next_count <= capacity and frequency == hz,
                "invalid client header")
        require(not dropped and not error and flags & 2 and (exports & 23) == 23 and (hooks & 23) == 23,
                "incomplete client callback trace")
        stream.seek(header_size)
        data = stream.read(count * record_size)
    require(len(data) == count * record_size, "truncated client trace")
    by_thread = defaultdict(list)
    moves, motion_inputs, publications, fallbacks = [], [], {}, []
    fallback_reasons = {1: "registration_failed", 2: "queued_poll_timeout", 3: "input_lease_expired"}
    for offset in range(0, len(data), record_size):
        committed, event, thread, flags, begin, end, pitch, yaw, third = record.unpack_from(data, offset)
        require(committed and 0 < begin <= end, "invalid client row")
        if event == 5:
            require(flags not in publications, "reused publication key")
            publications[flags] = (thread, end)
        if event == 8:
            require(flags in fallback_reasons and begin == end, "invalid SHM fallback event")
            fallbacks.append({"reason": fallback_reasons[flags], "qpc": end})
        if event in (1, 6) and flags & 1 and all(math.isfinite(a) for a in (pitch, yaw)):
            if event == 1:
                by_thread[thread].append((end, pitch, yaw))
            elif flags & 2:
                moves.append((end, pitch, yaw, bool(flags & 4)))
        if event == 7 and flags & 3 == 3:
            require(all(math.isfinite(value) for value in (pitch, yaw, third)), "invalid movement command")
            motion_inputs.append((end, pitch, yaw, third, flags >> 8 & 0xFFFF))
    require(moves and by_thread and publications, "missing client events")
    for events in by_thread.values():
        events.sort()
    require(len(fallbacks) <= 1, "repeated SHM fallback in one session")
    return pid, sorted(moves), by_thread, publications, sorted(motion_inputs), fallbacks


def server_trace(path, pairs, to_ms, protocol="legacy"):
    entries = defaultdict(dict)
    frames = []
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            event = row["event"]
            row["frame"] = int(row["server_frame"])
            row["clock"] = int(row["tickcount_raw"])
            if event == "FRAME_ENTER":
                frames.append(row)
            elif event not in ("INPUT_READ", "INPUT_POLL", "POSTTHINK_APPLIED"):
                entries[int(row["request_id"])][event] = row
    require(any("DUMP_BEGIN" in rows for rows in entries.values()), "incomplete server trace")
    if protocol == "2":
        # V2 START/CONTROL are separate RPCs. The consumer action span cannot
        # identify them individually; do not manufacture a legacy request join.
        reset_targets = {}
        for c, _ in pairs:
            if c["command"] == "STATE HEADRESET 1" and "control_trial" in c:
                # Independent expected view of HEAD scenario 1 (distance 320).
                reset_targets[c["control_trial"]] = {"yaw": 0.0, "pitch": math.degrees(math.atan(10 / 320))}
        games = [float(f["get_gametime_seconds"]) for f in frames]
        return {}, reset_targets, stats([(b - a) * 1000 for a, b in zip(games, games[1:]) if b > a]), None
    requests = [rows for rows in entries.values()
                if rows.get("PARSE", {}).get("request_kind") in ("RESET", "STEP", "SAMPLE")]
    requests_to_match = []
    for i, (c, r) in enumerate(pairs):
        if r["action"][0] and c["command"] != "STATE TIMINGDUMP":
            command = c["command"].removeprefix("STATE ").split()[0]
            requests_to_match.append((i, "RESET" if command.startswith("HEADRESET") else command, r["action"]))
        if r["sample"][0]:
            requests_to_match.append((i, "SAMPLE", r["sample"]))
    lower, upper = -math.inf, math.inf
    steps = {}
    reset_targets = {}
    for rows, (index, kind, (sent, received)) in zip(requests, requests_to_match, strict=True):
        parsed, socket = rows["PARSE"], rows["SOCKET_WRITE_FULL"]
        require(parsed["request_kind"] == kind and socket["frame"] >= parsed["frame"],
                "server request join mismatch")
        lower = max(lower, to_ms(sent) - parsed["clock"] - 1)
        upper = min(upper, to_ms(received) - socket["clock"] + 1)
        if kind == "STEP":
            require(int(rows["STEP_ACCEPTED"]["action"]) == int(pairs[index][0]["command"].split()[-1]),
                    "wrong server action id")
            steps[index] = rows
        elif kind == "RESET" and "control_trial" in pairs[index][0]:
            reset_targets[pairs[index][0]["control_trial"]] = rows["RESET_TARGET"]
    frame_range = range(requests[0]["PARSE"]["frame"], requests[-1]["SOCKET_WRITE_FULL"]["frame"] + 1)
    games = [float(f["get_gametime_seconds"]) for f in frames if f["frame"] in frame_range]
    return steps, reset_targets, stats([(b - a) * 1000 for a, b in zip(games, games[1:]) if b > a]), (
        (lower, upper) if lower <= upper else None
    )


def first_angle_effect(previous, events, axis_index, sign, ms, threshold=0.10):
    """Return first signed change or first confirmed 45 ms stable suffix."""
    if not events or previous is None:
        return None
    if sign:
        for event in events:
            if angle_delta(event[axis_index], previous[axis_index]) * sign >= threshold:
                return event[0]
            previous = event
        return None
    last = events[-1]
    start = len(events) - 1
    while start and abs(angle_delta(events[start - 1][axis_index], last[axis_index])) < threshold:
        start -= 1
    for event in events[start:]:
        if ms(event[0] - events[start][0]) >= 45:
            return event[0]
    return None


def summarize_group(group, counts):
    eligible = counts["trials"] - counts["effect_ineligible"]
    return {
        "counts": dict(counts),
        **{name: stats(values) for name, values in group.items()},
        "effect_observation": {
            name: {"eligible": eligible, "ineligible": counts["effect_ineligible"],
                   "detected": len(group.get(name, ())),
                   "unresolved_in_window": eligible - len(group.get(name, ()))}
            for name in ("usercmd_effect_ms", "camera_effect_ms", "visual_effect_ms")
        },
    }


def summarize(directory, expected_mode):
    header, *consumer = read_jsonl(directory / "consumer.jsonl")
    consumer = [row for row in consumer if "command" in row]
    pairs = list(zip(consumer, read_jsonl(directory / "receiver.jsonl"), strict=True))
    hz = header["qpc_hz"]
    require(hz > 0, "invalid QPC frequency")
    ms = lambda ticks: ticks * 1000 / hz
    pid, commands, camera, events, _, fallbacks = client_trace(directory / "timing-client.bin", hz)
    command_times = [event[0] for event in commands]
    camera_times = {thread: [row[0] for row in rows] for thread, rows in camera.items()}
    protocol = header.get("training_protocol", "legacy")
    steps, reset_targets, server_period, epoch = server_trace(directory / "timing_server.csv", pairs, ms, protocol)
    direct = expected_mode in ("direct", "shm")
    timing_key = "local_input" if direct else "action"
    if direct:
        require(all(pairs[i][0]["command"] == "STATE STEP 0" for i in steps),
                "direct matrix sent action STEP to HLDS")
    shared = shared_trace(directory, hz) if expected_mode == "shm" else None
    shared_ticks = [row["publish_qpc"] for row in shared["commands"]] if shared else []
    pixels = memoryview((directory / "telemetry-luma.bin").read_bytes())
    trials = defaultdict(lambda: defaultdict(list))
    resets = {}
    pixel_index = 0
    emitted = 0
    previous_seq = 0
    first_captured = last_captured = None
    for i, (c, r) in enumerate(pairs):
        require(c["command"] == r["command"] and c["sequence"] == r["sequence"], "command trace join mismatch")
        if "control_trial" not in c:
            continue
        trial = c["control_trial"]
        if c["command"] == "STATE HEADRESET 1":
            require(c["state"]["ms"] == 0, "reset did not start at zero")
            resets[trial] = c["state"]
            continue
        f = r["candidates"][-1]
        sequence = c["sequence"]
        require(sequence > previous_seq and f["sequence"] == sequence and f["ready"] == c["ready"], "capture mismatch")
        previous_seq = sequence
        if first_captured is None:
            first_captured = f
        last_captured = f
        thread, publication = events[sequence]
        require(publication == f["ready"], "client publication QPC mismatch")
        ci = bisect_right(camera_times[thread], f["native"][0]) - 1
        require(ci >= 0, "missing camera frame")
        picture = pixels[pixel_index * LUMA_BYTES:(pixel_index + 1) * LUMA_BYTES]
        pixel_index += 1
        trials[trial][c["control_segment"]].append((i, c, r, f, camera[thread][ci], picture))
    require(pixel_index * LUMA_BYTES == len(pixels), "grayscale trace length mismatch")
    require(trials and set(trials) == set(resets) == set(reset_targets), "unmatched trial resets")

    metrics = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(Counter)
    rejected = []
    reset_ack_diff = 0
    commands_in_window = []
    first_publish = last_publish = None
    for trial, segments in trials.items():
        require(list(segments) == list(range(10)), "missing control segment")
        neutral = segments[0][-1][4]
        reset_target = reset_targets[trial]
        reset_ack_diff += int(any(abs(angle_delta(resets[trial][name], float(reset_target[name]))) > 0.75
                                  for name in ("pitch", "yaw")))
        if any(abs(angle_delta(neutral[axis], float(reset_target[name]))) > 0.75
               for axis, name in ((1, "pitch"), (2, "yaw"))):
            rejected.append(trial)
            continue
        initial_action = int(segments[1][0][1]["command"].split()[-1])
        axis = "yaw" if initial_action in (1, 2) else "pitch"
        axis_index = 2 if axis == "yaw" else 1
        for segment in range(1, 9):
            frames = segments[segment]
            previous = segments[segment - 1][-1]
            index, first, r, f, _, _ = frames[0]
            kind = first["control_kind"]
            start, ack = r[timing_key]
            finish = segments[segment + 1][0][2][timing_key][0]
            require(0 < start <= ack and finish > start, "invalid command boundaries")
            step = steps[index] if not direct and protocol != "2" else {}
            action = int(first["command"].split()[-1])
            sign = (1 if action in (1, 4) else -1) if action else 0
            key = f"{axis}.{kind}"
            result, count = metrics[key], counts[key]
            count["trials"] += 1
            prior_segment = segments[segment - 1]
            old_action = int(prior_segment[-1][1]["command"].split()[-1])
            old_sign = (1 if old_action in (1, 4) else -1) if old_action else 0
            old_end = prior_segment[-1][4]
            old_begin = next(row[4] for row in prior_segment if ms(old_end[0] - row[4][0]) <= 70)
            prior_motion = angle_delta(old_end[axis_index], old_begin[axis_index]) * old_sign >= 0.10
            if old_sign and not prior_motion:
                count["prior_direction_unresolved"] += 1
            result["duration_ms"].append(ms(finish - start))
            result["local_publish_ms" if shared else "file_publish_ms" if direct else "ack_ms"].append(ms(ack - start))
            shared_ack = None
            if shared:
                position = bisect_left(shared_ticks, start)
                require(position < len(shared_ticks) and shared_ticks[position] <= ack,
                        "missing publication for command change")
                seq = shared["commands"][position]["seq"]
                if read := shared["read"].get(seq):
                    result["send_to_read_ms"].append(ms(read["read_qpc"] - start))
                else:
                    count["missing_read_ack"] += 1
                shared_ack = shared["applied"].get(seq)
                if shared_ack:
                    result["send_to_apply_ms"].append(ms(shared_ack["apply_qpc"] - start))
                    result["read_to_apply_ms"].append(ms(shared_ack["apply_qpc"] - shared_ack["read_qpc"]))
                else:
                    count["missing_input_ack"] += 1
            result["first_frame_ms"].append(ms(first["ready"] - start))
            accepted = step.get("STEP_ACCEPTED")
            if accepted:
                result["server_accept_to_postthink_ticks"].append(step["POSTTHINK_ACK"]["frame"] - accepted["frame"])
            for event in ("FIRST_INTEGRATE", "STUFF_CMD_SENT"):
                if event not in step:
                    continue
                emitted += int(event == "STUFF_CMD_SENT")
                row = step[event]
                result[f"{event.lower()}_ticks_after_accept"].append(row["frame"] - accepted["frame"])
                if epoch is not None:
                    result[f"send_to_{event.lower()}_estimated_ms"].append(
                        row["clock"] + sum(epoch) / 2 - ms(start))

            lo, hi = bisect_left(command_times, start), bisect_left(command_times, finish)
            commands_in_window.extend(commands[lo:hi])
            current = [row[4] for row in frames if start <= row[4][0] < finish]
            admissible = sign != 0 or prior_motion
            if not admissible:
                count["effect_ineligible"] += 1
            move_effect = first_angle_effect(commands[lo - 1] if lo else None, commands[lo:hi],
                                             axis_index, sign, ms) if admissible else None
            camera_effect = first_angle_effect(previous[4], current, axis_index, sign, ms) if admissible else None
            for metric, tick in (("usercmd_effect_ms", move_effect), ("camera_effect_ms", camera_effect)):
                if tick is not None:
                    result[metric].append(ms(tick - start))
                    if shared_ack and tick >= shared_ack["apply_qpc"]:
                        result["apply_to_" + metric].append(ms(tick - shared_ack["apply_qpc"]))
            result["camera_displacement_deg"].append(
                angle_delta(frames[-1][4][axis_index], previous[4][axis_index]) * (sign or 1))
            if sign and camera_effect is not None:
                moving = [row for row in current if row[0] >= camera_effect]
                if len(moving) >= 2 and ms(moving[-1][0] - moving[0][0]) >= 35:
                    result["camera_rate_deg_s"].append(
                        sign * angle_delta(moving[-1][axis_index], moving[0][axis_index])
                        * 1000 / ms(moving[-1][0] - moving[0][0]))
            if sign:
                visual_sign = sign if axis == "yaw" else -sign
                reference = previous[-1]
                reference_camera = previous[4]
                for j, (_, c, _, frame, cam, image) in enumerate(frames):
                    if cam[0] >= start:
                        shift = picture_shift(reference, image, axis)
                        camera_step = sign * angle_delta(cam[axis_index], reference_camera[axis_index])
                        matched = shift * visual_sign > 0 and camera_step >= 0.10
                        if shift * visual_sign > 0 and not matched:
                            count["unconfirmed_visual_shift"] += 1
                        if j == 0:
                            count["first_visual_expected" if matched else "first_visual_opposite"
                                  if shift * visual_sign < 0 and camera_step <= -0.10
                                  else "first_visual_unresolved"] += 1
                        if matched:
                            result["visual_effect_ms"].append(ms(c["ready"] - start))
                            result["visible_camera_to_capture_ms"].append(ms(frame["native"][0] - cam[0]))
                            result["visible_capture_to_publication_ms"].append(ms(c["ready"] - frame["native"][0]))
                            if shared_ack and cam[0] >= shared_ack["apply_qpc"]:
                                result["apply_to_visual_publication_ms"].append(ms(c["ready"] - shared_ack["apply_qpc"]))
                            break
                    reference = image
                    reference_camera = cam
            elif prior_motion:
                last = frames[-1]
                stable_start = len(frames) - 1
                while stable_start > 0:
                    row = frames[stable_start - 1]
                    if (abs(angle_delta(row[4][axis_index], last[4][axis_index])) >= 0.10
                            or picture_shift(last[-1], row[-1], axis)):
                        break
                    stable_start -= 1
                for row in frames[stable_start:]:
                    if ms(row[1]["ready"] - frames[stable_start][1]["ready"]) >= 45:
                        result["visual_effect_ms"].append(ms(row[1]["ready"] - start))
                        break
            for _, c, _, _, cam, _ in frames:
                camera_angle = cam[axis_index]
                result["sample_camera_difference_deg"].append(abs(angle_delta(c["state"][axis], camera_angle)))
                count["captured"] += 1
                if c["state"]["ms"] >= 3200:
                    count["terminal"] += 1
            if first_publish is None:
                first_publish = f
            last_publish = frames[-1][3]
    require(first_publish is not None, "no trial passed reset check")
    require(commands_in_window, "no active usercmd during control windows")
    if protocol != "2":
        require((expected_mode == "client") == (emitted > 0), "server trace disagrees with requested control path")
    publications = last_captured["sequence"] - first_captured["sequence"] + 1
    swaps = last_captured["swap"] - first_captured["swap"] + 1
    turn_visual_effect = [
        value for key, group in metrics.items()
        if key.split(".", 1)[1] in ("hold", "windup", "reverse", "alternate")
        for value in group.get("visual_effect_ms", ())
    ]
    return {
        "mode": expected_mode,
        "training_protocol": protocol,
        "server_request_join": "unavailable_v2" if protocol == "2" else "legacy",
        **({"shared_input": {**shared["summary"], "poll_fallbacks": fallbacks}} if shared else {}),
        "pid": pid, "trials": len(trials), "trials_rejected_at_reset": rejected,
        "reset_acks_off_target": reset_ack_diff,
        "observed_swap_fps": (last_publish["swap"] - first_publish["swap"]) * 1000
                             / ms(last_publish["ready"] - first_publish["ready"]),
        "server_period_game_ms": server_period,
        "joined_frames": pixel_index,
        "swaps_without_publication": swaps - publications,
        "publications_without_delivered_frame": publications - pixel_index,
        "server_relay_marks": None if protocol == "2" else emitted,
        "server_step_requests": None if protocol == "2" else len(steps),
        "server_clock_alignment_width_ms": epoch[1] - epoch[0] if epoch is not None else None,
        "foreground_usercmd": sum(event[3] for event in commands_in_window),
        "active_usercmd": len(commands_in_window),
        "foreground_usercmd_full_session": sum(event[3] for event in commands),
        "active_usercmd_full_session": len(commands),
        "turn_visual_effect_ms": stats(turn_visual_effect),
        "metrics": {key: summarize_group(group, counts[key])
                    for key, group in sorted(metrics.items())},
    }


def shared_trace(directory, hz):
    """Join transport events by the monotonic sequence, excluding watchdog releases."""
    payload = json.loads((directory / "shm-input.json").read_text(encoding="utf-8"))
    commands, records = payload["commands"], payload["acks"]
    by_seq = {row["seq"]: row for row in commands}
    require(list(by_seq) == sorted(set(by_seq)) and len(by_seq) == len(commands),
            "shared-memory publications must be strictly increasing")
    require(all(row["flags"] in (1, 2, 4, 8, 16, 32) for row in records), "unknown SHM acknowledgement flags")
    applied, read = {}, {}
    releases = defaultdict(list)
    for row in records:
        published = by_seq.get(row["seq"])
        require(published and row["generation"] == published["generation"]
                and row["publish_qpc"] == published["publish_qpc"], "unmatched SHM acknowledgement")
        require(row["publish_qpc"] <= row["read_qpc"], "invalid SHM read QPC")
        if row["flags"] == 8:
            require(row["apply_qpc"] == 0 and row["seq"] not in read
                    and row["mask"] == published["mask"], "invalid independent read acknowledgement")
            read[row["seq"]] = row
            continue
        require(row["apply_qpc"] == 0 or row["read_qpc"] <= row["apply_qpc"], "invalid SHM apply QPC")
        if row["flags"] == 1:
            require(row["seq"] in read and row["read_qpc"] == read[row["seq"]]["read_qpc"]
                    and row["apply_qpc"] != 0, "application ACK without matching read")
            require(row["seq"] not in applied and row["mask"] == published["mask"],
                    "duplicate or mismatched application ACK")
            applied[row["seq"]] = row
        elif row["flags"] in (2, 16, 32):
            require(row["mask"] == 0, "fail-safe queued nonneutral input")
            releases[{2: "watchdog", 16: "generation", 32: "abandoned_mutex"}[row["flags"]]].append(row)
    ms = lambda ticks: ticks * 1000 / hz
    changed = [row["seq"] for i, row in enumerate(commands)
               if i == 0 or any(row[key] != commands[i - 1][key] for key in ("mask", "generation"))]
    summary = {
        "published": len(commands), "read": len(read), "applied": len(applied),
        "changed_published": len(changed), "changed_read": sum(seq in read for seq in changed),
        "changed_applied": sum(seq in applied for seq in changed),
        "without_read_ack": sorted(set(by_seq) - set(read)),
        "read_without_apply_ack": sorted(set(read) - set(applied)),
        "without_apply_ack": sorted(set(by_seq) - set(applied)),
        "counters": {key: payload[key] for key in ("polls", "timeouts", "skipped", "applied_mask", "lost_acks", "status")},
        "publish_to_read_ms": stats([ms(row["read_qpc"] - row["publish_qpc"]) for row in read.values()]),
        "read_to_apply_ms": stats([ms(row["apply_qpc"] - row["read_qpc"]) for row in applied.values()]),
        "publish_to_apply_ms": stats([ms(row["apply_qpc"] - row["publish_qpc"]) for row in applied.values()]),
        "changed_publish_to_apply_ms": stats([ms(applied[seq]["apply_qpc"] - applied[seq]["publish_qpc"])
                                              for seq in changed if seq in applied]),
        "lease_release_ms": stats([ms(row["apply_qpc"] - row["publish_qpc"])
                                   for row in releases["watchdog"] if row["apply_qpc"]]),
        "release_events": dict(releases),
    }
    return {"commands": commands, "read": read, "applied": applied, "summary": summary}


def summarize_movement(directory, shared=False):
    header, *consumer = read_jsonl(directory / "consumer.jsonl")
    consumer = [row for row in consumer if "command" in row]
    pairs = list(zip(consumer, read_jsonl(directory / "receiver.jsonl"), strict=True))
    hz = header["qpc_hz"]
    ms = lambda ticks: ticks * 1000 / hz
    shared = shared_trace(directory, hz) if shared else None
    pid, angles, _, _, commands, fallbacks = client_trace(directory / "timing-client.bin", hz)
    require(commands, "movement logger did not record valid active usercmd")
    protocol = header.get("training_protocol", "legacy")
    steps, _, period, epoch = server_trace(directory / "timing_server.csv", pairs, ms, protocol)
    if protocol != "2":
        require(epoch is not None, "server clock alignment unavailable")
    require(all(pairs[i][0]["command"] == "STATE STEP 0" and "STUFF_CMD_SENT" not in r
                for i, r in steps.items()), "direct probe used a server input relay")
    with (directory / "timing_server.csv").open(encoding="utf-8") as stream:
        server_rows = list(csv.DictReader(stream))
        if protocol == "2":
            require(all(int(r["action"]) == 0 for r in server_rows if r["event"] == "CONTROL_ACCEPTED"),
                    "SHM movement probe sent nonneutral server control")
        server = [(int(r["tickcount_raw"]) + sum(epoch) / 2,
                   tuple(float(r[f"origin_{axis}"]) for axis in "xyz"),
                   tuple(float(r[f"velocity_{axis}"]) for axis in "xyz"))
                  for r in server_rows if r["event"] == "POSTTHINK_APPLIED"] if epoch is not None else []
    phases = defaultdict(list)
    for c, r in pairs:
        require(c["command"] == r["command"] and c["sequence"] == r["sequence"], "movement trace join mismatch")
        if "movement_phase" in c:
            phases[c["movement_phase"]].append((c, r))
    result = {}
    starts = [(label, rows[0][1]["local_input"][0] or rows[0][0]["send"])
              for label, rows in phases.items()]
    starts.append(("", next(reversed(phases.values()))[-1][0]["hip"][-1]))
    for (phase, begin), (_, end) in zip(starts, starts[1:]):
        rows = [row for row in commands if begin <= row[0] < end]
        positions = [row for row in server if ms(begin) <= row[0] < ms(end)]
        views = [row for row in angles if begin <= row[0] < end]
        publications = [r["local_input"][1] for _, r in phases[phase] if r["local_input"][1]]
        stop = {}
        if phase in ("stop", "final_stop") and publications:
            neutral = next((row for row in rows if all(abs(x) <= 1 for x in row[1:4])), None)
            if shared:
                release = next((row for row in shared["commands"]
                                if begin <= row["publish_qpc"] <= publications[0] and row["mask"] == 0), None)
                if release is not None:
                    applied = shared["applied"].get(release["seq"])
                    start = release["publish_qpc"]
                    stop["publish_to_neutral_ack_ms"] = ms(applied["apply_qpc"] - start) if applied else None
                    stop["publish_to_neutral_usercmd_ms"] = ms(neutral[0] - start) if neutral else None
            elif neutral:
                stop["send_to_first_neutral_usercmd_ms"] = ms(neutral[0] - begin)
        result[phase] = {
            **stop,
            "qpc": [begin, end],
            "duration_ms": ms(end - begin), "usercmds": len(rows), "game_position_samples": len(positions),
            "local_publications": len(publications), "last_local_publication_qpc": max(publications, default=None),
            "forward_positive": sum(row[1] > 1 for row in rows), "forward_negative": sum(row[1] < -1 for row in rows),
            "right_positive": sum(row[2] > 1 for row in rows),
            "forward_and_right": sum(row[1] > 1 and row[2] > 1 for row in rows),
            "jump_and_duck": sum(row[4] & 6 == 6 for row in rows),
            "yaw_delta_deg": angle_delta(views[-1][2], views[0][2]) if views else None,
            "origin_first": positions[0][1] if positions else None,
            "origin_last": positions[-1][1] if positions else None,
            "distance_xy": math.dist(positions[0][1][:2], positions[-1][1][:2]) if positions else None,
            "speed_last": math.hypot(*positions[-1][2][:2]) if positions else None,
            "last_move": list(rows[-1][1:4]) if rows else None,
        }
    writer_stall = result["writer_stall"]
    fault = phases["failed_stop_publish"][0][0].get("writer_fault")
    if shared:
        require(fault and fault["writer_exit_qpc"] > fault["writer_publication_qpc"]
                and fault["writer_pid"] != pid, "writer crash not recorded")
    lease_start = fault["writer_publication_qpc"] if fault else result["before_writer_stall"]["last_local_publication_qpc"]
    require(lease_start and not writer_stall["local_publications"], "writer stall not isolated")
    samples = [row for row in commands if lease_start <= row[0] < writer_stall["qpc"][1]]
    active = next((i for i, row in enumerate(samples) if abs(row[1]) > 1), None)
    released = next((row[0] for row in samples[active + 1:] if all(abs(x) <= 1 for x in row[1:4])),
                    None) if active is not None else None
    stall_tail = [row for row in angles if ms(writer_stall["qpc"][1] - row[0]) >= 0
                  and ms(writer_stall["qpc"][1] - row[0]) <= 150]
    before_f = phases["settle"][0][1]["candidates"][-1]
    after_f = phases["final_stop"][-1][1]["candidates"][-1]
    return {
        **({"shared_input": {**shared["summary"], "poll_fallbacks": fallbacks}} if shared else {}),
        "pid": pid, "server_step_requests": None if protocol == "2" else len(steps), "game_period_ms": period,
        "training_protocol": protocol, "server_position_analysis_available": epoch is not None,
        "observed_swap_fps": (after_f["swap"] - before_f["swap"]) * 1000 / ms(after_f["ready"] - before_f["ready"]),
        "foreground_usercmd": sum(row[3] for row in angles), "active_usercmd": len(angles),
        "clock_alignment_width_ms": epoch[1] - epoch[0] if epoch is not None else None,
        "stall_last_publish_to_movement_release_ms": ms(released - lease_start) if released else None,
        "stall_tail_yaw_delta_deg": angle_delta(stall_tail[-1][2], stall_tail[0][2]) if stall_tail else None,
        "writer_fault": fault,
        "stall_writer_exit_to_movement_release_ms": ms(released - fault["writer_exit_qpc"]) if fault and released else None,
        "blocked_stop_publish_tested": not shared and "failed_stop_publish" in result,
        "phases": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mode", choices=("server", "client", "direct", "direct-movement", "shm", "shm-movement"), required=True)
    args = parser.parse_args()
    if args.mode.endswith("-movement"):
        output = summarize_movement(args.directory, args.mode == "shm-movement")
    else:
        output = summarize(args.directory, args.mode)
    print(json.dumps(output, indent=2))
