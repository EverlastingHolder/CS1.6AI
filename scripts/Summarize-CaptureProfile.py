"""Join the local consumer and receiver traces and summarize a capture run."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def distribution(values):
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "mean": fmean(ordered),
        **{f"p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1] for p in (50, 95, 99)},
        "max": ordered[-1],
    }


def visual_telemetry(directory, pairs, qpc_hz):
    path = directory / "telemetry-luma.bin"
    if not path.is_file():
        return None
    width, height = 320, 180
    frame_bytes = width * height
    images = memoryview(path.read_bytes())
    rows = [c for c, _ in pairs if c["phase"] == "telemetry" and "hip" in c]
    require(len(images) == len(rows) * frame_bytes, "telemetry luma size mismatch")
    group = defaultdict(list)
    first_detection_ms = []
    attempts = 0
    # Compare the static scene, omitting the crosshair, target and bottom HUD.
    positions = [y * width + x for y in range(25, 116, 4)
                 for x in range(35, 286, 4) if not (120 < x < 200 and y > 55)]
    neutral = None
    sample = 0
    previous_command = None
    for index, row in enumerate(rows):
        command = row["command"]
        offset = index * frame_bytes
        image = images[offset:offset + frame_bytes]
        if command == "STEP 0":
            neutral = [(pos, image[pos]) for pos in positions]
            sample = 0
            detected = False
            attempts += 1
            previous_command = command
            continue
        require(neutral is not None and previous_command in ("STEP 0", command), "unmatched telemetry image pair")
        previous_command = command
        sample += 1
        if sample == 1:
            first_ready = row["ready"]

        def error(dx, dy):
            shift = dy * width + dx
            return sum(abs(value - image[pos + shift]) for pos, value in neutral)

        no_motion = error(0, 0)
        # A small translation approximates the local motion of the background.
        # Equal objectives prefer the smaller displacement.
        x_range, y_range = (range(-24, 25), range(-4, 5)) if command in {"STEP 1", "STEP 2"} else (
            range(-4, 5), range(-16, 17))
        loss, _, dx, dy = min((error(dx, dy), abs(dx) + abs(dy), dx, dy) for dx in x_range for dy in y_range)
        axis_shift = dx if command in {"STEP 1", "STEP 2"} else dy
        want_positive = command in {"STEP 1", "STEP 3"}
        status = "without_detectable_motion"
        if axis_shift and no_motion and loss <= 0.95 * no_motion:
            status = "same_direction" if (axis_shift > 0) == want_positive else "opposite_direction"
        if status == "same_direction" and not detected:
            first_detection_ms.append((row["ready"] - first_ready) * 1000 / qpc_hz)
            detected = True
        group[(command, sample)].append((4 * dx, 4 * dy, status))
    return {
        "attempts_without_detected_motion": attempts - len(first_detection_ms),
        "first_detection_from_first_publication_ms": distribution(first_detection_ms) if first_detection_ms else None,
        "telemetry_host_pixel_bytes": len(rows) * 1280 * 720 * 4,
        "per_action_and_sample": {f"{command}, sample {sample}": {
            "pairs": len(results),
            **{status: sum(row[2] == status for row in results) for status in
               ("same_direction", "opposite_direction", "without_detectable_motion")},
            "dx_output_px": distribution([row[0] for row in results]),
            "dy_output_px": distribution([row[1] for row in results]),
        }
        for (command, sample), results in sorted(group.items())},
    }


def summarize(directory, warmup, load_log=None):
    header, *consumer = read_rows(directory / "consumer.jsonl")
    receiver = read_rows(directory / "receiver.jsonl")
    hz = header["qpc_hz"]
    require(hz > 0, "invalid QPC frequency")
    require(len(consumer) == len(receiver), "trace lengths differ")
    pairs = list(zip(consumer, receiver, strict=True))
    frames = [(c, r) for c, r in pairs if c["phase"] == "performance" and "hip" in c]
    require(len(frames) >= warmup + 2, "need at least two measured frames after warmup")
    first, last = frames[warmup][0], frames[-1][0]
    measured = [(c, r) for c, r in pairs if first["send"] <= c["send"] <= last["send"]]
    latency = defaultdict(list)
    reply_finish_offset = []
    skip_samples = defaultdict(list)
    start_qpc = first["send"]
    end_qpc = last["hip"][-1]
    workload = None
    if load_log is not None:
        ready, workload = read_rows(load_log)
        require(ready["ready"] and not workload["ready"], "incomplete load log")
        require(ready["qpc_frequency"] == workload["qpc_frequency"] == hz, "load QPC frequency mismatch")
        telemetry_end = max(c["hip"][-1] for c, _ in pairs if "hip" in c)
        require(workload["start_qpc"] <= frames[0][0]["send"] and telemetry_end <= workload["end_qpc"],
                "GPU workload did not cover all frame requests")
        workload = {"device": ready, "result": workload}
    seconds = (end_qpc - start_qpc) / hz
    fps_windows = [0] * int(seconds)
    publications = []
    delivered = []
    consistency = defaultdict(int)
    direction = defaultdict(list)
    previous_state_ms = None
    previous_state = None
    previous_sequence = 0
    previous_ready = 0
    previous_command = None

    def ms(end, start):
        return (end - start) * 1000 / hz

    def span(name, start, end):
        latency[name].append(ms(end, start))

    for c, r in pairs:
        require(c["command"] == r["command"] and c["sequence"] == r["sequence"], "trace join mismatch")
        require(c["send"] <= r["rx"] <= r["tx"] <= c["received"] + 1, "invalid TCP QPC ordering")
        if c["command"].startswith("STATE HEADRESET "):
            require(c["state"]["ms"] == 0, "reset did not return ms=0")
            previous_state_ms = None
            consistency["resets"] += 1
        if c["command"].startswith("STEP "):
            state = c["state"]
            require(state is not None, "missing STEP telemetry")
            require(previous_state_ms is None or state["ms"] >= previous_state_ms, "server ms regressed")
            previous_state_ms = state["ms"]
            consistency["step_replies"] += 1
            if c["phase"] == "telemetry" and c["command"] != "STEP 0" and previous_command != c["command"]:
                action = int(c["command"].split()[1])
                require(previous_command == "STEP 0" and previous_state is not None, "missing neutral sample")
                axis = "yaw" if action in (1, 2) else "pitch"
                delta = (state[axis] - previous_state[axis] + 180) % 360 - 180
                require(delta * (1 if action in (1, 4) else -1) > 0, "wrong axis direction")
                direction[c["command"]].append(delta)
            previous_state = state
        previous_command = c["command"]
        if "hip" not in c:
            if c["command"].startswith("STEP "):
                require(c["state"]["ms"] >= 3200, "missing frame before terminal")
                consistency["terminal_replies"] += 1
            continue
        require(c["sequence"] > previous_sequence and c["ready"] > previous_ready, "frame order regressed")
        previous_sequence, previous_ready = c["sequence"], c["ready"]
        f = r["candidates"][-1]
        require(f["sequence"] == c["sequence"] and f["ready"] == c["ready"], "native frame join mismatch")
        require(c["send"] <= r["minimum"] <= c["ready"] <= r["selected"] <= r["tx"], "frame timing mismatch")
        require(all(frame["ready"] < r["minimum"] for frame in r["candidates"][:-1]), "fresh frame discarded")
        require(c["received"] <= c["parsed"] <= c["hip"][0] <= c["hip"][1] <= c["hip"][2], "HIP timing mismatch")
        consistency["frame_replies"] += 1
        consistency["starts_before_freshness_gate"] += int(f["native"][0] < r["minimum"])
        if c["command"].startswith("STEP "):
            require(c["ready"] <= r["sample"][0] <= r["sample"][1] <= r["preprocess"][0], "SAMPLE out of order")
            if r["action"][0]:
                require(r["action"][0] <= r["action"][1] <= r["minimum"], "STEP ack out of order")
            consistency["step_frames"] += 1

    for c, r in measured:
        span("tcp_request", c["send"], r["rx"])
        span("tcp_reply", r["tx"], c["received"])
        span("tcp_roundtrip_outside_handler", c["send"], r["rx"] + c["received"] - r["tx"])
        span("receiver_json_and_write", r["tx"], r["sent"])
        reply_finish_offset.append(ms(c["received"], r["sent"]))
        span("consumer_json_parse", c["received"], c["parsed"])
        if r["action"][0]:
            span("bridge_action_or_reset", *r["action"])
        if r["sample"][0]:
            span("bridge_sample", *r["sample"])
        if r["minimum"]:
            span("wait_fresh_including_copies", r["minimum"], r["selected"])
            fresh = r["candidates"][-1]
            span("freshness_gate_to_publication", r["minimum"], fresh["ready"])
            span("fresh_publication_to_selected", fresh["ready"], r["selected"])
        for candidate in r["candidates"]:
            publications.append((candidate, candidate["sequence"] == c["sequence"]))
        if "hip" not in c:
            continue
        f = r["candidates"][-1]
        delivered.append(f)
        elapsed = (c["hip"][-1] - start_qpc) / hz
        if int(elapsed) < len(fps_windows):
            fps_windows[int(elapsed)] += 1
        span("request_to_hip", c["send"], c["hip"][-1])
        span("age_capture_to_hip", f["native"][0], c["hip"][-1])
        span("age_publish_to_hip", f["ready"], c["hip"][-1])
        if r["sample"][0]:
            span("publish_to_sample_request", f["ready"], r["sample"][0])
            span("publish_to_sample_reply", f["ready"], r["sample"][1])
        span("d3d12_cpu_record_submit", *r["preprocess"][:2])
        span("d3d12_fence_cpu", *r["preprocess"][1:])
        latency["d3d12_gpu_preprocess"].append(r["d3d12_gpu_ms"])
        span("hip_memcpy", *c["hip"][:2])
        span("hip_device_sync", *c["hip"][1:])

    native_names = ("producer_prepare_metadata", "producer_keyed_acquire", "wgl_lock",
                    "gl_state_and_blit", "wgl_unlock", "producer_d3d11_copy", "producer_keyed_release")
    copy_names = ("receiver_keyed_acquire", "receiver_fence_before_copy_submit", "receiver_d3d11_copy",
                  "receiver_keyed_release", "receiver_signal_flush_queue_wait_submit")
    publications = [(f, sent) for f, sent in publications if delivered[0]["sequence"] <= f["sequence"] <= delivered[-1]["sequence"]]
    for f, _ in publications:
        native_ticks = f["native"] + [f["ready"]]
        for name, begin, end in zip(native_names, native_ticks[:-1], native_ticks[1:], strict=True):
            span(name, begin, end)
        span("producer_total", native_ticks[0], native_ticks[-1])
        span("publication_to_copy_start", f["ready"], f["copy"][0])
        for name, begin, end in zip(copy_names, f["copy"][:-1], f["copy"][1:], strict=True):
            span(name, begin, end)
        span("receiver_copy_total", f["copy"][0], f["copy"][-1])
        skip_samples["copy_retries"].append(f["copy_retries"])

    for a, b in zip(delivered, delivered[1:]):
        skip_samples["publication_gap_between_deliveries"].append(b["sequence"] - a["sequence"] - 1)
        skip_samples["swap_gap_between_deliveries"].append(b["swap"] - a["swap"] - 1)
    for (a, _), (b, _) in zip(publications, publications[1:]):
        skip_samples["producer_skips_between_publications"].append(b["swap"] - a["swap"] - 1)
    begin, end = delivered[0], delivered[-1]
    swaps = end["swap"] - begin["swap"]
    published = end["sequence"] - begin["sequence"]
    skipped = swaps - published
    metadata_busy = end["metadata_busy"] - begin["metadata_busy"]
    texture_busy = end["texture_busy"] - begin["texture_busy"]
    for (a, _), (b, _) in zip(publications, publications[1:]):
        require(b["sequence"] > a["sequence"] and b["swap"] > a["swap"], "native publication order regressed")
    require(all(min(values) >= -1000 / hz for values in latency.values()), "negative stage duration")
    return {
        "seconds": seconds,
        "frame_size": [begin["width"], begin["height"]],
        "throughput": {"frames": len(delivered), "fps": len(delivered) / seconds,
                       "swaps_per_second": swaps * hz / (end["ready"] - begin["ready"]),
                       "publications_per_second": published * hz / (end["ready"] - begin["ready"]),
                       "hip_mib_per_s": len(delivered) * (1280 * 720 * 4) / (2**20 * seconds),
                       "fps_in_full_seconds": distribution(fps_windows) if fps_windows else None},
        "drops": {
            "swaps": swaps, "published": published, "delivered": len(delivered) - 1,
            "producer_skipped": skipped, "metadata_busy": metadata_busy,
            "texture_busy": texture_busy, "unclassified_producer_skips": skipped - metadata_busy - texture_busy,
            "stale_drains": sum(f["ready"] < r["minimum"] and begin["sequence"] <= f["sequence"] <= end["sequence"]
                                for _, r in measured for f in r["candidates"]),
            "terminal_selected_discards": sum(c["sequence"] is None and r["candidates"] and
                                              begin["sequence"] <= r["candidates"][-1]["sequence"] <= end["sequence"]
                                              for c, r in measured if r["candidates"]),
            "unobserved_publications": published + 1 - len(publications),
        },
        "latency_ms": {name: distribution(values) for name, values in latency.items()},
        "reply_arrival_minus_send_finish_ms": distribution(reply_finish_offset),
        "gap_distributions": {name: distribution(values) for name, values in skip_samples.items()},
        "tcp_application_bytes": {
            "request": sum(c["request_bytes"] for c, _ in measured),
            "response": sum(c["response_bytes"] for c, _ in measured),
        },
        "telemetry": dict(consistency),
        "telemetry_angle_degrees": {key: distribution(values) for key, values in direction.items()},
        "telemetry_visual": visual_telemetry(directory, pairs, hz),
        "workload": workload,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--load-log", type=Path)
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    print(json.dumps(summarize(args.directory, args.warmup, args.load_log), indent=2))
