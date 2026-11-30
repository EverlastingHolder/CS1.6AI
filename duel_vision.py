"""Train from rendered aim_ak-colt frames and audit real-client duels locally."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, suppress
import ctypes
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import subprocess
from threading import Event
import time

import numpy as np
from PIL import Image

from duel_bridge import DuelBridge
from duel_vision_window import GameWindow


FORWARD = 0x11


def pixels_to_angle(dx: float, dy: float, frame: np.ndarray, focal: float) -> tuple[float, float]:
    height, width = frame.shape[:2]
    return (math.degrees(math.atan(dx * width / (height * focal))),
            math.degrees(math.atan(dy / focal)))


def turn_mouse(game: GameWindow, yaw: float, pitch: float, args) -> None:
    game.turn(round(yaw / args.mouse_yaw), round(pitch / args.mouse_pitch))


def cycle_forward(game: GameWindow, enabled: bool) -> None:
    game.key(FORWARD, enabled)


def qpc() -> int:
    ticks = ctypes.c_longlong()
    if not ctypes.windll.kernel32.QueryPerformanceCounter(ctypes.byref(ticks)):
        raise ctypes.WinError()
    return ticks.value


def observe(call, trace):
    if trace is None:
        return call()
    before = qpc()
    state = call()
    after = qpc()
    print(json.dumps({"before_qpc": before, "after_qpc": after, "state": asdict(state)}),
          file=trace)
    return state


def observer_tick(bridge: DuelBridge, stop: Event, trace=None):
    while not stop.is_set():
        state = observe(lambda: bridge.step("wait"), trace)
        if state.outcome != "ongoing":
            return state
    return None


def open_game(args) -> GameWindow:
    game = GameWindow(args.window, args.pid, getattr(args, "capture", "mss"))
    try:
        game.activate()
    except BaseException:
        game.close()
        raise
    return game


def connect(args) -> None:
    with open_game(args) as game:
        if not args.already_connected:
            game.console(f"connect 127.0.0.1:{args.game_port}", already_open=args.console_open)
            time.sleep(4)
        game.tap(0x1C)
        time.sleep(0.5)
        game.tap(0x03)
        time.sleep(0.4)
        game.tap(0x02)


def clear_client_movement(game: GameWindow, *, enable_mouse_look=False) -> None:
    # Clear GoldSrc's latched movement even when this process did not press it.
    releases = ("-forward", "-back", "-moveleft", "-moveright")
    commands = ("+mlook", *releases) if enable_mouse_look else releases
    game.console(";".join(commands))


def label_target(state, frame, focal: float):
    invisible = (math.nan,) * 4
    if not state.opponent_visible or not state.shooting:
        return invisible
    yaw = math.radians(state.opponent_yaw)
    distance = max(1.0, state.opponent_distance)
    pitch = math.radians(state.shooting.opponent_head_pitch) + math.atan2(14.0, distance)
    height, width = frame.shape[:2]
    depth = distance * math.cos(yaw)
    if depth <= 1.0:
        return invisible
    scale = height * focal / depth
    x = 0.5 - math.tan(yaw) * height * focal / width
    y = 0.5 + math.tan(pitch) * focal / math.cos(yaw)
    box_width = 30.0 * scale / width
    box_height = 64.0 * scale / height
    if not (0.05 < x < 0.95 and 0.08 < y < 0.83):
        return invisible
    return x, y, min(box_width, 1.0), min(box_height, 1.0)


def calibrate(args) -> None:
    with open_game(args) as game, DuelBridge(port=args.port) as bridge:
        bridge.ping()
        first = bridge.reset(args.scenarios[0])
        first = bridge.step("wait")
        before = game.frame()
        game.turn(250, 100)
        after = bridge.step("wait")
        frame = game.frame()
        yaw_delta = (after.yaw - first.yaw + 180) % 360 - 180
        print(json.dumps({
            "before": [first.yaw, first.pitch, first.opponent_yaw, first.opponent_distance],
            "after": [after.yaw, after.pitch, after.opponent_yaw, after.opponent_distance],
            "mouse_yaw": abs(yaw_delta / 250), "mouse_pitch": (after.pitch - first.pitch) / 100,
            "target_before": label_target(first, before, args.focal),
            "target_after": label_target(after, frame, args.focal),
        }), flush=True)
        image = Image.fromarray(frame)
        image.thumbnail((1000, 740))
        image.save(args.output)


def collect(args) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    random = np.random.default_rng(args.seed)
    with open_game(args) as game, DuelBridge(port=args.port) as bridge:
        bridge.ping()
        for repeat in range(args.repeats):
            for scenario in args.scenarios:
                file = args.output / f"{repeat:02d}-{scenario}.npz"
                if file.exists():
                    continue
                game.release()
                state = bridge.reset(scenario)
                frames, labels = [], []
                for step in range(args.samples):
                    if state.outcome != "ongoing":
                        break
                    frame = game.frame()
                    target = label_target(state, frame, args.focal)
                    frames.append(np.asarray(Image.fromarray(frame).resize(
                        (args.capture_width, round(frame.shape[0] * args.capture_width / frame.shape[1])),
                        Image.Resampling.BILINEAR,
                    )))
                    labels.append(target)
                    # During collection only, the bridge labels the images and varies the view.
                    if step % 3 == 0 and state.opponent_visible:
                        x_offset = random.uniform(-28.0, 28.0)
                        y_offset = random.uniform(-8.0, 8.0)
                        turn_mouse(game, -state.opponent_yaw + x_offset,
                                   state.shooting.opponent_head_pitch + y_offset, args)
                    elif not state.opponent_visible and step % 4 == 0:
                        turn_mouse(game, float(random.choice((-18.0, 18.0))), -state.pitch * 0.6, args)
                    cycle_forward(game, step % 12 < 4 and (not state.opponent_visible or repeat % 2 == 1))
                    state = bridge.step("wait")
                game.release()
                if not frames:
                    raise RuntimeError(f"No frames were recorded for {scenario}.")
                np.savez_compressed(file, frames=np.stack(frames), targets=np.asarray(labels, dtype=np.float32))
                print(json.dumps({"scenario": scenario, "count": len(frames),
                                  "visible": sum(math.isfinite(label[0]) for label in labels)}), flush=True)


class FramePolicy:
    def __init__(self, game: GameWindow, detector, args, trace=None):
        self.game = game
        self.detector = detector
        self.args = args
        self.trace = trace
        self.last_seen = self.moving_until = time.perf_counter()
        self.last_fire = -math.inf
        self.next_turn = 0.0
        self.scan_bearing = 0.0
        self.aligned = deque(maxlen=3 if args.stable_aim else 2)
        self.latest_turn = -math.inf
        self.frame_ms = []
        self.requests = 0
        self.detector_frames = 0
        self.centered_frames = 0
        self.max_confidence = 0.0
        self.started_at = self.last_seen

    def seek(self, now: float) -> None:
        self.aligned.clear()
        since_sight = now - self.last_seen
        if since_sight < 0.24:
            cycle_forward(self.game, False)
            return
        if since_sight < 3.0:
            desired_bearing = 58 * math.sin(math.tau * (since_sight - 0.24) / 2.8)
        else:
            desired_bearing = 78.0 * (since_sight - 3.0)
        if now >= self.next_turn:
            yaw = float(np.clip(desired_bearing - self.scan_bearing, -10.0, 10.0))
            turn_mouse(self.game, yaw, 0.0, self.args)
            self.latest_turn = now
            self.scan_bearing += yaw
            self.next_turn = now + 0.045
        forward = abs((self.scan_bearing + 180) % 360 - 180) < 27 and (since_sight % 1.45) < 0.95
        cycle_forward(self.game, forward)
        if forward:
            self.moving_until = now + self.args.settle

    def play_frame(self) -> None:
        began = time.perf_counter()
        frame = self.game.frame()
        target = self.detector.predict(frame)
        now = time.perf_counter()
        self.frame_ms.append((now - began) * 1000)
        if target is not None:
            self.max_confidence = max(self.max_confidence, target.confidence)
        if target is None or target.confidence < self.args.confidence:
            self.seek(now)
            return
        self.detector_frames += 1
        self.last_seen = now
        self.scan_bearing = 0.0
        dx, dy = target.x - 0.5, target.y - 0.5
        close_distance = target.width >= self.args.min_width
        advancing = not close_distance and abs(dx) < 0.13
        cycle_forward(self.game, advancing)
        if advancing:
            self.moving_until = now + self.args.settle
        centered = (abs(dx) < max(0.0010, self.args.horizontal_gate * target.width)
                    and abs(dy) < max(0.0030, self.args.vertical_gate * target.height))
        tracking_ok = centered
        if self.args.stable_aim:
            # Keep aiming at moving targets. Fire only once the latest frames agree
            # that the crosshair stayed on the target after the last mouse input.
            tracking_ok &= now - self.latest_turn >= 0.055
        if self.trace is not None:
            self.trace.write(json.dumps({
                "elapsed": now - self.started_at, "x": dx, "y": dy, "width": target.width,
                "height": target.height, "confidence": target.confidence,
                "centered": centered, "moving": now < self.moving_until, "at_range": close_distance,
            }) + "\n")
        self.centered_frames += centered
        self.aligned.append((tracking_ok, dx, dy))
        if now >= self.next_turn:
            if not centered:
                yaw, pitch = pixels_to_angle(dx, dy, frame, self.args.focal)
                turn_mouse(self.game, float(np.clip(yaw * self.args.aim_gain, -17, 17)),
                           float(np.clip(pitch * self.args.aim_gain, -9, 9)), self.args)
                self.latest_turn = now
                self.next_turn = now + 0.045
                return
            if (len(self.aligned) == self.aligned.maxlen and all(item[0] for item in self.aligned)
                    and (not self.args.stable_aim or
                         np.ptp([item[1] for item in self.aligned]) <= 0.16 * target.width)
                    and now >= self.moving_until
                    and now - self.last_fire >= self.args.shot_gap and close_distance):
                self.game.shot()
                self.last_fire = time.perf_counter()
                self.requests += 1
                self.aligned.clear()


def evaluate(args) -> None:
    import torch
    from duel_vision_model import VisionDetector

    torch.set_num_threads(args.threads)
    detector = VisionDetector(args.model, device=args.device, confidence_threshold=0.05)
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    frame_times = []
    with (open_game(args) as game, DuelBridge(port=args.port) as bridge,
          ThreadPoolExecutor(max_workers=1) as pool,
          (args.output / "rounds.jsonl").open("w", encoding="utf-8", buffering=1) as log):
        bridge.ping()
        for _ in range(args.repeats):
            for scenario in args.scenarios:
                game.release()
                initial = bridge.reset(scenario)
                trace_file = (args.output / f"{initial.round_id}-aim.jsonl") if args.trace_aim else None
                trace = trace_file.open("w", encoding="utf-8") if trace_file else None
                try:
                    policy = FramePolicy(game, detector, args, trace)
                    stop = Event()
                    audit = pool.submit(observer_tick, bridge, stop)
                    try:
                        while not audit.done():
                            policy.play_frame()
                            time.sleep(0.002)
                    finally:
                        stop.set()
                        game.release()
                    state = audit.result()
                finally:
                    if trace is not None:
                        trace.close()
                if not state or not state.shooting:
                    raise RuntimeError(f"Server did not return the result for {scenario}.")
                if not policy.frame_ms:
                    raise RuntimeError(f"The visual policy processed no frames for {scenario}.")
                frame_times.extend(policy.frame_ms)
                row = {
                    "round": state.round_id, "scenario": scenario, "outcome": state.outcome,
                    "elapsed": state.elapsed, "confirmed_kill": state.agent_killed_allen,
                    "shots": state.shooting.shots_fired, "hits": state.shooting.shots_hit,
                    "head_hits": state.shooting.head_hits, "fire_requests": policy.requests,
                    "frames": len(policy.frame_ms), "detector_frames": policy.detector_frames,
                    "centered_frames": policy.centered_frames, "max_confidence": policy.max_confidence,
                    "capture_inference_median_ms": float(np.median(policy.frame_ms)),
                    "capture_inference_p95_ms": float(np.percentile(policy.frame_ms, 95)),
                }
                print(json.dumps(row), file=log)
                print(json.dumps(row), flush=True)
                results.append(row)
    shots = sum(row["shots"] for row in results)
    hits = sum(row["hits"] for row in results)
    summary = {
        "model": str(args.model.resolve()), "scenarios": args.scenarios, "device": args.device,
        "rounds": len(results), "outcomes": dict(Counter(row["outcome"] for row in results)),
        "rounds_with_shot": sum(row["shots"] > 0 for row in results),
        "confirmed_kills": sum(row["confirmed_kill"] for row in results),
        "shots": shots, "hits": hits, "accuracy": hits / shots if shots else None,
        "capture_inference_median_ms": float(np.median(frame_times)),
        "capture_inference_p95_ms": float(np.percentile(frame_times, 95)),
        "confidence": args.confidence, "shot_gap": args.shot_gap,
        "horizontal_gate": args.horizontal_gate, "vertical_gate": args.vertical_gate,
        "min_width": args.min_width, "settle": args.settle, "focal": args.focal,
        "mouse_yaw": args.mouse_yaw, "mouse_pitch": args.mouse_pitch, "threads": args.threads,
        "capture": args.capture, "aim_gain": args.aim_gain,
        "stable_aim": args.stable_aim,
        "results": results,
    }
    (args.output / "report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "results"}), flush=True)


def rust_command(args) -> list[str]:
    command = [
        str(args.runtime.resolve()), "--model", str(args.model.resolve()), "--ort-dll", str(args.ort_dll.resolve()),
        "--window", str(args.window), "--pid", str(args.pid), "--device", str(args.adapter),
        "--confidence", str(args.confidence), "--min-width", str(args.min_width),
        "--horizontal-gate", str(args.horizontal_gate), "--vertical-gate", str(args.vertical_gate),
        "--mouse-yaw", str(args.mouse_yaw), "--mouse-pitch", str(args.mouse_pitch), "--focal", str(args.focal),
    ]
    if args.gpu_frames:
        command.append("--gpu-frames")
    if getattr(args, "cpu_inference", False):
        command.append("--cpu-inference")
    if getattr(args, "gdi_capture", False):
        command.append("--gdi-capture")
    if args.learn_fire:
        command.extend(["--learn-fire", "--policy-seed", str(args.policy_seed)])
    if getattr(args, "unified_policy", False):
        command.append("--unified-policy")
    if getattr(args, "unified_no_fire", False):
        command.append("--unified-no-fire")
    if args.no_input_delays:
        command.append("--no-input-delays")
    if args.aim_pursuit is not None:
        command.extend(["--aim-pursuit", str(args.aim_pursuit.resolve())])
    if getattr(args, "tactical", None) is not None:
        command.extend(["--tactical", str(args.tactical.resolve())])
    if getattr(args, "trace_native", None) is not None:
        command.extend(["--trace-native", str(args.trace_native.resolve())])
    if getattr(args, "trace_shot_clock", None) is not None:
        command.extend(["--trace-shot-clock", str(args.trace_shot_clock.resolve())])
    return command


def evaluate_rust(args) -> None:
    command = rust_command(args)
    unified = getattr(args, "unified_policy", False)
    tactical_path = getattr(args, "tactical", None)
    tactical = json.loads(tactical_path.read_text(encoding="utf-8-sig")) if tactical_path else None
    if tactical_path and not isinstance(tactical, dict):
        raise ValueError("Expected a tactical configuration object")
    environment = os.environ.copy()
    environment["PATH"] = str(args.ort_dll.resolve().parent) + os.pathsep + environment.get("PATH", "")
    args.output.mkdir(parents=True, exist_ok=False)
    trace_native = getattr(args, "trace_native", None)
    receipts = ((args.output / "server-states.jsonl").open("w", encoding="utf-8", buffering=1)
                if unified and trace_native is not None else nullcontext())
    results = []
    with (open_game(args) as game, DuelBridge(port=args.port) as bridge,
          receipts as trace,
          (args.output / "runtime-stderr.txt").open("w", encoding="utf-8") as errors,
          (args.output / "rounds.jsonl").open("w", encoding="utf-8", buffering=1) as log):
        bridge.ping()
        preflight = getattr(args, "input_preflight", None)
        if preflight is not None:
            preflight(game, bridge)
        if tactical_path or unified:
            clear_client_movement(game, enable_mouse_look=True)
        runtime = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                                   text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW,
                                   env=environment)
        try:
            ready = read_runtime(runtime, "ready")
            if args.cpu_inference and ready.get("provider") != "CPU":
                raise RuntimeError("The Rust client did not select CPU inference")
            if args.no_input_delays and ready.get("no_input_delays") is not True:
                raise RuntimeError("The Rust client did not enable --no-input-delays")
            if args.aim_pursuit is not None and not ready.get("aim_pursuit"):
                raise RuntimeError("The Rust client did not enable --aim-pursuit")
            if unified and (
                ready.get("unified_policy") is not True or ready.get("provider") != "DirectML"
                or ready.get("frames_in_vram") is not True or ready.get("input_size") != [2560, 1440]
            ):
                raise RuntimeError("The Rust client did not enable native unified model control")
            if trace is not None and ready.get("trace_native") is not True:
                raise RuntimeError("The Rust client did not enable native decision tracing")
            if tactical_path and (
                ready.get("tactical") != tactical or ready.get("learn_fire") is not True
                or ready.get("provider") != "DirectML" or ready.get("frames_in_vram") is not True
                or ready.get("input_size") != [2560, 1440] or ready.get("cover_head") is not True
            ):
                raise RuntimeError("The Rust client did not enable the native tactical fire configuration")
            stop_file = getattr(args, "stop_file", None)
            for _ in range(args.repeats):
                if stop_file is not None and stop_file.exists():
                    break
                for scenario in args.scenarios:
                    if stop_file is not None and stop_file.exists():
                        break
                    observe(lambda: bridge.reset(scenario), trace)
                    send_runtime(runtime, "play")
                    state = observer_tick(bridge, Event(), trace)
                    send_runtime(runtime, "stop")
                    metrics = read_runtime(runtime, "round")
                    if not state.shooting:
                        raise RuntimeError(f"Missing server-side shot counters for {scenario}")
                    if args.aim_pursuit is not None and (metrics["fire_requests"] or state.shooting.shots_fired):
                        raise RuntimeError(f"An aim-only trial fired in {scenario}")
                    if unified and (
                        metrics.get("unified_policy") is not True or metrics.get("capture_size") != [2560, 1440]
                        or getattr(args, "unified_no_fire", False) and (metrics["fire_requests"] or state.shooting.shots_fired)
                    ):
                        raise RuntimeError(f"Invalid unified model trial in round {state.round_id}")
                    if trace is not None and not metrics.get("frame_trace"):
                        raise RuntimeError(f"Missing native decision trace in round {state.round_id}")
                    if tactical_path and (
                        metrics.get("tactical") != tactical or metrics.get("capture_size") != [2560, 1440]
                        or not metrics.get("tactical_decisions")
                    ):
                        raise RuntimeError(f"Missing native tactical observations in round {state.round_id}")
                    row = {
                        **metrics,
                        "round": state.round_id, "scenario": scenario, "outcome": state.outcome,
                        "elapsed": state.elapsed, "confirmed_kill": state.agent_killed_allen,
                        "shots": state.shooting.shots_fired, "hits": state.shooting.shots_hit,
                        "head_hits": state.shooting.head_hits,
                    }
                    print(json.dumps(row), file=log)
                    console_row = {key: value for key, value in row.items()
                                   if key not in {"decisions", "tactical_decisions", "tactical"}}
                    if "decisions" in row:
                        console_row["decision_count"] = len(row["decisions"])
                    if tactical_path:
                        console_row["tactical_decision_count"] = len(row["tactical_decisions"])
                    print(json.dumps(console_row), flush=True)
                    results.append(row)
            send_runtime(runtime, "quit")
            if runtime.wait(timeout=10) != 0:
                raise RuntimeError("The Rust vision client reported an error.")
        finally:
            with suppress(OSError):
                runtime.stdin.close()
            if runtime.poll() is None:
                try:
                    runtime.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    runtime.terminate()
                    runtime.wait(timeout=5)
            runtime.stdout.close()

    shots = sum(row["shots"] for row in results)
    hits = sum(row["hits"] for row in results)
    seconds = sum(row["elapsed_s"] for row in results)
    frames = sum(row["frames"] for row in results)
    summary = {
        "provider": ready["provider"], "model": str(args.model.resolve()),
        "no_input_delays": ready.get("no_input_delays", False),
        "scenarios": args.scenarios, "rounds": len(results),
        "outcomes": dict(Counter(row["outcome"] for row in results)),
        "rounds_with_shot": sum(row["shots"] > 0 for row in results),
        "confirmed_kills": sum(row["confirmed_kill"] for row in results),
        "shots": shots, "hits": hits, "accuracy": hits / shots if shots else None,
        "frames": frames, "elapsed_s": seconds, "fresh_fps": frames / seconds if seconds else None,
        "skipped_frames": sum(row["skipped_frames"] for row in results), "command": command, "results": results,
    }
    (args.output / "report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key not in {"results", "command"}}), flush=True)


def send_runtime(runtime, command: str) -> None:
    try:
        runtime.stdin.write(command + "\n")
        runtime.stdin.flush()
    except OSError as error:
        raise RuntimeError("The Rust vision client ended early. See runtime-stderr.txt.") from error


def read_runtime(runtime, event: str) -> dict:
    line = runtime.stdout.readline()
    if not line:
        raise RuntimeError("The Rust vision client ended early. See runtime-stderr.txt.")
    result = json.loads(line)
    if result.get("event") != event:
        raise RuntimeError(f"Expected {event} from the Rust client, got {result.get('event')}.")
    return result


def audit_results(args) -> None:
    report = json.loads(args.report.read_text(encoding="utf-8"))
    events = defaultdict(lambda: defaultdict(list))
    prefixes = {
        "BRIDGE_DUEL_START", "BRIDGE_DUEL_OPPONENT", "BRIDGE_DUEL_SHOT", "BRIDGE_DUEL_RESULT",
        "BRIDGE_DUEL_KILL", "BRIDGE_DUEL_SIGHT", "BRIDGE_WEAPONS_PREPARED",
    }
    for line in args.server_log.read_text(encoding="utf-8", errors="replace").splitlines():
        event, _, payload = line.partition(" ")
        if event in prefixes:
            fields = dict(item.split("=", 1) for item in payload.split() if "=" in item)
            events[fields["round"]][event].append(fields)

    submitted = {row["round"]: row for row in report["results"]}
    if len(submitted) != len(report["results"]) or submitted.keys() != events.keys():
        raise RuntimeError("Server and client rounds do not match.")
    confirmed_shots = confirmed_hits = under_fire = 0
    for round_id, row in submitted.items():
        observed = events[round_id]
        fixture = {"round": round_id, "name": "Gunner", "difficulty": "3"}
        if observed["BRIDGE_DUEL_OPPONENT"] != [fixture]:
            raise RuntimeError(f"Incorrect opponent in round {round_id}")
        preparation = observed["BRIDGE_WEAPONS_PREPARED"]
        if len(preparation) != 1 or any(preparation[0][key] != "30"
                                        for key in ("agent_clip", "opponent_clip")):
            raise RuntimeError(f"Missing weapon preparation in round {round_id}")
        starts, ends, shots = (observed[key] for key in (
            "BRIDGE_DUEL_START", "BRIDGE_DUEL_RESULT", "BRIDGE_DUEL_SHOT",
        ))
        if (len(starts) != 1 or len(ends) != 1 or starts[0]["scenario"] != row["scenario"]
                or ends[0]["outcome"] != row["outcome"] or ends[0]["scenario"] != row["scenario"]):
            raise RuntimeError(f"Start or outcome mismatch in round {round_id}")
        hits = sum(int(shot["hit"]) for shot in shots)
        heads = sum(int(shot["head"]) for shot in shots)
        if ([int(shot["clip"]) for shot in shots] != list(range(29, 29 - len(shots), -1))
                or (len(shots), hits, heads) != (row["shots"], row["hits"], row["head_hits"])
                or bool(observed["BRIDGE_DUEL_KILL"]) != row["confirmed_kill"]):
            raise RuntimeError(f"Shot telemetry mismatch in round {round_id}")
        confirmed_shots += len(shots)
        confirmed_hits += hits
        under_fire += any(int(sample["allen_clip"]) < 30 for sample in observed["BRIDGE_DUEL_SIGHT"])
    summary = {
        "rounds": len(submitted), "rounds_with_opponent_fire": under_fire,
        "shots": confirmed_shots, "hits": confirmed_hits,
        "accuracy": confirmed_hits / confirmed_shots if confirmed_shots else None,
        "accuracy_floor_met": confirmed_shots > 0 and confirmed_hits / confirmed_shots >= 0.90,
    }
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    join = commands.add_parser("connect")
    join.add_argument("--game-port", type=int, required=True)
    join.add_argument("--console-open", action="store_true")
    join.add_argument("--already-connected", action="store_true")
    join.set_defaults(handler=connect)
    calibration = commands.add_parser("calibrate")
    calibration.set_defaults(handler=calibrate)
    dataset = commands.add_parser("collect")
    dataset.add_argument("--seed", type=int, default=123)
    dataset.add_argument("--samples", type=int, default=46)
    dataset.add_argument("--capture-width", type=int, default=640)
    dataset.add_argument("--repeats", type=int, default=1)
    dataset.set_defaults(handler=collect)
    test = commands.add_parser("evaluate")
    test.add_argument("--model", type=Path, required=True)
    test.add_argument("--device", default="cpu")
    test.add_argument("--capture", choices=("mss", "dxgi"), default="mss")
    test.add_argument("--trace-aim", action="store_true")
    test.add_argument("--stable-aim", action="store_true")
    test.add_argument("--threads", type=int, default=2)
    test.add_argument("--repeats", type=int, default=1)
    test.add_argument("--confidence", type=float, default=0.72)
    test.add_argument("--horizontal-gate", type=float, default=0.17)
    test.add_argument("--vertical-gate", type=float, default=0.24)
    test.add_argument("--min-width", type=float, default=0.013)
    test.add_argument("--shot-gap", type=float, default=0.47)
    test.add_argument("--settle", type=float, default=0.15)
    test.add_argument("--aim-gain", type=float, default=0.65)
    test.set_defaults(handler=evaluate)
    rust = commands.add_parser("evaluate-rust")
    rust.add_argument("--runtime", type=Path, required=True)
    rust.add_argument("--ort-dll", type=Path, required=True)
    rust.add_argument("--model", type=Path, required=True)
    rust.add_argument("--adapter", type=int, default=0)
    rust.add_argument("--gpu-frames", action="store_true", help="Keep window frames and preprocessing in video memory")
    rust.add_argument("--cpu-inference", action="store_true", help="Use ONNX Runtime CPU inference for a VM pilot")
    rust.add_argument("--gdi-capture", action="store_true", help="Use GDI for VM window capture with CPU inference")
    rust.add_argument("--learn-fire", action="store_true", help="Use and record the optional visual fire policy")
    rust.add_argument("--unified-policy", action="store_true", help="Use one network for movement, aim and trigger")
    rust.add_argument("--unified-no-fire", action="store_true", help="Disable attack during a unified-policy drill")
    rust.add_argument("--aim-pursuit", type=Path, help="Load a no-fire aim and pursuit controller")
    rust.add_argument("--tactical", type=Path, help="Load native tactical movement and aim for --learn-fire")
    rust.add_argument("--trace-native", type=Path, help="Record native frames and unified-policy decisions")
    rust.add_argument("--trace-shot-clock", type=Path, help="Record native firing frames and QPC input timestamps")
    rust.add_argument("--no-input-delays", action="store_true", help="Evaluate aim and trigger on every fresh frame")
    rust.add_argument("--policy-seed", type=int, default=31)
    rust.add_argument("--repeats", type=int, default=1)
    rust.add_argument("--confidence", type=float, default=0.56)
    rust.add_argument("--horizontal-gate", type=float, default=0.24)
    rust.add_argument("--vertical-gate", type=float, default=0.28)
    rust.add_argument("--min-width", type=float, default=0.0105)
    rust.set_defaults(handler=evaluate_rust)
    audit = commands.add_parser("audit")
    audit.add_argument("report", type=Path)
    audit.add_argument("server_log", type=Path)
    audit.add_argument("output", type=Path)
    audit.set_defaults(handler=audit_results)
    for command in (join, calibration, dataset, test, rust):
        command.add_argument("--window", type=int, required=True, help="Verified CS window handle")
        command.add_argument("--pid", type=int, required=True, help="PID owning that window")
        if command is not join:
            command.add_argument("output", type=Path)
            command.add_argument("--port", type=int, required=True, help="Local audit bridge port")
            command.add_argument("--scenarios", nargs="+", required=True)
            command.add_argument("--mouse-yaw", type=float, default=0.01276)
            command.add_argument("--mouse-pitch", type=float, default=0.01276)
            command.add_argument("--focal", type=float, default=2 / 3, help="Focal length / frame height")
    args = parser.parse_args()
    if args.command == "evaluate-rust" and args.gdi_capture and not args.cpu_inference:
        parser.error("--gdi-capture requires --cpu-inference")
    if args.command == "evaluate-rust" and args.cpu_inference and (args.gpu_frames or args.learn_fire):
        parser.error("--cpu-inference cannot be combined with --gpu-frames or --learn-fire")
    if args.command == "evaluate-rust" and args.learn_fire and args.aim_pursuit is not None:
        parser.error("--aim-pursuit cannot be combined with --learn-fire")
    if args.command == "evaluate-rust" and args.tactical is not None:
        if not args.learn_fire or args.no_input_delays:
            parser.error("--tactical requires --learn-fire with discrete taps")
    if args.command == "evaluate-rust" and args.trace_shot_clock is not None and args.tactical is None:
        parser.error("--trace-shot-clock requires native --tactical --learn-fire")
    if args.command == "evaluate-rust" and args.trace_native is not None and not args.unified_policy:
        parser.error("--trace-native requires --unified-policy")
    if args.command == "evaluate-rust" and args.unified_no_fire and not args.unified_policy:
        parser.error("--unified-no-fire requires --unified-policy")
    if args.command == "evaluate-rust" and args.unified_policy and (
        not args.gpu_frames or args.tactical is not None or args.aim_pursuit is not None or args.learn_fire
    ):
        parser.error("--unified-policy requires --gpu-frames and selects its own controller")
    if args.command == "evaluate-rust" and args.learn_fire:
        if not args.gpu_frames:
            parser.error("--learn-fire requires --gpu-frames")
        if not 0 < args.policy_seed < 2**64:
            parser.error("--policy-seed must be a positive 64-bit integer")
    args.handler(args)


if __name__ == "__main__":
    main()
