"""Pair native Rust captures with the HUD markers in a prepared CS 1.6 POV demo."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from duel_record import read_event, read_frame
from duel_vision import open_game


WIDTH, HEIGHT = 2560, 1440
GLYPH_WIDTH = 3
GAP_WIDTH = 24
GLYPH_OFFSETS = np.arange(29) * GLYPH_WIDTH


def read_runs(row: np.ndarray) -> tuple[int, int] | None:
    # GoldSrc draws the HUD font additively. Recognize the white two-pixel strokes
    # against their one-pixel gaps rather than comparing absolute glyph colors.
    pixels = row.astype(np.int16)
    left = pixels[:, GLYPH_OFFSETS]
    middle = pixels[:, GLYPH_OFFSETS + 1]
    right = pixels[:, GLYPH_OFFSETS + 2]
    contrast = (np.minimum(left, middle) - right).max(axis=2)
    white = (np.minimum(left, middle) >= 246).all(axis=2)
    glyphs = np.count_nonzero((contrast >= 20) & white, axis=0) >= 4
    first = next((i for i in range(11) if not glyphs[i]), 11)
    if not 3 <= first <= 10:
        return None
    second_start = first + GAP_WIDTH // GLYPH_WIDTH
    second = next((i for i in range(11) if not glyphs[second_start + i]), 11)
    if 3 <= second <= 10 and not glyphs[first:second_start].any():
        return first - 3, second - 3
    return None


def marker_on_frame(rgb: np.ndarray, positions: list[list[float]]) -> int | None:
    digits = []
    for x, y in positions:
        left = int(round(x * 8192) * WIDTH / 8192)
        top = int(round(y * 8192) * HEIGHT / 8192) + 4
        runs = read_runs(rgb[top:top + 9, left:left + 3 * len(GLYPH_OFFSETS)])
        if runs is None:
            return None
        digits.extend(runs)
    return 1 + sum(digit << (3 * index) for index, digit in enumerate(digits))


def write_shard(path: Path, rows: list[tuple]) -> None:
    frames, movement, aim, marker_ids, source_times, present_times = zip(*rows, strict=True)
    temporary = path.with_suffix(".pending")
    with temporary.open("xb") as output:
        np.savez(
            output, frames=np.stack(frames), movement=np.asarray(movement, dtype=np.int64),
            aim=np.asarray(aim, dtype=np.float32), marker_id=np.asarray(marker_ids, dtype=np.int32),
            demo_time_s=np.asarray(source_times, dtype=np.float64),
            present_times=np.asarray(present_times, dtype=np.int64),
        )
    temporary.replace(path)


def collect(args) -> None:
    data = json.loads(args.labels.read_text(encoding="utf-8"))
    labels = {int(key): row for key, row in data["labels"].items()}
    positions = data["marker"]["positions_xy"]
    if data["marker"].get("encoding") != "four I runs, octal digits plus three" or len(positions) != 2 or not labels:
        raise ValueError("The demo has no supported HUD markers.")
    if any(row["attack"] for row in labels.values()):
        raise ValueError("Expected a demo prepared without attack actions.")

    prefix = data["demo"].lower()
    final_marker = max(labels)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.glob(f"{prefix}-*.npz")):
        raise FileExistsError(f"Capture already exists for {prefix} in {args.output}")
    stderr_path = args.output / f"{prefix}-recorder-stderr.txt"
    previous = 0
    confirmed: list[int] = []
    rows: list[tuple] = []
    writes = []
    candidate = None
    number = 0
    with (open_game(args) as game,
          stderr_path.open("wb") as errors,
          ThreadPoolExecutor(max_workers=1) as writer,
          subprocess.Popen(
              [str(args.runtime.resolve()), "record", "--window", str(args.window), "--pid", str(args.pid)],
              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
              creationflags=subprocess.CREATE_NO_WINDOW,
          ) as proc):
        ready = read_event(proc, "ready")
        if ready["pixel_format"] != "RGB8" or ready["backend"] != "DXGI Desktop Duplication":
            raise RuntimeError("Unexpected recorder protocol")
        game.console(f"playdemo {args.demo_name}", already_open=args.console_open)
        time.sleep(0.45)
        if args.hide_menu:
            game.tap(0x01)
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            image, previous = read_frame(proc, args, previous)
            marker_id = marker_on_frame(image, positions)
            if marker_id not in labels or (confirmed and marker_id <= confirmed[-1]):
                continue
            if candidate is None or candidate[0] != marker_id:
                candidate = (marker_id, image, previous)
                continue
            _, first_image, first_present = candidate
            row = labels[marker_id]
            movement, aim = row["movement_class"], row["camera_delta_deg"]
            rows.append((first_image, (movement["forward"], movement["side"]),
                         (aim["yaw"], aim["pitch"]), marker_id, row["source_time"], first_present))
            confirmed.append(marker_id)
            candidate = None
            if len(rows) >= args.shard_size or marker_id == final_marker:
                path = args.output / f"{prefix}-{number:03d}.npz"
                writes.append(writer.submit(write_shard, path, rows))
                rows = []
                number += 1
                print(json.dumps({"demo": prefix, "captured": len(confirmed), "expected": len(labels),
                                  "marker": marker_id, "time": row["source_time"]}), flush=True)
            if marker_id == final_marker:
                break
        if rows:
            writes.append(writer.submit(write_shard, args.output / f"{prefix}-{number:03d}.npz", rows))
        for job in writes:
            job.result()
        proc.stdin.write(b"quit\n")
        proc.stdin.flush()
        try:
            status = proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise
        if status:
            raise RuntimeError(f"Rust recorder exited with {status}")

    covered = len(confirmed) / len(labels)
    report = {"player": data["demo"], "native_size": [WIDTH, HEIGHT], "capture": ready,
              "labels": len(labels), "confirmed_markers": confirmed, "coverage": covered}
    (args.output / f"{prefix}-capture.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8",
    )
    if covered < args.min_coverage:
        raise RuntimeError(f"Only {len(confirmed)} of {len(labels)} markers were confirmed for {prefix}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--demo-name", required=True, help="Demo filename without extension, in the CS folder")
    for name in ("window", "pid"):
        parser.add_argument("--" + name, required=True, type=int)
    parser.add_argument("--timeout", required=True, type=float)
    parser.add_argument("--min-coverage", type=float, default=0.8)
    parser.add_argument("--shard-size", type=int, default=20)
    parser.add_argument("--console-open", action="store_true")
    parser.add_argument("--hide-menu", action="store_true")
    args = parser.parse_args()
    if not args.demo_name.isascii() or not args.demo_name.isalnum():
        parser.error("demo name must use ASCII letters and digits")
    if args.timeout <= 0 or args.shard_size < 1 or not 0 < args.min_coverage <= 1:
        parser.error("positive timeout and shard size required; min-coverage is in (0, 1]")
    args.width, args.height = WIDTH, HEIGHT
    args.capture = "input"
    collect(args)


if __name__ == "__main__":
    main()
