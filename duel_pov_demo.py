#!/usr/bin/env python3
"""Prepare GoldSrc POV demos as marked, no-attack visual training clips.

The source .dem is never edited. Output is a byte-for-byte copy with SVC_TEMPENTITY
TE_TEXTMESSAGE HUD markers appended to selected server packets, plus JSON labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "work/demos/cs16-pov-20261126/manifest.json"
HEADER_SIZE = 544
TRACK_SIZE = 92
DEMO_MAGIC = b"HLDEMO\0\0"
HUD_POSITIONS = ((0.82, 0.025), (0.82, 0.055))
HUD_CHANNELS = (0, 1)
HUD_GAP = "      "
ATTACK_BUTTONS = 1 | (1 << 11)


class DemoError(ValueError):
    pass


@dataclass
class Packet:
    offset: int
    end: int
    kind: int
    rel_time: float
    frame: int
    network_time: float | None = None
    health: float | None = None
    spectator: float | None = None
    intermission: float | None = None
    paused: float | None = None
    yaw: float | None = None
    pitch: float | None = None
    forward: float | None = None
    side: float | None = None
    buttons: int = 0

    @property
    def active(self) -> bool:
        return (
            self.kind == 1 and self.health is not None and self.health > 0.0
            and not self.spectator and not self.intermission and not self.paused
            and self.network_time is not None and math.isfinite(self.network_time)
            and self.forward is not None and self.side is not None
            and self.yaw is not None and self.pitch is not None
        )


def _read_header(blob: bytes) -> tuple[int, int, int]:
    if len(blob) < HEADER_SIZE:
        raise DemoError("file is shorter than the GoldSrc demo header")
    magic, demo_protocol, net_protocol = struct.unpack_from("<8sii", blob)
    if magic != DEMO_MAGIC or demo_protocol != 5 or net_protocol != 48:
        raise DemoError(f"expected GoldSrc protocol 5/net48, got {magic!r}/{demo_protocol}/{net_protocol}")
    directory = struct.unpack_from("<i", blob, 540)[0]
    if directory < HEADER_SIZE or directory + 4 > len(blob):
        raise DemoError("directory offset is outside the file")
    count = struct.unpack_from("<i", blob, directory)[0]
    if count < 1 or directory + 4 + count * TRACK_SIZE > len(blob):
        raise DemoError("invalid demo track directory")
    return directory, count, demo_protocol


def _tracks(blob: bytes, directory: int, count: int) -> list[dict]:
    result = []
    for i in range(count):
        pos = directory + 4 + i * TRACK_SIZE
        kind, label, flags, cdtrack, duration, frames, offset, length = struct.unpack_from("<i64siifiii", blob, pos)
        name = label.split(b"\0", 1)[0].decode("ascii", "replace")
        result.append({"kind": kind, "label": name, "flags": flags, "cdtrack": cdtrack,
                       "duration": duration, "frames": frames, "offset": offset, "length": length,
                       "dir_pos": pos})
    return result


def parse_packets(blob: bytes) -> tuple[list[Packet], int, dict, int]:
    directory, track_count, _ = _read_header(blob)
    tracks = _tracks(blob, directory, track_count)
    playback = next((t for t in tracks if t["kind"] == 1), None)
    if playback is None:
        raise DemoError("demo has no playback track")
    start, end = playback["offset"], playback["offset"] + playback["length"]
    if start < HEADER_SIZE or end > directory or end < start:
        raise DemoError("playback track bounds are invalid")
    packets: list[Packet] = []
    pos = start
    while pos < end:
        if end - pos < 9:
            raise DemoError(f"truncated macro frame at 0x{pos:x}")
        kind, rel_time, frame = struct.unpack_from("<BfI", blob, pos)
        p = pos + 9
        if kind in (0, 1):
            if end - p < 468:
                raise DemoError(f"truncated packet metadata at 0x{pos:x}")
            rp = p + 4
            # RefParams are serialized before usercmd. Their fields match the SDK
            # structure used by the original demo writer.
            view_angles = struct.unpack_from("<3f", blob, rp + 12)
            intermission = struct.unpack_from("<i", blob, rp + 68)[0]
            paused = struct.unpack_from("<i", blob, rp + 72)[0]
            spectator = struct.unpack_from("<i", blob, rp + 76)[0]
            health = struct.unpack_from("<i", blob, rp + 140)[0]
            user = p + 236
            forward, side = struct.unpack_from("<2f", blob, user + 16)
            buttons = struct.unpack_from("<H", blob, user + 30)[0]
            size = struct.unpack_from("<I", blob, p + 464)[0]
            packet_end = p + 468 + size
            if packet_end > end:
                raise DemoError(f"network message overruns track at 0x{pos:x}")
            # The leading float in the network payload is a command timestamp, often
            # zero for recorded client-side POV demos. Macro `time` is the playback
            # clock used by the demo recorder and is the reliable source timeline.
            pkt = Packet(pos, packet_end, kind, rel_time, frame, rel_time, health,
                         spectator, intermission, paused, view_angles[1], view_angles[0],
                         forward, side, buttons)
        elif kind in (2, 5):
            packet_end = p
            pkt = Packet(pos, packet_end, kind, rel_time, frame)
        elif kind == 3:
            packet_end = p + 64
            pkt = Packet(pos, packet_end, kind, rel_time, frame)
        elif kind == 4:
            packet_end = p + 32
            pkt = Packet(pos, packet_end, kind, rel_time, frame)
        elif kind == 6:
            packet_end = p + 84
            pkt = Packet(pos, packet_end, kind, rel_time, frame)
        elif kind == 7:
            packet_end = p + 8
            pkt = Packet(pos, packet_end, kind, rel_time, frame)
        elif kind == 8:
            if end - p < 24:
                raise DemoError(f"truncated customdata header at 0x{pos:x}")
            size = struct.unpack_from("<I", blob, p + 4)[0]
            packet_end = p + 24 + size
            pkt = Packet(pos, packet_end, kind, rel_time, frame)
        elif kind == 9:
            if end - p < 4:
                raise DemoError(f"truncated sound header at 0x{pos:x}")
            size = struct.unpack_from("<I", blob, p)[0]
            packet_end = p + 4 + size
            pkt = Packet(pos, packet_end, kind, rel_time, frame)
        else:
            raise DemoError(f"unknown macro frame type {kind} at 0x{pos:x}")
        if packet_end > end:
            raise DemoError(f"macro frame type {kind} overruns track at 0x{pos:x}")
        pkt.end = packet_end
        packets.append(pkt)
        pos = packet_end
    if pos != end:
        raise DemoError("macro frame walk did not end at playback boundary")
    return packets, directory, playback, track_count


def angle_delta(a: float, b: float) -> float:
    return (b - a + 180.0) % 360.0 - 180.0


def move_class(v: float) -> int:
    if abs(v) < 1.0:
        return 1
    return 2 if v > 0 else 0


def eligible_samples(packets: list[Packet], begin: float, end: float, stride: float,
                     horizon: float, horizontal_yaw_threshold: float | None = None
                     ) -> tuple[list[tuple[Packet, Packet, list[Packet]]], dict[str, int]]:
    by_time = [p for p in packets if p.kind == 1 and p.network_time is not None]
    by_time.sort(key=lambda p: p.network_time)
    if not by_time:
        raise DemoError("playback track contains no network packets")
    selected: list[tuple[Packet, Packet, list[Packet]]] = []
    counts = {"eligible": 0, "right": 0, "yaw": 0, "both": 0, "targeted": 0}
    target = begin
    j = 0
    last_eligible_offset = None
    while target <= end:
        while j < len(by_time) and by_time[j].network_time < target:
            j += 1
        if j >= len(by_time):
            break
        src = by_time[j]
        if src.network_time > end:
            break
        future = j + 1
        while future < len(by_time) and by_time[future].network_time < src.network_time + horizon:
            future += 1
        if future >= len(by_time):
            break
        dst = by_time[future]
        interval = by_time[j:future + 1]
        valid = (dst.network_time - src.network_time <= horizon + 0.05
                 and all(p.active and not p.buttons & ATTACK_BUTTONS for p in interval))
        if valid and src.offset != last_eligible_offset:
            last_eligible_offset = src.offset
            counts["eligible"] += 1
            yaw = angle_delta(src.yaw, dst.yaw)
            side = sum(p.side for p in interval) / len(interval)
            is_right = move_class(side) == 2
            is_yaw = (horizontal_yaw_threshold is not None
                      and abs(yaw) >= horizontal_yaw_threshold)
            counts["right"] += int(is_right)
            counts["yaw"] += int(is_yaw)
            counts["both"] += int(is_right and is_yaw)
            if horizontal_yaw_threshold is None or is_right or is_yaw:
                counts["targeted"] += 1
                selected.append((src, dst, interval))
        target += stride
    if not selected:
        raise DemoError("no alive, active, attack-free samples in requested time window")
    if len(selected) > 4095:
        raise DemoError(f"{len(selected)} samples exceed HUD marker ID capacity 4095; increase --stride")
    return selected, counts


def marker_text(sample_id: int) -> tuple[str, str]:
    if not 1 <= sample_id <= 4095:
        raise ValueError("HUD marker IDs are in 1..4095")
    n = sample_id - 1
    runs = ["I" * (3 + ((n >> shift) & 7)) for shift in range(0, 12, 3)]
    return HUD_GAP.join(runs[:2]), HUD_GAP.join(runs[2:])


def _hud_message(sample_id: int, hold: float) -> bytes:
    """SVC_TEMPENTITY/TE_TEXTMESSAGE payload as parsed by GoldSrc/ReHLDS."""
    parts = bytearray()
    for (x, y), channel, text in zip(HUD_POSITIONS, HUD_CHANNELS, marker_text(sample_id), strict=True):
        parts += bytes((23, 29, channel))  # SVC_TEMPENTITY, TE_TEXTMESSAGE, channel
        parts += struct.pack("<hh", round(x * 8192), round(y * 8192))
        parts.append(0)  # effect
        parts += bytes((255, 255, 255, 255, 0, 0, 0, 0))  # fg RGBA, transparent bg RGBA
        parts += struct.pack("<HHH", 0, 0, min(65535, round(hold * 256)))
        parts += text.encode("ascii") + b"\0"
    return bytes(parts)


def marker_hold(stride: float) -> float:
    return min(0.12, max(0.03, stride * 0.7))


def make_marked_demo(src: Path, dst: Path, selected: list[tuple[Packet, Packet, list[Packet]]],
                     demo_id: str, horizon: float, stride: float,
                     target_yaw_threshold: float | None = None,
                     target_counts: dict[str, int] | None = None) -> dict:
    blob = src.read_bytes()
    packets, directory, playback, track_count = parse_packets(blob)
    # Track edits change absolute directory offsets; the playback offset is unchanged,
    # only its length grows. Rebuild the track and then move the directory as one block.
    additions: dict[int, bytes] = {}
    labels: dict[str, dict] = {}
    for marker_id, (p, future, interval) in enumerate(selected, start=1):
        additions[p.offset] = _hud_message(marker_id, marker_hold(stride))
        yaw = angle_delta(p.yaw, future.yaw)
        pitch = angle_delta(p.pitch, future.pitch)
        fwd = sum(x.forward for x in interval) / len(interval)
        side = sum(x.side for x in interval) / len(interval)
        labels[str(marker_id)] = {
            "demo": demo_id, "source_time": round(p.network_time, 6),
            "horizon_seconds": round(future.network_time - p.network_time, 6),
            "camera_delta_deg": {"yaw": round(yaw, 5), "pitch": round(pitch, 5)},
            "movement_class": {"forward": move_class(fwd), "side": move_class(side)},
            "attack": False, "source_buttons": p.buttons,
            "marker_text": marker_text(marker_id),
            "source_frame": p.frame,
        }
    out = bytearray()
    pos = playback["offset"]
    for p in packets:
        if p.offset != pos:
            raise DemoError("packet offsets are not contiguous")
        raw = blob[p.offset:p.end]
        extra = additions.get(p.offset, b"")
        if extra and p.kind == 1:
            # Netmessage bytes follow the usercmd/movevars/view/seq metadata.
            pkt_len_pos = p.offset + 9 + 464
            old_len = struct.unpack_from("<I", blob, pkt_len_pos)[0]
            raw = bytearray(raw)
            struct.pack_into("<I", raw, 9 + 464, old_len + len(extra))
            raw = bytes(raw) + extra
        out += raw
        pos = p.end
    rebuilt = bytearray(blob[:playback["offset"]]) + out
    length_delta = len(out) - playback["length"]
    rebuilt += blob[pos:]
    new_dir = directory + length_delta
    struct.pack_into("<i", rebuilt, 540, new_dir)
    # Playback track length field; position in 92-byte record is +88.
    struct.pack_into("<i", rebuilt, playback["dir_pos"] + length_delta + 88,
                     playback["length"] + length_delta)
    for track in _tracks(blob, directory, track_count):
        if track["offset"] >= pos:
            struct.pack_into("<i", rebuilt, track["dir_pos"] + length_delta + 84,
                             track["offset"] + length_delta)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(rebuilt)
    if hashlib.sha256(src.read_bytes()).digest() != hashlib.sha256(blob).digest():
        raise DemoError("source changed while preparing output")
    return {"schema_version": 1, "demo": demo_id, "source_file": str(src),
            "source_sha256": hashlib.sha256(blob).hexdigest(), "marked_file": str(dst),
            "marked_sha256": hashlib.sha256(rebuilt).hexdigest(),
            "frame_size": "native 2560x1440 capture is performed by the parent Rust runner",
            "labels": labels, "marker": {"positions_xy": HUD_POSITIONS, "channels": HUD_CHANNELS,
                        "encoding": "four I runs, octal digits plus three", "effect": 0,
                        "hold_seconds": marker_hold(stride)},
            "sampling": {"target_yaw_threshold_degrees": target_yaw_threshold,
                         "criteria_counts": target_counts},
            "label_schema": {"camera_delta_deg": "wrapped view-angle change over first packet at/after horizon",
                             "movement_class": "0 backward/left, 1 idle, 2 forward/right",
                             "attack": "always false; samples whose full horizon intersects attack are excluded"}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "work/demos/cs16-pov-20261126/prepared")
    parser.add_argument("--players", nargs="+", default=["Delpan", "manne"], choices=["Delpan", "manne", "markeloff"])
    parser.add_argument("--begin", type=float, default=20.0, help="start time in recorded POV seconds")
    parser.add_argument("--end", type=float, default=300.0, help="end time in recorded POV seconds")
    parser.add_argument("--stride", type=float, default=1.0, help="sample interval in seconds")
    parser.add_argument("--horizon", type=float, default=0.1, help="future action aggregation window in seconds")
    parser.add_argument("--target-right-or-yaw", action="store_true",
                        help="keep only right-strafe or sufficiently large horizontal-turn intervals")
    parser.add_argument("--horizontal-yaw-threshold", type=float, default=1.5,
                        help="minimum absolute horizontal view-angle change for targeted sampling")
    parser.add_argument("--dry-run", action="store_true", help="parse and report sample counts without writing outputs")
    args = parser.parse_args()
    if (args.begin < 0 or args.end <= args.begin or args.stride <= 0 or args.horizon <= 0
            or args.horizontal_yaw_threshold <= 0):
        parser.error("require begin >= 0 and end > begin, stride/horizon > 0")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    selected_names = {p.casefold() for p in args.players}
    results = []
    for item in manifest["demos"]:
        if item["player"].casefold() not in selected_names:
            continue
        src = args.manifest.parent / item["file"]
        if not src.exists():
            raise DemoError(f"missing demo: {src}")
        raw = src.read_bytes()
        packets, directory, playback, _ = parse_packets(raw)
        end = min(args.end, item["duration_seconds"])
        threshold = args.horizontal_yaw_threshold if args.target_right_or_yaw else None
        selected, counts = eligible_samples(packets, args.begin, end, args.stride, args.horizon,
                                            threshold)
        if args.dry_run:
            results.append({"player": item["player"], "map": item["map"], "samples": len(selected),
                            "criteria_counts": counts, "target_yaw_threshold_degrees": threshold,
                            "source": str(src), "window_seconds": [args.begin, end],
                            "playback_packets": sum(p.kind == 1 for p in packets),
                            "directory_offset": directory, "track_frames": playback["frames"]})
            continue
        output = args.out_dir / f"{item['player'].lower()}_{item['map']}_marked.dem"
        metadata = make_marked_demo(src, output, selected, item["player"], args.horizon, args.stride,
                                    threshold, counts)
        meta_path = output.with_suffix(".labels.json")
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        results.append({"player": item["player"], "map": item["map"], "samples": len(selected),
                        "criteria_counts": counts,
                        "marked_demo": str(output), "labels": str(meta_path)})
    if not results:
        raise DemoError("manifest did not contain any selected players")
    print(json.dumps({"dry_run": args.dry_run, "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (DemoError, OSError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
