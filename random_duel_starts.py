"""Draw reproducible, distinct aim_ak-colt start pairs from recorded positions."""

from __future__ import annotations

import argparse
from itertools import combinations
import math
from pathlib import Path
import random
import struct


ARENA_CENTER = (768.0, -768.0)
MAX_SCENARIOS = 100  # The Pawn bridge's scenario table limit.
DEFAULT_BSP = Path(__file__).resolve().parent / "work/cs16/server/cstrike/maps/aim_ak-colt.bsp"


def read_positions(path: Path) -> list[tuple[float, float, float]]:
    points = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        coords = tuple(float(value) for value in line.split())
        if len(coords) != 3 or not all(math.isfinite(value) for value in coords):
            raise ValueError(f"Expected three finite coordinates at {path}:{line_number}")
        x, y, z = (round(value, 3) for value in coords)
        points.setdefault((x, y), (x, y, z))
    return list(points.values())


def bsp_lump(data: bytes, index: int) -> bytes:
    offset, length = struct.unpack_from("<ii", data, 4 + index * 8)
    if offset < 0 or length < 0 or offset + length > len(data):
        raise ValueError(f"Invalid BSP lump {index}")
    return data[offset : offset + length]


def walkable_positions(points: list[tuple[float, float, float]], path: Path) -> list[tuple[float, float, float]]:
    data = path.read_bytes()
    if len(data) < 124 or struct.unpack_from("<i", data)[0] != 30:
        raise ValueError(f"Expected a GoldSrc v30 BSP: {path}")

    planes = list(struct.iter_unpack("<ffffi", bsp_lump(data, 1)))
    clipnodes = list(struct.iter_unpack("<ihh", bsp_lump(data, 9)))
    # The first model is the world. After nine floats, its second headnode is the standing player hull.
    standing_hull = struct.unpack_from("<i", bsp_lump(data, 14), 40)[0]
    walkable = []
    for x, y, ground_origin_z in points:
        z = round(ground_origin_z + 1.0, 3)
        node = standing_hull
        for _ in range(len(clipnodes) + 1):
            if node < 0:
                break
            plane, front, back = clipnodes[node]
            nx, ny, nz, distance, _ = planes[plane]
            node = front if x * nx + y * ny + z * nz >= distance else back
        else:
            raise ValueError("The BSP standing player hull contains a clipnode cycle")
        if node == -1:  # Empty contents at the player origin used for spawn.
            walkable.append((x, y, ground_origin_z))
    return walkable


def point_fields(point: tuple[float, float, float]) -> str:
    x, y, z = point
    yaw = math.degrees(math.atan2(ARENA_CENTER[1] - y, ARENA_CENTER[0] - x))
    return f"{x:.3f} {y:.3f} {z + 1.0:.3f} {yaw:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--min-distance", type=float, default=256.0)
    parser.add_argument("--bsp", type=Path, default=DEFAULT_BSP, help="aim_ak-colt BSP used to verify standing player clearance")
    args = parser.parse_args()
    if not 1 <= args.count <= MAX_SCENARIOS:
        parser.error(f"--count must be between 1 and {MAX_SCENARIOS}")
    if not math.isfinite(args.min_distance) or args.min_distance < 64.0:
        parser.error("--min-distance must be finite and at least 64 units")

    try:
        points = walkable_positions(read_positions(args.pool), args.bsp)
    except (ValueError, IndexError, OSError, struct.error) as exc:
        parser.error(str(exc))
    pairs = [(first, second) for first, second in combinations(points, 2)
             if math.dist(first[:2], second[:2]) >= args.min_distance]
    if len(pairs) < args.count:
        parser.error(f"only {len(pairs)} distinct pairs meet the minimum distance")

    rng = random.Random(args.seed)
    lines = [f"// Pairs sampled from {len(points)} positions; seed={args.seed}, min_distance={args.min_distance:g}.",
             "// CT x y z yaw, then T x y z yaw; both face the center of aim_ak-colt."]
    for index, (first, second) in enumerate(rng.sample(pairs, args.count), 1):
        ct, allen = (first, second) if rng.getrandbits(1) else (second, first)
        lines.append(f"duel_probe_add random{index:02} {point_fields(ct)} {point_fields(allen)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="ascii", newline="\n") as stream:
        stream.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
