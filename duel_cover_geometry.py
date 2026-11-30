"""Conservative left/right walkable-distance labels from a GoldSrc BSP."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct


MAX_CLEARANCE = 128.0


def _lump(data: bytes, index: int) -> bytes:
    offset, length = struct.unpack_from("<ii", data, 4 + index * 8)
    if offset < 0 or length < 0 or offset + length > len(data):
        raise ValueError(f"invalid BSP lump {index}")
    return data[offset:offset + length]


@dataclass(frozen=True)
class StandingHull:
    planes: tuple[tuple[float, float, float, float, int], ...]
    clipnodes: tuple[tuple[int, int, int], ...]
    root: int

    @classmethod
    def from_bsp(cls, path: Path) -> "StandingHull":
        data = path.read_bytes()
        if len(data) < 124 or struct.unpack_from("<i", data)[0] != 30:
            raise ValueError(f"expected a GoldSrc v30 BSP: {path}")
        plane_data, node_data, model_data = _lump(data, 1), _lump(data, 9), _lump(data, 14)
        if len(plane_data) % 20 or len(node_data) % 8 or len(model_data) < 64:
            raise ValueError("BSP has malformed plane, clipnode, or model lumps")
        planes = tuple(struct.iter_unpack("<ffffi", plane_data))
        nodes = tuple(struct.iter_unpack("<ihh", node_data))
        # GoldSrc model_t: headnode[0] is hull 0, headnode[1] is standing hull 1.
        root = struct.unpack_from("<i", model_data, 40)[0]
        if not planes or not nodes or not 0 <= root < len(nodes):
            raise ValueError("BSP has no valid world standing hull")
        for plane, front, back in nodes:
            if not 0 <= plane < len(planes):
                raise ValueError("BSP clipnode references an invalid plane")
            if any(child >= len(nodes) for child in (front, back)):
                raise ValueError("BSP clipnode references an invalid child")
        return cls(planes, nodes, root)

    def contents(self, x: float, y: float, z: float) -> int:
        node = self.root
        # Negative contents are terminal values: -1 is empty, -2 is solid.
        for _ in range(len(self.clipnodes) + 1):
            if node < 0:
                return node
            plane_index, front, back = self.clipnodes[node]
            nx, ny, nz, distance, _ = self.planes[plane_index]
            node = front if x * nx + y * ny + z * nz >= distance else back
        raise ValueError("BSP standing hull contains a clipnode cycle")

    def floor_origin(self, x: float, y: float, near_z: float,
                     rise: float = 18.0, drop: float = 24.0) -> float | None:
        """Return a nearby standing origin with solid immediately below it."""
        # Fine vertical sampling gives a bounded 2-unit floor estimate. Reject
        # water, lava and other contents as support; only CONTENTS_SOLID (-2)
        # is a usable floor.
        start = math.floor((near_z + rise) / 2.0) * 2.0
        stop = near_z - drop
        z = start
        while z >= stop:
            if self.contents(x, y, z) == -1 and self.contents(x, y, z - 2.0) == -2:
                return z
            z -= 2.0
        return None

    def clearance(self, x: float, y: float, z: float, yaw: float,
                  limit: float = MAX_CLEARANCE, sample_step: float = 4.0,
                  max_drop: float = 24.0, max_rise: float = 18.0) -> tuple[float, float]:
        """Measure walkable left/right path, clipped in map units to ``limit``.

        Rays use the standing player hull, stop at walls/holes/non-solid floors,
        limit both local step changes and total elevation changes, and require
        support below each sample. GoldSrc yaw 0 faces +X, so right is -Y.
        """
        if not all(math.isfinite(v) for v in (x, y, z, yaw, limit, sample_step)):
            raise ValueError("pose and sampling parameters must be finite")
        if limit <= 0 or sample_step <= 0:
            raise ValueError("limit and sample_step must be positive")
        angle = math.radians(yaw)
        right = (math.sin(angle), -math.cos(angle))
        result: list[float] = []
        for sign in (-1.0, 1.0):  # left, then right
            dx, dy = right[0] * sign, right[1] * sign
            previous_z = z
            distance = 0.0
            while distance + 1e-6 < limit:
                next_distance = min(distance + sample_step, limit)
                px, py = x + dx * next_distance, y + dy * next_distance
                floor_z = self.floor_origin(px, py, previous_z, rise=max_rise, drop=max_drop)
                if floor_z is None or floor_z - previous_z > max_rise or previous_z - floor_z > max_drop:
                    break
                # A change bigger than a GoldSrc stair step cannot be traversed
                # reliably at this sampling density, even if a floor exists.
                if abs(floor_z - previous_z) > 18.0:
                    break
                distance, previous_z = next_distance, floor_z
            result.append(min(distance, limit))
        return result[0], result[1]


__all__ = ["MAX_CLEARANCE", "StandingHull"]
