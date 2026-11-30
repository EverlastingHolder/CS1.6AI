from pathlib import Path
import struct
import tempfile
import unittest

from random_duel_starts import walkable_positions


class RandomDuelStartsTests(unittest.TestCase):
    def test_standing_hull_rejects_solid_spawn_at_transmitted_height(self):
        header = bytearray(124)
        struct.pack_into("<i", header, 0, 30)
        lumps = {
            # Above z=36.5, a second plane still blocks the negative X side.
            1: struct.pack("<ffffi", 0.0, 0.0, 1.0, 36.5, 2) + struct.pack("<ffffi", 1.0, 0.0, 0.0, 0.0, 0),
            9: struct.pack("<ihh", 0, 1, -2) + struct.pack("<ihh", 1, -1, -2),
            14: bytes(64),
        }
        body = bytearray()
        for number, payload in lumps.items():
            struct.pack_into("<ii", header, 4 + number * 8, len(header) + len(body), len(payload))
            body.extend(payload)

        with tempfile.TemporaryDirectory() as folder:
            bsp = Path(folder) / "arena.bsp"
            bsp.write_bytes(header + body)
            starts = [(32.0, 0.0, 36.0), (-32.0, 0.0, 36.0), (32.0, 0.0, 35.0)]
            self.assertEqual(walkable_positions(starts, bsp), [(32.0, 0.0, 36.0)])
