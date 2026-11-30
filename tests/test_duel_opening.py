import json
from pathlib import Path
import tempfile
import unittest

from duel_opening import load_rounds, to_camera_action


class DuelOpeningTests(unittest.TestCase):
    def test_world_direction_is_expressed_in_the_applied_camera_yaw(self):
        self.assertEqual(to_camera_action(1, inward_yaw=0, camera_yaw=90), 4)
        self.assertEqual(to_camera_action(1, inward_yaw=0, camera_yaw=-90), 3)
        self.assertEqual(to_camera_action(3, inward_yaw=180, camera_yaw=180), 3)
        self.assertEqual(to_camera_action(0, inward_yaw=180, camera_yaw=12), 0)

    def test_samples_use_completed_rounds_and_rotate_human_input_to_the_spawn_axis(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            match = root / "match.json"
            actions = root / "commands.jsonl"
            match.write_text(json.dumps({"rounds": [{"session": "run", "round": 1, "scenario": "start"}]}))
            state = {"session": "run", "round": 1, "scenario": "start", "position": [500, -768, 37],
                     "velocity": [0, 0, 0], "aim_yaw": 90, "command_duration_ms": 10,
                     "movement_input": {"forward": 0, "side": 221, "up": 0}}
            rows = [dict(state, game_time_seconds=time) for time in (0.0, 0.06, 0.08)]
            rows.append(dict(state, round=2, game_time_seconds=0.06))
            actions.write_text("\n".join(map(json.dumps, rows)))

            output = load_rounds(actions, match, duration=1.5)
            self.assertEqual(list(output), [("run", 1)])
            series = output[("run", 1)][1]
            self.assertEqual([label for _, label in series], [1])
