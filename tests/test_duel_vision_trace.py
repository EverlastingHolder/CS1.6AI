import io
import json
from threading import Event
import unittest
from unittest.mock import patch

from duel_bridge import State
from duel_vision import observer_tick


class VisionTraceTest(unittest.TestCase):
    def test_receipts_preserve_the_observation_interval_and_terminal_state(self):
        states = [State("4", "cover", i, 1., 2., 3., 4., 5., 100, 30, 90, outcome=outcome)
                  for i, outcome in enumerate(("ongoing", "loss"))]

        class Bridge:
            def step(self, action):
                self.assert_wait = action == "wait"
                return next(iter_states)

        iter_states = iter(states)
        bridge = Bridge()
        stream = io.StringIO()
        with patch("duel_vision.qpc", side_effect=[100, 200, 300, 400]):
            terminal = observer_tick(bridge, Event(), stream)

        self.assertTrue(bridge.assert_wait)
        self.assertIs(terminal, states[-1])
        rows = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([(row["before_qpc"], row["after_qpc"]) for row in rows],
                         [(100, 200), (300, 400)])
        self.assertEqual([row["state"]["outcome"] for row in rows], ["ongoing", "loss"])


if __name__ == "__main__":
    unittest.main()
