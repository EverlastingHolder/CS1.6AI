import unittest

from duel_bridge import BridgeError, DuelBridge, ServerError


class LiveDuelBridgeTest(unittest.TestCase):
    def test_vertical_aim_persists_until_reset_without_changing_yaw(self):
        with DuelBridge() as bridge:
            initial = bridge.reset("train01")
            raised = bridge.step("look_up")
            held = bridge.step("wait")
            level = bridge.step("look_down")
            lowered = bridge.step("look_down")

            self.assertAlmostEqual(initial.pitch, 0, delta=0.1)
            self.assertAlmostEqual(raised.pitch, -5, delta=0.1)
            self.assertAlmostEqual(held.pitch, raised.pitch, delta=0.1)
            self.assertAlmostEqual(level.pitch, 0, delta=0.1)
            self.assertAlmostEqual(lowered.pitch, 5, delta=0.1)
            for state in (raised, held, level, lowered):
                self.assertAlmostEqual(state.yaw, initial.yaw, delta=0.1)

            reset = bridge.reset("train01")
            self.assertAlmostEqual(reset.pitch, 0, delta=0.1)
            self.assertAlmostEqual(bridge.step("wait").pitch, 0, delta=0.1)

    def test_turning_away_hides_opponent_position(self):
        with DuelBridge() as bridge:
            initial = bridge.reset("train01")
            self.assertTrue(initial.opponent_visible)
            self.assertAlmostEqual(initial.opponent_yaw, 0.0, delta=0.1)
            self.assertAlmostEqual(initial.opponent_distance, 82.84, delta=0.1)

            for _ in range(5):
                state = bridge.step("turn_right")
            self.assertEqual(state.outcome, "ongoing")
            self.assertFalse(state.opponent_visible)
            self.assertEqual((state.opponent_yaw, state.opponent_distance), (0.0, 0.0))

    def test_ping_move_fire_and_reset(self):
        with DuelBridge() as bridge:
            bridge.ping()
            initial = bridge.reset("train01")
            self.assertEqual(initial.step_index, 0)
            self.assertEqual((initial.x, initial.y, initial.z), (-1605, 2680, 37))
            self.assertEqual((initial.health, initial.clip, initial.reserve), (100, 30, 60))

            moved = bridge.step("forward")
            self.assertEqual(moved.round_id, initial.round_id)
            self.assertEqual(moved.step_index, 1)
            self.assertGreater(initial.x - moved.x, 1)
            self.assertLess(initial.x - moved.x, 25)
            self.assertAlmostEqual(moved.y, initial.y, delta=5)

            turned = bridge.step("turn_right")
            self.assertAlmostEqual(turned.yaw, moved.yaw - 15, delta=1)
            for _ in range(10):
                fired = bridge.step("fire")
                if fired.clip < initial.clip:
                    break
            self.assertLess(fired.clip, initial.clip)

            other = bridge.reset("check01")
            self.assertNotEqual(other.round_id, initial.round_id)
            self.assertEqual((other.x, other.y, other.z), (-1605, 2800, 37))
            reset = bridge.reset("train01")
            self.assertNotEqual(reset.round_id, other.round_id)
            self.assertEqual(reset.step_index, 0)
            self.assertEqual((reset.x, reset.y, reset.z), (initial.x, initial.y, initial.z))
            self.assertEqual((reset.health, reset.clip, reset.reserve), (100, 30, 60))
            self.assertEqual(bridge.step("wait").round_id, reset.round_id)

    def test_damage_dealt_accumulates_actual_health_loss_from_agent(self):
        with DuelBridge() as bridge:
            for scenario in ("train01", "train02", "train04"):
                state = bridge.reset(scenario)
                self.assertEqual(state.damage_dealt, 0)
                for _ in range(80):
                    if state.opponent_visible and abs(state.opponent_yaw) <= 7.5:
                        action = "fire"
                    elif state.opponent_visible and state.opponent_yaw > 0:
                        action = "turn_left"
                    else:
                        action = "turn_right"
                    state = bridge.step(action)
                    if state.damage_dealt > 0:
                        return
                    if state.outcome != "ongoing":
                        break

        self.fail("No attributed damage in three duels against Allen")

    def test_reconnect_requires_reset_and_accepts_new_scenario(self):
        with DuelBridge() as bridge:
            previous = bridge.reset("train02")

        with DuelBridge() as bridge:
            bridge.ping()
            with self.assertRaises(BridgeError):
                bridge.step("wait")
            with self.assertRaises(ServerError) as error:
                bridge.reset("missing")
            self.assertEqual(error.exception.code, "unknown_scenario")
            state = bridge.reset("train03")
            self.assertNotEqual(state.round_id, previous.round_id)
            self.assertEqual((state.x, state.y, state.z), (-1605, 2740, 37))
            self.assertEqual(bridge.step("wait").step_index, 1)
