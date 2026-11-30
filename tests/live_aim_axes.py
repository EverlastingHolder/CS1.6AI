import unittest

from duel_bridge import DuelBridge, ServerError


class LiveAimAxesTests(unittest.TestCase):
    def test_malformed_fractional_aim_is_rejected_without_advancing_or_applying(self):
        with DuelBridge(port=27616) as bridge:
            initial = bridge.reset("train01")
            for action in (
                "aimf_1000000_+1",
                "aimf_15000001_0",
                "aimf_123456789_0",
                "aimf_1_2x",
                "aimf_1_2_3",
            ):
                with self.subTest(action=action):
                    with self.assertRaises(ServerError) as error:
                        bridge._exchange(f"step {action}")
                    self.assertEqual(error.exception.code, "unknown_action")

            state = bridge.step("aimf_0_0")

        self.assertEqual(state.step_index, initial.step_index + 1)
        self.assertAlmostEqual(state.yaw, initial.yaw, delta=0.001)
        self.assertAlmostEqual(state.pitch, initial.pitch, delta=0.001)

    def test_fractional_aim_applies_positive_and_negative_microdegrees(self):
        with DuelBridge(port=27616) as bridge:
            initial = bridge.reset("train01")
            positive = bridge.step("aimf_1234567_-234567")
            restored = bridge.step("aimf_-1234567_234567")

        self.assertAlmostEqual(positive.yaw, initial.yaw + 1.234567, delta=0.001)
        self.assertAlmostEqual(positive.pitch, initial.pitch - 0.234567, delta=0.001)
        self.assertAlmostEqual(restored.yaw, initial.yaw, delta=0.001)
        self.assertAlmostEqual(restored.pitch, initial.pitch, delta=0.001)

    def test_combined_aim_axes_apply_once_and_hold_independently(self):
        with DuelBridge(port=27616) as bridge:
            initial = bridge.reset("train01")
            coarse_left_fine_up = bridge.step("aim_13")
            held = bridge.step("aim_00")
            coarse_right_fine_down = bridge.step("aim_24")

        self.assertAlmostEqual(initial.pitch, 5, delta=0.1)
        self.assertAlmostEqual(coarse_left_fine_up.yaw, initial.yaw + 15, delta=0.1)
        self.assertAlmostEqual(coarse_left_fine_up.pitch, initial.pitch - 1, delta=0.1)
        self.assertAlmostEqual(held.yaw, coarse_left_fine_up.yaw, delta=0.1)
        self.assertAlmostEqual(held.pitch, coarse_left_fine_up.pitch, delta=0.1)
        self.assertAlmostEqual(coarse_right_fine_down.yaw, initial.yaw, delta=0.1)
        self.assertAlmostEqual(coarse_right_fine_down.pitch, initial.pitch, delta=0.1)
