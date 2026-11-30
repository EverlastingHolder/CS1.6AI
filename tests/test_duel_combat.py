from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aim_shooting import Turn
from duel_bridge import ShootingStats, State
from duel_movement import MovementDuel


def starting_state(*, visible: bool) -> State:
    return State("1", "combat", 0, 500.0, -768.0, 37.0, 0.0, 0.0, 100, 30, 60,
                 opponent_visible=visible, damage_dealt=0, shooting=ShootingStats(), agent_killed_allen=False)


class CombatMovementTests(unittest.TestCase):
    def make_env(self, state: State, *, combat: bool) -> MovementDuel:
        with patch("duel_movement.ShootingPolicy"), patch("duel_movement.DuelBridge"):
            env = MovementDuel(SimpleNamespace(port=0, scenarios=["combat"], combat_control=combat))
        env.bridge.reset.return_value = state
        env.shooting.decide.return_value = (Turn(0.0, 0.0), False, None, None)
        env.reset(options={"scenario_id": "combat"})
        return env

    def test_hidden_target_sweep_checks_both_sides_of_navigation(self):
        state = starting_state(visible=False)
        env = self.make_env(state, combat=True)
        left, navigation = env.look_around(replace(state, elapsed=0.65))
        right, _ = env.look_around(replace(state, elapsed=1.95))
        self.assertEqual(navigation, 0.0)
        self.assertAlmostEqual(left.yaw, 60.0)
        self.assertAlmostEqual(right.yaw, -60.0)

    def test_visible_engagement_overrides_movement_between_shots(self):
        state = starting_state(visible=True)
        current = replace(state, step_index=1, elapsed=0.1)
        for combat, expected in ((True, "aimm_0_0_0_0"), (False, "aimm_0_0_0_1")):
            with self.subTest(combat=combat):
                env = self.make_env(state, combat=combat)
                env.recorded_hits = 2
                env.bridge.step.return_value = current
                env.step(1)
                env.bridge.step.assert_called_once_with(expected)

    def test_terminal_rewards_distinguish_kill_death_and_timeout(self):
        start = starting_state(visible=True)
        cases = (
            ("win", True, 100, 2.5),
            ("win", False, 100, 0.0),
            ("loss", False, 0, -2.5),
            ("draw", True, 0, 0.0),
            ("draw", False, 0, -2.5),
            ("timeout", False, 100, -1.0),
        )
        for outcome, killed, health, expected in cases:
            with self.subTest(outcome=outcome, killed=killed):
                env = self.make_env(start, combat=True)
                env.bridge.step.return_value = replace(
                    start, step_index=1, elapsed=0.1, outcome=outcome, agent_killed_allen=killed, health=health,
                )
                _, reward, done, truncated, info = env.step(0)
                self.assertTrue(done)
                self.assertFalse(truncated)
                self.assertEqual(info["outcome_reward"], expected)
                self.assertAlmostEqual(reward, expected - 0.006 * (100 - health) - 0.002)
