import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from duel_bridge import ACTIONS, BridgeError, ShootingStats
from duel_env import (
    AIM_CONTACT_REWARDS, AIM_HEAD_COUNTERS, AIM_HEAD_REWARDS, AIM_PRECISION_ACTIONS,
    AIM_PRECISION_REWARDS, AIM_TRACKING_COUNTERS,
    AIM_TRACKING_REWARDS, DuelEnv, OBSERVATION_NAMES,
)


def make_state(
    *,
    step_index=0,
    health=100,
    clip=30,
    reserve=90,
    pitch=0.0,
    yaw=0.0,
    opponent_visible=False,
    opponent_yaw=0.0,
    opponent_distance=0.0,
    elapsed=0.0,
    outcome="ongoing",
    scenario_id="train01",
    round_id="round-1",
    damage_dealt=None,
    shooting=None,
    agent_killed_allen=None,
    aim_on_opponent=None,
    aim_on_head=None,
    aim_screen_distance=None,
):
    return SimpleNamespace(
        round_id=round_id,
        scenario_id=scenario_id,
        step_index=step_index,
        damage_dealt=damage_dealt,
        shooting=shooting,
        agent_killed_allen=agent_killed_allen,
        aim_on_opponent=aim_on_opponent,
        aim_on_head=aim_on_head,
        aim_screen_distance=aim_screen_distance,
        health=health,
        clip=clip,
        reserve=reserve,
        pitch=pitch,
        yaw=yaw,
        opponent_visible=opponent_visible,
        opponent_yaw=opponent_yaw,
        opponent_distance=opponent_distance,
        elapsed=elapsed,
        outcome=outcome,
    )


class FakeBridge:
    def __init__(self, reset_states, step_states):
        self.reset_states = list(reset_states)
        self.step_states = list(step_states)
        self.reset_calls = []
        self.step_calls = []
        self.closed = False
        self.step_error = None

    def reset(self, scenario_id):
        self.reset_calls.append(scenario_id)
        state = self.reset_states.pop(0)
        return state(scenario_id) if callable(state) else state

    def step(self, action):
        self.step_calls.append(action)
        if self.step_error is not None:
            raise self.step_error
        return self.step_states.pop(0)

    def close(self):
        self.closed = True


class DuelEnvTests(unittest.TestCase):
    def test_action_space_and_observation_are_fixed_float32_and_normalized(self):
        bridge = FakeBridge(
            [make_state(health=50, clip=15, reserve=45, pitch=45, yaw=-90,
                        opponent_visible=True, opponent_yaw=90,
                        opponent_distance=2048)],
            [],
        )
        env = DuelEnv(bridge=bridge)
        observation, info = env.reset(seed=7)

        self.assertEqual(env.action_space.n, 10)
        self.assertEqual(env.observation_space.shape, (len(OBSERVATION_NAMES),))
        self.assertEqual(env.observation_space.dtype, np.dtype(np.float32))
        self.assertTrue(env.observation_space.contains(observation))
        self.assertEqual(observation.dtype, np.float32)
        values = dict(zip(OBSERVATION_NAMES, observation))
        self.assertAlmostEqual(values["agent_hp"], 0.5)
        self.assertAlmostEqual(values["agent_clip"], 0.5)
        self.assertAlmostEqual(values["agent_reserve"], 0.5)
        self.assertAlmostEqual(values["agent_pitch"], 0.5)
        self.assertAlmostEqual(values["agent_yaw"], -0.5)
        self.assertEqual(values["opponent_visible"], 1.0)
        self.assertAlmostEqual(values["opponent_yaw"], 0.5)
        self.assertGreaterEqual(values["opponent_distance"], 0.0)
        self.assertEqual(info["outcome"], "ongoing")
        env.close()

    def test_vertical_actions_follow_existing_action_indices(self):
        bridge = FakeBridge([make_state()], [make_state(pitch=-5), make_state(pitch=0)])
        with DuelEnv(bridge=bridge) as env:
            env.reset()
            raised, *_ = env.step(8)
            level, *_ = env.step(9)

        self.assertEqual(ACTIONS[:8], ("wait", "forward", "backward", "left", "right", "turn_left", "turn_right", "fire"))
        self.assertEqual(bridge.step_calls, ["look_up", "look_down"])
        self.assertAlmostEqual(raised[3], -5 / 90)
        self.assertAlmostEqual(level[3], 0)

    def test_aim_axes_send_both_components_in_one_step(self):
        bridge = FakeBridge(
            [make_state(aim_on_opponent=False, shooting=ShootingStats())],
            [make_state(aim_on_opponent=False, shooting=ShootingStats(), pitch=5, yaw=1)],
        )
        with DuelEnv(bridge=bridge, aim_tracking_rewards=True, aim_precision=True, aim_axes=True) as env:
            env.reset()
            with self.assertRaises(ValueError):
                env.step(np.array([3, 5]))
            observation, _, _, _, info = env.step(np.array([3, 2]))

        self.assertEqual(bridge.step_calls, ["aim_32"])
        self.assertAlmostEqual(observation[3], 5 / 90)
        self.assertAlmostEqual(observation[4], 1 / 180)
        self.assertEqual(info["aim_tracking_steps"], 1)

    def test_continuous_aim_sends_fractional_turns_in_one_step(self):
        bridge = FakeBridge(
            [make_state(aim_on_opponent=False, shooting=ShootingStats())],
            [make_state(aim_on_opponent=False, shooting=ShootingStats(), yaw=1.875, pitch=-3.125)],
        )
        with DuelEnv(bridge=bridge, aim_tracking_rewards=True, aim_precision=True, aim_continuous=True) as env:
            env.reset()
            for invalid in ([float("nan"), 0.5], [0, 1.1], [0.125]):
                with self.assertRaises(ValueError):
                    env.step(np.array(invalid, dtype=np.float32))
            observation, _, _, _, info = env.step(np.array([0.125, -0.625], dtype=np.float32))

        self.assertEqual(bridge.step_calls, ["aimf_1875000_-3125000"])
        self.assertAlmostEqual(observation[3], -3.125 / 90)
        self.assertAlmostEqual(observation[4], 1.875 / 180)
        self.assertEqual(info["aim_tracking_steps"], 1)

    def test_aim_hold_penalty_only_charges_movement_while_previously_on_target(self):
        bridge = FakeBridge(
            [make_state(shooting=ShootingStats(), aim_on_opponent=False, yaw=179)],
            [
                make_state(step_index=1, shooting=ShootingStats(), aim_on_opponent=True,
                           opponent_visible=True, yaw=-179),  # acquiring across the yaw wrap
                make_state(step_index=2, shooting=ShootingStats(), aim_on_opponent=True,
                           opponent_visible=True, yaw=-179),  # holding still
                make_state(step_index=3, shooting=ShootingStats(), aim_on_opponent=True,
                           opponent_visible=True, yaw=-178.5),  # 0.5 degrees while on target
                make_state(step_index=4, shooting=ShootingStats(), aim_on_opponent=False,
                           opponent_visible=True, yaw=179.5),  # wrapped 2 degrees while losing contact
                make_state(step_index=5, shooting=ShootingStats(), aim_on_opponent=False,
                           opponent_visible=True, yaw=179),  # already off target
            ],
        )
        with DuelEnv(
            bridge=bridge, aim_tracking_rewards=True, aim_precision=True,
            aim_continuous=True, aim_contact_only=True, aim_hold_penalty=0.25,
        ) as env:
            env.reset()
            rewards = [env.step(np.array([0.0, 0.0], dtype=np.float32))[1] for _ in range(5)]

        self.assertEqual(rewards[:2], [AIM_CONTACT_REWARDS["on_target"]] * 2)
        self.assertAlmostEqual(rewards[2], AIM_CONTACT_REWARDS["on_target"] - 0.25 * 0.5)
        self.assertAlmostEqual(rewards[3], AIM_CONTACT_REWARDS["visible_miss"] - 0.25)
        self.assertEqual(rewards[4], AIM_CONTACT_REWARDS["visible_miss"])

    def test_aim_hold_penalty_validation_and_spec(self):
        for penalty in (-0.01, 0.51, float("nan"), float("inf"), True):
            with self.subTest(penalty=penalty):
                with self.assertRaisesRegex(ValueError, "finite and between 0 and 0.5"):
                    DuelEnv(bridge=FakeBridge([], []), aim_hold_penalty=penalty)

        with self.assertRaisesRegex(ValueError, "requires aim_continuous"):
            DuelEnv(bridge=FakeBridge([], []), aim_hold_penalty=0.1)

        env = DuelEnv(
            bridge=FakeBridge([], []), aim_tracking_rewards=True, aim_precision=True,
            aim_continuous=True, aim_hold_penalty=0.5,
        )
        try:
            self.assertEqual(env.spec.kwargs["aim_hold_penalty"], 0.5)
        finally:
            env.close()

    def test_reset_uses_seeded_training_scenarios_and_accepts_explicit_scenario(self):
        bridge = FakeBridge(
            [lambda scenario: make_state(scenario_id=scenario) for _ in range(3)],
            [],
        )
        first = DuelEnv(bridge=bridge)
        second = DuelEnv(bridge=FakeBridge(
            [lambda scenario: make_state(scenario_id=scenario)], [],
        ))
        try:
            _, first_info = first.reset(seed=123)
            _, second_info = second.reset(seed=123)
            self.assertEqual(first_info["scenario_id"], second_info["scenario_id"])
            self.assertIn(first_info["scenario_id"], {f"train{i:02d}" for i in range(1, 9)})

            _, requested_info = first.reset(options={"scenario_id": "final"})
            self.assertEqual(requested_info["scenario_id"], "final")
            self.assertEqual(bridge.reset_calls, [first_info["scenario_id"], "final"])
        finally:
            first.close()
            second.close()

    def test_constructor_scenario_is_default_and_reset_option_overrides_it(self):
        bridge = FakeBridge(
            [lambda scenario: make_state(scenario_id=scenario) for _ in range(2)],
            [],
        )
        with DuelEnv(bridge=bridge, default_scenario_id="aim01") as env:
            _, first_info = env.reset(seed=7)
            _, second_info = env.reset(options={"scenario_id": "check01"})
        self.assertEqual((first_info["scenario_id"], second_info["scenario_id"]), ("aim01", "check01"))
        self.assertEqual(bridge.reset_calls, ["aim01", "check01"])

    def test_step_maps_action_and_reports_round_metadata(self):
        bridge = FakeBridge(
            [make_state()],
            [make_state(step_index=1, elapsed=1.25)],
        )
        env = DuelEnv(bridge=bridge)
        try:
            env.reset(seed=1)
            observation, reward, terminated, truncated, info = env.step(1)
            self.assertEqual(bridge.step_calls, [ACTIONS[1]])
            self.assertEqual(reward, 0.0)
            self.assertFalse(terminated)
            self.assertFalse(truncated)
            self.assertEqual(info, {
                "round_id": "round-1",
                "scenario_id": "train01",
                "step_index": 1,
                "outcome": "ongoing",
                "elapsed": 1.25,
                "damage_dealt": None,
                "damage_taken": 0,
            })
            self.assertTrue(env.observation_space.contains(observation))
        finally:
            env.close()

    def test_terminal_rewards_timeout_truncation_and_reset_requirement(self):
        cases = (("win", 1.0, True, False), ("loss", -1.0, True, False),
                 ("draw", 0.0, True, False), ("timeout", 0.0, False, True))
        for outcome, expected_reward, expected_terminated, expected_truncated in cases:
            with self.subTest(outcome=outcome):
                bridge = FakeBridge(
                    [make_state()],
                    [make_state(step_index=1, outcome=outcome, elapsed=30)],
                )
                env = DuelEnv(bridge=bridge)
                try:
                    env.reset(seed=0)
                    result = env.step(0)
                    self.assertEqual(result[1], expected_reward)
                    self.assertEqual(result[2], expected_terminated)
                    self.assertEqual(result[3], expected_truncated)
                    with self.assertRaises(BridgeError):
                        env.step(0)
                finally:
                    env.close()

    def test_damage_reward_counts_new_damage_including_the_final_step(self):
        bridge = FakeBridge(
            [make_state(damage_dealt=0)] * 2,
            [make_state(health=90, damage_dealt=30), make_state(health=90, damage_dealt=30),
             make_state(health=80, damage_dealt=100, outcome="win"), make_state(damage_dealt=0)],
        )
        with DuelEnv(bridge=bridge, damage_rewards=True) as env:
            initial, _ = env.reset()
            observation, reward, _, _, info = env.step(0)
            self.assertAlmostEqual(reward, 0.05)
            self.assertEqual((info["damage_dealt"], info["damage_taken"]), (30, 10))
            np.testing.assert_array_equal(observation[1:], initial[1:])
            self.assertEqual(env.step(0)[1], 0.0)
            _, reward, terminated, _, info = env.step(0)
            self.assertAlmostEqual(reward, 1.15)
            self.assertTrue(terminated)
            self.assertEqual((info["damage_dealt"], info["damage_taken"]), (100, 20))
            _, reset_info = env.reset()
            self.assertEqual((reset_info["damage_dealt"], reset_info["damage_taken"]), (0, 0))
            self.assertEqual(env.step(0)[1], 0.0)

    def test_damage_reward_requires_telemetry_and_rejects_backwards_counter(self):
        bridge = FakeBridge(
            [make_state(), make_state(damage_dealt=0)],
            [make_state(damage_dealt=20), make_state(damage_dealt=10)],
        )
        with DuelEnv(bridge=bridge, damage_rewards=True) as env:
            with self.assertRaisesRegex(BridgeError, "damage_dealt"):
                env.reset()
            env.reset()
            env.step(0)
            with self.assertRaisesRegex(BridgeError, "damage_dealt"):
                env.step(0)
            with self.assertRaisesRegex(BridgeError, "reset"):
                env.step(0)

    def test_outcome_mode_records_damage_with_unchanged_rewards(self):
        bridge = FakeBridge(
            [make_state(damage_dealt=0)],
            [make_state(health=80, damage_dealt=40), make_state(health=0, damage_dealt=50, outcome="loss")],
        )
        with DuelEnv(bridge=bridge) as env:
            env.reset()
            self.assertEqual(env.step(0)[1], 0.0)
            _, reward, _, _, info = env.step(0)
        self.assertEqual(reward, -1.0)
        self.assertEqual((info["damage_dealt"], info["damage_taken"]), (50, 100))

    def test_kill_only_mode_uses_confirmed_kill_and_penalizes_every_other_outcome(self):
        from duel_bridge import ShootingStats

        counters = ShootingStats(8, 2, 1, 2, 3, 8)
        reset_state = make_state(
            damage_dealt=0, shooting=ShootingStats(), agent_killed_allen=False,
        )
        ongoing = make_state(
            step_index=1, health=70, damage_dealt=30, shooting=counters,
            agent_killed_allen=False,
        )
        confirmed_win = make_state(
            step_index=2, outcome="win", health=0, damage_dealt=100, shooting=counters,
            agent_killed_allen=True,
        )
        bridge = FakeBridge([reset_state], [ongoing, confirmed_win])
        with DuelEnv(bridge=bridge, kill_only_rewards=True) as env:
            observation, info = env.reset()
            self.assertEqual((env.action_space.n, observation.shape), (14, (9,)))
            self.assertEqual(info["shots_fired"], 0)
            _, reward, terminated, truncated, _ = env.step(0)
            self.assertEqual(reward, 0.0)
            self.assertFalse(terminated or truncated)
            _, reward, terminated, truncated, info = env.step(0)
            self.assertEqual((reward, terminated, truncated, info["outcome"]), (1.0, True, False, "win"))

        cases = (
            ("win", False, -1.0, True, False, "loss"),
            ("loss", False, -1.0, True, False, "loss"),
            ("draw", False, -1.0, True, False, "draw"),
            ("timeout", False, -1.0, True, False, "timeout"),
        )
        for outcome, killed, expected, terminated, truncated, reported_outcome in cases:
            with self.subTest(outcome=outcome, killed=killed):
                bridge = FakeBridge(
                    [reset_state],
                    [make_state(step_index=1, outcome=outcome, damage_dealt=100,
                                shooting=counters, agent_killed_allen=killed)],
                )
                with DuelEnv(bridge=bridge, kill_only_rewards=True) as env:
                    env.reset()
                    _, reward, actual_terminated, actual_truncated, info = env.step(0)
                self.assertEqual(
                    (reward, actual_terminated, actual_truncated, info["outcome"]),
                    (expected, terminated, truncated, reported_outcome),
                )

    def test_kill_only_mode_rejects_missing_kill_telemetry_but_allows_shaping_modes(self):
        from duel_bridge import ShootingStats

        bridge = FakeBridge([make_state(shooting=ShootingStats(), agent_killed_allen=None)], [])
        with DuelEnv(bridge=bridge, kill_only_rewards=True) as env:
            with self.assertRaisesRegex(BridgeError, "agent_killed_allen"):
                env.reset()

        for extra in ({"damage_rewards": True}, {"marksmanship_rewards": True}):
            with self.subTest(extra=extra):
                with DuelEnv(bridge=FakeBridge([], []), kill_only_rewards=True, **extra) as env:
                    self.assertTrue(env.kill_only_rewards)

    def test_kill_only_shaping_adds_once_and_uses_confirmed_win_for_efficiency(self):
        from duel_bridge import ShootingStats

        initial = make_state(
            health=100, damage_dealt=0, shooting=ShootingStats(), agent_killed_allen=False,
        )
        confirmed_win = make_state(
            health=90, damage_dealt=40, outcome="win",
            shooting=ShootingStats(4, 2, 1, 1, 1, 4), agent_killed_allen=True,
        )
        timeout = make_state(
            outcome="timeout", damage_dealt=0, shooting=ShootingStats(),
            agent_killed_allen=False,
        )
        uncredited_win = make_state(
            outcome="win", damage_dealt=0, shooting=ShootingStats(2, 2),
            agent_killed_allen=False,
        )
        bridge = FakeBridge([initial, initial, initial], [confirmed_win, timeout, uncredited_win])
        with DuelEnv(
            bridge=bridge, kill_only_rewards=True, damage_rewards=True, marksmanship_rewards=True,
        ) as env:
            env.reset()
            _, reward, terminated, truncated, info = env.step(0)
            # +1 kill, +0.075 net HP, +0.01 aimed, +0.03 head hit, -0.01 excess miss,
            # and +0.10 efficiency (0.20 / two hits); damage is counted only once.
            self.assertAlmostEqual(reward, 1.205)
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            self.assertEqual(info["outcome"], "win")

            env.reset()
            _, reward, terminated, truncated, info = env.step(0)
            self.assertEqual((reward, terminated, truncated, info["outcome"]), (-1.0, True, False, "timeout"))

            env.reset()
            _, reward, terminated, truncated, info = env.step(0)
            self.assertEqual((reward, terminated, truncated, info["outcome"]), (-1.0, True, False, "loss"))

    def test_aim_practice_enables_precise_controls_and_ninth_pitch_observation(self):
        initial = make_state(
            shooting=ShootingStats(opponent_head_pitch=-30.0),
            opponent_visible=True, opponent_yaw=30.0,
        )
        bridge = FakeBridge([initial], [])
        with DuelEnv(bridge=bridge, aim_practice_rewards=True) as env:
            observation, _ = env.reset()
            self.assertEqual((env.action_space.n, observation.shape), (14, (9,)))
            self.assertAlmostEqual(observation[8], -30.0 / 180.0)

    def test_aim_potential_rewards_improvement_penalizes_worsening_and_does_not_farm(self):
        initial = make_state(
            shooting=ShootingStats(opponent_head_pitch=27.0),
            opponent_visible=True, opponent_yaw=36.0,
        )
        bridge = FakeBridge(
            [initial],
            [
                make_state(step_index=1, shooting=ShootingStats(opponent_head_pitch=9.0),
                           opponent_visible=True, opponent_yaw=12.0),
                make_state(step_index=2, shooting=ShootingStats(opponent_head_pitch=9.0),
                           opponent_visible=True, opponent_yaw=12.0),
                make_state(step_index=3, shooting=ShootingStats(opponent_head_pitch=18.0),
                           opponent_visible=True, opponent_yaw=24.0),
                make_state(step_index=4, shooting=ShootingStats(), opponent_visible=False),
            ],
        )
        with DuelEnv(bridge=bridge, aim_practice_rewards=True) as env:
            env.reset()
            self.assertAlmostEqual(env.step(0)[1], 0.01)
            self.assertAlmostEqual(env.step(0)[1], 0.0)
            self.assertAlmostEqual(env.step(0)[1], -0.005)
            self.assertAlmostEqual(env.step(0)[1], -0.01)

    def test_aim_practice_penalizes_only_real_misses_and_includes_hit_deltas(self):
        bridge = FakeBridge(
            [make_state(shooting=ShootingStats())],
            [
                make_state(step_index=1, shooting=ShootingStats()),
                make_state(step_index=2, shooting=ShootingStats(shots_fired=1)),
                make_state(step_index=3, shooting=ShootingStats(shots_fired=2, shots_hit=1)),
            ],
        )
        with DuelEnv(bridge=bridge, aim_practice_rewards=True) as env:
            env.reset()
            self.assertEqual(env.step(7)[1], 0.0)  # Dry trigger: no confirmed ammo consumption.
            self.assertAlmostEqual(env.step(7)[1], -0.01)
            self.assertEqual(env.step(7)[1], 0.0)  # A hit is not a miss.

    def test_aim_practice_terminal_uses_zero_potential_and_counts_final_miss(self):
        initial = make_state(
            shooting=ShootingStats(), opponent_visible=True, opponent_yaw=0.0,
        )
        final = make_state(
            step_index=1, outcome="loss", shooting=ShootingStats(shots_fired=1),
            opponent_visible=True, opponent_yaw=0.0,
        )
        bridge = FakeBridge([initial], [final])
        with DuelEnv(bridge=bridge, aim_practice_rewards=True) as env:
            env.reset()
            _, reward, terminated, truncated, _ = env.step(0)
        self.assertAlmostEqual(reward, -1.03)
        self.assertTrue(terminated)
        self.assertFalse(truncated)

    def test_aim_practice_requires_monotonic_shot_counters(self):
        bridge = FakeBridge(
            [make_state(shooting=ShootingStats())],
            [make_state(step_index=1, shooting=ShootingStats(shots_fired=1)),
             make_state(step_index=2, shooting=ShootingStats())],
        )
        with DuelEnv(bridge=bridge, aim_practice_rewards=True) as env:
            env.reset()
            env.step(0)
            with self.assertRaisesRegex(BridgeError, "shooting counters decreased"):
                env.step(0)

    def test_aim_practice_composes_with_marksmanship_and_kill_only_rewards(self):
        initial = make_state(
            damage_dealt=0, shooting=ShootingStats(), agent_killed_allen=False,
            opponent_visible=True, opponent_yaw=0.0,
        )
        state = make_state(
            step_index=1, damage_dealt=0,
            shooting=ShootingStats(shots_fired=1, head_aimed_shots=1,
                                   excess_spray_misses=1, longest_burst=1),
            agent_killed_allen=False, opponent_visible=True, opponent_yaw=0.0,
        )
        bridge = FakeBridge([initial], [state])
        with DuelEnv(
            bridge=bridge, aim_practice_rewards=True,
            marksmanship_rewards=True, kill_only_rewards=True,
        ) as env:
            env.reset()
            _, reward, terminated, truncated, _ = env.step(7)
        self.assertAlmostEqual(reward, -0.01)  # aim miss + head aim - marksmanship spray penalty
        self.assertFalse(terminated or truncated)

    def test_aim_tracking_rewards_require_exclusive_mode_before_opening_bridge(self):
        conflicts = (
            {"damage_rewards": True},
            {"marksmanship_rewards": True},
            {"kill_only_rewards": True},
            {"aim_practice_rewards": True},
        )
        with patch("duel_env.DuelBridge") as bridge_factory:
            for options in conflicts:
                with self.subTest(options=options), self.assertRaisesRegex(ValueError, "aim_tracking_rewards"):
                    DuelEnv(aim_tracking_rewards=True, **options)
        bridge_factory.assert_not_called()

    def test_aim_precision_requires_aim_tracking_before_opening_bridge(self):
        with patch("duel_env.DuelBridge") as bridge_factory:
            with self.assertRaisesRegex(ValueError, "aim_precision requires aim_tracking_rewards"):
                DuelEnv(aim_precision=True)
        bridge_factory.assert_not_called()

    def test_aim_precision_actions_and_distance_rewards(self):
        self.assertEqual(AIM_PRECISION_REWARDS, {
            "on_target": 1.0,
            "max_visible_miss": 0.2,
            "halfway": 0.0,
            "hidden": -1.0,
            "terminal": 0.0,
            "positive_visible_multiplier": 0.2,
        })
        initial = make_state(shooting=ShootingStats(), aim_on_opponent=False)
        bridge = FakeBridge(
            [initial],
            [
                make_state(step_index=1, shooting=ShootingStats(), opponent_visible=True,
                           aim_on_opponent=True, aim_screen_distance=0.9),
                make_state(step_index=2, shooting=ShootingStats(), opponent_visible=True,
                           aim_on_opponent=False, aim_screen_distance=0.25),
                make_state(step_index=3, shooting=ShootingStats(), opponent_visible=True,
                           aim_on_opponent=False, aim_screen_distance=0.5),
                make_state(step_index=4, shooting=ShootingStats(), opponent_visible=True,
                           aim_on_opponent=False, aim_screen_distance=0.75),
                make_state(step_index=5, shooting=ShootingStats(), opponent_visible=True,
                           aim_on_opponent=False, aim_screen_distance=1.0),
                make_state(step_index=6, shooting=ShootingStats(), opponent_visible=False,
                           aim_on_opponent=False),
                make_state(step_index=7, outcome="win", shooting=ShootingStats(),
                           opponent_visible=True, aim_on_opponent=True),
            ],
        )
        with DuelEnv(bridge=bridge, aim_tracking_rewards=True, aim_precision=True) as env:
            observation, _ = env.reset()
            self.assertEqual((env.actions, env.action_space.n, observation.shape),
                             (AIM_PRECISION_ACTIONS, 9, (9,)))
            self.assertEqual(AIM_PRECISION_ACTIONS, (
                "wait", "turn_left", "turn_right", "look_up", "look_down",
                "turn_left_fine", "turn_right_fine", "look_up_fine", "look_down_fine",
            ))
            self.assertEqual(env.step(0)[1], AIM_PRECISION_REWARDS["on_target"])
            self.assertAlmostEqual(env.step(0)[1], 0.1)  # Positive visible base is scaled by 0.2.
            self.assertEqual(env.step(0)[1], AIM_PRECISION_REWARDS["halfway"])
            self.assertAlmostEqual(env.step(0)[1], -0.5)  # Negative visible base is unchanged.
            self.assertEqual(env.step(0)[1], -1.0)  # At d=1, the negative base is unchanged.
            _, reward, _, _, info = env.step(0)
            self.assertEqual(reward, AIM_PRECISION_REWARDS["hidden"])
            self.assertEqual(tuple(info[name] for name in AIM_TRACKING_COUNTERS), (6, 1, 5))
            _, reward, terminated, truncated, info = env.step(0)
            self.assertEqual(reward, AIM_PRECISION_REWARDS["terminal"])
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            self.assertEqual(tuple(info[name] for name in AIM_TRACKING_COUNTERS), (6, 1, 5))

    def test_aim_contact_only_requires_aim_precision_before_opening_bridge(self):
        with patch("duel_env.DuelBridge") as bridge_factory:
            with self.assertRaisesRegex(ValueError, "aim_contact_only requires aim_precision"):
                DuelEnv(aim_contact_only=True)
        bridge_factory.assert_not_called()

    def test_aim_contact_only_scores_contact_visibility_and_terminal(self):
        self.assertEqual(AIM_CONTACT_REWARDS, {
            "on_target": 1.0,
            "visible_miss": -1.0,
            "hidden": -2.0,
            "terminal": 0.0,
        })
        initial = make_state(shooting=ShootingStats(), aim_on_opponent=False)
        bridge = FakeBridge(
            [initial],
            [
                make_state(step_index=1, shooting=ShootingStats(), opponent_visible=True,
                           aim_on_opponent=True),
                make_state(step_index=2, shooting=ShootingStats(), opponent_visible=True,
                           aim_on_opponent=False),
                make_state(step_index=3, shooting=ShootingStats(), opponent_visible=False,
                           aim_on_opponent=False),
                make_state(step_index=4, outcome="timeout", shooting=ShootingStats(),
                           opponent_visible=True, aim_on_opponent=True),
            ],
        )
        with DuelEnv(
            bridge=bridge, aim_tracking_rewards=True, aim_precision=True, aim_contact_only=True,
        ) as env:
            observation, _ = env.reset()
            self.assertEqual((env.actions, env.action_space.n, observation.shape),
                             (AIM_PRECISION_ACTIONS, 9, (9,)))
            self.assertEqual(env.step(0)[1], AIM_CONTACT_REWARDS["on_target"])
            self.assertEqual(env.step(0)[1], AIM_CONTACT_REWARDS["visible_miss"])
            _, reward, _, _, info = env.step(0)
            self.assertEqual(reward, AIM_CONTACT_REWARDS["hidden"])
            self.assertEqual(tuple(info[name] for name in AIM_TRACKING_COUNTERS), (3, 1, 2))
            _, reward, terminated, truncated, info = env.step(0)
            self.assertEqual(reward, AIM_CONTACT_REWARDS["terminal"])
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            self.assertEqual(tuple(info[name] for name in AIM_TRACKING_COUNTERS), (3, 1, 2))

    def test_aim_head_bonus_scores_head_body_miss_hidden_and_terminal(self):
        self.assertEqual(AIM_HEAD_REWARDS, {
            **AIM_CONTACT_REWARDS,
            "on_head": 2.0,
        })
        initial = make_state(
            shooting=ShootingStats(), aim_on_opponent=False, aim_on_head=False,
        )
        bridge = FakeBridge(
            [initial, initial],
            [
                make_state(step_index=1, shooting=ShootingStats(), opponent_visible=True,
                           aim_on_opponent=True, aim_on_head=True),
                make_state(step_index=2, shooting=ShootingStats(), opponent_visible=True,
                           aim_on_opponent=True, aim_on_head=False),
                make_state(step_index=3, shooting=ShootingStats(), opponent_visible=True,
                           aim_on_opponent=False, aim_on_head=False),
                make_state(step_index=4, shooting=ShootingStats(), opponent_visible=False,
                           aim_on_opponent=False, aim_on_head=False),
                make_state(step_index=5, outcome="timeout", shooting=ShootingStats(),
                           opponent_visible=True, aim_on_opponent=True, aim_on_head=True),
            ],
        )
        with DuelEnv(
            bridge=bridge, aim_tracking_rewards=True, aim_precision=True,
            aim_contact_only=True, aim_head_bonus=True,
        ) as env:
            observation, _ = env.reset()
            self.assertEqual((env.action_space.n, observation.shape), (9, (9,)))
            self.assertEqual(env.actions, AIM_PRECISION_ACTIONS)
            self.assertEqual(env.step(0)[1], AIM_HEAD_REWARDS["on_head"])
            self.assertEqual(env.step(0)[1], AIM_CONTACT_REWARDS["on_target"])
            self.assertEqual(env.step(0)[1], AIM_CONTACT_REWARDS["visible_miss"])
            _, reward, _, _, info = env.step(0)
            self.assertEqual(reward, AIM_CONTACT_REWARDS["hidden"])
            expected_counts = (4, 2, 3, 1)
            self.assertEqual(tuple(info[name] for name in AIM_HEAD_COUNTERS), expected_counts)
            _, reward, terminated, truncated, info = env.step(0)
            self.assertEqual(reward, AIM_HEAD_REWARDS["terminal"])
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            self.assertEqual(tuple(info[name] for name in AIM_HEAD_COUNTERS), expected_counts)

            _, info = env.reset()
            self.assertEqual(tuple(info[name] for name in AIM_HEAD_COUNTERS), (0, 0, 0, 0))

    def test_aim_head_bonus_requires_contact_mode_and_boolean_telemetry(self):
        with patch("duel_env.DuelBridge") as bridge_factory:
            with self.assertRaisesRegex(ValueError, "aim_head_bonus requires aim_contact_only"):
                DuelEnv(aim_head_bonus=True)
        bridge_factory.assert_not_called()

        missing_reset = FakeBridge(
            [make_state(shooting=ShootingStats(), aim_on_opponent=False)], [],
        )
        with DuelEnv(
            bridge=missing_reset, aim_tracking_rewards=True, aim_precision=True,
            aim_contact_only=True, aim_head_bonus=True,
        ) as env:
            with self.assertRaisesRegex(BridgeError, "aim_on_head"):
                env.reset()

        false_is_valid = FakeBridge(
            [make_state(shooting=ShootingStats(), aim_on_opponent=False, aim_on_head=False)],
            [make_state(step_index=1, shooting=ShootingStats(), opponent_visible=True,
                        aim_on_opponent=True, aim_on_head=False)],
        )
        with DuelEnv(
            bridge=false_is_valid, aim_tracking_rewards=True, aim_precision=True,
            aim_contact_only=True, aim_head_bonus=True,
        ) as env:
            env.reset()
            self.assertEqual(env.step(0)[1], AIM_CONTACT_REWARDS["on_target"])

        missing_step = FakeBridge(
            [make_state(shooting=ShootingStats(), aim_on_opponent=False, aim_on_head=False)],
            [make_state(step_index=1, shooting=ShootingStats(), aim_on_opponent=True)],
        )
        with DuelEnv(
            bridge=missing_step, aim_tracking_rewards=True, aim_precision=True,
            aim_contact_only=True, aim_head_bonus=True,
        ) as env:
            env.reset()
            with self.assertRaisesRegex(BridgeError, "aim_on_head"):
                env.step(0)

    def test_aim_tracking_uses_fixed_actions_counts_only_ongoing_samples_and_resets(self):
        initial = make_state(
            shooting=ShootingStats(), opponent_visible=True, aim_on_opponent=False,
            aim_screen_distance=0.8,
        )
        bridge = FakeBridge(
            [initial, initial],
            [
                make_state(step_index=1, shooting=ShootingStats(),
                           opponent_visible=True, aim_on_opponent=True, aim_screen_distance=0.0),
                make_state(step_index=2, shooting=ShootingStats(),
                           opponent_visible=True, aim_on_opponent=False, aim_screen_distance=0.5),
                make_state(step_index=3, shooting=ShootingStats(),
                           opponent_visible=True, aim_on_opponent=False, aim_screen_distance=1.0),
                make_state(step_index=4, shooting=ShootingStats(),
                           opponent_visible=False, aim_on_opponent=False),
                make_state(step_index=5, outcome="win", shooting=ShootingStats(),
                           opponent_visible=True, aim_on_opponent=True),
            ],
        )
        with DuelEnv(bridge=bridge, aim_tracking_rewards=True) as env:
            observation, info = env.reset()
            self.assertEqual((env.action_space.n, observation.shape), (14, (9,)))
            self.assertEqual(tuple(info[name] for name in AIM_TRACKING_COUNTERS), (0, 0, 0))
            self.assertEqual(env.step(0)[1], AIM_TRACKING_REWARDS["on_target"])
            _, reward, _, _, info = env.step(0)
            self.assertEqual(reward, AIM_TRACKING_REWARDS["halfway"])
            _, reward, _, _, info = env.step(0)
            self.assertEqual(reward, -1.0)
            self.assertEqual(tuple(info[name] for name in AIM_TRACKING_COUNTERS), (3, 1, 3))
            _, reward, _, _, info = env.step(0)
            self.assertEqual(reward, AIM_TRACKING_REWARDS["hidden"])
            self.assertEqual(tuple(info[name] for name in AIM_TRACKING_COUNTERS), (4, 1, 3))
            _, reward, terminated, truncated, info = env.step(0)
            self.assertEqual(reward, AIM_TRACKING_REWARDS["terminal"])
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            self.assertEqual(tuple(info[name] for name in AIM_TRACKING_COUNTERS), (4, 1, 3))

            _, info = env.reset()
            self.assertEqual(tuple(info[name] for name in AIM_TRACKING_COUNTERS), (0, 0, 0))

    def test_aim_tracking_terminal_outcomes_are_zero_terminal_and_not_counted(self):
        for outcome in ("win", "loss", "draw", "timeout"):
            with self.subTest(outcome=outcome):
                initial = make_state(shooting=ShootingStats(), aim_on_opponent=False)
                terminal = make_state(
                    step_index=1, outcome=outcome, shooting=ShootingStats(),
                    opponent_visible=True, aim_on_opponent=True,
                )
                bridge = FakeBridge([initial], [terminal])
                with DuelEnv(bridge=bridge, aim_tracking_rewards=True) as env:
                    env.reset()
                    _, reward, terminated, truncated, info = env.step(0)
                self.assertEqual(reward, AIM_TRACKING_REWARDS["terminal"])
                self.assertTrue(terminated)
                self.assertFalse(truncated)
                self.assertEqual(tuple(info[name] for name in AIM_TRACKING_COUNTERS), (0, 0, 0))

    def test_aim_tracking_requires_boolean_telemetry_at_reset_and_step(self):
        missing_reset = FakeBridge([make_state(shooting=ShootingStats())], [])
        with DuelEnv(bridge=missing_reset, aim_tracking_rewards=True) as env:
            with self.assertRaisesRegex(BridgeError, "aim_on_opponent"):
                env.reset()

        missing_step = FakeBridge(
            [make_state(shooting=ShootingStats(), aim_on_opponent=False)],
            [make_state(step_index=1, shooting=ShootingStats())],
        )
        with DuelEnv(bridge=missing_step, aim_tracking_rewards=True) as env:
            env.reset()
            with self.assertRaisesRegex(BridgeError, "aim_on_opponent"):
                env.step(0)

    def test_aim_tracking_rejects_missing_or_out_of_range_distance_for_visible_samples(self):
        for distance in (None, -0.01, 1.01, float("nan")):
            with self.subTest(distance=distance):
                initial = make_state(shooting=ShootingStats(), aim_on_opponent=False)
                visible = make_state(
                    step_index=1, shooting=ShootingStats(), opponent_visible=True,
                    aim_on_opponent=False, aim_screen_distance=distance,
                )
                bridge = FakeBridge([initial], [visible])
                with DuelEnv(bridge=bridge, aim_tracking_rewards=True) as env:
                    env.reset()
                    with self.assertRaisesRegex(BridgeError, "aim_screen_distance"):
                        env.step(0)

    def test_aim_tracking_counters_are_absent_from_legacy_info(self):
        bridge = FakeBridge([make_state()], [])
        with DuelEnv(bridge=bridge) as env:
            _, info = env.reset()
        self.assertFalse(set(AIM_TRACKING_COUNTERS) & info.keys())

    def test_outcome_rewards_are_unchanged_when_aim_practice_is_off(self):
        bridge = FakeBridge(
            [make_state(shooting=ShootingStats(), opponent_visible=True)],
            [make_state(step_index=1, shooting=ShootingStats(shots_fired=1),
                        opponent_visible=True, opponent_yaw=0.0)],
        )
        with DuelEnv(bridge=bridge, aim_practice_rewards=False) as env:
            observation, _ = env.reset()
            self.assertEqual((env.action_space.n, observation.shape), (10, (8,)))
            self.assertEqual(env.step(7)[1], 0.0)

    def test_bridge_error_requires_reset_and_is_not_converted_to_reward(self):
        bridge = FakeBridge([make_state(), make_state()], [make_state(step_index=1)])
        env = DuelEnv(bridge=bridge)
        try:
            env.reset(seed=4)
            bridge.step_error = BridgeError("transport failed")
            with self.assertRaisesRegex(BridgeError, "transport failed"):
                env.step(0)
            with self.assertRaises(BridgeError):
                env.step(0)

            bridge.step_error = None
            env.reset(seed=5)
            self.assertEqual(env.step(0)[1], 0.0)
        finally:
            env.close()

    def test_close_closes_injected_bridge(self):
        bridge = FakeBridge([make_state()], [])
        env = DuelEnv(bridge=bridge)
        env.close()
        self.assertTrue(bridge.closed)


if __name__ == "__main__":
    unittest.main()
