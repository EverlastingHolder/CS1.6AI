from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from stable_baselines3 import PPO
import torch

from duel_bridge import BridgeError, DuelBridge
from duel_env import DuelEnv
from test_duel_env import FakeBridge, make_state


class MarksmanshipTests(unittest.TestCase):
    def test_bridge_reads_crosshair_contact_and_accepts_older_states(self):
        response = "ok state r1 train01 2 0 0 0 0 0 100 30 60 1 0 200 0.2 ongoing 0 0 0 0 0 0 0 0 0 1".split()
        with DuelBridge(port=0) as bridge:
            legacy_state = bridge._parse_state_response(response)
            self.assertTrue(legacy_state.aim_on_opponent)
            self.assertIsNone(legacy_state.aim_screen_distance)
            self.assertIsNone(bridge._parse_state_response(response[:-1]).aim_on_opponent)
            self.assertEqual(bridge._parse_state_response(response + ["0.0000"]).aim_screen_distance, 0)
            response[-1] = "0"
            self.assertFalse(bridge._parse_state_response(response).aim_on_opponent)
            self.assertEqual(bridge._parse_state_response(response + ["0.5000"]).aim_screen_distance, 0.5)
            response[-1] = "2"
            with self.assertRaisesRegex(BridgeError, "crosshair contact"):
                bridge._parse_state_response(response)

    def test_bridge_rejects_invalid_aim_screen_distance(self):
        response = "ok state r1 train01 2 0 0 0 0 0 100 30 60 1 0 0 0.2 ongoing 0 0 0 0 0 0 0 0 0 0".split()
        for visible, contact, distance in (
            ("1", "0", "nan"), ("1", "0", "1.01"), ("1", "0", "-0.01"),
            ("0", "0", "0.5"), ("1", "1", "0.5"),
        ):
            with self.subTest(visible=visible, contact=contact, distance=distance), DuelBridge(port=0) as bridge:
                response[13] = visible
                response[-1] = contact
                with self.assertRaisesRegex(BridgeError, "aim screen distance"):
                    bridge._parse_state_response(response + [distance])

    def test_bridge_reads_head_contact_without_changing_older_states(self):
        response = "ok state r1 train01 2 0 0 0 0 0 100 30 60 1 0 200 0.2 ongoing 0 0 0 0 0 0 0 0 0 1 0".split()
        with DuelBridge(port=0) as bridge:
            self.assertIsNone(bridge._parse_state_response(response).aim_on_head)
            self.assertFalse(bridge._parse_state_response(response + ["0"]).aim_on_head)
            self.assertTrue(bridge._parse_state_response(response + ["1"]).aim_on_head)
            with self.assertRaisesRegex(BridgeError, "head contact"):
                bridge._parse_state_response(response + ["2"])
            response[-2] = "0"
            with self.assertRaisesRegex(BridgeError, "head contact"):
                bridge._parse_state_response(response + ["1"])

    def test_bridge_reads_kill_attribution_and_validates_the_outcome(self):
        response = "ok state r1 train01 2 0 0 0 0 0 100 29 60 0 0 0 0.2 win 100 1 1 1 1 0 1 0 1".split()
        with DuelBridge(port=0) as bridge:
            self.assertTrue(bridge._parse_state_response(response).agent_killed_allen)
            self.assertIsNone(bridge._parse_state_response(response[:-1]).agent_killed_allen)
            response[17] = "timeout"
            with self.assertRaisesRegex(BridgeError, "kill attribution"):
                bridge._parse_state_response(response)

    def test_bridge_reads_extended_shooting_state_and_rejects_impossible_hit_counts(self):
        response = "ok state r1 train01 2 0 0 0 0 0 100 24 60 1 3 50 0.2 ongoing 55 6 2 1 1 1 6 -5.5".split()
        with DuelBridge(port=0) as bridge:
            state = bridge._parse_state_response(response)
            self.assertEqual((state.damage_dealt, state.shooting.shots_fired, state.shooting.head_hits), (55, 6, 1))
            self.assertEqual(state.shooting.opponent_head_pitch, -5.5)
            response[-6] = "7"
            with self.assertRaisesRegex(BridgeError, "shooting"):
                bridge._parse_state_response(response)

    def test_reward_counts_new_aimed_shots_head_hits_and_excess_misses_once(self):
        from duel_bridge import ShootingStats

        initial = make_state(damage_dealt=0, opponent_visible=True,
                             shooting=ShootingStats(opponent_head_pitch=-18))
        first = make_state(damage_dealt=30, shooting=ShootingStats(1, 1, 1, 1, 0, 1))
        burst = make_state(damage_dealt=30, shooting=ShootingStats(5, 1, 1, 1, 1, 5))
        final = make_state(damage_dealt=100, health=90, outcome="win", shooting=ShootingStats(6, 2, 1, 1, 1, 6))
        bridge = FakeBridge([initial, initial], [first, first, burst, final, initial])
        with DuelEnv(bridge=bridge, marksmanship_rewards=True) as env:
            obs, info = env.reset()
            self.assertEqual(obs.shape, (9,))
            self.assertEqual(env.action_space.n, 14)
            self.assertAlmostEqual(obs[-1], -0.1)
            self.assertEqual(info["shots_fired"], 0)
            self.assertAlmostEqual(env.step(7)[1], 0.115)
            self.assertEqual(env.step(7)[1], 0)
            self.assertAlmostEqual(env.step(7)[1], -0.01)
            _, reward, ended, _, info = env.step(7)
            self.assertTrue(ended)
            self.assertAlmostEqual(reward, 1.25)
            self.assertEqual((info["shots_hit"], info["longest_burst"]), (2, 6))
            env.reset()
            self.assertEqual(env.step(10)[1], 0)
            self.assertEqual(bridge.step_calls[-1], "turn_left_fine")

    def test_ppo_evaluates_marksmanship_checkpoint_with_the_same_observation_shape(self):
        from duel_bridge import ShootingStats
        import ppo_train

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)

        def reset(scenario):
            return make_state(scenario_id=scenario, damage_dealt=0, shooting=ShootingStats())

        win = make_state(damage_dealt=100, outcome="win", shooting=ShootingStats(1, 1, 1, 1, 0, 1))
        training_bridge = FakeBridge([reset] * 129, [win] * 128)
        checking_bridge = FakeBridge([reset] * 4, [win] * 4)
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            with patch.object(ppo_train, "DuelEnv", side_effect=lambda **opts: DuelEnv(bridge=training_bridge, **opts)):
                report = ppo_train.train(run_dir, checkpoints=1, steps_per_checkpoint=128, marksmanship_rewards=True)
            with patch.object(ppo_train, "DuelEnv", side_effect=lambda **opts: DuelEnv(bridge=checking_bridge, **opts)):
                checked = ppo_train.evaluate(run_dir, duels_per_scenario=1)
            self.assertEqual(report["reward_mode"], "marksmanship")
            model = PPO.load(run_dir / "checkpoint-128.zip", device="cpu")
            self.assertEqual(model.observation_space.shape, (9,))
            self.assertEqual(model.action_space.n, 14)
            self.assertTrue(all(duel["reward"] == 1.0 and duel["shots_fired"] == 1 for duel in checked["duels"]))
