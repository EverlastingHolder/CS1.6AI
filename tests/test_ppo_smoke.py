from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from stable_baselines3 import PPO
import torch

import ppo_smoke
from duel_env import DuelEnv
from test_duel_env import FakeBridge, make_state


class PPOSmokeTest(unittest.TestCase):
    def test_initial_and_trained_checkpoints_can_be_loaded(self):
        def reset(scenario):
            return make_state(scenario_id=scenario)

        steps = ppo_smoke.TOTAL_STEPS
        win = make_state(step_index=1, elapsed=0.1, outcome="win")
        training_bridge = FakeBridge([reset] * (steps + 1), [win] * steps)
        replay_bridge = FakeBridge([reset], [win])
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)

        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            with patch.object(ppo_smoke, "DuelEnv", return_value=DuelEnv(bridge=training_bridge)):
                training = ppo_smoke.train(run_dir)
            initial = PPO.load(run_dir / "initial.zip", device="cpu")
            trained = PPO.load(run_dir / "smoke.zip", device="cpu")
            with patch.object(ppo_smoke, "DuelEnv", return_value=DuelEnv(bridge=replay_bridge)):
                replayed = ppo_smoke.replay(run_dir)

        self.assertEqual(initial.num_timesteps, 0)
        self.assertEqual(trained.num_timesteps, steps)
        self.assertEqual(training["steps"], len(training_bridge.step_calls))
        self.assertGreater(training["steps_per_second"], 0.0)
        self.assertTrue(any(
            not torch.equal(weights, trained.policy.state_dict()[name])
            for name, weights in initial.policy.state_dict().items()
        ))
        self.assertEqual(replay_bridge.reset_calls, ["train01"])
        self.assertEqual((replayed["outcome"], replayed["reward"]), ("win", 1.0))
        self.assertTrue(training_bridge.closed and replay_bridge.closed)
