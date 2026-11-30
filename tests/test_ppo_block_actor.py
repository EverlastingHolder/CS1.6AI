import unittest

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box, Discrete
import torch

from ppo_block_actor import BlockMonitor, RolloutBlock


class FakeBridge:
    def __init__(self):
        self.resets = 0
        self.steps = 0


class FakeDuel(gym.Env):
    """Tiny deterministic duel: one live step followed by a timeout."""

    metadata = {}

    def __init__(self):
        self.bridge = FakeBridge()
        self.observation_space = Box(-1, 1, shape=(1,), dtype=np.float32)
        self.action_space = Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.bridge.resets += 1
        self._step = 0
        return np.array([0.0], dtype=np.float32), {"outcome": "ongoing"}

    def step(self, action):
        self.bridge.steps += 1
        self._step += 1
        if self._step == 1:
            return np.array([0.25], dtype=np.float32), 1.0, False, False, {"outcome": "ongoing"}
        return np.array([0.75], dtype=np.float32), 2.0, False, True, {"outcome": "timeout"}


class FakeAxesDuel(FakeDuel):
    def __init__(self):
        super().__init__()
        self.action_space = gym.spaces.MultiDiscrete([5, 5])
        self.actions = []

    def step(self, action):
        self.actions.append(np.asarray(action).copy())
        return super().step(action)


class FakeContinuousDuel(FakeDuel):
    def __init__(self):
        super().__init__()
        self.action_space = Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.actions = []

    def step(self, action):
        self.actions.append(np.asarray(action).copy())
        return super().step(action)


class PPOBlockActorTest(unittest.TestCase):
    def setUp(self):
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)

    def make_actor(self):
        self.env = FakeDuel()
        self.actor = BlockMonitor(self.env, info_keywords=("outcome",), actor_seed=1234)
        self.actor.reset()
        self.policy = self.actor._get_policy()
        with torch.no_grad():
            for parameter in self.policy.parameters():
                parameter.zero_()
            self.policy.mlp_extractor.value_net[0].weight[0, 0] = 1.0
            self.policy.mlp_extractor.value_net[2].weight[0, 0] = 1.0
            self.policy.value_net.weight[0, 0] = 1.0
        return self.actor, self.policy

    def test_timeout_bootstraps_terminal_observation_but_monitor_keeps_raw_reward(self):
        actor, policy = self.make_actor()
        weights = {name: tensor.detach().cpu().numpy().copy() for name, tensor in policy.state_dict().items()}

        first = actor.collect_block(weights, steps=1, gamma=0.9)
        second = actor.collect_block(weights, steps=1, gamma=0.9)
        third = actor.collect_block(weights, steps=1, gamma=0.9)
        terminal_value = policy.predict_values(torch.tensor([[0.75]])).item()
        reset_value = policy.predict_values(torch.tensor([[0.0]])).item()

        self.assertIsInstance(first, RolloutBlock)
        self.assertEqual(first.rewards[0], 1.0)
        self.assertFalse(first.dones[0])
        self.assertTrue(first.episode_starts[0])
        self.assertFalse(second.episode_starts[0])
        self.assertTrue(second.dones[0])
        self.assertEqual(second.infos[0]["TimeLimit.truncated"], True)
        np.testing.assert_array_equal(second.infos[0]["terminal_observation"], [0.75])
        self.assertAlmostEqual(second.rewards[0], 2.0 + 0.9 * terminal_value, places=6)
        self.assertNotAlmostEqual(second.rewards[0], 2.0 + 0.9 * reset_value, places=3)
        self.assertEqual(second.infos[0]["episode"]["r"], 3.0)
        self.assertEqual(self.env.bridge.resets, 2)
        self.assertEqual(self.env.bridge.steps, 3)
        np.testing.assert_array_equal(second.last_observation, [0.0])
        self.assertAlmostEqual(second.last_value, reset_value, places=6)
        self.assertTrue(third.episode_starts[0])
        np.testing.assert_array_equal(third.observations[0], [0.0])

    def test_collect_block_preserves_both_multidiscrete_action_components(self):
        env = FakeAxesDuel()
        actor = BlockMonitor(env, info_keywords=("outcome",), actor_seed=1234)
        actor.reset()
        policy = actor._get_policy()
        weights = {name: tensor.detach().cpu().numpy().copy() for name, tensor in policy.state_dict().items()}

        block = actor.collect_block(weights, steps=2, gamma=0.9)

        self.assertEqual(block.actions.shape, (2, 2))
        self.assertTrue(np.all((block.actions >= 0) & (block.actions < 5)))
        self.assertEqual([action.shape for action in env.actions], [(2,), (2,)])
        np.testing.assert_array_equal(block.actions, env.actions)

    def test_box_block_stores_unclipped_float_samples_and_clips_only_environment_actions(self):
        env = FakeContinuousDuel()
        actor = BlockMonitor(env, info_keywords=("outcome",), actor_seed=1234)
        actor.reset()
        policy = actor._get_policy()
        with torch.no_grad():
            for parameter in policy.parameters():
                parameter.zero_()
            policy.action_net.bias.fill_(4.0)
            policy.log_std.fill_(-20.0)
        weights = {name: tensor.detach().cpu().numpy().copy() for name, tensor in policy.state_dict().items()}

        block = actor.collect_block(weights, steps=1, gamma=0.9)

        self.assertEqual(block.actions.shape, (1, 2))
        self.assertEqual(block.actions.dtype, np.dtype(np.float32))
        np.testing.assert_allclose(block.actions[0], [4.0, 4.0], atol=1e-5)
        np.testing.assert_array_equal(env.actions[0], [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
