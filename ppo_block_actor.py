"""Independent, persistent PPO rollout collection inside a Gymnasium worker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.policies import ActorCriticPolicy
import torch


@dataclass
class RolloutBlock:
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    episode_starts: np.ndarray
    dones: np.ndarray
    values: np.ndarray
    log_probs: np.ndarray
    infos: list[dict[str, Any]]
    last_observation: np.ndarray
    last_value: float


class BlockMonitor(Monitor):
    """A Monitor that owns its observation and collects local PPO rollout blocks."""

    def __init__(
        self,
        env: gym.Env,
        filename: str | None = None,
        allow_early_resets: bool = True,
        reset_keywords: tuple[str, ...] = (),
        info_keywords: tuple[str, ...] = (),
        override_existing: bool = True,
        *,
        actor_seed: int,
    ):
        super().__init__(
            env,
            filename=filename,
            allow_early_resets=allow_early_resets,
            reset_keywords=reset_keywords,
            info_keywords=info_keywords,
            override_existing=override_existing,
        )
        self.actor_seed = int(actor_seed)
        self._observation: np.ndarray | None = None
        self._episode_start = True
        self._policy: ActorCriticPolicy | None = None
        torch.set_num_threads(1)

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        observation, info = super().reset(**kwargs)
        self._observation = np.asarray(observation).copy()
        self._episode_start = True
        return observation, info

    def _get_policy(self) -> ActorCriticPolicy:
        if self._policy is None:
            # Each worker has its own seed and a persistent torch sampling stream.
            torch.manual_seed(self.actor_seed)
            self._policy = ActorCriticPolicy(
                self.observation_space,
                self.action_space,
                lr_schedule=lambda _: 0.0,
            )
            self._policy.set_training_mode(False)
        return self._policy

    @torch.no_grad()
    def collect_block(
        self, weights: dict[str, np.ndarray], steps: int, gamma: float
    ) -> RolloutBlock:
        if not isinstance(self.action_space, (gym.spaces.Discrete, gym.spaces.MultiDiscrete, gym.spaces.Box)):
            raise TypeError("block actor requires a Discrete, MultiDiscrete or Box action space")
        if steps < 1:
            raise ValueError("steps must be positive")
        if self._observation is None:
            raise RuntimeError("reset must be called before collecting a block")

        policy = self._get_policy()
        policy.load_state_dict({name: torch.as_tensor(array) for name, array in weights.items()})
        policy.set_training_mode(False)

        observations: list[np.ndarray] = []
        actions: list[int | np.ndarray] = []
        rewards: list[float] = []
        episode_starts: list[bool] = []
        dones: list[bool] = []
        values: list[float] = []
        log_probs: list[float] = []
        infos: list[dict[str, Any]] = []

        for _ in range(steps):
            observation = self._observation.copy()
            obs_tensor = torch.as_tensor(observation).unsqueeze(0)
            action_tensor, value_tensor, log_prob_tensor = policy(obs_tensor)
            sampled_action = action_tensor.cpu().numpy()[0]
            if isinstance(self.action_space, gym.spaces.Discrete):
                action = int(sampled_action.item())
            else:
                action = np.asarray(sampled_action).copy()
            env_action = action
            if isinstance(self.action_space, gym.spaces.Box):
                if policy.squash_output:
                    env_action = policy.unscale_action(action)
                else:
                    env_action = np.clip(action, self.action_space.low, self.action_space.high)
            value = float(value_tensor.item())
            log_prob = float(log_prob_tensor.item())

            new_observation, reward, terminated, truncated, info = self.step(env_action)
            done = bool(terminated or truncated)
            info = dict(info)
            info["TimeLimit.truncated"] = bool(truncated and not terminated)
            if done:
                info["terminal_observation"] = np.asarray(new_observation).copy()

            effective_reward = float(reward)
            if done and info["TimeLimit.truncated"]:
                terminal_tensor = torch.as_tensor(new_observation).unsqueeze(0)
                terminal_value = float(policy.predict_values(terminal_tensor).item())
                effective_reward += float(gamma) * terminal_value

            observations.append(observation)
            actions.append(action)
            rewards.append(effective_reward)
            episode_starts.append(self._episode_start)
            dones.append(done)
            values.append(value)
            log_probs.append(log_prob)
            infos.append(info)

            if done:
                new_observation, _ = self.reset()
            else:
                self._observation = np.asarray(new_observation).copy()
                self._episode_start = False

        last_observation = self._observation.copy()
        last_tensor = torch.as_tensor(last_observation).unsqueeze(0)
        last_value = float(policy.predict_values(last_tensor).item())

        return RolloutBlock(
            observations=np.asarray(observations, dtype=np.float32),
            actions=np.asarray(actions),
            rewards=np.asarray(rewards, dtype=np.float32),
            episode_starts=np.asarray(episode_starts, dtype=np.bool_),
            dones=np.asarray(dones, dtype=np.bool_),
            values=np.asarray(values, dtype=np.float32),
            log_probs=np.asarray(log_probs, dtype=np.float32),
            infos=infos,
            last_observation=last_observation,
            last_value=last_value,
        )


__all__ = ["BlockMonitor", "RolloutBlock"]
