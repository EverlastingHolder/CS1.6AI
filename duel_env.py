"""Gymnasium environment for one-on-one CS 1.6 duels."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.envs.registration import EnvSpec
from gymnasium.spaces import Box, Discrete, MultiDiscrete

from duel_bridge import (
    ACTIONS, AIM_MAX_PITCH_MICRODEGREES, AIM_MAX_YAW_MICRODEGREES, FINE_AIM_ACTIONS,
    BridgeError, DuelBridge, State,
)


TRAIN_SCENARIOS = tuple(f"train{number:02d}" for number in range(1, 9))
OBSERVATION_NAMES = (
    "agent_hp",
    "agent_clip",
    "agent_reserve",
    "agent_pitch",
    "agent_yaw",
    "opponent_visible",
    "opponent_yaw",
    "opponent_distance",
)
MAX_HEALTH = 100.0
MAX_CLIP = 30.0
MAX_RESERVE = 90.0
MAX_OPPONENT_DISTANCE = 4096.0
DAMAGE_REWARD_PER_HP = 0.0025
HEAD_AIM_REWARD = 0.01
HEAD_HIT_REWARD = 0.03
EXCESS_SPRAY_MISS_PENALTY = 0.01
MISS_PENALTY = 0.01
MAX_AIM_POTENTIAL = 0.02
AIM_ERROR_LIMIT_DEGREES = 60.0
WIN_HIT_EFFICIENCY_REWARD = 0.20
AIM_TRACKING_REWARDS = {"on_target": 1.0, "halfway": 0.0, "hidden": -1.0, "terminal": 0.0}
AIM_PRECISION_REWARDS = {
    "on_target": 1.0,
    "max_visible_miss": 0.2,
    "halfway": 0.0,
    "hidden": -1.0,
    "terminal": 0.0,
    "positive_visible_multiplier": 0.2,
}
AIM_CONTACT_REWARDS = {
    "on_target": 1.0,
    "visible_miss": -1.0,
    "hidden": -2.0,
    "terminal": 0.0,
}
AIM_TRACKING_COUNTERS = ("aim_tracking_steps", "aim_on_opponent_steps", "aim_visible_steps")
AIM_HEAD_REWARDS = {**AIM_CONTACT_REWARDS, "on_head": 2.0}
AIM_HEAD_COUNTERS = AIM_TRACKING_COUNTERS + ("aim_on_head_steps",)
AIM_PRECISION_ACTIONS = (
    "wait", "turn_left", "turn_right", "look_up", "look_down",
    "turn_left_fine", "turn_right_fine", "look_up_fine", "look_down_fine",
)
_TERMINAL_REWARDS = {"win": 1.0, "loss": -1.0, "draw": 0.0}
_KILL_ONLY_TERMINAL_REWARDS = {"win": 1.0, "loss": -1.0, "draw": -1.0, "timeout": -1.0}


def validate_scenario_id(scenario_id: str | None, *, field_name: str = "scenario_id") -> None:
    if scenario_id is not None and (
        not isinstance(scenario_id, str)
        or not 1 <= len(scenario_id) <= 31
        or not scenario_id.isascii()
        or any(not (char.isalnum() or char in "_-") for char in scenario_id)
    ):
        raise ValueError(f"{field_name} must be 1–31 ASCII letters, digits, underscores or hyphens")


class DuelEnv(gym.Env[np.ndarray, int | np.ndarray]):
    """Control a duel through a bridge.

    The environment owns its bridge, including one passed through ``bridge``;
    calling :meth:`close` closes that bridge. A new ``reset`` is required
    after any bridge error or completed episode.
    """

    metadata = {"render_modes": []}

    def __init__(
        self, bridge: Any | None = None, *, damage_rewards: bool = False,
        marksmanship_rewards: bool = False, marksmanship_controls: bool = False,
        kill_only_rewards: bool = False, aim_practice_rewards: bool = False,
        aim_tracking_rewards: bool = False, default_scenario_id: str | None = None,
        aim_precision: bool = False, aim_contact_only: bool = False, aim_head_bonus: bool = False,
        aim_axes: bool = False, aim_continuous: bool = False, aim_hold_penalty: float = 0.0,
    ):
        super().__init__()
        if (
            isinstance(aim_hold_penalty, bool)
            or not isinstance(aim_hold_penalty, (int, float))
            or not math.isfinite(aim_hold_penalty)
            or not 0.0 <= aim_hold_penalty <= 0.5
        ):
            raise ValueError("aim_hold_penalty must be finite and between 0 and 0.5")
        if aim_hold_penalty and not aim_continuous:
            raise ValueError("aim_hold_penalty requires aim_continuous")
        if aim_axes and not aim_precision:
            raise ValueError("aim_axes requires aim_precision")
        if aim_continuous and (not aim_precision or aim_axes):
            raise ValueError("aim_continuous requires aim_precision and is exclusive with aim_axes")
        if aim_contact_only and not aim_precision:
            raise ValueError("aim_contact_only requires aim_precision")
        if aim_head_bonus and not aim_contact_only:
            raise ValueError("aim_head_bonus requires aim_contact_only")
        if aim_precision and not aim_tracking_rewards:
            raise ValueError("aim_precision requires aim_tracking_rewards")
        if aim_tracking_rewards and (
            damage_rewards or marksmanship_rewards or kill_only_rewards or aim_practice_rewards
        ):
            raise ValueError(
                "aim_tracking_rewards cannot be combined with damage_rewards, marksmanship_rewards, "
                "kill_only_rewards or aim_practice_rewards"
            )
        validate_scenario_id(default_scenario_id, field_name="default_scenario_id")
        self.bridge = bridge if bridge is not None else DuelBridge()
        self.default_scenario_id = default_scenario_id
        self.damage_rewards = damage_rewards or marksmanship_rewards
        self.marksmanship_rewards = marksmanship_rewards
        self.kill_only_rewards = kill_only_rewards
        self.aim_practice_rewards = aim_practice_rewards
        self.aim_tracking_rewards = aim_tracking_rewards
        self.aim_precision = aim_precision
        self.aim_axes = aim_axes
        self.aim_continuous = aim_continuous
        self.aim_hold_penalty = float(aim_hold_penalty)
        self.aim_contact_only = aim_contact_only
        self.aim_head_bonus = aim_head_bonus
        self.marksmanship_controls = (
            marksmanship_controls or marksmanship_rewards or kill_only_rewards or aim_practice_rewards
            or aim_tracking_rewards
        )
        if self.aim_precision:
            self.actions = AIM_PRECISION_ACTIONS
        else:
            self.actions = ACTIONS + FINE_AIM_ACTIONS if self.marksmanship_controls else ACTIONS
        if aim_continuous:
            self.action_space = Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        elif aim_axes:
            self.action_space = MultiDiscrete([5, 5])
        else:
            self.action_space = Discrete(len(self.actions))
        lower_bounds = [0, 0, 0, -1, -1, 0, -1, 0]
        if self.marksmanship_controls:
            lower_bounds.append(-1)
        self.observation_space = Box(
            low=np.asarray(lower_bounds, dtype=np.float32),
            high=np.ones(len(lower_bounds), dtype=np.float32),
            dtype=np.float32,
        )
        self.spec = EnvSpec(
            id="CS16Duel-v0",
            entry_point="duel_env:DuelEnv",
            nondeterministic=True,
            kwargs={
                "damage_rewards": damage_rewards,
                "marksmanship_rewards": marksmanship_rewards,
                "marksmanship_controls": marksmanship_controls,
                "kill_only_rewards": kill_only_rewards,
                "aim_practice_rewards": aim_practice_rewards,
                "aim_tracking_rewards": aim_tracking_rewards,
                "default_scenario_id": default_scenario_id,
                "aim_precision": aim_precision,
                "aim_axes": aim_axes,
                "aim_continuous": aim_continuous,
                "aim_hold_penalty": aim_hold_penalty,
                "aim_contact_only": aim_contact_only,
                "aim_head_bonus": aim_head_bonus,
            },
        )
        self._previous_state: State | None = None
        self._damage_taken = 0
        self._aim_tracking_counts = dict.fromkeys(
            AIM_HEAD_COUNTERS if self.aim_head_bonus else AIM_TRACKING_COUNTERS, 0,
        )
        self._needs_reset = True
        self._closed = False

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if self._closed:
            raise BridgeError("environment is closed")
        options = {} if options is None else options
        if not isinstance(options, Mapping):
            raise TypeError("options must be a mapping")
        unknown_options = set(options) - {"scenario_id"}
        if unknown_options:
            raise ValueError(f"unsupported reset options: {unknown_options!r}")
        scenario_id = options.get("scenario_id", self.default_scenario_id)
        if scenario_id is None:
            scenario_id = str(self.np_random.choice(TRAIN_SCENARIOS))
        validate_scenario_id(scenario_id)

        self._needs_reset = True
        state = self.bridge.reset(scenario_id)
        self._validate_aim_tracking_telemetry(state)
        observation = self._observation(state, self.marksmanship_controls)
        if self.damage_rewards and state.damage_dealt != 0:
            raise BridgeError("damage reward requires damage_dealt to start at zero on reset")
        if self._needs_shooting_telemetry:
            if state.shooting is None:
                raise BridgeError("shooting rewards require shooting telemetry in every state")
            if any(state.shooting.counters().values()):
                raise BridgeError("shooting counters must start at zero on reset")
        outcome = self._outcome(state)
        self._previous_state = state
        self._damage_taken = 0
        self._aim_tracking_counts = dict.fromkeys(
            AIM_HEAD_COUNTERS if self.aim_head_bonus else AIM_TRACKING_COUNTERS, 0,
        )
        self._needs_reset = False
        return observation, self._info(state, outcome)

    def step(self, action: int | np.ndarray):
        if self._closed:
            raise BridgeError("environment is closed")
        previous = self._previous_state
        if self._needs_reset or previous is None:
            raise BridgeError("reset is required before stepping")
        if not self.action_space.contains(action):
            if self.aim_continuous:
                raise ValueError("action must contain two finite aim values from -1 to 1")
            if self.aim_axes:
                raise ValueError("action must contain a yaw index and a pitch index from 0 to 4")
            raise ValueError(f"action must be an integer from 0 to {len(self.actions) - 1}")

        if self.aim_continuous:
            yaw, pitch = action
            yaw_delta = round(float(yaw) * AIM_MAX_YAW_MICRODEGREES)
            pitch_delta = round(float(pitch) * AIM_MAX_PITCH_MICRODEGREES)
            command = f"aimf_{yaw_delta}_{pitch_delta}"
        elif self.aim_axes:
            yaw, pitch = action
            command = f"aim_{int(yaw)}{int(pitch)}"
        else:
            command = self.actions[int(action)]
        self._needs_reset = True
        state = self.bridge.step(command)
        self._validate_aim_tracking_telemetry(state)
        observation = self._observation(state, self.marksmanship_controls)
        outcome = self._outcome(state)
        terminated = outcome in _TERMINAL_REWARDS
        truncated = outcome == "timeout" and not (self.kill_only_rewards or self.aim_tracking_rewards)
        if outcome == "timeout" and (self.kill_only_rewards or self.aim_tracking_rewards):
            terminated = True
        if not (terminated or truncated or outcome == "ongoing"):
            raise BridgeError(f"unsupported outcome: {outcome!r}")
        if self.aim_tracking_rewards:
            reward = (
                AIM_CONTACT_REWARDS["terminal"]
                if self.aim_contact_only else AIM_TRACKING_REWARDS["terminal"]
            )
            if outcome == "ongoing":
                reward = self._aim_tracking_reward(state)
                if self.aim_hold_penalty and previous.aim_on_opponent:
                    yaw_delta = (float(state.yaw) - float(previous.yaw) + 180.0) % 360.0 - 180.0
                    pitch_delta = float(state.pitch) - float(previous.pitch)
                    reward -= self.aim_hold_penalty * min(1.0, math.hypot(yaw_delta, pitch_delta))
        elif self.kill_only_rewards:
            reward = _KILL_ONLY_TERMINAL_REWARDS.get(outcome, 0.0)
        else:
            reward = _TERMINAL_REWARDS.get(outcome, 0.0)
        damage_taken = max(0, previous.health - state.health)
        if self.damage_rewards:
            if state.damage_dealt is None or previous.damage_dealt is None:
                raise BridgeError("damage reward requires damage_dealt in every state")
            damage_dealt = state.damage_dealt - previous.damage_dealt
            if damage_dealt < 0:
                raise BridgeError("damage_dealt decreased within the current duel")
            reward += DAMAGE_REWARD_PER_HP * (damage_dealt - damage_taken)
        if self.marksmanship_rewards or self.aim_practice_rewards:
            counters, deltas = self._shooting_deltas(previous, state)
            if self.aim_practice_rewards:
                missed_shots = deltas["shots_fired"] - deltas["shots_hit"]
                reward -= MISS_PENALTY * missed_shots
                reward += self._aim_potential(state, outcome) - self._aim_potential(previous, previous.outcome)
            if self.marksmanship_rewards:
                reward += (
                    HEAD_AIM_REWARD * deltas["head_aimed_shots"]
                    + HEAD_HIT_REWARD * deltas["head_hits"]
                    - EXCESS_SPRAY_MISS_PENALTY * deltas["excess_spray_misses"]
                )
                if outcome == "win" and counters["shots_hit"]:
                    reward += WIN_HIT_EFFICIENCY_REWARD / counters["shots_hit"]
        self._damage_taken += damage_taken
        self._previous_state = state
        self._needs_reset = terminated or truncated
        return observation, reward, terminated, truncated, self._info(state, outcome)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.bridge.close()

    @staticmethod
    def _observation(state: State, head_observation: bool = False) -> np.ndarray:
        agent_yaw = (float(state.yaw) + 180.0) % 360.0 - 180.0
        values = (
            np.clip(float(state.health) / MAX_HEALTH, 0.0, 1.0),
            np.clip(float(state.clip) / MAX_CLIP, 0.0, 1.0),
            np.clip(float(state.reserve) / MAX_RESERVE, 0.0, 1.0),
            np.clip(float(state.pitch) / 90.0, -1.0, 1.0),
            agent_yaw / 180.0,
            float(bool(state.opponent_visible)),
            float(state.opponent_yaw) / 180.0 if state.opponent_visible else 0.0,
            np.clip(float(state.opponent_distance) / MAX_OPPONENT_DISTANCE, 0.0, 1.0)
            if state.opponent_visible
            else 0.0,
        )
        if head_observation:
            if state.shooting is None:
                raise BridgeError("head observation requires shooting telemetry in every state")
            head_pitch = state.shooting.opponent_head_pitch if state.opponent_visible else 0.0
            values += (head_pitch / 180.0,)
        return np.asarray(values, dtype=np.float32)

    def _outcome(self, state: State) -> str:
        if not self.kill_only_rewards:
            return state.outcome
        if state.agent_killed_allen is None:
            raise BridgeError("kill-only reward requires agent_killed_allen telemetry in every state")
        if state.outcome == "win" and not state.agent_killed_allen:
            return "loss"
        return state.outcome

    def _validate_aim_tracking_telemetry(self, state: State) -> None:
        if self.aim_tracking_rewards and getattr(state, "aim_on_opponent", None) is None:
            raise BridgeError("aim tracking reward requires aim_on_opponent telemetry in every state")
        if self.aim_head_bonus:
            aim_on_head = getattr(state, "aim_on_head", None)
            if not isinstance(aim_on_head, bool):
                raise BridgeError("aim head bonus requires boolean aim_on_head telemetry in every state")

    def _aim_tracking_reward(self, state: State) -> float:
        if self.aim_contact_only:
            if state.opponent_visible:
                if self.aim_head_bonus and state.aim_on_head:
                    reward = AIM_HEAD_REWARDS["on_head"]
                elif state.aim_on_opponent:
                    reward = AIM_CONTACT_REWARDS["on_target"]
                else:
                    reward = AIM_CONTACT_REWARDS["visible_miss"]
                self._aim_tracking_counts["aim_visible_steps"] += 1
            else:
                reward = AIM_CONTACT_REWARDS["hidden"]
        elif state.opponent_visible:
            if self.aim_precision and state.aim_on_opponent:
                reward = AIM_PRECISION_REWARDS["on_target"]
            else:
                distance = getattr(state, "aim_screen_distance", None)
                if distance is None:
                    raise BridgeError("aim tracking reward requires aim_screen_distance for visible opponents")
                if (
                    isinstance(distance, bool)
                    or not isinstance(distance, (int, float))
                    or not np.isfinite(distance)
                    or not 0.0 <= distance <= 1.0
                ):
                    raise BridgeError("aim_screen_distance must be finite and between 0 and 1")
                reward = 1.0 - 2.0 * float(distance)
                if self.aim_precision and reward > 0.0:
                    reward *= AIM_PRECISION_REWARDS["positive_visible_multiplier"]
            self._aim_tracking_counts["aim_visible_steps"] += 1
        else:
            reward = AIM_TRACKING_REWARDS["hidden"]
        self._aim_tracking_counts["aim_tracking_steps"] += 1
        if state.aim_on_opponent:
            self._aim_tracking_counts["aim_on_opponent_steps"] += 1
        if self.aim_head_bonus and state.aim_on_head:
            self._aim_tracking_counts["aim_on_head_steps"] += 1
        return reward

    @property
    def _needs_shooting_telemetry(self) -> bool:
        return self.marksmanship_rewards or self.kill_only_rewards or self.aim_practice_rewards or self.marksmanship_controls

    @staticmethod
    def _shooting_deltas(previous: State, state: State) -> tuple[dict[str, int], dict[str, int]]:
        if previous.shooting is None or state.shooting is None:
            raise BridgeError("shooting rewards require shooting telemetry in every state")
        counters = state.shooting.counters()
        previous_counters = previous.shooting.counters()
        deltas = {name: counters[name] - previous_counters[name] for name in counters}
        if min(deltas.values()) < 0:
            raise BridgeError("shooting counters decreased within the current duel")
        if deltas["shots_hit"] > deltas["shots_fired"]:
            raise BridgeError("shots_hit increased without a corresponding fired shot")
        return counters, deltas

    @staticmethod
    def _aim_potential(state: State, outcome: str) -> float:
        if not state.opponent_visible or outcome in {*_TERMINAL_REWARDS, "timeout"}:
            return 0.0
        if state.shooting is None:
            raise BridgeError("aim practice reward requires shooting telemetry in every state")
        error = float(np.hypot(state.opponent_yaw, state.shooting.opponent_head_pitch))
        return MAX_AIM_POTENTIAL * max(0.0, 1.0 - error / AIM_ERROR_LIMIT_DEGREES)

    def _info(self, state: State, outcome: str | None = None) -> dict[str, Any]:
        info = {
            "round_id": state.round_id,
            "scenario_id": state.scenario_id,
            "step_index": state.step_index,
            "outcome": state.outcome if outcome is None else outcome,
            "elapsed": state.elapsed,
            "damage_dealt": state.damage_dealt,
            "damage_taken": self._damage_taken,
        }
        if state.shooting is not None:
            info.update(state.shooting.counters())
        if self.aim_tracking_rewards:
            info.update(self._aim_tracking_counts)
        return info


__all__ = [
    "AIM_CONTACT_REWARDS", "AIM_HEAD_COUNTERS", "AIM_HEAD_REWARDS", "AIM_PRECISION_ACTIONS",
    "AIM_PRECISION_REWARDS", "AIM_TRACKING_COUNTERS", "AIM_TRACKING_REWARDS", "DuelEnv", "MAX_OPPONENT_DISTANCE",
    "OBSERVATION_NAMES", "TRAIN_SCENARIOS", "validate_scenario_id",
]
