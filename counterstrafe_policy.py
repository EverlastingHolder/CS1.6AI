"""Small image-and-history PPO policy for the counter-strafe exercise."""

from __future__ import annotations

import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical
from torch.utils.checkpoint import checkpoint


FRAME_WIDTH = 160
FRAME_HEIGHT = 90
ACTION_VALUES = (-1, 0, 1)


def _normalize_action_values(action_values) -> tuple[int, ...]:
    values = tuple(int(value) for value in action_values)
    if not values:
        raise ValueError("action_values must not be empty")
    if len(set(values)) != len(values):
        raise ValueError("action_values must contain unique integers")
    if 0 not in values:
        raise ValueError("action_values must include 0 for the initial previous action")
    return values


def _normalize_allowed_actions(allowed_actions, action_count: int) -> tuple[int, ...] | None:
    """Normalize output indices whose logits are available to the actor."""
    if allowed_actions is None:
        return None
    indices = tuple(int(index) for index in allowed_actions)
    if not indices:
        raise ValueError("allowed_actions must not be empty")
    if len(set(indices)) != len(indices):
        raise ValueError("allowed_actions must contain unique output indices")
    if any(index < 0 or index >= action_count for index in indices):
        raise ValueError(f"allowed_actions indices must be in [0, {action_count})")
    return indices


def _policy_logits(logits: torch.Tensor, allowed_actions=None, temperature: float = 1.0):
    if not math.isfinite(float(temperature)) or temperature <= 0:
        raise ValueError("sampling_temperature must be finite and positive")
    allowed = _normalize_allowed_actions(allowed_actions, logits.shape[-1])
    if temperature != 1.0:
        logits = logits / float(temperature)
    if allowed is not None and len(allowed) != logits.shape[-1]:
        mask = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
        mask[list(allowed)] = True
        logits = logits.masked_fill(~mask, -torch.inf)
    return logits


class CounterStrafePolicy(nn.Module):
    """CNN + GRU actor and critic with a small previous-action embedding."""

    def __init__(
        self,
        device: str | torch.device = "cpu",
        action_values: tuple[int, ...] = ACTION_VALUES,
        encoder_device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        self.device_name = str(device)
        self.encoder_device_name = str(encoder_device or device)
        self.action_values = _normalize_action_values(action_values)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 3)),
            nn.Flatten(),
        )
        self.previous_action_embedding = nn.Embedding(len(self.action_values), 8)
        self.recurrent = nn.GRU(48 * 2 * 3 + 8, 128)
        self.actor = nn.Linear(128, len(self.action_values))
        self.critic = nn.Linear(128, 1)
        self.to(device)
        if self.encoder_device_name != self.device_name:
            self.encoder.to(self.encoder_device_name)

    def initial_state(self, batch_size: int = 1) -> torch.Tensor:
        return torch.zeros(1, batch_size, 128, device=self.device_name)

    def _encode(self, frames: torch.Tensor) -> torch.Tensor:
        """Normalize uint8 RGB or BGRA frames and resize larger inputs."""
        if frames.ndim == 3:
            frames = frames.unsqueeze(0)
        if frames.ndim != 4:
            raise ValueError("Frames must have shape HWC or NHWC RGB")
        frame_mode = frames.shape[1:] == (720, 1280, 4)
        if frame_mode:
            frames = frames[..., [2, 1, 0]].permute(0, 3, 1, 2)
        elif frames.shape[-1] == 3:
            frames = frames.permute(0, 3, 1, 2)
        elif frames.shape[1] != 3:
            raise ValueError("Frames must have three RGB channels")
        frames = frames.to(device=self.encoder_device_name, dtype=torch.float32)
        if frame_mode:
            frames = frames / 255.0
        else:
            if frames.max().item() > 1.0:
                frames = frames / 255.0
        if not frame_mode and frames.shape[-2:] != (FRAME_HEIGHT, FRAME_WIDTH):
            frames = F.interpolate(
                frames, size=(FRAME_HEIGHT, FRAME_WIDTH), mode="bilinear", align_corners=False
            )
        return self.encoder(frames).to(device=self.device_name)

    def forward(
        self,
        frames: torch.Tensor,
        previous_actions: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run T x B frame sequences, returning logits, values and final GRU state."""
        if frames.ndim == 4:
            frames = frames.unsqueeze(0)
        time, batch = frames.shape[:2]
        images = self._encode(frames.reshape(time * batch, *frames.shape[2:]))
        actions = self.previous_action_embedding(previous_actions.reshape(-1).long())
        features = torch.cat((images, actions), dim=1).view(time, batch, -1)
        recurrent, final_state = self.recurrent(features, state)
        return self.actor(recurrent), self.critic(recurrent).squeeze(-1), final_state

    def forward_features(
        self,
        image_features: torch.Tensor,
        previous_actions: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the GRU and value/action heads on precomputed CNN features."""
        if image_features.ndim == 2:
            image_features = image_features.unsqueeze(0)
        if image_features.ndim != 3 or image_features.shape[-1] != 288:
            raise ValueError("image_features must have shape [T, B, 288] or [B, 288]")
        image_features = image_features.to(device=self.device_name, dtype=torch.float32)
        time, batch = image_features.shape[:2]
        actions = self.previous_action_embedding(previous_actions.reshape(-1).long())
        recurrent_input = torch.cat(
            (image_features.reshape(time * batch, -1), actions), dim=1
        ).view(time, batch, -1)
        recurrent, final_state = self.recurrent(recurrent_input, state)
        return self.actor(recurrent), self.critic(recurrent).squeeze(-1), final_state

    @torch.no_grad()
    def act(
        self,
        frame: np.ndarray,
        previous_action: int = 0,
        state: torch.Tensor | None = None,
        *,
        deterministic: bool = False,
        allowed_actions=None,
    ) -> tuple[int, torch.Tensor, float]:
        """Choose an action from one HWC frame and advance the recurrent state."""
        frame_tensor = torch.as_tensor(np.asarray(frame)).view(1, 1, *np.asarray(frame).shape)
        action_index = self.action_values.index(previous_action)
        previous = torch.tensor([[action_index]], device=self.device_name)
        logits, value, new_state = self(frame_tensor, previous, state)
        action_logits = _policy_logits(logits[0, 0], allowed_actions)
        selected = action_logits.argmax() if deterministic else Categorical(logits=action_logits).sample()
        return self.action_values[int(selected.item())], new_state, float(value[0, 0].item())

    @torch.no_grad()
    def act_features(
        self,
        image_features: np.ndarray,
        previous_action: int = 0,
        state: torch.Tensor | None = None,
        *,
        deterministic: bool = False,
        allowed_actions=None,
    ) -> tuple[int, torch.Tensor, float, float]:
        """Choose an action from a precomputed 288-value CNN feature vector."""
        features = torch.as_tensor(
            np.asarray(image_features, dtype=np.float32),
            device=self.device_name,
        ).view(1, 1, -1)
        if features.shape[-1] != 288:
            raise ValueError("image_features must contain exactly 288 values")
        previous = torch.tensor(
            [[self.action_values.index(previous_action)]],
            device=self.device_name,
        )
        logits, value, new_state = self.forward_features(features, previous, state)
        action_logits = _policy_logits(logits[0, 0], allowed_actions)
        distribution = Categorical(logits=action_logits)
        selected = action_logits.argmax() if deterministic else distribution.sample()
        return (
            self.action_values[int(selected.item())],
            new_state,
            float(value[0, 0].item()),
            float(distribution.log_prob(selected).item()),
        )


def _reset(env) -> np.ndarray:
    result = env.reset()
    frame = result[0] if isinstance(result, tuple) else result
    if getattr(env, "feature_mode", False):
        image = np.asarray(frame, dtype=np.float32)
        if image.shape != (288,) or not np.isfinite(image).all():
            raise ValueError(f"env.reset() must return 288 finite CNN features, got {image.shape}")
        return image
    image = np.asarray(frame, dtype=np.uint8)
    channels = 4 if getattr(env, "frame_mode", False) else 3
    if image.ndim != 3 or image.shape[-1] != channels:
        pixel_format = "BGRA" if channels == 4 else "RGB"
        raise ValueError(f"env.reset() must return HWC {pixel_format}, got {image.shape}")
    if getattr(env, "frame_mode", False) and image.shape[:2] != (720, 1280):
        raise ValueError(f"env.reset() must return 720x1280 BGRA, got {image.shape}")
    return image


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _move_state_to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _move_state_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_state_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_state_to_cpu(item) for item in value)
    return value


def _episode_time_ms(env, info=None, fallback_ms: float = 0.0) -> float:
    """Read the server episode clock when available, otherwise estimate from frames."""
    state = getattr(env, "state", None)
    value = getattr(state, "ms", None)
    if value is None and isinstance(info, dict):
        value = info.get("episode_ms", info.get("elapsed_ms"))
    try:
        value = float(value)
        if math.isfinite(value):
            return value
    except (TypeError, ValueError):
        pass
    return float(fallback_ms)


def _collect_episode(
    policy: CounterStrafePolicy, env, max_steps: int, action_hold_ms: int = 0,
    allowed_actions=None, sampling_temperature: float = 1.0,
):
    frame = _reset(env)
    previous_action = 0
    recurrent_state = policy.initial_state()
    frames, previous_actions, actions, old_log_probs, old_values, rewards = [], [], [], [], [], []
    decision_steps, intervals_ms = [], []
    last_info = {}
    episode_return = 0.0
    terminal = False
    elapsed_ms = _episode_time_ms(env, fallback_ms=0.0)
    last_decision_ms = None
    held_action = 0

    for step_index in range(max_steps):
        observation_ms = elapsed_ms
        frames.append(frame)
        previous_actions.append(policy.action_values.index(previous_action))
        with torch.no_grad():
            frame_tensor = torch.as_tensor(frame).view(1, 1, *frame.shape)
            prior_tensor = torch.tensor([[previous_actions[-1]]], device=policy.device_name)
            if getattr(env, "feature_mode", False):
                logits, value, next_state = policy.forward_features(
                    frame_tensor, prior_tensor, recurrent_state
                )
            else:
                logits, value, next_state = policy(frame_tensor, prior_tensor, recurrent_state)
            action_logits = _policy_logits(logits[0, 0], allowed_actions, sampling_temperature)
            distribution = Categorical(logits=action_logits)
            make_decision = (
                action_hold_ms <= 0
                or last_decision_ms is None
                or elapsed_ms - last_decision_ms >= action_hold_ms
            )
            if make_decision:
                sampled = distribution.sample()
                held_action = policy.action_values[int(sampled.item())]
                old_log_probs.append(float(distribution.log_prob(sampled).item()))
                last_decision_ms = elapsed_ms
            else:
                old_log_probs.append(0.0)
            old_values.append(float(value[0, 0].item()))
        action = held_action
        decision_steps.append(make_decision)
        recurrent_state = next_state

        frame, reward, done, last_info = env.step(action)
        if getattr(env, "feature_mode", False):
            if not done:
                frame = np.asarray(frame, dtype=np.float32)
                if frame.shape != (288,) or not np.isfinite(frame).all():
                    raise ValueError(f"env.step() must return 288 finite CNN features, got {frame.shape}")
        else:
            if not (getattr(env, "frame_mode", False) and done):
                frame = np.asarray(frame, dtype=np.uint8)
                channels = 4 if getattr(env, "frame_mode", False) else 3
                if frame.ndim != 3 or frame.shape[-1] != channels:
                    pixel_format = "BGRA" if channels == 4 else "RGB"
                    raise ValueError(f"env.step() must return HWC {pixel_format}, got {frame.shape}")
                if getattr(env, "frame_mode", False) and frame.shape != (720, 1280, 4):
                    raise ValueError(f"env.step() must return 720x1280 BGRA, got {frame.shape}")
        actions.append(policy.action_values.index(action))
        rewards.append(float(reward))
        episode_return += float(reward)
        previous_action = action
        terminal = bool(done)
        elapsed_ms = _episode_time_ms(
            env, last_info, fallback_ms=(step_index + 1) * 62.0
        )
        intervals_ms.append(max(0.0, elapsed_ms - observation_ms))
        if terminal:
            break

    bootstrap_value = 0.0
    if not terminal:
        with torch.no_grad():
            last_frame = torch.as_tensor(frame).view(1, 1, *frame.shape)
            previous = torch.tensor([[policy.action_values.index(previous_action)]], device=policy.device_name)
            if getattr(env, "feature_mode", False):
                _, value, _ = policy.forward_features(last_frame, previous, recurrent_state)
            else:
                _, value, _ = policy(last_frame, previous, recurrent_state)
            bootstrap_value = float(value[0, 0].item())

    values = np.asarray(old_values + [bootstrap_value], dtype=np.float32)
    advantages = np.zeros(len(rewards), dtype=np.float32)
    gae = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        continuation = 0.0 if terminal and index == len(rewards) - 1 else 1.0
        if action_hold_ms > 0:
            interval_ms = max(1.0, intervals_ms[index])
            discount = 0.99 ** (interval_ms / 62.0)
            trace_decay = 0.95 ** (interval_ms / 62.0)
        else:
            discount, trace_decay = 0.99, 0.95
        delta = rewards[index] + discount * values[index + 1] * continuation - values[index]
        gae = delta + discount * trace_decay * continuation * gae
        advantages[index] = gae

    return {
        "features" if getattr(env, "feature_mode", False) else "frames": np.stack(frames),
        "previous_actions": np.asarray(previous_actions, dtype=np.int64),
        "actions": np.asarray(actions, dtype=np.int64),
        "old_log_probs": np.asarray(old_log_probs, dtype=np.float32),
        "old_values": np.asarray(old_values, dtype=np.float32),
        "decision_mask": np.asarray(decision_steps, dtype=np.bool_),
        "decision_count": int(np.count_nonzero(decision_steps)),
        "mean_observation_interval_ms": float(np.mean(intervals_ms)) if intervals_ms else 0.0,
        "returns": advantages + values[:-1],
        "advantages": advantages,
        "terminal": terminal,
        "length": len(rewards),
        "episode_return": episode_return,
        "info": last_info if isinstance(last_info, dict) else {"result": last_info},
    }


def _optimize(
    policy: CounterStrafePolicy, optimizer, episodes: list[dict], epochs: int,
    allowed_actions=None, sampling_temperature: float = 1.0,
    frame_chunk_size: int = 4,
) -> dict:
    max_length = max(episode["length"] for episode in episodes)
    batch = len(episodes)
    feature_mode = "features" in episodes[0]
    frame_mode = not feature_mode and episodes[0]["frames"].shape[1:] == (720, 1280, 4)
    observation_shape = (288,) if feature_mode else (
        (720, 1280, 4) if frame_mode else (FRAME_HEIGHT, FRAME_WIDTH, 3)
    )
    observation_dtype = np.float32 if feature_mode else np.uint8
    observation_key = "features" if feature_mode else "frames"
    frames = None if frame_mode else np.zeros(
        (max_length, batch, *observation_shape), dtype=observation_dtype
    )
    previous = np.zeros((max_length, batch), dtype=np.int64)
    actions = np.zeros((max_length, batch), dtype=np.int64)
    old_log_probs = np.zeros((max_length, batch), dtype=np.float32)
    old_values = np.zeros((max_length, batch), dtype=np.float32)
    returns = np.zeros((max_length, batch), dtype=np.float32)
    advantages = np.zeros((max_length, batch), dtype=np.float32)
    mask = np.zeros((max_length, batch), dtype=np.float32)
    decision_mask = np.zeros((max_length, batch), dtype=np.float32)

    for column, episode in enumerate(episodes):
        length = episode["length"]
        if ("features" in episode) != feature_mode:
            raise ValueError("rollout mixes image frames and frozen CNN features")
        if frame_mode:
            if episode["frames"].shape[1:] != observation_shape:
                raise ValueError("frame PPO rollouts must contain 720x1280 BGRA observations")
        else:
            frames[:length, column] = episode[observation_key]
        previous[:length, column] = episode["previous_actions"]
        actions[:length, column] = episode["actions"]
        old_log_probs[:length, column] = episode["old_log_probs"]
        old_values[:length, column] = episode["old_values"]
        returns[:length, column] = episode["returns"]
        advantages[:length, column] = episode["advantages"]
        mask[:length, column] = 1.0
        decision_mask[:length, column] = episode.get(
            "decision_mask", np.ones(length, dtype=np.bool_)
        )

    device = policy.device_name
    frame_tensor = None if frame_mode else torch.as_tensor(frames, device=device)
    previous_tensor = torch.as_tensor(previous, device=device)
    action_tensor = torch.as_tensor(actions, device=device)
    log_prob_tensor = torch.as_tensor(old_log_probs, device=device)
    old_value_tensor = torch.as_tensor(old_values, device=device)
    return_tensor = torch.as_tensor(returns, device=device)
    mask_tensor = torch.as_tensor(mask, device=device)
    decision_mask_tensor = torch.as_tensor(decision_mask, device=device)
    allowed = _normalize_allowed_actions(allowed_actions, len(policy.action_values))
    if allowed is not None:
        allowed_mask = torch.zeros(len(policy.action_values), dtype=torch.bool, device=device)
        allowed_mask[list(allowed)] = True
        selected_decisions = action_tensor[decision_mask_tensor.bool()]
        if selected_decisions.numel() and not bool(allowed_mask[selected_decisions].all()):
            raise ValueError("rollout contains actions excluded by allowed_actions")
        # Padding is not a sampled action; give it a harmless valid index before log_prob.
        action_tensor = torch.where(
            decision_mask_tensor.bool(), action_tensor, int(allowed[0])
        )
    advantage_tensor = torch.as_tensor(advantages, device=device)
    valid_advantages = advantage_tensor[decision_mask_tensor.bool()]
    advantage_tensor = (advantage_tensor - valid_advantages.mean()) / (valid_advantages.std(unbiased=False) + 1e-8)

    policy_losses, value_losses, entropies = [], [], []
    for _ in range(epochs):
        if feature_mode:
            logits, values, _ = policy.forward_features(frame_tensor, previous_tensor)
        elif frame_mode:
            encoded_episodes = []
            for episode in episodes:
                episode_frames = episode["frames"]
                encoded_chunks = []
                for start in range(0, len(episode_frames), frame_chunk_size):
                    cpu_chunk = torch.as_tensor(
                        episode_frames[start:start + frame_chunk_size]
                    )

                    def encode_cpu_chunk(chunk):
                        return policy._encode(chunk.to(device=device))

                    encoded_chunks.append(checkpoint(
                        encode_cpu_chunk,
                        cpu_chunk,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    ))
                encoded = torch.cat(encoded_chunks, dim=0)
                padding = max_length - len(episode_frames)
                if padding:
                    encoded = F.pad(encoded, (0, 0, 0, padding))
                encoded_episodes.append(encoded)
            image_features = torch.stack(encoded_episodes, dim=1)
            logits, values, _ = policy.forward_features(image_features, previous_tensor)
        else:
            logits, values, _ = policy(frame_tensor, previous_tensor)
        distribution = Categorical(logits=_policy_logits(logits, allowed, sampling_temperature))
        new_log_probs = distribution.log_prob(action_tensor)
        ratios = torch.exp(new_log_probs - log_prob_tensor)
        unclipped = ratios * advantage_tensor
        clipped = torch.clamp(ratios, 0.8, 1.2) * advantage_tensor
        policy_loss = -(torch.minimum(unclipped, clipped) * decision_mask_tensor).sum() / decision_mask_tensor.sum()
        clipped_values = old_value_tensor + torch.clamp(values - old_value_tensor, -0.2, 0.2)
        value_loss = 0.5 * (
            torch.maximum((values - return_tensor).square(), (clipped_values - return_tensor).square())
            * mask_tensor
        ).sum() / mask_tensor.sum()
        entropy = (distribution.entropy() * decision_mask_tensor).sum() / decision_mask_tensor.sum()
        loss = policy_loss + value_loss * 0.5 - entropy * 0.015
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        parameter_devices = {parameter.device for parameter in policy.parameters()}
        if len(parameter_devices) == 1:
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        else:
            grad_norm = math.sqrt(sum(
                parameter.grad.detach().float().norm().item() ** 2
                for parameter in policy.parameters()
                if parameter.grad is not None
            ))
            scale = min(1.0, 0.5 / (grad_norm + 1e-6))
            if scale < 1.0:
                for parameter in policy.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(scale)
        optimizer.step()
        policy_losses.append(float(policy_loss.item()))
        value_losses.append(float(value_loss.item()))
        entropies.append(float(entropy.item()))

    return {
        "policy_loss": float(np.mean(policy_losses)),
        "value_loss": float(np.mean(value_losses)),
        "entropy": float(np.mean(entropies)),
        "decisions": int(decision_mask_tensor.sum().item()),
        "observations": int(mask_tensor.sum().item()),
    }


def train(
    env,
    output_dir: str | Path,
    *,
    seed: int,
    updates: int,
    episodes_per_update: int,
    device: str = "cpu",
    resume_from: str | Path | None = None,
    checkpoint_every: int | None = None,
    action_hold_ms: int = 0,
    action_values: tuple[int, ...] = ACTION_VALUES,
    allowed_actions=None,
    sampling_temperature: float = 1.0,
    reset_optimizer: bool = False,
    frozen_encoder: bool = False,
    encoder_device: str | torch.device | None = None,
    frame_chunk_size: int = 4,
) -> CounterStrafePolicy:
    """Train on RGB frame episodes, optionally resuming a full training checkpoint."""
    if updates < 1 or episodes_per_update < 1:
        raise ValueError("updates and episodes_per_update must both be positive")
    if action_hold_ms < 0:
        raise ValueError("action_hold_ms must be non-negative")
    if checkpoint_every is not None and checkpoint_every < 1:
        raise ValueError("checkpoint_every must be positive")
    if frame_chunk_size < 1:
        raise ValueError("frame_chunk_size must be positive")
    if not math.isfinite(float(sampling_temperature)) or sampling_temperature <= 0:
        raise ValueError("sampling_temperature must be finite and positive")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    torch.use_deterministic_algorithms(False)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    action_values = _normalize_action_values(action_values)
    allowed_actions = _normalize_allowed_actions(allowed_actions, len(action_values))
    policy = CounterStrafePolicy(
        device,
        action_values=action_values,
        encoder_device=encoder_device,
    )
    frame_training = bool(getattr(env, "frame_mode", False))
    if frozen_encoder:
        for name, parameter in policy.named_parameters():
            if name.startswith("encoder."):
                parameter.requires_grad_(False)
    trainable_parameters = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(trainable_parameters, lr=2.5e-4)
    start_update = 0
    if resume_from is not None:
        checkpoint_path = Path(resume_from)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        required = {"state_dict", "update"} if reset_optimizer else {"state_dict", "optimizer", "update"}
        if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
            raise ValueError(f"resume checkpoint must contain {', '.join(sorted(required))}: {checkpoint_path}")
        checkpoint_action_values = _normalize_action_values(checkpoint.get("action_values", ACTION_VALUES))
        if checkpoint_action_values != action_values:
            raise ValueError(f"resume checkpoint action space does not match: {checkpoint_path}")
        policy.load_state_dict(checkpoint["state_dict"])
        if not reset_optimizer and not frozen_encoder:
            optimizer.load_state_dict(checkpoint["optimizer"])
        elif (frozen_encoder and not reset_optimizer and checkpoint.get("feature_training")
              and "optimizer" in checkpoint):
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_update = int(checkpoint["update"])
        if start_update < 0:
            raise ValueError(f"resume checkpoint has an invalid update number: {start_update}")
    # At a fresh-frame cadence a 4.2 second drill can exceed 160 observations.
    max_steps = 768
    checkpoint_interval = checkpoint_every or max(1, updates // 10)
    log_path = output / "progress.jsonl"

    with log_path.open("a", encoding="utf-8") as progress:
        for update in range(start_update + 1, start_update + updates + 1):
            started = perf_counter()
            episodes = [
                _collect_episode(policy, env, max_steps, action_hold_ms, allowed_actions, sampling_temperature)
                for _ in range(episodes_per_update)
            ]
            losses = _optimize(
                policy, optimizer, episodes, epochs=4,
                allowed_actions=allowed_actions,
                sampling_temperature=sampling_temperature,
                frame_chunk_size=frame_chunk_size,
            )
            summaries = {
                "episodes": len(episodes),
                "mean_return": float(np.mean([episode["episode_return"] for episode in episodes])),
                "mean_length": float(np.mean([episode["length"] for episode in episodes])),
                "mean_decisions": float(np.mean([episode["decision_count"] for episode in episodes])),
                "mean_observation_interval_ms": float(np.mean([episode["mean_observation_interval_ms"] for episode in episodes])),
                "terminal_episodes": sum(episode["terminal"] for episode in episodes),
                "info": [_json_safe(episode["info"]) for episode in episodes],
            }
            record = {
                "update": update,
                "seed": seed,
                "action_hold_ms": action_hold_ms,
                "allowed_actions": allowed_actions,
                "sampling_temperature": sampling_temperature,
                "seconds": round(perf_counter() - started, 3),
                **summaries,
                **losses,
            }
            progress.write(json.dumps(record, allow_nan=False) + "\n")
            progress.flush()
            print(json.dumps(record, allow_nan=False), flush=True)

            completed_updates = update - start_update
            if completed_updates in (1, updates) or completed_updates % checkpoint_interval == 0:
                torch.save({
                    "state_dict": _move_state_to_cpu(policy.state_dict()),
                    "optimizer": _move_state_to_cpu(optimizer.state_dict()),
                    "seed": seed,
                    "action_hold_ms": action_hold_ms,
                    "allowed_actions": allowed_actions,
                    "sampling_temperature": sampling_temperature,
                    "reset_optimizer": reset_optimizer,
                    "update": update,
                    "action_values": policy.action_values,
                    "frame_shape": ((720, 1280, 4) if frame_training else
                                    ((720, 1280, 3) if frozen_encoder else
                                     (FRAME_HEIGHT, FRAME_WIDTH, 3))),
                    "feature_shape": (288,) if frozen_encoder else None,
                    "feature_training": bool(frozen_encoder),
                    "frozen_encoder": bool(frozen_encoder),
                    "backbuffer_frames": frame_training,
                    "resumed_from": str(Path(resume_from).resolve()) if resume_from is not None else None,
                    "resumed_from_update": start_update if resume_from is not None else None,
                }, output / f"checkpoint-{update:05d}.pt")
                if frozen_encoder:
                    torch.save({
                        "state_dict": _move_state_to_cpu(policy.state_dict()),
                        "action_values": policy.action_values,
                        "frame_shape": (720, 1280, 3),
                        "feature_shape": (288,),
                        "feature_training": True,
                        "frozen_encoder": True,
                    }, output / "policy.pt")
                elif policy.action_values == ACTION_VALUES and not getattr(env, "frame_mode", False):
                    # Keep the legacy standalone export format for existing consumers.
                    torch.save(policy.state_dict(), output / "policy.pt")
                else:
                    torch.save({
                        "state_dict": _move_state_to_cpu(policy.state_dict()),
                        "action_values": policy.action_values,
                        "frame_shape": ((720, 1280, 4) if getattr(env, "frame_mode", False)
                                        else (FRAME_HEIGHT, FRAME_WIDTH, 3)),
                        "backbuffer_frames": bool(getattr(env, "frame_mode", False)),
                    }, output / "policy.pt")
            del episodes

    return policy


def evaluate(policy: CounterStrafePolicy, env, episodes: int, *, allowed_actions=None) -> list[dict]:
    """Run deterministic argmax evaluation and return final info per episode."""
    if episodes < 1:
        raise ValueError("episodes must be positive")
    allowed_actions = _normalize_allowed_actions(allowed_actions, len(policy.action_values))
    results = []
    for _ in range(episodes):
        frame = _reset(env)
        previous_action = 0
        recurrent_state = policy.initial_state()
        episode_return = 0.0
        final_info = {}
        for _ in range(768):
            if getattr(env, "feature_mode", False):
                action, recurrent_state, _, _ = policy.act_features(
                    frame, previous_action, recurrent_state, deterministic=True,
                    allowed_actions=allowed_actions,
                )
            else:
                action, recurrent_state, _ = policy.act(
                    frame, previous_action, recurrent_state, deterministic=True,
                    allowed_actions=allowed_actions,
                )
            frame, reward, done, final_info = env.step(action)
            if not ((getattr(env, "feature_mode", False) or
                     getattr(env, "frame_mode", False)) and done):
                frame = np.asarray(frame, dtype=np.float32 if getattr(env, "feature_mode", False) else np.uint8)
            episode_return += float(reward)
            previous_action = action
            if done:
                break
        result = _json_safe(final_info if isinstance(final_info, dict) else {"result": final_info})
        result["episode_return"] = episode_return
        results.append(result)
    return results


def load_policy(path: str | Path, device: str = "cpu") -> CounterStrafePolicy:
    """Load a saved policy state dict for deterministic evaluation or runtime use."""
    loaded = torch.load(path, map_location=device, weights_only=False)
    metadata = isinstance(loaded, dict) and "state_dict" in loaded
    action_values = _normalize_action_values(loaded.get("action_values", ACTION_VALUES)) if metadata else ACTION_VALUES
    policy = CounterStrafePolicy(device, action_values=action_values)
    weights = loaded["state_dict"] if metadata else loaded
    policy.load_state_dict(weights)
    policy.eval()
    return policy
