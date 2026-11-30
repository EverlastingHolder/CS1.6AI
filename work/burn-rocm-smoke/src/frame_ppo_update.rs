//! PPO update for the frame policy. Frames may remain in host RAM or in ROCm memory.
//! CNN activations are recomputed in chunks while recurrent activations remain on device.

use burn::{
    module::{Module, ModuleVisitor, Param},
    optim::{GradientsAccumulator, GradientsParams, ModuleOptimizer},
    tensor::{
        Device, Tensor, TensorData,
        activation::{log_softmax, softmax},
    },
};
use serde::Serialize;
use std::{env, time::Instant};

use super::frame_ppo_model::{GpuFrame, Policy};

const FEATURE_WIDTH: usize = 288;
const OUTPUTS: usize = 9;
const TEMPERATURE: f32 = 4.0;
pub const DEFAULT_FRAME_CHUNK: usize = 4;

pub struct UpdateOptions<'a> {
    pub epochs: usize,
    pub freeze_cnn: bool,
    pub allowed_actions: &'a [i64],
    pub frame_chunk: usize,
    pub profile_stages: bool,
    pub batched_gru: bool,
    pub joint_cnn_backward: bool,
    pub block_cnn_checkpoint: bool,
}

pub fn frame_chunk_from_env() -> anyhow::Result<usize> {
    let chunk = match env::var("CS16_PPO_FRAME_CHUNK") {
        Ok(value) if value.is_empty() => DEFAULT_FRAME_CHUNK,
        Ok(value) => value.parse().map_err(|_| anyhow::anyhow!("invalid PPO frame chunk: {value}"))?,
        Err(env::VarError::NotPresent) => DEFAULT_FRAME_CHUNK,
        Err(error) => return Err(error.into()),
    };
    anyhow::ensure!((4..=32).contains(&chunk), "frame chunk must be between 4 and 32");
    Ok(chunk)
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct StageSeconds {
    setup: f64,
    cnn_features: f64,
    recurrent_ppo: f64,
    cnn_backward: f64,
    adam_and_metrics: f64,
    verify_weights: f64,
}

fn mark_stage(device: &Device, elapsed: &mut f64, started: &mut Instant) -> UpdateResult<()> {
    device.sync().map_err(|error| format!("PPO profiling synchronization failed: {error:?}"))?;
    *elapsed += started.elapsed().as_secs_f64();
    *started = Instant::now();
    Ok(())
}

#[derive(Clone, Debug)]
pub struct Transition {
    pub frame: Frame,
    pub previous_action: i64,
    pub action: i64,
    pub decision: bool,
    pub old_log_prob: f32,
    pub old_value: f32,
    pub reward: f32,
    pub dt_ms: f32,
}

#[derive(Clone, Debug)]
pub enum Frame {
    Ram(Vec<u8>),
    Gpu(GpuFrame),
}

impl Frame {
    fn byte_len(&self) -> usize {
        match self {
            Self::Ram(bytes) => bytes.len(),
            Self::Gpu(frame) => frame.dims().iter().product(),
        }
    }

    fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu(_))
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct UpdateStats {
    pub policy_loss: f32,
    pub value_loss: f32,
    pub entropy: f32,
    pub cnn_grad_l1: f32,
    pub gru_grad_l1: f32,
    pub cnn_delta_l1: f32,
    pub gru_delta_l1: f32,
    pub actor_delta_l1: f32,
    pub critic_delta_l1: f32,
    pub epochs: usize,
    pub frames: usize,
    pub decisions: usize,
    pub frame_chunk: usize,
    pub batched_gru: bool,
    pub joint_cnn_backward: bool,
    pub block_cnn_checkpoint: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stage_seconds: Option<StageSeconds>,
}

type UpdateResult<T> = Result<T, Box<dyn std::error::Error>>;

fn encode_frames(
    policy: &Policy,
    transitions: &[Transition],
    device: &Device,
    block_cnn_checkpoint: bool,
) -> UpdateResult<Tensor<2>> {
    let Some(first) = transitions.first() else {
        return Err("cannot encode an empty frame chunk".into());
    };
    let gpu = first.frame.is_gpu();
    if transitions
        .iter()
        .any(|transition| transition.frame.is_gpu() != gpu)
    {
        return Err("frame chunk mixes RAM and GPU observations".into());
    }
    if gpu {
        let frames = transitions
            .iter()
            .map(|transition| match &transition.frame {
                Frame::Gpu(frame) => frame.clone(),
                Frame::Ram(_) => unreachable!("frame storage was checked above"),
            })
            .collect::<Vec<_>>();
        Ok(if block_cnn_checkpoint {
            super::frame_ppo_cnn_checkpoint::encode(policy, &frames)
        } else {
            policy.encode_gpu_bgra(&frames, device)
        })
    } else {
        let frames = transitions
            .iter()
            .map(|transition| match &transition.frame {
                Frame::Ram(frame) => frame.clone(),
                Frame::Gpu(_) => unreachable!("frame storage was checked above"),
            })
            .collect::<Vec<_>>();
        Ok(policy.encode_bgra(&frames, device))
    }
}

/// Run PPO on complete episodes. Losses and optimizer math execute on `device` (ROCm
/// in the game runner). Observations can remain in host RAM or ROCm memory. CNN activations
/// are recomputed in short chunks and their gradients are accumulated before one Adam step.
pub fn update(
    mut policy: Policy,
    optimizer: &mut ModuleOptimizer,
    episodes: &[Vec<Transition>],
    device: &Device,
    options: UpdateOptions<'_>,
) -> UpdateResult<(Policy, UpdateStats)> {
    let UpdateOptions {
        epochs, freeze_cnn, allowed_actions, frame_chunk, profile_stages, batched_gru,
        joint_cnn_backward, block_cnn_checkpoint,
    } = options;
    let mut stage_started = Instant::now();
    let mut timings = StageSeconds::default();
    if episodes.is_empty() || episodes.iter().any(Vec::is_empty) {
        return Err("PPO update needs at least one non-empty episode".into());
    }
    if epochs == 0 {
        return Err("PPO update needs at least one epoch".into());
    }
    if !(4..=32).contains(&frame_chunk) {
        return Err("PPO frame chunk must be between 4 and 32".into());
    }

    let batch = episodes.len();
    let max_len = episodes.iter().map(Vec::len).max().unwrap();
    let frames = episodes.iter().map(Vec::len).sum::<usize>();
    let decisions = episodes.iter().flatten().filter(|t| t.decision).count();
    if decisions == 0 {
        return Err("PPO update has no decision transitions".into());
    }
    for transition in episodes.iter().flatten() {
        if let Frame::Gpu(frame) = &transition.frame {
            if frame.dims() != [720 * 1280 * 4] || frame.dtype() != burn::tensor::DType::U8 {
                return Err("GPU observations must be 1280x720 BGRA8 U8 tensors".into());
            }
        }
        if transition.frame.byte_len() != 720 * 1280 * 4 {
            return Err(format!(
                "expected 720x1280 BGRA8, got {} bytes",
                transition.frame.byte_len()
            )
            .into());
        }
        if !(0..OUTPUTS as i64).contains(&transition.action)
            || !(0..OUTPUTS as i64).contains(&transition.previous_action)
        {
            return Err("action and previous_action must be output indices in 0..9".into());
        }
        if ![
            transition.old_log_prob,
            transition.old_value,
            transition.reward,
            transition.dt_ms,
        ]
        .iter()
        .all(|x| x.is_finite())
        {
            return Err("transition contains a non-finite scalar".into());
        }
        if transition.decision && !allowed_actions.contains(&transition.action) {
            return Err(
                format!("sampled action {} is outside {allowed_actions:?}", transition.action).into(),
            );
        }
    }

    let gpu_frames = episodes.iter().flatten().next().unwrap().frame.is_gpu();
    if block_cnn_checkpoint && (!joint_cnn_backward || freeze_cnn || !gpu_frames) {
        return Err("block checkpoint needs joint backward, thawed CNN, and GPU observations".into());
    }
    if episodes
        .iter()
        .flatten()
        .any(|transition| transition.frame.is_gpu() != gpu_frames)
    {
        return Err("all transitions in one PPO batch must use the same frame storage".into());
    }

    let (
        previous,
        actions,
        old_log_probs,
        old_values,
        rewards,
        next_values,
        discounts,
        gae_coefficients,
        valid_mask,
        decision_mask,
    ) = pack_rollout(episodes, batch, max_len, device, allowed_actions);
    let valid_count = frames as f32;
    let decision_count = decisions as f32;

    let allowed_idx = Tensor::<1, burn::tensor::Int>::from_data(
        TensorData::new(allowed_actions.to_vec(), [allowed_actions.len()]), device,
    );
    let mut stats = UpdateStats {
        epochs,
        frames,
        decisions,
        frame_chunk,
        batched_gru,
        joint_cnn_backward,
        block_cnn_checkpoint,
        ..Default::default()
    };
    let cnn_start = cnn_weights(&policy);
    let cnn_bias_start = [&policy.conv1, &policy.conv2, &policy.conv3]
        .map(|conv| conv.bias.as_ref().map(|bias| bias.val()));
    let gru_start = policy.gru.update_gate.input_transform.weight.val().clone();
    let actor_start = policy.actor.weight.val().clone();
    let critic_start = policy.critic.weight.val().clone();
    if profile_stages {
        mark_stage(device, &mut timings.setup, &mut stage_started)?;
    }

    let encode_batch = |policy: &Policy| -> UpdateResult<Tensor<3>> {
        let mut batch_features = Vec::with_capacity(batch);
        for episode in episodes {
            let mut chunks = Vec::new();
            for chunk in episode.chunks(frame_chunk) {
                chunks.push(encode_frames(policy, chunk, device, block_cnn_checkpoint)?);
            }
            let encoded = Tensor::cat(chunks, 0);
            let pad = max_len - episode.len();
            let padded = if pad == 0 {
                encoded
            } else {
                Tensor::cat(
                    vec![encoded, Tensor::zeros([pad, FEATURE_WIDTH], device)],
                    0,
                )
            };
            batch_features.push(padded.unsqueeze());
        }
        Ok(Tensor::cat(batch_features, 0))
    };
    let frozen_features = if freeze_cnn {
        Some(encode_batch(&policy.valid())?.detach().autodiff())
    } else {
        None
    };

    for _ in 0..epochs {
        let feature_leaf = match &frozen_features {
            Some(features) => features.clone(),
            None if joint_cnn_backward => encode_batch(&policy)?,
            None => encode_batch(&policy.valid())?.detach().autodiff().require_grad(),
        };
        if profile_stages {
            mark_stage(device, &mut timings.cnn_features, &mut stage_started)?;
        }

        let (logits, values, _last_hidden) =
            policy.heads_with_gru(feature_leaf.clone(), previous.clone(), None, batched_gru);
        let deltas = rewards.clone() + discounts.clone() * next_values.clone() - old_values.clone();
        let raw_advantages = gae_coefficients
            .clone()
            .matmul(deltas.unsqueeze_dim(2))
            .squeeze_dim::<2>(2);
        let returns = raw_advantages.clone() + old_values.clone();
        let advantage_mean =
            (raw_advantages.clone() * decision_mask.clone()).sum() / decision_count;
        let centered_advantages = raw_advantages - advantage_mean.unsqueeze::<2>();
        let advantage_variance =
            (centered_advantages.clone().powf_scalar(2.0) * decision_mask.clone()).sum()
                / decision_count;
        let normalized_advantages =
            centered_advantages / (advantage_variance.sqrt() + 1e-8).unsqueeze::<2>();
        let scaled_logits = logits / TEMPERATURE;
        let policy_logits = scaled_logits.select(2, allowed_idx.clone());
        let log_probs = log_softmax(policy_logits.clone(), 2);
        let probs = softmax(policy_logits.clone(), 2);
        let picked_log_prob = log_probs
            .clone()
            .gather(2, actions.clone())
            .squeeze_dim::<2>(2);
        let ratios = (picked_log_prob - old_log_probs.clone()).exp();
        let unclipped = ratios.clone() * normalized_advantages.clone();
        let clipped = ratios.clamp(0.8, 1.2) * normalized_advantages;
        let policy_loss =
            -((unclipped.min_pair(clipped)) * decision_mask.clone()).sum() / decision_count;

        let clipped_values =
            old_values.clone() + (values.clone() - old_values.clone()).clamp(-0.2, 0.2);
        let value_error = (values.clone() - returns.clone()).powf_scalar(2.0);
        let clipped_error = (clipped_values - returns.clone()).powf_scalar(2.0);
        let value_loss =
            (value_error.max_pair(clipped_error) * valid_mask.clone()).sum() / valid_count * 0.5;
        let entropy_by_step = -(probs * log_probs).sum_dim(2).squeeze_dim::<2>(2);
        let entropy = (entropy_by_step * decision_mask.clone()).sum() / decision_count;
        let loss = policy_loss.clone() + value_loss.clone() * 0.5 - entropy.clone() * 0.015;

        let backward = loss.backward();
        if profile_stages {
            mark_stage(device, &mut timings.recurrent_ppo, &mut stage_started)?;
        }
        let gradients = if freeze_cnn || joint_cnn_backward {
            GradientsParams::from_grads(backward, &policy)
        } else {
            let feature_grad = feature_leaf
                .grad(&backward)
                .ok_or("GRU/head backward did not return CNN feature gradient")?;
            let mut accumulated = GradientsAccumulator::<Policy>::new();
            let head_grads = GradientsParams::from_grads(backward, &policy);
            accumulated.accumulate(&policy, head_grads);

            // An unfrozen CNN needs its activations and gradient recomputed in chunks.
            for (b, episode) in episodes.iter().enumerate() {
                for start in (0..episode.len()).step_by(frame_chunk) {
                    let end = (start + frame_chunk).min(episode.len());
                    let encoded = encode_frames(&policy, &episode[start..end], device, false)?;
                    let upstream = feature_grad
                        .clone()
                        .slice([b..b + 1, start..end, 0..FEATURE_WIDTH])
                        .reshape([end - start, FEATURE_WIDTH]);
                    let cnn_surrogate = (encoded * upstream).sum();
                    let cnn_grads = GradientsParams::from_grads(cnn_surrogate.backward(), &policy);
                    accumulated.accumulate(&policy, cnn_grads);
                }
            }
            accumulated.grads()
        };
        if profile_stages {
            mark_stage(device, &mut timings.cnn_backward, &mut stage_started)?;
        }

        let gradients = clip_global_norm(gradients, &policy, 0.5);
        let cnn_grad = if freeze_cnn {
            0.0
        } else {
            gradients
                .get::<4>(policy.conv1.weight.id)
                .ok_or("CNN convolution gradient missing")?
                .abs()
                .sum()
                .into_scalar::<f32>()
        };
        let gru_grad = gradients
            .get::<2>(policy.gru.update_gate.input_transform.weight.id)
            .ok_or("GRU gradient missing")?
            .abs()
            .sum()
            .into_scalar::<f32>();
        if !cnn_grad.is_finite()
            || (!freeze_cnn && cnn_grad <= 0.0)
            || !gru_grad.is_finite()
            || gru_grad <= 0.0
        {
            return Err(format!("CNN/GRU gradient invalid: CNN={cnn_grad}, GRU={gru_grad}").into());
        }

        policy = optimizer.step(2.5e-4, policy, gradients);
        stats.policy_loss += policy_loss.into_scalar::<f32>() / epochs as f32;
        stats.value_loss += value_loss.into_scalar::<f32>() / epochs as f32;
        stats.entropy += entropy.into_scalar::<f32>() / epochs as f32;
        stats.cnn_grad_l1 += cnn_grad / epochs as f32;
        stats.gru_grad_l1 += gru_grad / epochs as f32;
        if profile_stages {
            mark_stage(device, &mut timings.adam_and_metrics, &mut stage_started)?;
        }
    }

    stats.cnn_delta_l1 = cnn_weights(&policy)
        .iter()
        .zip(cnn_start.iter())
        .map(|(after, before)| {
            (after.clone() - before.clone())
                .abs()
                .sum()
                .into_scalar::<f32>()
        })
        .sum();
    if freeze_cnn {
        let cnn_bias_delta = [&policy.conv1, &policy.conv2, &policy.conv3]
            .into_iter()
            .zip(cnn_bias_start)
            .filter_map(|(conv, before)| conv.bias.as_ref().zip(before))
            .map(|(after, before)| (after.val() - before).abs().sum().into_scalar::<f32>())
            .sum::<f32>();
        if cnn_bias_delta != 0.0 {
            return Err("CNN biases changed while frozen".into());
        }
    }
    stats.gru_delta_l1 = (policy.gru.update_gate.input_transform.weight.val().clone() - gru_start)
        .abs()
        .sum()
        .into_scalar::<f32>();
    stats.actor_delta_l1 = (policy.actor.weight.val().clone() - actor_start)
        .abs()
        .sum()
        .into_scalar();
    stats.critic_delta_l1 = (policy.critic.weight.val().clone() - critic_start)
        .abs()
        .sum()
        .into_scalar();
    if !stats.cnn_delta_l1.is_finite() || (stats.cnn_delta_l1 == 0.0) != freeze_cnn {
        return Err("CNN weight changes did not match its training mode".into());
    }
    if !stats.gru_delta_l1.is_finite()
        || stats.gru_delta_l1 == 0.0
        || !stats.actor_delta_l1.is_finite()
        || stats.actor_delta_l1 == 0.0
        || !stats.critic_delta_l1.is_finite()
        || stats.critic_delta_l1 == 0.0
    {
        return Err("one or more GRU, actor, or critic weights did not change".into());
    }
    if profile_stages {
        mark_stage(device, &mut timings.verify_weights, &mut stage_started)?;
        stats.stage_seconds = Some(timings);
    }
    Ok((policy, stats))
}

fn pack_rollout(
    episodes: &[Vec<Transition>],
    batch: usize,
    max_len: usize,
    device: &Device,
    allowed_actions: &[i64],
) -> (
    Tensor<2, burn::tensor::Int>,
    Tensor<3, burn::tensor::Int>,
    Tensor<2>,
    Tensor<2>,
    Tensor<2>,
    Tensor<2>,
    Tensor<2>,
    Tensor<3>,
    Tensor<2>,
    Tensor<2>,
) {
    let mut previous = vec![0i64; batch * max_len];
    let mut actions = vec![0i64; batch * max_len];
    let mut old_logp = vec![0f32; batch * max_len];
    let mut old_value = vec![0f32; batch * max_len];
    let mut rewards = vec![0f32; batch * max_len];
    let mut next_values = vec![0f32; batch * max_len];
    let mut discounts = vec![0f32; batch * max_len];
    let mut coefficients = vec![0f32; batch * max_len * max_len];
    let mut valid = vec![0f32; batch * max_len];
    let mut decision = vec![0f32; batch * max_len];
    for (b, episode) in episodes.iter().enumerate() {
        let n = episode.len();
        let offset = b * max_len;
        for t in 0..n {
            let tr = &episode[t];
            previous[offset + t] = tr.previous_action;
            old_logp[offset + t] = tr.old_log_prob;
            old_value[offset + t] = tr.old_value;
            valid[offset + t] = 1.0;
            decision[offset + t] = if tr.decision { 1.0 } else { 0.0 };
            // Store the position within the enabled outputs for Burn's gather operation.
            let action_local = allowed_actions
                .iter()
                .position(|&a| a == tr.action)
                .unwrap_or(0) as i64;
            actions[offset + t] = action_local;
            let idx = offset + t;
            rewards[idx] = tr.reward;
            next_values[idx] = if t + 1 < n {
                episode[t + 1].old_value
            } else {
                0.0
            };
            let dt = tr.dt_ms.max(1.0);
            let gamma = 0.99f32.powf(dt / 62.0);
            discounts[idx] = gamma;
            let mut weight = 1.0f32;
            for j in t..n {
                coefficients[(b * max_len + t) * max_len + j] = weight;
                weight *= 0.99f32.powf(episode[j].dt_ms.max(1.0) / 62.0)
                    * 0.95f32.powf(episode[j].dt_ms.max(1.0) / 62.0);
            }
        }
    }
    (
        Tensor::from_data(TensorData::new(previous, [batch, max_len]), device),
        Tensor::from_data(TensorData::new(actions, [batch, max_len, 1]), device),
        Tensor::from_data(TensorData::new(old_logp, [batch, max_len]), device),
        Tensor::from_data(TensorData::new(old_value, [batch, max_len]), device),
        Tensor::from_data(TensorData::new(rewards, [batch, max_len]), device),
        Tensor::from_data(TensorData::new(next_values, [batch, max_len]), device),
        Tensor::from_data(TensorData::new(discounts, [batch, max_len]), device),
        Tensor::from_data(
            TensorData::new(coefficients, [batch, max_len, max_len]),
            device,
        ),
        Tensor::from_data(TensorData::new(valid, [batch, max_len]), device),
        Tensor::from_data(TensorData::new(decision, [batch, max_len]), device),
    )
}

fn cnn_weights(policy: &Policy) -> [Tensor<4>; 3] {
    [
        policy.conv1.weight.val().clone(),
        policy.conv2.weight.val().clone(),
        policy.conv3.weight.val().clone(),
    ]
}

/// Global L2 norm clipping using GPU reductions over all trainable tensors.
fn clip_global_norm(
    mut gradients: GradientsParams,
    policy: &Policy,
    max_norm: f32,
) -> GradientsParams {
    let mut norm_sq: Option<Tensor<1>> = None;
    struct NormVisitor<'a> {
        gradients: &'a GradientsParams,
        sum: &'a mut Option<Tensor<1>>,
    }
    impl ModuleVisitor for NormVisitor<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if let Some(grad) = self.gradients.get::<D>(param.id) {
                let part = grad.square().sum();
                *self.sum = Some(match self.sum.take() {
                    Some(prev) => prev + part,
                    None => part,
                });
            }
        }
    }
    policy.visit(&mut NormVisitor {
        gradients: &gradients,
        sum: &mut norm_sq,
    });
    let norm = norm_sq.expect("model produced no gradients").sqrt();
    let scale = (norm.clone() * 0.0 + max_norm) / norm;
    let scale = scale.clamp_max(1.0);
    struct ScaleVisitor<'a> {
        gradients: &'a mut GradientsParams,
        scale: Tensor<1>,
    }
    impl ModuleVisitor for ScaleVisitor<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if let Some(grad) = self.gradients.remove::<D>(param.id) {
                let scale = self.scale.clone().reshape([1usize; D]);
                self.gradients.register::<D>(param.id, grad * scale);
            }
        }
    }
    policy.visit(&mut ScaleVisitor {
        gradients: &mut gradients,
        scale,
    });
    gradients
}
