use std::{
    ffi::{OsStr, OsString},
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use burn::tensor::Device;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    EPOCHS, FRAME_BYTES,
    frame_ppo_checkpoint::TrainingState,
    frame_ppo_model::Policy,
    frame_ppo_update::{self, Frame, Transition, UpdateOptions},
    write_json,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FrameStorage {
    Ram,
    Gpu,
}

impl FrameStorage {
    pub fn parse(value: &OsStr) -> Result<Self> {
        match value.to_str() {
            Some("ram") => Ok(Self::Ram),
            Some("gpu") => Ok(Self::Gpu),
            _ => bail!("frame storage must be ram or gpu"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ram => "ram",
            Self::Gpu => "gpu",
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Step {
    previous_action: i64,
    action: i64,
    decision: bool,
    old_log_prob: f32,
    old_value: f32,
    reward: f32,
    dt_ms: f32,
}

#[derive(Serialize, Deserialize)]
struct Header {
    version: u32,
    checkpoint: u64,
    seed: u64,
    #[serde(default)]
    allowed_actions: Option<Vec<i64>>,
    episodes: Vec<Vec<Step>>,
}

pub fn record(
    path: &Path, checkpoint: u64, seed: u64, episodes: &[Vec<Transition>], allowed_actions: &[i64],
) -> Result<()> {
    let header = Header {
        version: 1,
        checkpoint,
        seed,
        allowed_actions: Some(allowed_actions.to_vec()),
        episodes: episodes
            .iter()
            .map(|episode| {
                episode
                    .iter()
                    .map(|row| Step {
                        previous_action: row.previous_action,
                        action: row.action,
                        decision: row.decision,
                        old_log_prob: row.old_log_prob,
                        old_value: row.old_value,
                        reward: row.reward,
                        dt_ms: row.dt_ms,
                    })
                    .collect()
            })
            .collect(),
    };
    let mut out = BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?);
    serde_json::to_writer(&mut out, &header)?;
    out.write_all(b"\n")?;
    for row in episodes.iter().flatten() {
        let Frame::Ram(bytes) = &row.frame else {
            bail!("recording requires RAM frames");
        };
        ensure!(bytes.len() == FRAME_BYTES, "invalid BGRA frame size");
        out.write_all(bytes)?;
    }
    out.flush()?;
    Ok(())
}

fn allocator(device: &Device) -> Value {
    match device.memory_pool_usage() {
        Some(m) => json!({
            "bytes_in_use": m.bytes_in_use,
            "bytes_padding": m.bytes_padding,
            "bytes_reserved": m.bytes_reserved,
        }),
        None => Value::Null,
    }
}

fn synchronize(device: &Device) -> Result<()> {
    device.sync().map_err(|error| anyhow::anyhow!("{error:?}"))
}

pub fn run(
    weights: &Path,
    device: &Device,
    mut args: impl Iterator<Item = OsString>,
) -> Result<()> {
    let input = PathBuf::from(args.next().context("rollout file is required")?);
    let output = PathBuf::from(args.next().context("replay output directory is required")?);
    let storage = FrameStorage::parse(&args.next().context("frame storage is required")?)?;
    let mode = args.next();
    let repeats: usize = if mode.as_deref() == Some(OsStr::new("--repeat-updates")) {
        args.next().context("replay update count is required")?.to_string_lossy().parse()?
    } else {
        1
    };
    ensure!((1..=8).contains(&repeats), "replay update count must be between 1 and 8");
    let (verify_resume, profile_stages, joint_cnn_backward, native_checkpointing, block_cnn_checkpoint) = match mode {
        None => (false, false, false, false, false),
        Some(flag) if flag == "--repeat-updates" => (false, false, false, false, false),
        Some(flag) if flag == "--verify-resume" => (true, false, false, false, false),
        Some(flag) if flag == "--profile-stages" => (false, true, false, false, false),
        Some(flag) if flag == "--joint-autodiff" => (false, false, true, false, false),
        Some(flag) if flag == "--native-checkpointing" => (false, false, true, true, false),
        Some(flag) if flag == "--block-cnn-checkpoint" => (false, false, true, false, true),
        _ => bail!("unexpected replay options"),
    };
    let frame_chunk = frame_ppo_update::frame_chunk_from_env()?;
    let batched_gru = std::env::var("CS16_PPO_BATCHED_GRU").is_ok_and(|value| value == "1");
    ensure!(args.next().is_none(), "unexpected replay arguments");
    fs::create_dir_all(&output)?;
    let phase_file = output.join("phase.txt");
    let mut input = BufReader::new(File::open(input)?);
    let mut line = String::new();
    input.read_line(&mut line)?;
    let header: Header = serde_json::from_str(&line)?;
    ensure!(header.version == 1, "unexpected rollout version");
    let allowed_actions = header.allowed_actions.as_deref().unwrap_or(&super::VERTICAL_ACTIONS);
    ensure!(
        allowed_actions == super::VERTICAL_ACTIONS || allowed_actions == super::TWO_AXIS_ACTIONS,
        "unsupported rollout action space {allowed_actions:?}"
    );
    let update_options = || UpdateOptions {
        epochs: EPOCHS,
        freeze_cnn: false,
        allowed_actions,
        frame_chunk,
        profile_stages,
        batched_gru,
        joint_cnn_backward,
        block_cnn_checkpoint,
    };

    let training_device = device.clone().autodiff();
    let training_device = if native_checkpointing {
        training_device.gradient_checkpointing()
    } else {
        training_device
    };
    device.seed(header.seed);
    let mut state = TrainingState::load(weights, &training_device, header.seed)?;
    let checkpoint = state.update;
    ensure!(
        checkpoint == header.checkpoint,
        "weights do not match rollout checkpoint"
    );
    synchronize(device)?;
    let baseline = allocator(device);
    let prepare_started = Instant::now();
    let mut episodes = Vec::with_capacity(header.episodes.len());
    for steps in header.episodes {
        let mut episode = Vec::with_capacity(steps.len());
        for (index, row) in steps.into_iter().enumerate() {
            let mut bytes = vec![0u8; FRAME_BYTES];
            input.read_exact(&mut bytes)?;
            episode.push(Transition {
                frame: match storage {
                    FrameStorage::Ram => Frame::Ram(bytes),
                    FrameStorage::Gpu => Frame::Gpu(Policy::upload_bgra(bytes, device)),
                },
                previous_action: row.previous_action,
                action: row.action,
                decision: row.decision,
                old_log_prob: row.old_log_prob,
                old_value: row.old_value,
                reward: row.reward,
                dt_ms: row.dt_ms,
            });
            // In live collection, action inference drains the upload queue on every
            // frame. Bound the queued transfers when reading a saved batch at disk speed.
            if storage == FrameStorage::Gpu && (index + 1) % 4 == 0 {
                synchronize(device)?;
            }
        }
        episodes.push(episode);
    }
    ensure!(
        input.fill_buf()?.is_empty(),
        "unexpected data after rollout"
    );
    synchronize(device)?;
    let prep_seconds = prepare_started.elapsed().as_secs_f64();
    let batch_ready = allocator(device);
    fs::write(&phase_file, "ready")?;
    // Give the external WDDM sampler time to see the resident batch.
    thread::sleep(Duration::from_secs(2));
    let episode_lengths = episodes.iter().map(Vec::len).collect::<Vec<_>>();
    fs::write(&phase_file, "update")?;
    let mut update_seconds_samples = Vec::with_capacity(repeats);
    let mut stats = None;
    for index in 0..repeats {
        if index > 0 {
            device.seed(header.seed);
            state = TrainingState::load(weights, &training_device, header.seed)?;
            synchronize(device)?;
        }
        let update_started = Instant::now();
        let (updated, measured) = frame_ppo_update::update(
            state.policy, &mut state.optimizer, &episodes, &training_device, update_options(),
        )
        .map_err(|error| anyhow::anyhow!("{error}"))?;
        synchronize(device)?;
        let seconds = update_started.elapsed().as_secs_f64();
        state.policy = updated;
        stats = Some(measured);
        update_seconds_samples.push(seconds);
        if repeats > 1 {
            println!("Replay update {}/{}: {seconds:.3} s.", index + 1, repeats);
        }
    }
    let stats = stats.context("no replay update ran")?;
    let update_seconds = *update_seconds_samples.last().context("no replay timing")?;
    let update_complete = allocator(device);
    fs::write(&phase_file, "done")?;
    if verify_resume {
        let path = output.join("continuation-start.bpk");
        state.update += 1;
        state.adam_steps += EPOCHS as u64;
        state.episodes_seen += episodes.len() as u64;
        state.save(&path)?;
        let restored = TrainingState::load(&path, &training_device, header.seed)?;
        ensure!(
            (
                restored.update,
                restored.adam_steps,
                restored.episodes_seen,
                restored.seed
            ) == (
                state.update,
                state.adam_steps,
                state.episodes_seen,
                state.seed
            ),
            "restored training counters differ"
        );
        for (name, mut branch) in [("uninterrupted", state), ("restored", restored)] {
            let (policy, _) = frame_ppo_update::update(
                branch.policy,
                &mut branch.optimizer,
                &episodes,
                &training_device,
                update_options(),
            )
            .map_err(|error| anyhow::anyhow!("{error}"))?;
            policy
                .save(output.join(format!("{name}.json")), branch.update + 1)
                .map_err(|error| anyhow::anyhow!("{error}"))?;
        }
        println!("Saved both continuation branches for numerical comparison.");
        return Ok(());
    }
    // The allocator may retain unused pages after the raw frame handles are dropped.
    drop(episodes);
    synchronize(device)?;
    let batch_dropped = allocator(device);
    state
        .policy
        .save(output.join("checkpoint.json"), checkpoint + 1)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    write_json(
        &output.join("benchmark.json"),
        &json!({
            "frame_storage": storage.as_str(), "initial_checkpoint": checkpoint, "epochs": EPOCHS,
            "native_checkpointing": native_checkpointing,
            "autotune": cfg!(feature = "autotune"),
            "persistence": cfg!(feature = "persistence"), "fusion": cfg!(feature = "fusion"),
            "allowed_actions": allowed_actions,
            "episode_lengths": episode_lengths, "bgra_bytes": stats.frames * FRAME_BYTES,
            "prep_seconds": prep_seconds, "update_seconds": update_seconds,
            "update_seconds_samples": update_seconds_samples, "stats": stats,
            "allocator": { "baseline": baseline, "ready": batch_ready, "updated": update_complete,
                           "dropped": batch_dropped },
        }),
    )?;
    println!(
        "Replay {}: {} frames, {update_seconds:.3} s update.",
        storage.as_str(),
        stats.frames
    );
    Ok(())
}
