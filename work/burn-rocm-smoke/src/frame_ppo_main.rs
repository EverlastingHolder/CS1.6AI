use anyhow::{Context, Result, bail, ensure};
use burn::{
    module::Module,
    tensor::{Device, Distribution, Int, Tensor, TensorData, activation::log_softmax},
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    env,
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, Read, Write},
    net::{Shutdown, TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

mod frame_ppo_checkpoint;
mod frame_ppo_cnn_checkpoint;
mod frame_ppo_hip_import;
mod frame_ppo_hip_probe;
mod frame_ppo_model;
mod frame_ppo_replay;
mod frame_ppo_update;

use frame_ppo_checkpoint::TrainingState;
use frame_ppo_hip_import::ImportedFrame;
use frame_ppo_model::Policy;
use frame_ppo_replay::FrameStorage;
use frame_ppo_update::{Frame, Transition, UpdateOptions};

const VERTICAL_ACTIONS: [i64; 3] = [0, 3, 4];
const TWO_AXIS_ACTIONS: [i64; 5] = [0, 1, 2, 3, 4];
const TRAIN_STARTS: [usize; 8] = [8, 2, 5, 7, 3, 6, 4, 1];
const EVAL_STARTS: [usize; 4] = [9, 10, 11, 12];
const ATTEMPT_MS: u32 = 3200;
const HOLD_BONUS_MS: u32 = 500;
const SHORT_HOLD_BONUSES: [(u32, f32); 3] = [(50, 0.05), (100, 0.10), (250, 0.15)];
const RANDOM_EVAL_SEED: u64 = 0xb911_f236_c137_5d8e;
const YAW_SEED_MASK: u64 = 0xf266_9d1a_73c0_54d8;
const MIN_START_OFFSET_DEG: f32 = 0.5;
const MAX_START_OFFSET_DEG: f32 = 2.5;
const MAX_TWO_AXIS_TRAIN_OFFSET_DEG: f32 = 3.0;
const FRAME_BYTES: usize = 720 * 1280 * 4;
const EPOCHS: usize = 4;

#[derive(Clone, Copy, Debug, Deserialize)]
struct State {
    ms: u32,
    yaw: f32,
    pitch: f32,
    hitgroup: u8,
    legs_ms: u32,
    body_ms: u32,
    head_ms: u32,
    head_streak_ms: u32,
    longest_head_ms: u32,
    miss_ms: Option<u32>,
}

impl State {
    fn validate(self) -> Result<Self> {
        ensure!(
            self.yaw.is_finite()
                && self.pitch.is_finite()
                && self.hitgroup <= 10
                && self.legs_ms + self.body_ms + self.head_ms + self.miss_ms.unwrap_or(0) <= self.ms
                && self.head_streak_ms <= self.longest_head_ms
                && self.longest_head_ms <= self.head_ms,
            "invalid aim state: {self:?}"
        );
        Ok(self)
    }
}

#[derive(Deserialize)]
struct Reply {
    ready: Option<bool>,
    state: Option<State>,
    frame_bytes: Option<usize>,
    hip_handle: Option<usize>,
    hip_pid: Option<u32>,
    hip_size: Option<u64>,
    hip_bytes: Option<usize>,
    hip_type: Option<u32>,
    hip_sequence: Option<u64>,
    same_frame: Option<bool>,
    prepare_ms: Option<f64>,
    ready_ms: Option<f64>,
    sync: Option<String>,
}

impl Reply {
    fn import_frame(&self, device: &Device) -> Result<ImportedFrame> {
        ensure!(
            self.hip_bytes == Some(FRAME_BYTES),
            "invalid shared BGRA frame size"
        );
        ImportedFrame::import(
            self.hip_pid.context("missing D3D12 producer PID")?,
            self.hip_handle.context("missing shared D3D12 handle")?,
            self.hip_size
                .context("missing shared D3D12 allocation size")?,
            self.hip_type.context("missing D3D12 handle type")?,
            device,
        )
    }
}

struct Launcher(Child);

impl Launcher {
    fn wait(&mut self, duration: Duration) -> Result<()> {
        let deadline = Instant::now() + duration;
        while Instant::now() < deadline {
            if let Some(status) = self.0.try_wait()? {
                ensure!(status.success(), "capture launcher exited with {status}");
                return Ok(());
            }
            thread::sleep(Duration::from_millis(100));
        }
        bail!("capture launcher did not exit")
    }
}

impl Drop for Launcher {
    fn drop(&mut self) {
        let _ = self.wait(Duration::from_secs(10));
        if matches!(self.0.try_wait(), Ok(None)) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CaptureMode {
    Ram,
    Direct,
    Probe,
}

#[derive(Clone, Copy, Default)]
struct CaptureStats {
    hip_frames: usize,
    host_frames: usize,
    hip_copy_seconds: f64,
}

struct Capture {
    stream: TcpStream,
    reader: BufReader<TcpStream>,
    launcher: Launcher,
    mode: CaptureMode,
    hip: Option<ImportedFrame>,
    last_sequence: Option<u64>,
    decision_every_frames: Option<usize>,
    short_hold_bonus: bool,
    random_start_seed: Option<u64>,
    two_axes: bool,
    miss_penalty_per_second: f32,
    stats: CaptureStats,
}

impl Capture {
    fn open(
        runtime: &Path,
        game: &Path,
        output: &Path,
        mode: CaptureMode,
        device: &Device,
    ) -> Result<Self> {
        let decision_every_frames = match env::var("CS16_PPO_DECISION_EVERY_FRAMES") {
            Ok(value) => match value.as_str() {
                "1" => Some(1),
                "2" => Some(2),
                _ => bail!("decision cadence must be one or two frames"),
            },
            Err(env::VarError::NotPresent) => None,
            Err(error) => return Err(error.into()),
        };
        let miss_penalty_per_second: f32 =
            match env::var("CS16_PPO_MISS_PENALTY_PER_SECOND") {
                Ok(value) => value.parse().context("invalid miss penalty")?,
                Err(env::VarError::NotPresent) => 0.0,
                Err(error) => return Err(error.into()),
            };
        ensure!(
            (0.0..=3.0).contains(&miss_penalty_per_second),
            "miss penalty must be between 0 and 3 points per second"
        );
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        listener.set_nonblocking(true)?;
        let scratch = runtime.join("temp");
        fs::create_dir_all(&scratch)?;
        let mut launcher = Launcher(
            Command::new(runtime.join("backbuffer-bench32.exe"))
                .arg(game)
                .arg("--aim-ppo")
                .current_dir(runtime)
                .env("CS16_PPO_PORT", listener.local_addr()?.port().to_string())
                .env("CS16_PPO_FRAMES", "1")
                .env(
                    "CS16_PPO_HIP_PROBE",
                    if mode == CaptureMode::Probe { "1" } else { "0" },
                )
                .env(
                    "CS16_PPO_HIP_DIRECT",
                    if mode == CaptureMode::Direct {
                        "1"
                    } else {
                        "0"
                    },
                )
                .env("CS16_PPO_TRAINING_WAIT_SECS", "600")
                .env("TEMP", &scratch)
                .env("TMP", &scratch)
                .stdout(Stdio::from(File::create(
                    output.join("runtime-stdout.txt"),
                )?))
                .stderr(Stdio::from(File::create(
                    output.join("runtime-stderr.txt"),
                )?))
                .spawn()
                .context("starting the dedicated CS client")?,
        );
        let deadline = Instant::now() + Duration::from_secs(120);
        let stream = loop {
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {}
                Err(error) => return Err(error.into()),
            }
            if let Some(status) = launcher.0.try_wait()? {
                bail!(
                    "capture launcher exited during startup with {status}; see runtime-stderr.txt"
                );
            }
            ensure!(
                Instant::now() < deadline,
                "timed out waiting for capture runtime"
            );
            thread::sleep(Duration::from_millis(100));
        };
        stream.set_nonblocking(false)?;
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(Duration::from_secs(180)))?;
        stream.set_write_timeout(Some(Duration::from_secs(15)))?;
        let reader = BufReader::new(stream.try_clone()?);
        let mut capture = Self {
            stream,
            reader,
            launcher,
            mode,
            hip: None,
            last_sequence: None,
            decision_every_frames,
            short_hold_bonus: env::var("CS16_PPO_SHORT_HOLD_BONUS").is_ok_and(|v| v == "1"),
            random_start_seed: None,
            two_axes: env::var("CS16_PPO_TWO_AXES").is_ok_and(|value| value == "1"),
            miss_penalty_per_second,
            stats: CaptureStats::default(),
        };
        let ready = capture.read_reply()?;
        ensure!(ready.ready == Some(true), "capture runtime is not ready");
        if mode == CaptureMode::Direct {
            capture.hip = Some(
                ready
                    .import_frame(device)
                    .context("importing the live D3D12 capture buffer into HIP")?,
            );
            println!("Live D3D12 capture buffer imported into HIP.");
        }
        Ok(capture)
    }

    fn read_reply(&mut self) -> Result<Reply> {
        let mut line = String::new();
        ensure!(
            self.reader.read_line(&mut line)? > 0,
            "capture runtime closed; see runtime-stderr.txt"
        );
        Ok(serde_json::from_str(&line)?)
    }

    fn request(&mut self, command: &str) -> Result<Reply> {
        writeln!(self.stream, "{command}")?;
        self.read_reply()
            .with_context(|| format!("reading reply to {command}"))
    }

    fn pixels(&mut self, size: Option<usize>) -> Result<Vec<u8>> {
        ensure!(
            self.mode != CaptureMode::Direct,
            "CPU pixel transfers are disabled in direct mode"
        );
        ensure!(
            size == Some(FRAME_BYTES),
            "expected 720p BGRA8 payload, got {size:?}"
        );
        let mut pixels = vec![0; FRAME_BYTES];
        self.reader.read_exact(&mut pixels)?;
        self.stats.host_frames += 1;
        Ok(pixels)
    }

    fn observation(&mut self, reply: Reply, device: &Device) -> Result<Frame> {
        let Some(hip) = self.hip.as_ref() else {
            return Ok(Frame::Ram(self.pixels(reply.frame_bytes)?));
        };
        ensure!(
            reply.frame_bytes == Some(0),
            "direct capture returned a CPU pixel payload"
        );
        let sequence = reply
            .hip_sequence
            .context("direct capture did not provide a GPU frame sequence")?;
        ensure!(
            self.last_sequence.is_none_or(|last| sequence > last),
            "stale direct capture frame {sequence}"
        );
        // The producer waits for the D3D12 fence before the reply. Copy into
        // Burn-owned memory before requesting another frame in the shared slot.
        let started = Instant::now();
        let frame = hip.copy_to_gpu(FRAME_BYTES, device)?;
        self.stats.hip_copy_seconds += started.elapsed().as_secs_f64();
        self.stats.hip_frames += 1;
        self.last_sequence = Some(sequence);
        Ok(Frame::Gpu(frame))
    }

    fn frame(&mut self, device: &Device) -> Result<Frame> {
        let reply = self.request("FRAME")?;
        self.observation(reply, device)
    }

    fn state(&mut self, command: &str) -> Result<State> {
        self.request(&format!("STATE {command}"))?
            .state
            .context("capture did not provide state")?
            .validate()
    }

    fn reset(&mut self, scenario: usize) -> Result<State> {
        let start = self.state(&format!("HEADRESET {scenario}"))?;
        ensure!(
            start.ms == 0 && matches!(start.hitgroup, 2 | 3),
            "wrong start {scenario}: {start:?}"
        );
        Ok(start)
    }

    fn reset_attempt(&mut self, scenario: usize, angles: Option<StartAngles>) -> Result<State> {
        let command = if let Some(StartAngles { yaw, pitch }) = angles {
            format!("HEADRESETX {scenario} {yaw:.3} {pitch:.3}")
        } else if self.miss_penalty_per_second > 0.0 {
            format!("HEADRESETX {scenario}")
        } else {
            return self.reset(scenario);
        };
        let start = self.state(&command)?;
        ensure!(
            start.ms == 0
                && start.miss_ms == Some(0)
                && angles.is_none_or(|angles| {
                    (start.pitch - angles.pitch).abs() < 0.01
                        && (start.yaw - angles.yaw).abs() < 0.01
                }),
            "unexpected start {scenario}: {start:?}"
        );
        Ok(start)
    }

    fn allowed_actions(&self) -> &'static [i64] {
        if self.two_axes { &TWO_AXIS_ACTIONS } else { &VERTICAL_ACTIONS }
    }

    fn step(&mut self, action: i64, device: &Device) -> Result<(State, Option<Frame>)> {
        let reply = self.request(&format!("STEP {action}"))?;
        let state = reply
            .state
            .context("capture step did not provide state")?
            .validate()?;
        let pixels = if state.ms >= ATTEMPT_MS {
            ensure!(
                reply.frame_bytes == Some(0) && reply.hip_sequence.is_none(),
                "terminal step provided a frame"
            );
            None
        } else {
            Some(self.observation(reply, device)?)
        };
        Ok((state, pixels))
    }

    fn finish(mut self) -> Result<()> {
        drop(self.hip.take());
        writeln!(self.stream, "QUIT")?;
        self.launcher.wait(Duration::from_secs(30))
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        drop(self.hip.take());
        let _ = self.stream.shutdown(Shutdown::Both);
    }
}

fn preflight(capture: &mut Capture, output: &Path) -> Result<[f32; 13]> {
    let mut pitches = [0.0; 13];
    for (scenario, target) in pitches.iter_mut().enumerate() {
        let initial = capture.reset(scenario)?;
        let mut first = None;
        let mut last = 0.0;
        for quarter in -24..=12 {
            let pitch = quarter as f32 / 4.0;
            let state = capture.state(&format!("AIM {:.4} {pitch:.2}", initial.yaw))?;
            if state.hitgroup == 1 {
                first.get_or_insert(pitch);
                last = pitch;
            }
        }
        *target =
            (first.with_context(|| format!("no head angle at start {scenario}"))? + last) / 2.0;
    }
    let initial = capture.reset(0)?;
    capture.state("STEP 3")?;
    thread::sleep(Duration::from_millis(100));
    let turn = capture.state("STEP 0")?.pitch - initial.pitch;
    ensure!(
        (-3.5..-0.6).contains(&turn),
        "unexpected camera movement: {turn}"
    );
    let mut yaw_steps = Vec::new();
    if capture.two_axes {
        for (action, sign) in [(1, 1.0), (2, -1.0)] {
            let initial = capture.reset_attempt(0, Some(StartAngles { yaw: 0.0, pitch: pitches[0] }))?;
            capture.state(&format!("STEP {action}"))?;
            thread::sleep(Duration::from_millis(100));
            let delta = capture.state("STEP 0")?.yaw - initial.yaw;
            ensure!((0.6..3.5).contains(&(delta * sign)), "unexpected yaw movement: {delta}");
            yaw_steps.push(delta);
        }
    }
    let initial = capture.reset(0)?;
    capture.state(&format!("AIM {:.4} {:.3}", initial.yaw, pitches[0]))?;
    thread::sleep(Duration::from_millis(580));
    let held = capture.state("SAMPLE")?;
    ensure!(
        held.hitgroup == 1 && held.head_streak_ms >= HOLD_BONUS_MS,
        "head hold calibration failed"
    );
    capture.reset(0)?;
    write_json(
        &output.join("head-preflight.json"),
        &json!({
            "head_pitches": pitches, "pitch_step": turn, "yaw_steps": yaw_steps,
            "verified_hold_ms": held.head_streak_ms,
        }),
    )?;
    println!(
        "Calibrated 12 layouts and confirmed {} ms head hold.",
        held.head_streak_ms
    );
    Ok(pitches)
}

#[derive(Serialize)]
struct Attempt {
    scenario: usize,
    initial_yaw: f32,
    initial_pitch: f32,
    head_pitch: f32,
    initial_hitgroup: u8,
    steps: usize,
    action_counts: [usize; 9],
    episode_ms: u32,
    first_head_ms: Option<u32>,
    head_ms: u32,
    longest_head_ms: u32,
    body_ms: u32,
    legs_ms: u32,
    miss_ms: Option<u32>,
    episode_return: f32,
}

#[derive(Clone, Copy)]
struct StartAngles {
    yaw: f32,
    pitch: f32,
}

#[derive(Serialize)]
struct ActionObservation {
    step: usize,
    frame_sequence: Option<u64>,
    ms_before: u32,
    ms_after: u32,
    action: i64,
    decision: bool,
    pitch_before: f32,
    pitch_after: f32,
    pitch_delta: f32,
    hitgroup_after: u8,
}

fn choose(
    logits: Tensor<3>,
    values: Tensor<2>,
    held_action: i64,
    decision: bool,
    training: bool,
    actions: &[i64],
    device: &Device,
) -> Result<(i64, f32, f32)> {
    let value = values.reshape([1]);
    if !decision {
        let value = value.into_scalar::<f32>();
        ensure!(value.is_finite(), "nonfinite critic value");
        return Ok((held_action, 0.0, value));
    }
    let scores = logits
        .reshape([9])
        .select(0, Tensor::<1, Int>::from_data(
            TensorData::new(actions.to_vec(), [actions.len()]), device,
        ));
    let scores = if training { scores / 4.0 } else { scores };
    let sampled = if training {
        let uniform = Tensor::<1>::random(
            [actions.len()], Distribution::Uniform(1.0e-7, 1.0 - 1.0e-7), device,
        );
        (scores.clone() - uniform.log().neg().log()).argmax(0)
    } else {
        scores.clone().argmax(0)
    };
    let selected_log = log_softmax(scores, 0).gather(0, sampled.clone());
    // Synchronize once for the selected action and two telemetry scalars.
    let packed = Tensor::cat(vec![sampled.float(), selected_log, value], 0).into_data();
    let parts = packed
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    ensure!(
        parts.len() == 3 && parts.iter().all(|x| x.is_finite()),
        "nonfinite action data"
    );
    let action = *actions
        .get(parts[0] as usize)
        .context("sampled an unknown action")?;
    Ok((action, parts[1], parts[2]))
}

fn attempt(
    capture: &mut Capture,
    policy: &Policy,
    device: &Device,
    scenario: usize,
    head_pitch: f32,
    start_angles: Option<StartAngles>,
    training: bool,
    trace: Option<&mut Vec<ActionObservation>>,
) -> Result<(Attempt, Vec<Transition>)> {
    let initial = capture.reset_attempt(scenario, start_angles)?;
    let actions = capture.allowed_actions();
    let two_axes = capture.two_axes;
    let aim_error = |state: State| {
        let pitch_error = (state.pitch - head_pitch).abs();
        if two_axes { pitch_error.hypot(state.yaw) } else { pitch_error }
    };
    let mut current = initial;
    let mut best_error = aim_error(current);
    let progress_scale = best_error.max(1.0);
    let mut first_head = None;
    let mut total_reward = 0.0;
    let mut held_action = 0;
    let mut hidden = None;
    let mut last_decision = None;
    let mut transitions = Vec::new();
    let mut trace = trace;
    thread::sleep(Duration::from_millis(60));
    let mut frame = capture.frame(device)?;
    let mut steps = 0;
    let mut action_counts = [0; 9];

    loop {
        ensure!(steps < 768, "attempt {scenario} exceeded the frame limit");
        let decision = match capture.decision_every_frames {
            Some(stride) => steps % stride == 0,
            None => !training || last_decision.is_none_or(|ms| current.ms - ms >= 30),
        };
        let previous_action = held_action;
        let feature = match &frame {
            Frame::Ram(frame) => policy.encode_bgra(std::slice::from_ref(frame), device),
            Frame::Gpu(frame) => policy.encode_gpu_bgra(std::slice::from_ref(frame), device),
        };
        let feature = feature.reshape([1, 1, 288]);
        let previous = Tensor::<2, Int>::from_data([[previous_action]], device);
        let (logits, values, next_hidden) = policy.heads(feature, previous, hidden);
        hidden = Some(next_hidden);
        let (action, old_log_prob, old_value) =
            choose(logits, values, held_action, decision, training, actions, device)?;
        action_counts[action as usize] += 1;
        held_action = action;
        if decision {
            last_decision = Some(current.ms);
        }
        let decision_frame_sequence = capture.last_sequence;
        let (state, next_frame) = capture.step(action, device)?;
        if let Some(observations) = trace.as_deref_mut() {
            observations.push(ActionObservation {
                step: steps,
                frame_sequence: decision_frame_sequence,
                ms_before: current.ms,
                ms_after: state.ms,
                action,
                decision,
                pitch_before: current.pitch,
                pitch_after: state.pitch,
                pitch_delta: state.pitch - current.pitch,
                hitgroup_after: state.hitgroup,
            });
        }
        ensure!(
            current.ms <= state.ms
                && state.ms - current.ms <= 350
                && state.legs_ms >= current.legs_ms
                && state.body_ms >= current.body_ms
                && state.head_ms >= current.head_ms
                && state.miss_ms.is_some() == current.miss_ms.is_some()
                && state.miss_ms >= current.miss_ms
                && state.longest_head_ms >= current.longest_head_ms,
            "nonmonotonic or delayed aim sample: {current:?} -> {state:?}"
        );
        if first_head.is_none() && state.head_ms > 0 {
            first_head = Some(state.ms);
        }
        let updated_error = best_error.min(aim_error(state));
        let hold_bonus =
            current.longest_head_ms < HOLD_BONUS_MS && state.longest_head_ms >= HOLD_BONUS_MS;
        let short_hold_bonus = if capture.short_hold_bonus {
            SHORT_HOLD_BONUSES.iter()
                .filter(|&&(threshold, _)| {
                    current.longest_head_ms < threshold && state.longest_head_ms >= threshold
                })
                .map(|&(_, bonus)| bonus)
                .sum::<f32>()
        } else {
            0.0
        };
        let reward = 3.0 * (state.head_ms - current.head_ms) as f32 / 1000.0
            + 0.6 * (best_error - updated_error) / progress_scale
            + if hold_bonus { 1.0 } else { 0.0 }
            + short_hold_bonus
            - capture.miss_penalty_per_second
                * (state.miss_ms.unwrap_or(0) - current.miss_ms.unwrap_or(0)) as f32
                / 1000.0;
        best_error = updated_error;
        total_reward += reward;
        if training {
            transitions.push(Transition {
                frame,
                previous_action,
                action,
                decision,
                old_log_prob,
                old_value,
                reward,
                dt_ms: (state.ms - current.ms) as f32,
            });
        }
        current = state;
        steps += 1;
        match next_frame {
            Some(observation) => frame = observation,
            None => break,
        }
    }
    Ok((
        Attempt {
            scenario,
            initial_yaw: initial.yaw,
            initial_pitch: initial.pitch,
            head_pitch,
            initial_hitgroup: initial.hitgroup,
            steps,
            action_counts,
            episode_ms: current.ms,
            first_head_ms: first_head,
            head_ms: current.head_ms,
            longest_head_ms: current.longest_head_ms,
            body_ms: current.body_ms,
            legs_ms: current.legs_ms,
            miss_ms: current.miss_ms,
            episode_return: total_reward,
        },
        transitions,
    ))
}

fn random_start_offset(seed: u64, episode_index: u64, max_offset_deg: f32) -> f32 {
    // SplitMix64 gives each episode its own draw, independent of collection and resuming.
    let mut bits = seed.wrapping_add(episode_index.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    bits ^= bits >> 31;
    let unit = (bits >> 40) as f32 / 16_777_216.0;
    let magnitude = MIN_START_OFFSET_DEG + unit * (max_offset_deg - MIN_START_OFFSET_DEG);
    if bits & 1 == 0 { magnitude } else { -magnitude }
}

fn evaluate(
    capture: &mut Capture,
    policy: &Policy,
    device: &Device,
    pitches: &[f32; 13],
    count: usize,
) -> Result<Vec<Attempt>> {
    let policy = policy.valid();
    EVAL_STARTS
        .iter()
        .copied()
        .cycle()
        .take(count)
        .enumerate()
        .map(|(index, scenario)| {
            let head_pitch = pitches[scenario];
            let start_angles = capture.random_start_seed.map(|_| {
                let quadrant = index / EVAL_STARTS.len();
                let pitch = random_start_offset(RANDOM_EVAL_SEED, index as u64, MAX_START_OFFSET_DEG).abs();
                let yaw = if capture.two_axes {
                    random_start_offset(RANDOM_EVAL_SEED ^ YAW_SEED_MASK, index as u64, MAX_START_OFFSET_DEG).abs()
                } else { 0.0 };
                StartAngles {
                    yaw: if quadrant & 2 == 0 { -yaw } else { yaw },
                    pitch: head_pitch + if quadrant & 1 == 0 { -pitch } else { pitch },
                }
            });
            attempt(capture, &policy, device, scenario, head_pitch, start_angles, false, None)
                .map(|(report, _)| report)
        })
        .collect()
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    serde_json::to_writer_pretty(file, value)?;
    Ok(())
}

fn collect_batch(
    capture: &mut Capture,
    policy: &Policy,
    device: &Device,
    pitches: &[f32; 13],
    episodes_seen: u64,
    episode_count: usize,
) -> Result<(Vec<Vec<Transition>>, Vec<Attempt>)> {
    let valid = policy.valid();
    let first = (episodes_seen % TRAIN_STARTS.len() as u64) as usize;
    let max_offset_deg = if capture.two_axes { MAX_TWO_AXIS_TRAIN_OFFSET_DEG } else { MAX_START_OFFSET_DEG };
    let mut episodes = Vec::with_capacity(episode_count);
    let mut reports = Vec::with_capacity(episode_count);
    for (index, scenario) in TRAIN_STARTS
        .iter()
        .copied()
        .cycle()
        .skip(first)
        .take(episode_count)
        .enumerate()
    {
        let head_pitch = pitches[scenario];
        let start_angles = capture.random_start_seed.map(|seed| {
            let episode_index = episodes_seen + index as u64;
            StartAngles {
                yaw: if capture.two_axes {
                    random_start_offset(seed ^ YAW_SEED_MASK, episode_index, max_offset_deg)
                } else { 0.0 },
                pitch: head_pitch + random_start_offset(seed, episode_index, max_offset_deg),
            }
        });
        let (report, transitions) =
            attempt(capture, &valid, device, scenario, head_pitch, start_angles, true, None)?;
        println!(
            "Collected start {scenario}: {} frames, {} ms on head.",
            report.steps, report.head_ms
        );
        episodes.push(transitions);
        reports.push(report);
    }
    Ok((episodes, reports))
}

fn epoch_millis() -> Result<u128> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock is before Unix epoch")?
        .as_millis())
}

fn wait_for_focus_gate(output: &Path, phase: &str) -> Result<()> {
    let ready = output.join(format!("{phase}-ready"));
    let go = output.join(format!("{phase}-go"));
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&ready)
        .with_context(|| format!("creating {}", ready.display()))?;
    println!("Waiting for {} (30-second limit).", go.display());
    let deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < deadline {
        if go.is_file() {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(100));
    }
    bail!("timed out waiting for {}", go.display())
}

fn run_focus_phase(
    capture: &mut Capture,
    policy: &Policy,
    device: &Device,
    pitches: &[f32; 13],
    output: &Path,
    phase: &str,
    wait_for_gate: bool,
    count: usize,
    phase_started_ms: &mut Option<u128>,
) -> Result<serde_json::Value> {
    if wait_for_gate {
        wait_for_focus_gate(output, phase)?;
    }
    let started_ms = epoch_millis()?;
    *phase_started_ms = Some(started_ms);
    let frames_before = capture.stats.hip_frames;
    let host_frames_before = capture.stats.host_frames;
    let valid_policy = policy.valid();
    let mut attempts = Vec::with_capacity(count);
    let mut observations = Vec::new();
    for scenario in EVAL_STARTS.into_iter().cycle().take(count) {
        let (report, _) = attempt(
            capture,
            &valid_policy,
            device,
            scenario,
            pitches[scenario],
            None,
            false,
            Some(&mut observations),
        )?;
        attempts.push(report);
    }
    let ended_ms = epoch_millis()?;
    let fresh_frames = capture.stats.hip_frames - frames_before;
    let host_frames = capture.stats.host_frames - host_frames_before;
    let action_counts = [0_i64, 3, 4]
        .into_iter()
        .map(|action| {
            (
                action.to_string(),
                json!(observations.iter().filter(|item| item.action == action).count()),
            )
        })
        .collect::<serde_json::Map<String, serde_json::Value>>();
    let sign_matches = json!({
        "action_3_negative_pitch_delta": observations.iter()
            .filter(|item| item.action == 3 && item.pitch_delta < -0.01).count(),
        "action_3_observations": observations.iter()
            .filter(|item| item.action == 3).count(),
        "action_4_positive_pitch_delta": observations.iter()
            .filter(|item| item.action == 4 && item.pitch_delta > 0.01).count(),
        "action_4_observations": observations.iter()
            .filter(|item| item.action == 4).count(),
        "minimum_pitch_delta_degrees": 0.01,
    });
    ensure!(
        host_frames == 0,
        "focus probe unexpectedly transported {host_frames} host frames"
    );
    let phase_result = json!({
        "phase": phase,
        "started_epoch_ms": started_ms,
        "ended_epoch_ms": ended_ms,
        "scenarios": EVAL_STARTS,
        "decision_every_frames": capture.decision_every_frames.unwrap_or(1),
        "successful_episodes": attempts.len(),
        "fresh_frames": fresh_frames,
        "first_frame_sequence": observations.first().and_then(|item| item.frame_sequence),
        "last_frame_sequence": observations.last().and_then(|item| item.frame_sequence),
        "frame_transport": "d3d12_hip_d2d",
        "host_pixel_bytes": host_frames * FRAME_BYTES,
        "action_counts": action_counts,
        "pitch_sign_checks": sign_matches,
        "attempts": attempts,
        "action_observations": observations,
    });
    write_json(&output.join(format!("{phase}.json")), &phase_result)?;
    println!(
        "{phase}: {} episodes, {fresh_frames} fresh GPU frames, action 3/4 pitch changes checked.",
        attempts.len()
    );
    Ok(phase_result)
}

fn run_focus_probe(
    weights: &Path,
    device: &Device,
    mut args: impl Iterator<Item = std::ffi::OsString>,
) -> Result<()> {
    let runtime = PathBuf::from(args.next().context("capture runtime path is required")?);
    let game = PathBuf::from(args.next().context("game executable is required")?);
    let output = PathBuf::from(args.next().context("probe output directory is required")?);
    ensure!(args.next().is_none(), "unexpected focus probe arguments");
    fs::create_dir_all(&output)?;
    ensure!(
        !output.join("focus-probe.json").exists()
            && !output.join("foreground-ready").exists()
            && !output.join("foreground-go").exists()
            && !output.join("foreground.json").exists()
            && !output.join("background-ready").exists()
            && !output.join("background-go").exists()
            && !output.join("background.json").exists()
            && !output.join("focus-probe-error.json").exists(),
        "choose a new output directory for the focus probe"
    );
    let state = TrainingState::load(weights, device, 61)?;
    println!("Loaded checkpoint {} without enabling training.", state.update);
    let mut capture = Capture::open(&runtime, &game, &output, CaptureMode::Direct, device)?;
    let pitches = preflight(&mut capture, &output)?;
    let initial_sequence = capture.last_sequence;
    let mut foreground_started_ms = None;
    let foreground = run_focus_phase(
        &mut capture,
        &state.policy,
        device,
        &pitches,
        &output,
        "foreground",
        true,
        EVAL_STARTS.len(),
        &mut foreground_started_ms,
    );
    let result = match foreground {
        Ok(foreground) => {
            let mut background_started_ms = None;
            let background = run_focus_phase(
                &mut capture,
                &state.policy,
                device,
                &pitches,
                &output,
                "background",
                true,
                EVAL_STARTS.len(),
                &mut background_started_ms,
            );
            match background {
                Ok(background) => {
                    json!({
                        "status": "complete",
                        "checkpoint_update": state.update,
                        "checkpoint_adam_steps": state.adam_steps,
                        "training_enabled": false,
                        "initial_frame_sequence": initial_sequence,
                        "foreground": foreground,
                        "background": background,
                    })
                }
                Err(error) => {
                    write_json(
                        &output.join("focus-probe-error.json"),
                        &json!({
                            "phase": "background",
                            "phase_started_epoch_ms": background_started_ms,
                            "ended_epoch_ms": epoch_millis()?,
                            "error": format!("{error:#}"),
                            "capture": {
                                "gpu_frames": capture.stats.hip_frames,
                                "host_frames": capture.stats.host_frames,
                                "host_pixel_bytes": capture.stats.host_frames * FRAME_BYTES,
                                "last_gpu_sequence": capture.last_sequence,
                            },
                            "completed_foreground": foreground,
                        }),
                    )?;
                    return Err(error);
                }
            }
        }
        Err(error) => {
            write_json(
                &output.join("focus-probe-error.json"),
                &json!({
                    "phase": "foreground",
                    "phase_started_epoch_ms": foreground_started_ms,
                    "ended_epoch_ms": epoch_millis()?,
                    "error": format!("{error:#}"),
                    "capture": {
                        "gpu_frames": capture.stats.hip_frames,
                        "host_frames": capture.stats.host_frames,
                        "host_pixel_bytes": capture.stats.host_frames * FRAME_BYTES,
                        "last_gpu_sequence": capture.last_sequence,
                    },
                }),
            )?;
            return Err(error);
        }
    };
    let capture_stats = capture.stats;
    let last_sequence = capture.last_sequence;
    capture.finish()?;
    write_json(&output.join("capture-summary.json"), &json!({
        "transport": "d3d12_hip_d2d",
        "gpu_capture_frames": capture_stats.hip_frames,
        "host_capture_frames": capture_stats.host_frames,
        "host_pixel_bytes": capture_stats.host_frames * FRAME_BYTES,
        "last_gpu_sequence": last_sequence,
    }))?;
    write_json(&output.join("focus-probe.json"), &result)?;
    println!("Focus probe results: {}", output.join("focus-probe.json").display());
    Ok(())
}

fn run_background_probe(
    weights: &Path,
    device: &Device,
    mut args: impl Iterator<Item = std::ffi::OsString>,
) -> Result<()> {
    let runtime = PathBuf::from(args.next().context("capture runtime path is required")?);
    let game = PathBuf::from(args.next().context("game executable is required")?);
    let output = PathBuf::from(args.next().context("probe output directory is required")?);
    let count: usize = args
        .next()
        .map(|arg| arg.to_string_lossy().parse())
        .transpose()?
        .unwrap_or(EVAL_STARTS.len());
    ensure!(count > 0 && args.next().is_none(), "invalid background probe arguments");
    fs::create_dir_all(&output)?;
    ensure!(
        !output.join("background-probe.json").exists()
            && !output.join("background.json").exists()
            && !output.join("background-probe-error.json").exists()
            && !output.join("capture-summary.json").exists()
            && !output.join("head-preflight.json").exists(),
        "choose a new output directory for the background probe"
    );
    let state = TrainingState::load(weights, device, 61)?;
    println!("Loaded checkpoint {} without enabling training.", state.update);
    let mut capture = Capture::open(&runtime, &game, &output, CaptureMode::Direct, device)?;
    let pitches = preflight(&mut capture, &output)?;
    let mut phase_started_ms = None;
    let background = run_focus_phase(
        &mut capture,
        &state.policy,
        device,
        &pitches,
        &output,
        "background",
        false,
        count,
        &mut phase_started_ms,
    );
    let background = match background {
        Ok(background) => background,
        Err(error) => {
            write_json(
                &output.join("background-probe-error.json"),
                &json!({
                    "phase": "background",
                    "phase_started_epoch_ms": phase_started_ms,
                    "ended_epoch_ms": epoch_millis()?,
                    "error": format!("{error:#}"),
                    "capture": {
                        "gpu_frames": capture.stats.hip_frames,
                        "host_frames": capture.stats.host_frames,
                        "host_pixel_bytes": capture.stats.host_frames * FRAME_BYTES,
                        "last_gpu_sequence": capture.last_sequence,
                    },
                }),
            )?;
            return Err(error);
        }
    };
    let capture_stats = capture.stats;
    let last_sequence = capture.last_sequence;
    capture.finish()?;
    write_json(&output.join("capture-summary.json"), &json!({
        "transport": "d3d12_hip_d2d",
        "gpu_capture_frames": capture_stats.hip_frames,
        "host_capture_frames": capture_stats.host_frames,
        "host_pixel_bytes": capture_stats.host_frames * FRAME_BYTES,
        "last_gpu_sequence": last_sequence,
    }))?;
    write_json(
        &output.join("background-probe.json"),
        &json!({
            "status": "complete",
            "checkpoint_update": state.update,
            "checkpoint_adam_steps": state.adam_steps,
            "training_enabled": false,
            "background": background,
        }),
    )?;
    println!(
        "Background probe results: {}",
        output.join("background-probe.json").display()
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let weights = PathBuf::from(args.next().context("weight JSON path is required")?);
    let base_device = Device::rocm(0);
    println!("Training backend: {:?}.", base_device);
    let parity_max_error = if weights
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
    {
        let error = Policy::check_parity(&weights, &base_device)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        println!("Checkpoint parity max absolute error: {error:.6e}.");
        Some(error)
    } else {
        None
    };
    let training_device = base_device.clone().autodiff();
    let Some(runtime) = args.next() else {
        if parity_max_error.is_none() {
            let checkpoint = TrainingState::load(&weights, &training_device, 61)?;
            println!(
                "Loaded checkpoint {} with {} Adam steps.",
                checkpoint.update, checkpoint.adam_steps
            );
        }
        return Ok(());
    };
    if runtime == "--replay" {
        return frame_ppo_replay::run(&weights, &base_device, args);
    }
    if runtime == "--export-weights" {
        let output = PathBuf::from(args.next().context("weight export path is required")?);
        ensure!(args.next().is_none(), "unexpected weight export arguments");
        ensure!(!output.exists(), "refusing to overwrite {}", output.display());
        let state = TrainingState::load(&weights, &training_device, 61)?;
        return state
            .policy
            .save(output, state.update)
            .map_err(anyhow::Error::msg);
    }
    if runtime == "--hip-probe" {
        return frame_ppo_hip_probe::run(&weights, &base_device, args);
    }
    if runtime == "--focus-probe" {
        return run_focus_probe(&weights, &base_device, args);
    }
    if runtime == "--background-probe" {
        return run_background_probe(&weights, &base_device, args);
    }
    let runtime = PathBuf::from(runtime);
    let game = PathBuf::from(args.next().context("game executable is required")?);
    let output = PathBuf::from(args.next().context("output directory is required")?);
    let episode_count: usize = args
        .next()
        .context("number of training attempts is required")?
        .to_string_lossy()
        .parse()?;
    let eval_count: usize = args
        .next()
        .context("number of evaluation attempts is required")?
        .to_string_lossy()
        .parse()?;
    let seed: u64 = args
        .next()
        .context("seed is required")?
        .to_string_lossy()
        .parse()?;
    let storage = args
        .next()
        .map(|arg| FrameStorage::parse(&arg))
        .transpose()?
        .unwrap_or(FrameStorage::Gpu);
    let updates: u64 = args
        .next()
        .map(|arg| arg.to_string_lossy().parse())
        .transpose()?
        .unwrap_or(1);
    let recording = args.next().map(PathBuf::from);
    ensure!(
        args.next().is_none() && episode_count > 0 && updates > 0,
        "invalid training arguments"
    );
    ensure!(
        recording.is_none() || (storage == FrameStorage::Ram && updates == 1),
        "record a single rollout from RAM"
    );
    ensure!(
        !output.join("progress.jsonl").exists(),
        "use a new output directory for this run"
    );

    let mut state = TrainingState::load(&weights, &training_device, seed)?;
    let freeze_cnn = env::var("CS16_PPO_FREEZE_CNN").is_ok_and(|value| value == "1");
    let frame_chunk = frame_ppo_update::frame_chunk_from_env()?;
    let batched_gru = env::var("CS16_PPO_BATCHED_GRU").is_ok_and(|value| value == "1");
    ensure!(
        !freeze_cnn || state.adam_steps > 0,
        "freezing the CNN requires a training checkpoint with initialized Adam moments"
    );
    ensure!(
        state.update.checked_add(updates).is_some(),
        "checkpoint number overflow"
    );
    ensure!(
        updates
            .checked_mul(EPOCHS as u64)
            .and_then(|n| state.adam_steps.checked_add(n))
            .is_some(),
        "Adam step count overflow"
    );
    ensure!(
        updates
            .checked_mul(episode_count as u64)
            .and_then(|n| state.episodes_seen.checked_add(n))
            .is_some(),
        "episode count overflow"
    );
    println!(
        "Loaded checkpoint {} with {} Adam steps. Frame storage: {}.",
        state.update,
        state.adam_steps,
        storage.as_str()
    );
    let mode = match storage {
        FrameStorage::Ram => CaptureMode::Ram,
        FrameStorage::Gpu => CaptureMode::Direct,
    };
    let mut capture = Capture::open(&runtime, &game, &output, mode, &base_device)?;
    if capture.two_axes || env::var("CS16_PPO_RANDOM_START_PITCH").is_ok_and(|value| value == "1") {
        capture.random_start_seed = Some(state.seed);
    }
    let pitches = preflight(&mut capture, &output)?;
    let before = evaluate(
        &mut capture,
        &state.policy,
        &base_device,
        &pitches,
        eval_count,
    )?;
    write_json(&output.join("evaluation-initial.json"), &before)?;
    println!("Initial evaluation complete ({} attempts).", before.len());

    if let Some(recording) = recording {
        let rollout_seed = state.seed.wrapping_add(state.adam_steps);
        base_device.seed(rollout_seed);
        let (episodes, _) = collect_batch(
            &mut capture,
            &state.policy,
            &base_device,
            &pitches,
            state.episodes_seen,
            episode_count,
        )?;
        frame_ppo_replay::record(&recording, state.update, rollout_seed, &episodes, capture.allowed_actions())?;
        capture.finish()?;
        println!("Live rollout written to {}.", recording.display());
        return Ok(());
    }
    let mut progress = OpenOptions::new()
        .create_new(true)
        .append(true)
        .open(output.join("progress.jsonl"))?;
    for index in 0..updates {
        let initial_update = state.update;
        let initial_steps = state.adam_steps;
        let rollout_seed = state.seed.wrapping_add(initial_steps);
        let optimizer_source = match (initial_steps, index) {
            (0, _) => "fresh_adam",
            (_, 0) => "restored_adam",
            _ => "continued_adam",
        };
        base_device.seed(rollout_seed);
        let capture_before = capture.stats;
        let collect_started = Instant::now();
        let (episodes, attempts) = collect_batch(
            &mut capture,
            &state.policy,
            &base_device,
            &pitches,
            state.episodes_seen,
            episode_count,
        )?;
        let collect_seconds = collect_started.elapsed().as_secs_f64();
        let hip_frames = capture.stats.hip_frames - capture_before.hip_frames;
        let host_frames = capture.stats.host_frames - capture_before.host_frames;
        let hip_copy_seconds = capture.stats.hip_copy_seconds - capture_before.hip_copy_seconds;
        ensure!(
            hip_frames + host_frames == attempts.iter().map(|report| report.steps).sum::<usize>()
                && (mode != CaptureMode::Direct || host_frames == 0),
            "collected frame transport counters do not match the batch"
        );
        let update_started = Instant::now();
        let (policy, stats) = frame_ppo_update::update(
            state.policy,
            &mut state.optimizer,
            &episodes,
            &training_device,
            UpdateOptions {
                epochs: EPOCHS,
                freeze_cnn,
                allowed_actions: capture.allowed_actions(),
                frame_chunk,
                profile_stages: false,
                batched_gru,
                joint_cnn_backward: false,
                block_cnn_checkpoint: false,
            },
        )
        .map_err(|error| anyhow::anyhow!("{error}"))?;
        let update_seconds = update_started.elapsed().as_secs_f64();
        drop(episodes);
        state.policy = policy;
        state.update += 1;
        state.adam_steps += EPOCHS as u64;
        state.episodes_seen += attempts.len() as u64;
        let checkpoint = state.update;
        let name = format!("checkpoint-{checkpoint:05}.bpk");
        state.save(&output.join(&name))?;
        let record = json!({
            "mode": "burn_rocm_frames", "update": checkpoint, "checkpoint": name,
            "epochs": EPOCHS, "seed": state.seed, "rollout_seed": rollout_seed,
            "frame_storage": storage.as_str(), "initial_update": initial_update,
            "decision_every_frames": capture.decision_every_frames,
            "cnn_frozen": freeze_cnn,
            "short_hold_bonuses": if capture.short_hold_bonus { SHORT_HOLD_BONUSES.as_slice() } else { &[] },
            "random_start_pitch": capture.random_start_seed.is_some(),
            "random_start_yaw": capture.two_axes,
            "allowed_actions": capture.allowed_actions(),
            "miss_penalty_per_second": capture.miss_penalty_per_second,
            "frame_transport": if mode == CaptureMode::Direct { "d3d12_hip_d2d" } else { "host_tcp" },
            "gpu_capture_frames": hip_frames, "host_pixel_bytes": host_frames * FRAME_BYTES,
            "hip_copy_seconds": hip_copy_seconds,
            "optimizer": optimizer_source, "adam_steps_before": initial_steps, "adam_steps": state.adam_steps,
            "episodes": episode_count, "episodes_seen": state.episodes_seen, "terminal_episodes": attempts.len(),
            "observations": stats.frames, "decisions": stats.decisions, "bgra_bytes": stats.frames * FRAME_BYTES,
            "collect_seconds": collect_seconds, "update_seconds": update_seconds, "info": attempts,
            "parity_max_error": parity_max_error, "stats": stats,
        });
        writeln!(progress, "{record}")?;
        progress.flush()?;
        println!(
            "Updated checkpoint {checkpoint}. {} frames, {} decisions, {} Adam steps.",
            stats.frames, stats.decisions, state.adam_steps
        );
    }
    let after = evaluate(
        &mut capture,
        &state.policy,
        &base_device,
        &pitches,
        eval_count,
    )?;
    write_json(&output.join("evaluation.json"), &after)?;
    let capture_stats = capture.stats;
    let last_sequence = capture.last_sequence;
    capture.finish()?;
    write_json(
        &output.join("capture-summary.json"),
        &json!({
            "transport": if mode == CaptureMode::Direct { "d3d12_hip_d2d" } else { "host_tcp" },
            "gpu_capture_frames": capture_stats.hip_frames,
            "host_capture_frames": capture_stats.host_frames,
            "host_pixel_bytes": capture_stats.host_frames * FRAME_BYTES,
            "hip_copy_seconds": capture_stats.hip_copy_seconds,
            "last_gpu_sequence": last_sequence,
        }),
    )?;
    println!("Final evaluation complete ({} attempts).", after.len());
    Ok(())
}
