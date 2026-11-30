//! Runs the frozen CNN + GRU aim policy on frames captured from the CS backbuffer.

use std::fs;
use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use serde_json::json;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::Win32::Media::{timeBeginPeriod, timeEndPeriod};
use windows::Win32::System::Performance::QueryPerformanceCounter;
use windows::Win32::System::Threading::GetCurrentProcessId;

use crate::backbuffer_source::{BackbufferFrame, BackbufferSource};
use crate::gpu_device::GraphicsDevice;
use crate::gpu_inference::{GpuAimPolicy, GpuCnnModel};
use crate::gpu_preprocess::GpuPreprocessor;

const BRIDGE_ADDRESS: &str = "127.0.0.1:27034";
const ATTEMPT_MS: i32 = 3200;
const ATTEMPTS: [i32; 8] = [9, 10, 11, 12, 9, 10, 11, 12];
const ALLOWED_ACTIONS: [usize; 3] = [0, 3, 4];

struct CaptureTimer;

impl CaptureTimer {
    fn start() -> Result<Self> {
        ensure!(
            unsafe { timeBeginPeriod(1) } == 0,
            "could not set capture polling resolution"
        );
        Ok(Self)
    }
}

impl Drop for CaptureTimer {
    fn drop(&mut self) {
        unsafe { timeEndPeriod(1) };
    }
}

struct AimBridge {
    stream: TcpStream,
    reader: BufReader<TcpStream>,
    stopped: bool,
}

#[derive(Clone, Copy, Debug)]
struct AimState {
    ms: i32,
    yaw_deg: f32,
    pitch_deg: f32,
    hitgroup: i32,
    legs_ms: i32,
    body_ms: i32,
    head_ms: i32,
    head_streak_ms: i32,
    longest_head_ms: i32,
    miss_ms: Option<i32>,
}

impl AimBridge {
    fn accept(listener: &TcpListener) -> Result<Self> {
        println!("Waiting for CS aim-hall bridge on {BRIDGE_ADDRESS}");
        let (stream, _) = listener
            .accept()
            .context("accepting CS bridge connection")?;
        stream.set_read_timeout(Some(Duration::from_secs(6)))?;
        stream.set_write_timeout(Some(Duration::from_secs(6)))?;
        stream.set_nodelay(true)?;
        let reader_stream = stream.try_clone()?;
        let mut bridge = Self {
            stream,
            reader: BufReader::new(reader_stream),
            stopped: false,
        };
        ensure!(
            bridge.receive()? == ["READY"],
            "unexpected CS bridge greeting"
        );
        Ok(bridge)
    }

    fn receive(&mut self) -> Result<Vec<String>> {
        let mut line = String::new();
        let bytes = self
            .reader
            .read_line(&mut line)
            .context("reading CS bridge reply")?;
        ensure!(
            bytes > 0 && line.ends_with('\n'),
            "CS bridge closed or sent an incomplete reply"
        );
        let fields = line
            .split_whitespace()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        ensure!(!fields.is_empty(), "CS bridge returned an empty reply");
        if fields[0] == "ERROR" {
            bail!("CS bridge error: {fields:?}");
        }
        Ok(fields)
    }

    fn request(&mut self, command: &str) -> Result<Vec<String>> {
        writeln!(self.stream, "{command}").context("sending CS bridge command")?;
        self.stream.flush().context("flushing CS bridge command")?;
        self.receive()
    }

    fn state(&mut self, command: &str) -> Result<AimState> {
        let fields = self.request(command)?;
        ensure!(
            matches!(fields.len(), 10 | 11) && fields[0] == "STATE",
            "unexpected reply to {command}: {fields:?}"
        );
        let elapsed = fields[1].parse::<i32>()?;
        let yaw = fields[2].parse::<f32>()?;
        let pitch = fields[3].parse::<f32>()?;
        ensure!(
            yaw.is_finite() && pitch.is_finite(),
            "invalid aim angles: {fields:?}"
        );
        let values = fields[4..]
            .iter()
            .map(|value| value.parse::<i32>())
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let state = AimState {
            ms: elapsed,
            yaw_deg: yaw,
            pitch_deg: pitch,
            hitgroup: values[0],
            legs_ms: values[1],
            body_ms: values[2],
            head_ms: values[3],
            head_streak_ms: values[4],
            longest_head_ms: values[5],
            miss_ms: values.get(6).copied(),
        };
        ensure!(
            state.ms >= 0 && (0..=10).contains(&state.hitgroup),
            "invalid aim telemetry: {fields:?}"
        );
        ensure!(
            state.legs_ms >= 0 && state.body_ms >= 0 && state.head_ms >= 0,
            "negative hit-group score: {fields:?}"
        );
        ensure!(
            state.miss_ms.is_none_or(|miss_ms| miss_ms >= 0),
            "negative miss duration: {fields:?}"
        );
        ensure!(
            state.head_streak_ms >= 0
                && state.head_streak_ms <= state.longest_head_ms
                && state.longest_head_ms <= state.head_ms,
            "invalid head streak telemetry: {fields:?}"
        );
        Ok(state)
    }

    fn wait_for_player(&mut self) -> Result<()> {
        let deadline = Instant::now() + Duration::from_secs(120);
        while Instant::now() < deadline {
            match self.request("STATUS")?.as_slice() {
                [status, live] if status == "STATUS" && live == "1" => return Ok(()),
                [status, live] if status == "STATUS" && live == "0" => {
                    thread::sleep(Duration::from_millis(350))
                }
                fields => bail!("unexpected server status: {fields:?}"),
            }
        }
        bail!("no live player joined the aim-hall server")
    }

    fn stop(&mut self) {
        if !self.stopped {
            let _ = self.request("STEP 0");
            self.stopped = true;
        }
    }
}

impl Drop for AimBridge {
    fn drop(&mut self) {
        self.stop();
    }
}

fn next_frame(source: &mut BackbufferSource) -> Result<BackbufferFrame> {
    source
        .next(Duration::from_secs(2))?
        .context("timed out waiting for a fresh GPU frame")
}

fn qpc_now() -> Result<i64> {
    let mut counter = 0;
    unsafe { QueryPerformanceCounter(&mut counter) }?;
    ensure!(counter > 0, "invalid QPC timestamp");
    Ok(counter)
}

fn next_frame_after(source: &mut BackbufferSource, minimum_qpc: i64) -> Result<BackbufferFrame> {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        ensure!(!remaining.is_zero(), "timed out draining older GPU frames");
        let frame = source
            .next(remaining)?
            .context("timed out waiting for a GPU frame after the aim command")?;
        if frame.ready_qpc >= minimum_qpc {
            return Ok(frame);
        }
    }
}

fn infer_frame(
    frame: &BackbufferFrame,
    preprocess: &mut GpuPreprocessor,
    policy: &mut GpuAimPolicy,
    previous_action: usize,
) -> Result<[f32; 9]> {
    let input: &ID3D12Resource = preprocess.prepare_center_crop_flipped(
        &frame.texture,
        frame.source_width,
        frame.source_height,
    )?;
    policy.infer(input, previous_action)
}

fn encode_frame(
    frame: &BackbufferFrame,
    preprocess: &mut GpuPreprocessor,
    encoder: &mut GpuCnnModel,
) -> Result<[f32; GpuCnnModel::FEATURES]> {
    let input: &ID3D12Resource = preprocess.prepare_center_crop_flipped(
        &frame.texture,
        frame.source_width,
        frame.source_height,
    )?;
    encoder.encode(input)
}

fn state_json(state: AimState) -> serde_json::Value {
    json!({
        "ms": state.ms,
        "yaw": state.yaw_deg,
        "pitch": state.pitch_deg,
        "hitgroup": state.hitgroup,
        "legs_ms": state.legs_ms,
        "body_ms": state.body_ms,
        "head_ms": state.head_ms,
        "head_streak_ms": state.head_streak_ms,
        "longest_head_ms": state.longest_head_ms,
        "miss_ms": state.miss_ms,
    })
}

fn write_json_line(stream: &mut TcpStream, value: serde_json::Value) -> Result<()> {
    serde_json::to_writer(&mut *stream, &value)?;
    stream.write_all(b"\n")?;
    stream.flush()?;
    Ok(())
}

fn write_frame_response(
    stream: &mut TcpStream,
    mut value: serde_json::Value,
    pixels: Option<&[u8]>,
) -> Result<()> {
    let frame_bytes = pixels.map_or(0, <[u8]>::len);
    value["frame_bytes"] = json!(frame_bytes);
    serde_json::to_writer(&mut *stream, &value)?;
    stream.write_all(b"\n")?;
    if let Some(pixels) = pixels {
        stream.write_all(pixels)?;
    }
    stream.flush()?;
    Ok(())
}

fn accept_with_timeout(
    listener: &TcpListener,
    timeout: Duration,
    description: &str,
) -> Result<TcpStream> {
    listener.set_nonblocking(true)?;
    let deadline = Instant::now() + timeout;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false)?;
                listener.set_nonblocking(false)?;
                return Ok(stream);
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                ensure!(
                    Instant::now() < deadline,
                    "timed out waiting for {description}"
                );
                thread::sleep(Duration::from_millis(100));
            }
            Err(error) => return Err(error).with_context(|| format!("accepting {description}")),
        }
    }
}

/// Serves GPU-extracted CNN features to the Python PPO trainer while retaining
/// ownership of the game bridge, capture source, and preprocessing resources.
pub fn run_ppo(mut arguments: impl Iterator<Item = String>) -> Result<()> {
    let pid: u32 = arguments.next().context("missing capture PID")?.parse()?;
    let model = PathBuf::from(arguments.next().context("missing CNN encoder ONNX path")?);
    let runtime = PathBuf::from(arguments.next().context("missing ONNX Runtime DLL path")?);
    let trainer_port: u16 = arguments
        .next()
        .context("missing PPO trainer port")?
        .parse()?;
    ensure!(
        arguments.next().is_none(),
        "unexpected aim-ppo-backbuffer argument"
    );

    let bridge_listener =
        TcpListener::bind(BRIDGE_ADDRESS).context("binding the local CS training bridge")?;
    let frame_mode = std::env::var_os("CS16_PPO_FRAMES").is_some_and(|value| value == "1");
    let allowed_actions: &[usize] =
        if std::env::var_os("CS16_PPO_TWO_AXES").is_some_and(|value| value == "1") {
            &[0, 1, 2, 3, 4]
        } else {
            &ALLOWED_ACTIONS
        };
    let hip_direct_mode = std::env::var_os("CS16_PPO_HIP_DIRECT").is_some_and(|value| value == "1");
    ensure!(
        !hip_direct_mode || frame_mode,
        "CS16_PPO_HIP_DIRECT requires CS16_PPO_FRAMES=1"
    );
    // Connect before GPU/session startup so the trainer observes a closed
    // connection if initialization fails.
    let mut trainer = TcpStream::connect(("127.0.0.1", trainer_port))
        .with_context(|| format!("connecting to PPO trainer on port {trainer_port}"))?;
    trainer.set_nodelay(true)?;
    let training_wait = std::env::var("CS16_PPO_TRAINING_WAIT_SECS")
        .ok()
        .and_then(|seconds| seconds.parse::<u64>().ok())
        .filter(|seconds| *seconds > 0)
        .unwrap_or(180);
    trainer.set_read_timeout(Some(Duration::from_secs(training_wait)))?;
    trainer.set_write_timeout(Some(Duration::from_secs(30)))?;
    let trainer_reader = trainer.try_clone()?;
    let mut reader = BufReader::new(trainer_reader);

    let graphics = GraphicsDevice::open(0)?;
    let mut encoder = if frame_mode {
        None
    } else {
        Some(GpuCnnModel::open(
            &model,
            &runtime,
            &graphics.device,
            &graphics.queue,
        )?)
    };
    let hip_probe_mode =
        frame_mode && std::env::var_os("CS16_PPO_HIP_PROBE").is_some_and(|value| value == "1");
    ensure!(
        !hip_probe_mode || !hip_direct_mode,
        "select either the HIP probe or direct transport mode"
    );
    let mut preprocess = GpuPreprocessor::new_with_frame_interop(
        &graphics.device,
        &graphics.queue,
        GpuCnnModel::WIDTH as usize,
        GpuCnnModel::HEIGHT as usize,
        frame_mode && !hip_direct_mode,
        hip_probe_mode || hip_direct_mode,
    )?;
    let mut source = BackbufferSource::open(pid, &graphics.device, &graphics.queue)?;
    let _timer = CaptureTimer::start()?;
    source.start(4)?;
    let mut previous_sequence = next_frame(&mut source)?.sequence;

    let bridge_stream = accept_with_timeout(
        &bridge_listener,
        Duration::from_secs(120),
        "CS bridge connection",
    )?;
    bridge_stream.set_read_timeout(Some(Duration::from_secs(6)))?;
    bridge_stream.set_write_timeout(Some(Duration::from_secs(6)))?;
    bridge_stream.set_nodelay(true)?;
    let bridge_reader = BufReader::new(bridge_stream.try_clone()?);
    let mut bridge = AimBridge {
        stream: bridge_stream,
        reader: bridge_reader,
        stopped: false,
    };
    ensure!(
        bridge.receive()? == ["READY"],
        "unexpected CS bridge greeting"
    );
    bridge.wait_for_player()?;
    let ready = if hip_direct_mode {
        let (handle, allocation_bytes, frame_bytes) = preprocess.hip_shared_buffer_info()?;
        json!({
            "ready": true,
            "hip_handle": handle,
            "hip_pid": unsafe { GetCurrentProcessId() },
            "hip_size": allocation_bytes,
            "hip_bytes": frame_bytes,
            "hip_type": 5,
        })
    } else {
        json!({"ready": true})
    };
    write_json_line(&mut trainer, ready)?;

    let mut last_action = None;
    let mut hip_probe_frame: Option<BackbufferFrame> = None;
    loop {
        let mut command = String::new();
        let bytes = reader
            .read_line(&mut command)
            .context("reading PPO command")?;
        ensure!(bytes > 0, "PPO trainer closed the connection");
        let command = command.trim();
        if command == "QUIT" {
            bridge.stop();
            break;
        }

        if command == "HIPPROBE" {
            ensure!(hip_probe_mode, "HIP probe mode is disabled");
            ensure!(
                hip_probe_frame.is_none(),
                "HIPPROBE already captured a frame"
            );
            let started = Instant::now();
            let minimum_qpc = qpc_now()?;
            let frame = next_frame_after(&mut source, minimum_qpc)?;
            ensure!(
                frame.sequence > previous_sequence,
                "capture returned a duplicate frame"
            );
            previous_sequence = frame.sequence;
            let preprocess_started = Instant::now();
            let (handle, allocation_bytes, frame_bytes) = preprocess
                .prepare_center_crop_bgra8_for_hip(
                    &frame.texture,
                    frame.source_width,
                    frame.source_height,
                )?;
            let preprocess_ms = preprocess_started.elapsed().as_secs_f64() * 1000.0;
            let sequence = frame.sequence;
            hip_probe_frame = Some(frame);
            write_json_line(
                &mut trainer,
                json!({
                    "hip_handle": handle,
                    "hip_pid": unsafe { GetCurrentProcessId() },
                    "hip_size": allocation_bytes,
                    "hip_bytes": frame_bytes,
                    "hip_type": 5,
                    "hip_sequence": sequence,
                    "hip_width": GpuCnnModel::WIDTH,
                    "hip_height": GpuCnnModel::HEIGHT,
                    "prepare_ms": preprocess_ms,
                    "ready_ms": started.elapsed().as_secs_f64() * 1000.0,
                    "sync": "d3d12_fence_wait",
                }),
            )?;
            continue;
        }
        if command == "HIPRAM" {
            ensure!(hip_probe_mode, "HIP probe mode is disabled");
            ensure!(hip_probe_frame.is_some(), "call HIPPROBE before HIPRAM");
            let started = Instant::now();
            let pixels = preprocess.read_current_packed_frame()?;
            write_frame_response(
                &mut trainer,
                json!({
                    "same_frame": true,
                    "readback_ms": started.elapsed().as_secs_f64() * 1000.0,
                }),
                Some(pixels),
            )?;
            continue;
        }

        let response = if let Some(server_command) = command.strip_prefix("STATE ") {
            let state = bridge.state(server_command)?;
            if server_command.starts_with("HEADRESET ") || server_command.starts_with("HEADRESETX ") {
                // The first STEP starts the new trial even if it holds the view.
                last_action = None;
            }
            json!({"state": state_json(state)})
        } else if command == "FRAME" {
            let minimum_qpc = qpc_now()?;
            let frame = next_frame_after(&mut source, minimum_qpc)?;
            ensure!(
                frame.sequence > previous_sequence,
                "capture returned a duplicate frame"
            );
            previous_sequence = frame.sequence;
            if frame_mode {
                if hip_direct_mode {
                    preprocess.prepare_center_crop_bgra8_for_hip(
                        &frame.texture,
                        frame.source_width,
                        frame.source_height,
                    )?;
                    write_frame_response(
                        &mut trainer,
                        json!({"hip_sequence": frame.sequence}),
                        None,
                    )?;
                    continue;
                }
                let pixels = preprocess.prepare_center_crop_bgra8(
                    &frame.texture,
                    frame.source_width,
                    frame.source_height,
                )?;
                write_frame_response(&mut trainer, json!({}), Some(pixels))?;
                continue;
            }
            let features = encode_frame(
                &frame,
                &mut preprocess,
                encoder.as_mut().context("CNN encoder is unavailable")?,
            )?;
            json!({"features": features.as_slice()})
        } else if let Some(action_text) = command.strip_prefix("STEP ") {
            let action: usize = action_text.parse().context("parsing PPO action")?;
            ensure!(
                allowed_actions.contains(&action),
                "unsupported PPO aim action {action}"
            );
            let minimum_qpc = if last_action != Some(action) {
                bridge.state(&format!("STEP {action}"))?;
                last_action = Some(action);
                qpc_now()?
            } else {
                qpc_now()?
            };
            let frame = next_frame_after(&mut source, minimum_qpc)?;
            ensure!(
                frame.sequence > previous_sequence,
                "capture returned a duplicate frame"
            );
            previous_sequence = frame.sequence;
            let state = bridge.state("SAMPLE")?;
            if state.ms >= ATTEMPT_MS {
                if last_action != Some(0) {
                    bridge.state("STEP 0")?;
                    last_action = Some(0);
                }
                if frame_mode {
                    json!({"state": state_json(state)})
                } else {
                    json!({"state": state_json(state), "features": null})
                }
            } else {
                if frame_mode {
                    if hip_direct_mode {
                        preprocess.prepare_center_crop_bgra8_for_hip(
                            &frame.texture,
                            frame.source_width,
                            frame.source_height,
                        )?;
                        write_frame_response(
                            &mut trainer,
                            json!({
                                "state": state_json(state),
                                "hip_sequence": frame.sequence,
                            }),
                            None,
                        )?;
                        continue;
                    }
                    let pixels = preprocess.prepare_center_crop_bgra8(
                        &frame.texture,
                        frame.source_width,
                        frame.source_height,
                    )?;
                    write_frame_response(
                        &mut trainer,
                        json!({"state": state_json(state)}),
                        Some(pixels),
                    )?;
                    continue;
                }
                let features = encode_frame(
                    &frame,
                    &mut preprocess,
                    encoder.as_mut().context("CNN encoder is unavailable")?,
                )?;
                json!({"state": state_json(state), "features": features.as_slice()})
            }
        } else {
            bail!("unknown PPO command: {command}");
        };
        if frame_mode {
            write_frame_response(&mut trainer, response, None)?;
        } else {
            write_json_line(&mut trainer, response)?;
        }
    }
    Ok(())
}

pub fn run(mut arguments: impl Iterator<Item = String>) -> Result<()> {
    let pid: u32 = arguments.next().context("missing capture PID")?.parse()?;
    let model = PathBuf::from(arguments.next().context("missing aim policy ONNX path")?);
    let runtime = PathBuf::from(arguments.next().context("missing ONNX Runtime DLL path")?);
    let report = PathBuf::from(arguments.next().context("missing aim policy report path")?);
    ensure!(
        arguments.next().is_none(),
        "unexpected aim-policy benchmark argument"
    );

    let listener =
        TcpListener::bind(BRIDGE_ADDRESS).context("binding the local CS training bridge")?;
    let graphics = GraphicsDevice::open(0)?;
    let mut policy = GpuAimPolicy::open(&model, &runtime, &graphics.device, &graphics.queue)?;
    let mut preprocess = GpuPreprocessor::new(
        &graphics.device,
        &graphics.queue,
        GpuAimPolicy::WIDTH as usize,
        GpuAimPolicy::HEIGHT as usize,
    )?;
    let mut source = BackbufferSource::open(pid, &graphics.device, &graphics.queue)?;
    let _timer = CaptureTimer::start()?;
    source.start(4)?;
    let first_frame = next_frame(&mut source)?;
    let _ = infer_frame(&first_frame, &mut preprocess, &mut policy, 0)?;
    let render_size = [first_frame.source_width, first_frame.source_height];

    let mut bridge = AimBridge::accept(&listener)?;
    bridge.wait_for_player()?;
    let mut first_head_ms = Vec::new();
    let mut action_counts = [0_u64; 9];
    let mut attempts = Vec::with_capacity(ATTEMPTS.len());
    let mut frame_wait_ms = Vec::new();
    let mut preprocess_policy_ms = Vec::new();
    let mut previous_sequence = first_frame.sequence;

    for (attempt_index, scenario) in ATTEMPTS.into_iter().enumerate() {
        let state = bridge.state(&format!("HEADRESET {scenario}"))?;
        ensure!(
            state.ms == 0 && state.legs_ms == 0 && state.body_ms == 0 && state.head_ms == 0,
            "scenario {scenario} reset retained elapsed time or score: {state:?}"
        );
        ensure!(
            (2..=3).contains(&state.hitgroup),
            "scenario {scenario} did not start on the torso: {state:?}"
        );
        policy.reset();
        let mut previous_action = 0_usize;
        let mut last_action = None;
        thread::sleep(Duration::from_millis(60));
        let mut minimum_qpc = qpc_now()?;
        let mut frame = next_frame_after(&mut source, minimum_qpc)?;
        ensure!(
            frame.sequence > previous_sequence,
            "capture returned a stale frame after reset"
        );
        previous_sequence = frame.sequence;
        let inference_started = Instant::now();
        let mut logits = infer_frame(&frame, &mut preprocess, &mut policy, previous_action)?;
        preprocess_policy_ms.push(inference_started.elapsed().as_secs_f64() * 1000.0);
        let mut first_head = None;
        let mut steps = 0_u64;
        let mut current = state;
        let initial_pitch_deg = state.pitch_deg;

        while current.ms < ATTEMPT_MS {
            ensure!(
                logits.iter().all(|value| value.is_finite()),
                "policy returned non-finite logits"
            );
            let mut action = ALLOWED_ACTIONS[0];
            for candidate in ALLOWED_ACTIONS.into_iter().skip(1) {
                if logits[candidate] > logits[action] {
                    action = candidate;
                }
            }
            action_counts[action] += 1;
            if last_action != Some(action) {
                bridge.state(&format!("STEP {action}"))?;
                last_action = Some(action);
                minimum_qpc = qpc_now()?;
            }
            previous_action = action;

            let capture_started = Instant::now();
            frame = next_frame_after(&mut source, minimum_qpc)?;
            frame_wait_ms.push(capture_started.elapsed().as_secs_f64() * 1000.0);
            ensure!(
                frame.sequence > previous_sequence,
                "capture returned a duplicate frame"
            );
            previous_sequence = frame.sequence;
            let sampled = bridge.state("SAMPLE")?;
            ensure!(
                current.ms <= sampled.ms && sampled.ms <= current.ms + 350,
                "nonmonotonic or delayed aim sample: {} -> {}",
                current.ms,
                sampled.ms
            );
            ensure!(
                sampled.head_ms >= current.head_ms
                    && sampled.longest_head_ms >= current.longest_head_ms,
                "nonmonotonic head telemetry"
            );
            if first_head.is_none() && sampled.head_ms > 0 {
                first_head = Some(sampled.ms);
            }
            current = sampled;
            steps += 1;
            if current.ms < ATTEMPT_MS {
                let inference_started = Instant::now();
                logits = infer_frame(&frame, &mut preprocess, &mut policy, previous_action)?;
                preprocess_policy_ms.push(inference_started.elapsed().as_secs_f64() * 1000.0);
            }
        }
        if last_action != Some(0) {
            bridge.state("STEP 0")?;
        }
        first_head_ms.push(first_head);
        attempts.push(json!({
            "attempt": attempt_index + 1,
            "scenario": scenario,
            "episode_ms": current.ms,
            "initial_pitch_deg": initial_pitch_deg,
            "final_pitch_deg": current.pitch_deg,
            "steps": steps,
            "first_head_ms": first_head,
            "head_ms": current.head_ms,
            "longest_head_ms": current.longest_head_ms,
            "final_head_streak_ms": current.head_streak_ms,
            "legs_ms": current.legs_ms,
            "body_ms": current.body_ms,
        }));
    }
    bridge.stop();
    let total_head_ms: i32 = attempts
        .iter()
        .map(|attempt| attempt["head_ms"].as_i64().unwrap_or(0) as i32)
        .sum();
    let result = json!({
        "mode": "cs_opengl_backbuffer_to_directml_aim_policy",
        "checkpoint": "checkpoint-01387.pt",
        "weights_updated": false,
        "adapter": graphics.name,
        "source_pid": pid,
        "render_size": render_size,
        "model_input_size": [GpuAimPolicy::WIDTH, GpuAimPolicy::HEIGHT],
        "gpu_preprocess": "center_crop_floor_1_5_each_side_resize_y_flip",
        "attempt_count": attempts.len(),
        "attempts": attempts,
        "total_head_ms": total_head_ms,
        "mean_head_ms": total_head_ms as f64 / first_head_ms.len() as f64,
        "attempts_with_head_contact": first_head_ms.iter().filter(|value| value.is_some()).count(),
        "action_counts": action_counts,
        "frame_wait_ms_p50": percentile(&frame_wait_ms, 0.50),
        "frame_wait_ms_p95": percentile(&frame_wait_ms, 0.95),
        "preprocess_and_policy_ms_p50": percentile(&preprocess_policy_ms, 0.50),
        "preprocess_and_policy_ms_p95": percentile(&preprocess_policy_ms, 0.95),
        "frame_pixels_on_cpu": false,
        "hidden_state_reset_each_attempt": true,
    });
    fs::write(&report, serde_json::to_vec_pretty(&result)?)
        .with_context(|| format!("writing {}", report.display()))?;
    println!(
        "Completed {} frozen-policy aim attempts. Total head contact: {} ms. Report: {}",
        attempts.len(),
        total_head_ms,
        report.display()
    );
    Ok(())
}

fn percentile(samples: &[f64], fraction: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[((sorted.len() - 1) as f64 * fraction).ceil() as usize]
}
