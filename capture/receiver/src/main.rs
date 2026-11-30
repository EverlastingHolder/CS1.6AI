//! Локальный приёмник кадров. Экспорт D3D12 BGRA8 в HIP, без ML runtime.
mod backbuffer_source;
mod direct_control;
mod gpu_device;
mod gpu_preprocess;
mod profile;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};
use anyhow::{Context, Result, bail, ensure};
use serde_json::json;
use windows::Win32::Media::{timeBeginPeriod, timeEndPeriod};
use windows::Win32::System::Performance::QueryPerformanceCounter;
use windows::Win32::System::Threading::GetCurrentProcessId;
use backbuffer_source::{BackbufferFrame, BackbufferSource};
use direct_control::DirectControl;
use gpu_device::GraphicsDevice;
use gpu_preprocess::GpuPreprocessor;
use profile::stamp;
use game_bridge::{AimBridge, state_json, BRIDGE_ADDRESS, ATTEMPT_MS};
const WIDTH: usize = 1280;
const HEIGHT: usize = 720;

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

fn next_frame_after(
    source: &mut BackbufferSource, minimum_qpc: i64, mut trace: Option<&mut Vec<serde_json::Value>>,
) -> Result<BackbufferFrame> {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        ensure!(!remaining.is_zero(), "timed out draining older GPU frames");
        let frame = source
            .next(remaining)?
            .context("timed out waiting for a GPU frame after the aim command")?;
        if let Some(rows) = trace.as_deref_mut() {
            let native = frame.native_profile.context("missing profile sample for published frame")?;
            rows.push(json!({
                "sequence": frame.sequence, "swap": native.swap, "snapshot_swap": frame.swap_count,
                "width": frame.source_width, "height": frame.source_height,
                "ready": frame.ready_qpc, "native": native.qpc, "copy": frame.copy_qpc,
                "metadata_busy": native.metadata_busy, "texture_busy": native.texture_busy,
                "copy_retries": frame.copy_retries,
            }));
        }
        if frame.ready_qpc >= minimum_qpc {
            return Ok(frame);
        }
    }
}

fn write_json_line(stream: &mut TcpStream, value: &serde_json::Value) -> Result<()> {
    serde_json::to_writer(&mut *stream, value)?;
    stream.write_all(b"\n")?;
    stream.flush()?;
    Ok(())
}

struct CommandTrace {
    rx: i64,
    action: [i64; 2],
    local_input: [i64; 2],
    minimum: i64,
    selected: i64,
    sample: [i64; 2],
    preprocess: [i64; 3],
    gpu_ms: Option<f64>,
    candidates: Vec<serde_json::Value>,
}

fn reply(
    consumer: &mut TcpStream, value: serde_json::Value, trace: CommandTrace,
    rows: &mut Vec<serde_json::Value>, command: &str,
) -> Result<()> {
    let tx = stamp(trace.rx != 0);
    write_json_line(consumer, &value)?;
    if tx != 0 {
        let sent = stamp(true);
        rows.push(json!({
            "command": command, "rx": trace.rx, "action": trace.action,
            "local_input": trace.local_input,
            "minimum": trace.minimum, "selected": trace.selected, "sample": trace.sample,
            "preprocess": trace.preprocess, "candidates": trace.candidates,
            "d3d12_gpu_ms": trace.gpu_ms, "tx": tx, "sent": sent, "sequence": value["hip_sequence"],
        }));
    }
    Ok(())
}

fn main() -> Result<()> {
    let result = run();
    if let Err(error) = &result {
        if let Some(path) = std::env::var_os("CS16_CAPTURE_PROFILE") {
            let path = std::path::PathBuf::from(path).with_file_name("receiver-error.txt");
            let _ = std::fs::write(path, format!("{error:#}\n"));
        }
    }
    result
}

fn run() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let pid: u32 = args.next().context("missing game PID")?.parse()?;
    let port: u16 = args.next().context("missing consumer port")?.parse()?;
    ensure!(args.next().is_none() && port != 0, "usage: capture-receiver GAME_PID PORT");
    let listener = TcpListener::bind(BRIDGE_ADDRESS)?;
    let mut consumer = TcpStream::connect(("127.0.0.1", port))?;
    consumer.set_nodelay(true)?;
    consumer.set_read_timeout(Some(Duration::from_secs(600)))?;
    consumer.set_write_timeout(Some(Duration::from_secs(30)))?;
    let mut reader = BufReader::new(consumer.try_clone()?);
    let profile_path = std::env::var_os("CS16_CAPTURE_PROFILE").map(std::path::PathBuf::from);
    let profiling = profile_path.is_some();
    let mut direct = std::env::var_os("CS16_CAPTURE_DIRECT_INBOX")
        .map(|path| DirectControl::open(std::path::Path::new(&path))).transpose()?;
    let movement_probe = std::env::var_os("CS16_CAPTURE_DIRECT_MOVEMENT").is_some();
    ensure!(direct.is_none() || profiling, "direct control requires a diagnostic trace");
    let mut rows = Vec::new();
    let graphics = GraphicsDevice::open(0)?;
    let mut verify_pixels = std::env::var_os("CS16_CAPTURE_VERIFY_PIXELS").is_some();
    let mut preprocess = GpuPreprocessor::new_with_frame_interop(
        &graphics.device, &graphics.queue, WIDTH, HEIGHT, verify_pixels, true,
    )?;
    if profiling { preprocess.enable_profiling()?; }
    let mut source = BackbufferSource::open(pid, &graphics.device, &graphics.queue, profiling)?;
    let _timer = CaptureTimer::start()?;
    source.start(4)?;
    let mut previous_sequence = next_frame(&mut source)?.sequence;
    let mut bridge = AimBridge::accept(&listener)?;
    bridge.wait_for_player()?;
    let (handle, allocation_bytes, frame_bytes) = preprocess.hip_shared_buffer_info()?;
    write_json_line(&mut consumer, &json!({
        "ready": true, "hip_handle": handle, "hip_pid": unsafe { GetCurrentProcessId() },
        "hip_size": allocation_bytes, "hip_bytes": frame_bytes, "hip_type": 5,
        "width": WIDTH, "height": HEIGHT, "format": "BGRA8", "adapter": graphics.name,
    }))?;
    let mut last_action = None;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 { break; }
        let mut trace = CommandTrace {
            rx: stamp(profiling), action: [0; 2], local_input: [0; 2], minimum: 0, selected: 0, sample: [0; 2],
            preprocess: [0; 3], gpu_ms: None, candidates: Vec::new(),
        };
        let command = line.trim();
        if command == "QUIT" {
            if let Some(mailbox) = &mut direct { mailbox.stop()?; }
            bridge.stop();
            reply(&mut consumer, json!({"ok":true}), trace, &mut rows, command)?;
            break;
        }
        if command == "INPUT_FAULT" {
            ensure!(movement_probe, "fault injection requires the movement probe");
            direct.as_mut().context("fault injection requires direct control")?.probe_blocked_stop()?;
            reply(&mut consumer, json!({"ok":true,"error":"mailbox_temp_exists"}), trace, &mut rows, command)?;
            continue;
        }
        if let Some(server_command) = command.strip_prefix("STATE ") {
            let reset = server_command.starts_with("HEADRESET ") || server_command.starts_with("HEADRESETX ");
            if reset {
                if let Some(mailbox) = &mut direct { mailbox.stop()?; }
            }
            trace.action[0] = stamp(profiling);
            let state = bridge.state(server_command)?;
            trace.action[1] = stamp(profiling);
            if reset {
                last_action = None;
            }
            reply(&mut consumer, json!({"state":state_json(state),"frame_bytes":0}), trace, &mut rows, command)?;
            continue;
        }
        let sample_state = if command == "FRAME" { false } else if let Some(text) = command.strip_prefix("INPUT ") {
            ensure!(movement_probe, "input mask requires the movement probe");
            let mailbox = direct.as_mut().context("input mask requires direct control")?;
            let bits = text.parse::<u16>()?;
            let begin = qpc_now()?;
            if mailbox.publish(bits)? { trace.local_input = [begin, qpc_now()?]; }
            true
        } else if let Some(text) = command.strip_prefix("STEP ") {
            let action: usize = text.parse()?;
            ensure!(action <= 4, "unsupported aim-hall action");
            if let Some(mailbox) = &mut direct {
                let bits = if action == 0 { 0 } else { 1 << (action - 1) };
                let begin = qpc_now()?;
                if mailbox.publish(bits)? { trace.local_input = [begin, qpc_now()?]; }
            } else if last_action != Some(action) {
                trace.action[0] = stamp(profiling);
                bridge.state(&format!("STEP {action}"))?;
                trace.action[1] = stamp(profiling);
                last_action = Some(action);
            }
            true
        } else { bail!("unknown capture command: {command}"); };
        let minimum = qpc_now()?;
        trace.minimum = minimum;
        let frame = next_frame_after(&mut source, minimum, profiling.then_some(&mut trace.candidates))?;
        trace.selected = stamp(profiling);
        ensure!(frame.sequence > previous_sequence, "duplicate frame");
        previous_sequence = frame.sequence;
        let mut response = json!({"frame_bytes":0});
        if sample_state {
            trace.sample[0] = stamp(profiling);
            let state = bridge.state("SAMPLE")?;
            trace.sample[1] = stamp(profiling);
            response["state"] = state_json(state);
            if state.ms >= ATTEMPT_MS {
                if let Some(mailbox) = &mut direct {
                    mailbox.stop()?;
                } else if last_action != Some(0) {
                    bridge.state("STEP 0")?;
                    last_action = Some(0);
                }
                reply(&mut consumer, response, trace, &mut rows, command)?;
                continue;
            }
        }
        if verify_pixels {
            // Run the V1 D3D12 readback on the same source texture before the HIP export.
            let reference = preprocess.prepare_center_crop_bgra8(
                &frame.texture, frame.source_width, frame.source_height,
            )?;
            let mut hash = DefaultHasher::new();
            reference.hash(&mut hash);
            response["reference_bgra_hash"] = json!(hash.finish());
            verify_pixels = false;
        }
        preprocess.prepare_center_crop_bgra8_for_hip(
            &frame.texture, frame.source_width, frame.source_height,
            &mut trace.preprocess, &mut trace.gpu_ms,
        )?;
        response["hip_sequence"] = json!(frame.sequence);
        response["ready_qpc"] = json!(frame.ready_qpc);
        reply(&mut consumer, response, trace, &mut rows, command)?;
    }
    if let Some(path) = profile_path { profile::save(&path, &rows)?; }
    Ok(())
}
