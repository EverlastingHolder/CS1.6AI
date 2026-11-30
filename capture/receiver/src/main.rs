//! Локальный приёмник кадров. Экспорт D3D12 BGRA8 в HIP, без ML runtime.
mod backbuffer_source;
mod gpu_device;
mod gpu_preprocess;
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
use gpu_device::GraphicsDevice;
use gpu_preprocess::GpuPreprocessor;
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

fn write_json_line(stream: &mut TcpStream, value: serde_json::Value) -> Result<()> {
    serde_json::to_writer(&mut *stream, &value)?;
    stream.write_all(b"\n")?;
    stream.flush()?;
    Ok(())
}


fn main() -> Result<()> {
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
    let graphics = GraphicsDevice::open(0)?;
    let mut verify_pixels = std::env::var_os("CS16_CAPTURE_VERIFY_PIXELS").is_some();
    let mut preprocess = GpuPreprocessor::new_with_frame_interop(
        &graphics.device, &graphics.queue, WIDTH, HEIGHT, verify_pixels, true,
    )?;
    let mut source = BackbufferSource::open(pid, &graphics.device, &graphics.queue)?;
    let _timer = CaptureTimer::start()?;
    source.start(4)?;
    let mut previous_sequence = next_frame(&mut source)?.sequence;
    let mut bridge = AimBridge::accept(&listener)?;
    bridge.wait_for_player()?;
    let (handle, allocation_bytes, frame_bytes) = preprocess.hip_shared_buffer_info()?;
    write_json_line(&mut consumer, json!({
        "ready": true, "hip_handle": handle, "hip_pid": unsafe { GetCurrentProcessId() },
        "hip_size": allocation_bytes, "hip_bytes": frame_bytes, "hip_type": 5,
        "width": WIDTH, "height": HEIGHT, "format": "BGRA8", "adapter": graphics.name,
    }))?;
    let mut last_action = None;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 { break; }
        let command = line.trim();
        if command == "QUIT" { bridge.stop(); write_json_line(&mut consumer, json!({"ok":true}))?; break; }
        if let Some(server_command) = command.strip_prefix("STATE ") {
            let state = bridge.state(server_command)?;
            if server_command.starts_with("HEADRESET ") || server_command.starts_with("HEADRESETX ") {
                last_action = None;
            }
            write_json_line(&mut consumer, json!({"state":state_json(state),"frame_bytes":0}))?;
            continue;
        }
        let action = if command == "FRAME" { None } else if let Some(text) = command.strip_prefix("STEP ") {
            let action: usize = text.parse()?;
            ensure!(action <= 4, "unsupported aim-hall action");
            if last_action != Some(action) {
                bridge.state(&format!("STEP {action}"))?;
                last_action = Some(action);
            }
            Some(action)
        } else { bail!("unknown capture command: {command}"); };
        let frame = next_frame_after(&mut source, qpc_now()?)?;
        ensure!(frame.sequence > previous_sequence, "duplicate frame");
        previous_sequence = frame.sequence;
        let mut response = json!({"frame_bytes":0});
        if action.is_some() {
            let state = bridge.state("SAMPLE")?;
            response["state"] = state_json(state);
            if state.ms >= ATTEMPT_MS {
                if last_action != Some(0) { bridge.state("STEP 0")?; last_action = Some(0); }
                write_json_line(&mut consumer, response)?;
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
        preprocess.prepare_center_crop_bgra8_for_hip(&frame.texture, frame.source_width, frame.source_height)?;
        response["hip_sequence"] = json!(frame.sequence);
        response["ready_qpc"] = json!(frame.ready_qpc);
        write_json_line(&mut consumer, response)?;
    }
    Ok(())
}
