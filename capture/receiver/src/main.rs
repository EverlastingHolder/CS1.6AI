//! Локальный приёмник кадров. Экспорт D3D12 BGRA8 в HIP, без ML runtime.
mod backbuffer_source;
mod direct_control;
mod gpu_device;
mod gpu_preprocess;
mod profile;
mod shm_control;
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
use shm_control::ShmControl;
use gpu_device::GraphicsDevice;
use gpu_preprocess::GpuPreprocessor;
use profile::stamp;
use game_bridge::{AimBridge, state_json, BRIDGE_ADDRESS};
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

#[cfg(test)]
mod command_validation_tests {
    #[test]
    fn invalid_legacy_state_step_is_rejected_before_episode_start() {
        for text in ["STEP abc", "STEP 5", "STEP 0 extra", "STEP -1"] {
            assert!(super::state_step_needs_start(text, false).is_err());
        }
        assert!(super::state_step_needs_start("STEP 1", true).is_err());
        assert!(super::state_step_needs_start("STEP 0", true).unwrap());
    }

    #[test]
    fn explicit_control_and_sample_do_not_implicitly_start() {
        assert!(!super::state_step_needs_start("CONTROL 999", false).unwrap());
        assert!(!super::state_step_needs_start("SAMPLE", false).unwrap());
        assert!(super::state_step_needs_start("STEP 4", false).unwrap());
    }

    #[test]
    fn known_terminal_suppresses_nonzero_local_input_publication() {
        assert_eq!(super::local_mask_to_publish(0x3ff, false), None);
        assert_eq!(super::local_mask_to_publish(0x3ff, true), Some(0x3ff));
    }
}

fn local_mask_to_publish(mask: u16, start_allowed: bool) -> Option<u16> {
    start_allowed.then_some(mask)
}

fn state_step_needs_start(command: &str, direct: bool) -> Result<bool> {
    let Some(text) = command.strip_prefix("STEP ") else { return Ok(false); };
    let action: usize = text.parse().context("invalid legacy state STEP action")?;
    ensure!(action <= 4 && (!direct || action == 0), "unsupported legacy state STEP action");
    Ok(true)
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

enum LocalInput {
    Cfg(DirectControl),
    Shared(ShmControl),
}

impl LocalInput {
    fn open(pid: u32) -> Result<Option<Self>> {
        let cfg = std::env::var_os("CS16_CAPTURE_DIRECT_INBOX");
        let session = std::env::var_os("CS16_CAPTURE_SHM_SESSION");
        match (cfg, session) {
            (Some(path), None) => Ok(Some(Self::Cfg(DirectControl::open(std::path::Path::new(&path))?))),
            (None, Some(session)) => {
                let session = session.to_str().context("invalid shared input session encoding")?;
                Ok(Some(Self::Shared(ShmControl::open(session, pid)?)))
            }
            (None, None) => Ok(None),
            _ => bail!("select exactly one diagnostic local input transport"),
        }
    }

    fn publish(&mut self, mask: u16) -> Result<bool> {
        match self {
            Self::Cfg(input) => input.publish(mask),
            Self::Shared(input) => input.publish(mask),
        }
    }

    fn stop(&mut self) -> Result<()> {
        match self {
            Self::Cfg(input) => input.stop().map(|_| ()),
            Self::Shared(input) => input.stop().map(|_| ()),
        }
    }
}

impl Drop for LocalInput {
    fn drop(&mut self) {
        // Also runs when a bridge/consumer error unwinds the receive loop.
        // The existing client lease remains the fallback if publication fails.
        let _ = self.stop();
    }
}

fn crash_shared_writer(input: &mut ShmControl, pid: u32) -> Result<serde_json::Value> {
    use std::process::{Command, Stdio};

    let session = std::env::var("CS16_CAPTURE_SHM_SESSION")?;
    let mut child = Command::new(std::env::current_exe()?)
        .arg("--shm-writer-probe")
        .arg(session)
        .arg(pid.to_string())
        .env_remove("CS16_CAPTURE_PROFILE")
        .stdout(Stdio::piped())
        .spawn()?;
    let child_pid = child.id();
    let mut line = String::new();
    let read_result = child.stdout.take().context("missing writer probe stdout").and_then(|stdout| {
        let (sender, received) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut line = String::new();
            let result = BufReader::new(stdout).read_line(&mut line).map(|_| line);
            let _ = sender.send(result);
        });
        line = received.recv_timeout(Duration::from_secs(3))??;
        Ok(())
    });
    let kill = child.kill();
    let outcome = child.wait()?;
    let killed_qpc = qpc_now()?;
    read_result?;
    kill.context("terminating the probe writer")?;
    ensure!(!outcome.success(), "writer probe exited successfully before termination");
    let publication: serde_json::Value = serde_json::from_str(&line).context("missing writer probe publication")?;
    let generation = publication["generation"].as_u64().context("missing writer generation")?;
    let seq = publication["seq"].as_u64().context("missing writer sequence")?;
    let publish_qpc = publication["publish_qpc"].as_i64().context("missing writer publication QPC")?;
    input.adopt_for_probe(generation, seq, 17, publish_qpc)?;
    Ok(json!({"ok":true,"error":"writer_process_terminated","writer_pid":child_pid,
        "writer_publication_qpc":publish_qpc,"writer_exit_qpc":killed_qpc,"writer_seq":seq}))
}

fn run() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let first = args.next().context("missing game PID")?;
    if first == "--shm-writer-probe" {
        let session = args.next().context("missing shared input session")?;
        let pid = args.next().context("missing game PID")?.parse()?;
        ensure!(args.next().is_none(), "unexpected shared input probe arguments");
        let mut writer = ShmControl::attach_for_probe(&session, pid)?;
        let (generation, seq, publish_qpc) = writer.publish_now(17)?;
        writer.wait_applied_ack(generation, seq, Duration::from_secs(1))?;
        println!("{}", json!({"generation": generation, "seq": seq, "publish_qpc": publish_qpc}));
        std::io::stdout().flush()?;
        loop {
            std::thread::park();
        }
    }
    let pid: u32 = first.parse()?;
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
    let mut direct = LocalInput::open(pid)?;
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
    if let Some(LocalInput::Shared(input)) = &direct {
        input.wait_ready(Duration::from_secs(5))?;
    }
    let (handle, allocation_bytes, frame_bytes) = preprocess.hip_shared_buffer_info()?;
    write_json_line(&mut consumer, &json!({
        "ready": true, "hip_handle": handle, "hip_pid": unsafe { GetCurrentProcessId() },
        "hip_size": allocation_bytes, "hip_bytes": frame_bytes, "hip_type": 5,
        "width": WIDTH, "height": HEIGHT, "format": "BGRA8", "adapter": graphics.name,
    }))?;
    let command_result = (|| -> Result<()> {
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
            match &mut direct {
                Some(LocalInput::Cfg(input)) => { input.stop()?; }
                Some(LocalInput::Shared(input)) => {
                    let (generation, seq, _) = input.publish_now(0)?;
                    let applied = input.wait_applied_ack(generation, seq, Duration::from_secs(1));
                    if let Some(path) = &profile_path {
                        input.save(&path.with_file_name("shm-input.json"))?;
                    }
                    applied?;
                }
                None => {}
            }
            bridge.stop();
            reply(&mut consumer, json!({"ok":true}), trace, &mut rows, command)?;
            break;
        }
        if command == "INPUT_FAULT" {
            ensure!(movement_probe, "fault injection requires the movement probe");
            let response = match direct.as_mut().context("fault injection requires local input")? {
                LocalInput::Cfg(input) => {
                    input.probe_blocked_stop()?;
                    json!({"ok":true,"error":"mailbox_temp_exists"})
                }
                LocalInput::Shared(input) => crash_shared_writer(input, pid)?,
            };
            reply(&mut consumer, response, trace, &mut rows, command)?;
            continue;
        }
        if command == "INPUT_RECONNECT" || command == "INPUT_BURST" {
            ensure!(movement_probe, "shared input fault probe requires the movement probe");
            let Some(LocalInput::Shared(input)) = &mut direct else {
                bail!("probe requires shared input");
            };
            if command == "INPUT_RECONNECT" {
                let (generation, seq, _) = input.reconnect()?;
                input.wait_applied_ack(generation, seq, Duration::from_secs(1))?;
            } else {
                input.burst_for_probe([16, 32, 0])?;
            }
            reply(&mut consumer, json!({"ok":true}), trace, &mut rows, command)?;
            continue;
        }
        if let Some(server_command) = command.strip_prefix("STATE ") {
            let reset = server_command.starts_with("HEADRESET ") || server_command.starts_with("HEADRESETX ")
                || server_command.starts_with("RESET ");
            if reset || server_command == "STOP" {
                match &mut direct {
                    Some(LocalInput::Cfg(input)) => { input.stop()?; }
                    Some(LocalInput::Shared(input)) => {
                        let (generation, seq, _) = input.publish_now(0)?;
                        input.wait_applied_ack(generation, seq, Duration::from_secs(1))?;
                    }
                    None => {}
                }
            }
            trace.action[0] = stamp(profiling);
            if bridge.is_v2() && state_step_needs_start(server_command, direct.is_some())? {
                let _ = bridge.start_if_ready()?;
            }
            let state = bridge.state(server_command)?;
            trace.action[1] = stamp(profiling);
            if bridge.is_terminal(&state) {
                if let Some(mailbox) = &mut direct { mailbox.stop()?; }
            }
            if reset {
                last_action = None;
            }
            reply(&mut consumer, json!({"state":state_json(state),"snapshot":bridge.snapshot_json(),"frame_bytes":0}), trace, &mut rows, command)?;
            continue;
        }
        let sample_state = if command == "FRAME" { false } else if let Some(text) = command.strip_prefix("INPUT ") {
            ensure!(movement_probe, "input mask requires the movement probe");
            let bits = text.parse::<u16>()?;
            ensure!(bits <= 0x3ff, "input mask exceeds the supported ten bits");
            let can_publish = bridge.start_if_ready()?;
            let mailbox = direct.as_mut().context("input mask requires direct control")?;
            if let Some(mask) = local_mask_to_publish(bits, can_publish) {
                let begin = qpc_now()?;
                if mailbox.publish(mask)? { trace.local_input = [begin, qpc_now()?]; }
            } else {
                mailbox.stop()?;
            }
            true
        } else if let Some(text) = command.strip_prefix("STEP ") {
            let action: usize = text.parse()?;
            ensure!(action <= 4, "unsupported aim-hall action");
            let can_publish = bridge.start_if_ready()?;
            if let Some(mailbox) = &mut direct {
                let bits = if action == 0 { 0 } else { 1 << (action - 1) };
                if let Some(mask) = local_mask_to_publish(bits, can_publish) {
                    let begin = qpc_now()?;
                    if mailbox.publish(mask)? { trace.local_input = [begin, qpc_now()?]; }
                } else {
                    mailbox.stop()?;
                }
            } else if can_publish && last_action != Some(action) {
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
            response["snapshot"] = json!(bridge.snapshot_json());
            if bridge.is_terminal(&state) {
                if let Some(mailbox) = &mut direct {
                    mailbox.stop()?;
                } else if last_action != Some(0) {
                    bridge.stop();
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
        if let Some(LocalInput::Shared(input)) = &mut direct { input.collect()?; }
    }
    Ok(())
    })();
    if command_result.is_err() {
        // Request local neutral before AimBridge's network cleanup can wait
        // on a failed server. Preserve the partial trace for fault diagnosis.
        if let Some(mailbox) = &mut direct { let _ = mailbox.stop(); }
        if let Some(path) = &profile_path { let _ = profile::save(path, &rows); }
    }
    command_result?;
    if let Some(path) = profile_path { profile::save(&path, &rows)?; }
    Ok(())
}
