//! Diagnostic consumer, not an agent. The default path never downloads pixels.
#[path = "hip-smoke/control_probe.rs"]
mod control_probe;
#[path = "hip-smoke/training_probe.rs"]
mod training_probe;
#[path = "hip-smoke/terminal_timing.rs"]
mod terminal_timing;
use anyhow::{Context, Result, ensure};
use capture_hip::ImportedFrame;
use cubecl_hip_sys::{hipSetDevice, hipMalloc, hipFree, hipMemcpy, hipMemcpyKind_hipMemcpyDeviceToHost};
use serde_json::Value;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::{ffi::c_void, io::{BufRead, BufReader, Write}, net::{TcpListener,TcpStream}, process::{Command,Child}, ptr::null_mut, thread, time::{Duration,Instant}};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn QueryPerformanceCounter(value: *mut i64) -> i32;
    fn QueryPerformanceFrequency(value: *mut i64) -> i32;
}

fn stamp(enabled: bool) -> i64 {
    let mut value = 0;
    if enabled {
        assert_ne!(unsafe { QueryPerformanceCounter(&mut value) }, 0);
    }
    value
}

struct Trace {
    rows: Vec<Value>,
    enabled: bool,
    phase: &'static str,
}

fn read_telemetry_luma(
    destination: *mut c_void, bgra: &mut [u8], width: usize, images: &mut Vec<u8>,
) -> Result<()> {
    ensure!(unsafe {
        hipMemcpy(bgra.as_mut_ptr().cast(), destination, bgra.len(), hipMemcpyKind_hipMemcpyDeviceToHost)
    } == 0, "telemetry pixel readback failed");
    for row in bgra.chunks_exact(width * 4).step_by(4) {
        for pixel in row.chunks_exact(4).step_by(4) {
            let luma = 29 * u32::from(pixel[0]) + 150 * u32::from(pixel[1]) + 77 * u32::from(pixel[2]);
            images.push((luma >> 8) as u8);
        }
    }
    Ok(())
}

impl Trace {
    fn request(&mut self, reader: &mut BufReader<TcpStream>, command: &str) -> Result<Value> {
        let start = stamp(self.enabled);
        writeln!(reader.get_mut(), "{command}")?;
        reader.get_mut().flush()?;
        let sent = stamp(self.enabled);
        let mut line = String::new();
        let bytes = reader.read_line(&mut line)?;
        let received = stamp(self.enabled);
        ensure!(bytes > 0, "capture receiver disconnected");
        let value: Value = serde_json::from_str(&line)?;
        if self.enabled {
            let parsed = stamp(true);
            self.rows.push(serde_json::json!({
                "command": command, "phase": self.phase,
                "send": start, "sent": sent, "received": received, "parsed": parsed,
                "request_bytes": command.len()+1, "response_bytes": bytes,
                "sequence": value["hip_sequence"], "ready": value["ready_qpc"], "state": value["state"],
                "snapshot": value["snapshot"],
            }));
        }
        Ok(value)
    }

    unsafe fn copy(&mut self, source: &ImportedFrame, destination: *mut c_void, bytes: usize) -> Result<()> {
        if !self.enabled {
            return unsafe { source.copy_to(destination, bytes) };
        }
        let mut ticks = [0; 3];
        let mut index = 0;
        unsafe { source.copy_to_with_markers(destination, bytes, || {
            ticks[index] = stamp(true);
            index += 1;
        })?; }
        self.rows.last_mut().context("missing request trace")?["hip"] = serde_json::json!(ticks);
        Ok(())
    }

    fn save(&self, path: &std::path::Path) -> Result<()> {
        let mut frequency = 0;
        ensure!(unsafe { QueryPerformanceFrequency(&mut frequency) } != 0, "missing QPC frequency");
        let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
        writeln!(file, "{}", serde_json::json!({"qpc_hz":frequency,
            "training_protocol": std::env::var("CS16_TRAINING_PROTOCOL").unwrap_or_else(|_| "legacy".to_owned())}))?;
        for row in &self.rows {
            serde_json::to_writer(&mut file, row)?;
            file.write_all(b"\n")?;
        }
        file.flush()?;
        Ok(())
    }
}

struct Allocation(*mut c_void);
impl Drop for Allocation { fn drop(&mut self) { unsafe { hipFree(self.0); } } }

struct TimingProbe<'a> {
    trace: &'a mut Trace,
    reader: &'a mut BufReader<TcpStream>,
    imported: &'a ImportedFrame,
    destination: &'a Allocation,
    bytes: usize,
    width: usize,
    last_sequence: &'a mut u64,
}

impl TimingProbe<'_> {
    fn reset(&mut self) -> Result<()> {
        let reset = self.trace.request(self.reader, "STATE HEADRESET 1")?;
        ensure!(reset["state"]["ms"] == 0, "timing reset failed");
        Ok(())
    }

    fn frame(&mut self, command: &str) -> Result<Value> {
        let reply = self.trace.request(self.reader, command)?;
        let sequence = number(&reply, "hip_sequence")?;
        ensure!(sequence > *self.last_sequence && reply["frame_bytes"] == 0,
            "invalid frame in timing matrix");
        unsafe { self.trace.copy(self.imported, self.destination.0, self.bytes)?; }
        *self.last_sequence = sequence;
        Ok(reply)
    }

    fn guard_running(&self, reply: &Value, expected: Option<&Value>) -> Result<Value> {
        let snapshot = reply.get("snapshot").context("v2 timing reply lacks SNAP")?;
        ensure!(snapshot["phase"] == "RUNNING", "timing phase left Running: {reply}");
        let episode = snapshot["episode_id"].clone();
        ensure!(episode.as_i64().is_some_and(|id| id > 0), "invalid timing episode: {reply}");
        if let Some(expected) = expected {
            ensure!(episode == *expected, "timing episode changed: {reply}");
        }
        Ok(episode)
    }

    fn run(&mut self, images: &mut Vec<u8>) -> Result<()> {
        let v2 = std::env::var("CS16_TRAINING_PROTOCOL").ok().as_deref() == Some("2");
        let modes = ["timing-step", "timing-frame", "timing-delayed"];
        for round in 0..6 {
            for phase in modes.into_iter().cycle().skip(round % modes.len()).take(modes.len()) {
                self.trace.phase = phase;
                self.reset()?;
                let initial = self.trace.request(self.reader, "STATE STEP 0")?;
                let episode = if v2 { self.guard_running(&initial, None)? } else { Value::Null };
                for _ in 0..24 {
                    let frame = self.frame(if phase == "timing-step" { "STEP 0" } else { "FRAME" })?;
                    if v2 && phase == "timing-step" {
                        self.guard_running(&frame, Some(&episode))?;
                    }
                    if phase == "timing-delayed" {
                        let sample = self.trace.request(self.reader, "STATE SAMPLE")?;
                        if v2 { self.guard_running(&sample, Some(&episode))?; }
                    }
                }
                if phase == "timing-frame" && v2 {
                    self.trace.phase = "timing-frame-control-sample";
                    let sample = self.trace.request(self.reader, "STATE SAMPLE")?;
                    self.guard_running(&sample, Some(&episode))?;
                    let row = self.trace.rows.last_mut().context("missing frame control sample trace")?;
                    row["metric"] = serde_json::json!(false);
                    row["control_sample"] = serde_json::json!(true);
                }
            }
        }
        let mut bgra = vec![0; self.bytes];
        for (trial, (phase, action)) in (0..6)
            .flat_map(|_| ["timing-hold", "timing-reverse", "timing-alternate"])
            .flat_map(|phase| (1..=4).map(move |action| (phase, action)))
            .enumerate()
        {
            self.trace.phase = phase;
            self.reset()?;
            let opposite = if action % 2 == 0 { action - 1 } else { action + 1 };
            let mut actions = vec![0];
            if phase == "timing-reverse" {
                actions.extend(std::iter::repeat_n(opposite, 6));
            }
            actions.extend((0..8).map(|index| {
                if phase == "timing-alternate" && index % 2 != 0 { opposite } else { action }
            }));
            for (index, action) in actions.into_iter().enumerate() {
                self.frame(&format!("STEP {action}"))?;
                let row = self.trace.rows.last_mut().context("missing timing row")?;
                row["trial"] = serde_json::json!(trial);
                row["index"] = serde_json::json!(index);
                read_telemetry_luma(self.destination.0, &mut bgra, self.width, images)?;
            }
        }
        Ok(())
    }
}

struct Launcher(Child);
impl Drop for Launcher {
    fn drop(&mut self) {
        // Closing the TCP connection lets the receiver and launcher exit normally.
        let deadline = Instant::now()+Duration::from_secs(15);
        while Instant::now()<deadline {
            if self.0.try_wait().ok().flatten().is_some() { return; }
            thread::sleep(Duration::from_millis(100));
        }
        let _=self.0.kill();
        let _=self.0.wait();
    }
}
fn read(reader: &mut BufReader<TcpStream>) -> Result<Value> {
    let mut line=String::new();
    ensure!(reader.read_line(&mut line)? > 0, "capture receiver disconnected");
    Ok(serde_json::from_str(&line)?)
}
fn number(v: &Value, key: &str) -> Result<u64> { v[key].as_u64().with_context(||format!("missing {key}")) }
fn main() -> Result<()> {
    let mut args=std::env::args().skip(1);
    let launcher=args.next().context("missing launcher path")?;
    let game=args.next().context("missing hl.exe path")?;
    let count: usize=args.next().context("missing frame count")?.parse()?;
    let verify=match args.next().as_deref(){None=>false,Some("--verify-pixels")=>true,_=>anyhow::bail!("unknown option")};
    ensure!(args.next().is_none() && count>0, "invalid smoke arguments");
    ensure!(unsafe { hipSetDevice(0) }==0, "cannot select HIP device 0");
    let listener=TcpListener::bind(("127.0.0.1",0))?;
    listener.set_nonblocking(true)?;
    let mut command=Command::new(launcher);
    command.arg(game).arg("--hip")
        .env("CS16_CAPTURE_PORT",listener.local_addr()?.port().to_string())
        .env("CS16_CAPTURE_BACKGROUND","1")
        .env("CS16_CAPTURE_KEEP_GAME_OPEN", if std::env::var_os("CS16_TRAINING_KEEP_GAME").is_some() { "1" } else { "0" })
        .env_remove("CS16_CAPTURE_VERIFY_PIXELS");
    if verify { command.env("CS16_CAPTURE_VERIFY_PIXELS","1"); }
    let mut child=Launcher(command.spawn()?);
    let deadline=Instant::now()+Duration::from_secs(120);
    let stream=loop {
        match listener.accept() {
            Ok((s,_))=>break s,
            Err(e) if e.kind()==std::io::ErrorKind::WouldBlock=>{
                ensure!(child.0.try_wait()?.is_none(),"launcher exited before receiver connected");
                ensure!(Instant::now()<deadline,"receiver connection timed out");
                thread::sleep(Duration::from_millis(100));
            },
            Err(e)=>return Err(e.into())
        }
    };
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(180)))?;
    stream.set_write_timeout(Some(Duration::from_secs(15)))?;
    stream.set_nodelay(true)?;
    let mut reader=BufReader::new(stream);
    let profile_path=std::env::var_os("CS16_CAPTURE_PROFILE").map(std::path::PathBuf::from);
    let telemetry_pixels = std::env::var_os("CS16_CAPTURE_TELEMETRY_PIXELS").is_some();
    let timing_matrix = std::env::var_os("CS16_CAPTURE_TIMING_MATRIX").is_some();
    let terminal_timing = std::env::var_os("CS16_CAPTURE_TERMINAL_TIMING").is_some();
    let control_repeats = match std::env::var("CS16_CAPTURE_CONTROL_MATRIX") {
        Ok(value) => {
            let repeats: usize = value.parse().context("invalid control trial count")?;
            ensure!((1..=8).contains(&repeats), "invalid control trial count");
            Some(repeats)
        }
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => return Err(error.into()),
    };
    ensure!(!telemetry_pixels || profile_path.is_some(), "telemetry pixels require profiling");
    let shared_input_pixel_test = std::env::var_os("CS16_CAPTURE_SHM_SESSION").is_some()
        && std::env::var_os("CS16_CAPTURE_DIRECT_MOVEMENT").is_some()
        && std::env::var_os("CS16_CAPTURE_INPUT_ENDURANCE").is_none();
    ensure!(control_repeats.is_none() || (profile_path.is_some() && !timing_matrix
        && !telemetry_pixels && (!verify || shared_input_pixel_test)),
        "control matrix requires profiling and its own pixel checks");
    ensure!(!timing_matrix || (profile_path.is_some() && !telemetry_pixels && !verify),
        "timing matrix requires profiling and its own pixel checks");
    ensure!(!terminal_timing || (profile_path.is_some() && !timing_matrix && control_repeats == Some(1)
        && std::env::var("CS16_TRAINING_PROTOCOL").ok().as_deref() == Some("2")
        && std::env::var_os("CS16_CAPTURE_SHM_SESSION").is_some()),
        "terminal timing requires v2 SHM control profiling with one repeat");
    let mut trace=Trace { rows: Vec::new(), enabled: profile_path.is_some(), phase: "performance" };
    let ready=read(&mut reader)?;
    ensure!(ready["ready"]==true && ready["format"]=="BGRA8","invalid ready response");
    let bytes=usize::try_from(number(&ready,"hip_bytes")?)?;
    ensure!(bytes==usize::try_from(number(&ready,"width")?*number(&ready,"height")?*4)?,"invalid frame length");
    let imported=ImportedFrame::import(u32::try_from(number(&ready,"hip_pid")?)?,usize::try_from(number(&ready,"hip_handle")?)?,number(&ready,"hip_size")?,u32::try_from(number(&ready,"hip_type")?)?)?;
    let mut ptr=null_mut();
    ensure!(unsafe { hipMalloc(&mut ptr,bytes) }==0 && !ptr.is_null(),"HIP destination allocation failed");
    let destination=Allocation(ptr);
    let initial=trace.request(&mut reader,"STATE HEADRESET 1")?;
    ensure!(initial["state"]["ms"]==0,"reset failed");
    let mut last_sequence=0;
    let mut host_pixel_bytes: u64=0;
    let mut reference_bgra_hash=None;
    let endurance = std::env::var_os("CS16_CAPTURE_INPUT_ENDURANCE").is_some();
    let started=Instant::now();
    for index in 0..count {
        // Periodic neutral updates keep the input path active. Sparse SAMPLE
        // requests keep the fixed-capacity server timing log within its budget.
        let baseline_command = if index == 0 || (endurance && index % 8 != 0) {
            "FRAME"
        } else {
            "STEP 0"
        };
        let mut reply=trace.request(&mut reader,baseline_command)?;
        if reply.get("hip_sequence").is_none() {
            ensure!(reply["state"]["ms"].as_i64().is_some_and(|v|v>=3200),"missing frame before terminal");
            let reset=trace.request(&mut reader,"STATE HEADRESET 1")?;
            ensure!(reset["state"]["ms"]==0,"reset failed");
            reply=trace.request(&mut reader,"FRAME")?;
        }
        let seq=number(&reply,"hip_sequence")?;
        ensure!(seq>last_sequence && reply["frame_bytes"]==0,"stale frame or unexpected CPU payload");
        unsafe { trace.copy(&imported,destination.0,bytes)?; }
        last_sequence=seq;
        if verify && index==0 {
            let mut pixels=vec![0u8;bytes];
            ensure!(unsafe { hipMemcpy(pixels.as_mut_ptr().cast(),destination.0,bytes,hipMemcpyKind_hipMemcpyDeviceToHost) }==0,"diagnostic readback failed");
            ensure!(pixels.chunks_exact(4).all(|p|p[3]==255),"invalid BGRA alpha");
            ensure!(pixels.chunks_exact(4).any(|p|p[..3].iter().any(|&v|v!=0)),"frame is black");
            let mut hash=DefaultHasher::new();
            pixels.as_slice().hash(&mut hash);
            let reference=number(&reply,"reference_bgra_hash")?;
            ensure!(hash.finish()==reference,"HIP BGRA8 differs from the V1 D3D12 readback");
            reference_bgra_hash=Some(format!("{reference:016x}"));
            // One full readback in D3D12 and another in HIP.
            host_pixel_bytes=2*u64::try_from(bytes)?;
        }
    }
    let measurement_seconds = started.elapsed().as_secs_f64();
    if std::env::var_os("CS16_TRAINING_ACCEPTANCE").is_some() {
        training_probe::run(&mut trace, &mut reader)?;
    }
    let mut telemetry_images = Vec::new();
    if timing_matrix || control_repeats.is_some() {
        let width = usize::try_from(number(&ready, "width")?)?;
        let mut probe = TimingProbe {
            trace: &mut trace, reader: &mut reader, imported: &imported,
            destination: &destination, bytes, width, last_sequence: &mut last_sequence,
        };
        if let Some(repeats) = control_repeats {
            control_probe::run(&mut probe, repeats, &mut telemetry_images)?;
        } else {
            probe.run(&mut telemetry_images)?;
        }
        if terminal_timing {
            terminal_timing::run(&mut probe)?;
        }
    } else if trace.enabled {
        // Keep command changes out of the throughput scenario.
        trace.phase = "telemetry";
        let mut bgra = if telemetry_pixels { vec![0; bytes] } else { Vec::new() };
        let width = usize::try_from(number(&ready, "width")?)?;
        let action_samples = if telemetry_pixels { 5 } else { 1 };
        for action in (1..=4).cycle().take(48) {
            ensure!(trace.request(&mut reader, "STATE HEADRESET 1")?["state"]["ms"] == 0, "telemetry reset failed");
            let directed = format!("STEP {action}");
            for command in std::iter::once("STEP 0").chain(std::iter::repeat_n(directed.as_str(), action_samples)) {
                let reply = trace.request(&mut reader, command)?;
                ensure!(number(&reply, "hip_sequence")? > last_sequence && reply["frame_bytes"] == 0,
                    "stale telemetry frame or unexpected CPU payload");
                last_sequence = number(&reply, "hip_sequence")?;
                unsafe { trace.copy(&imported, destination.0, bytes)?; }
                if telemetry_pixels {
                    read_telemetry_luma(destination.0, &mut bgra, width, &mut telemetry_images)?;
                }
            }
        }
    }
    drop(destination);
    imported.close()?;
    if (timing_matrix || control_repeats.is_some()) && std::env::var_os("CS16_CAPTURE_SERVER_TIMING").is_some() {
        trace.phase = "timing-shutdown";
        trace.request(&mut reader, "STATE TIMINGDUMP")?;
    }
    ensure!(trace.request(&mut reader,"QUIT")?["ok"]==true,"quit not acknowledged");
    if let Some(path) = profile_path {
        trace.save(&path.with_file_name("consumer.jsonl"))?;
        if telemetry_pixels || timing_matrix || control_repeats.is_some() {
            std::fs::write(path.with_file_name("telemetry-luma.bin"), telemetry_images)?;
        }
    }
    println!("{}",serde_json::json!({"frames":count,"seconds":measurement_seconds,"last_sequence":last_sequence,"host_pixel_bytes":host_pixel_bytes,"verified_pixels":verify,"reference_bgra_hash":reference_bgra_hash,"frame_transport":"d3d12_hip_d2d"}));
    Ok(())
}
