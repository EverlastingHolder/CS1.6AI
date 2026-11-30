use std::{
    ffi::OsString,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use burn::{module::Module, tensor::Device};
use serde::Serialize;
use serde_json::json;

use super::{
    Capture, CaptureMode, FRAME_BYTES, TrainingState,
    frame_ppo_model::{GpuFrame, Policy},
    write_json,
};

const WARMUP: usize = 2;
const SAMPLES: usize = 16;
const SCENARIO: usize = 8;

#[derive(Clone, Copy, Serialize)]
struct Sample {
    transfer_ms: f64,
    to_features_ms: f64,
}

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn sync(device: &Device) -> Result<()> {
    device.sync().map_err(|error| anyhow::anyhow!("{error:?}"))
}

fn measure(
    model: &Policy,
    device: &Device,
    transfer: impl FnOnce() -> Result<GpuFrame>,
) -> Result<(GpuFrame, Vec<f32>, Sample)> {
    let start = Instant::now();
    let frame = transfer()?;
    sync(device)?;
    let transfer_ms = milliseconds(start.elapsed());
    let features = model
        .encode_gpu_bgra(std::slice::from_ref(&frame), device)
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|error| anyhow::anyhow!("{error:?}"))?;
    let to_features_ms = milliseconds(start.elapsed());
    Ok((
        frame,
        features,
        Sample {
            transfer_ms,
            to_features_ms,
        },
    ))
}

fn check_features(gpu: &[f32], ram: &[f32]) -> Result<f32> {
    ensure!(
        gpu.len() == 288 && ram.len() == 288,
        "unexpected CNN feature count"
    );
    ensure!(
        gpu.iter().chain(ram).all(|value| value.is_finite()),
        "non-finite CNN output"
    );
    let max_diff = gpu
        .iter()
        .zip(ram)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max);
    ensure!(
        max_diff <= 1e-5,
        "CNN max absolute difference {max_diff} exceeds 1e-5"
    );
    Ok(max_diff)
}

fn summarize(samples: &[Sample], metric: impl Fn(&Sample) -> f64) -> serde_json::Value {
    let mut values = samples.iter().map(metric).collect::<Vec<_>>();
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    json!({
        "median": (values[middle - 1] + values[middle]) / 2.0,
        "min": values[0],
        "max": values[values.len() - 1],
    })
}

fn ram_frame(capture: &mut Capture, device: &Device) -> Result<GpuFrame> {
    let reply = capture.request("HIPRAM")?;
    ensure!(
        reply.same_frame == Some(true),
        "RAM baseline did not use the fixed frame"
    );
    let pixels = capture.pixels(reply.frame_bytes)?;
    Ok(Policy::upload_bgra(pixels, device))
}

fn run_probe(capture: &mut Capture, model: &Policy, device: &Device) -> Result<serde_json::Value> {
    capture.reset(SCENARIO)?;
    std::thread::sleep(Duration::from_millis(60));
    let reply = capture.request("HIPPROBE")?;
    let bytes = reply
        .hip_bytes
        .context("producer did not provide packed BGRA size")?;
    ensure!(
        bytes == FRAME_BYTES,
        "unexpected shared BGRA buffer size {bytes}"
    );
    let allocation_bytes = reply
        .hip_size
        .context("producer did not provide shared allocation size")?;
    let handle_type = reply
        .hip_type
        .context("producer did not provide external handle type")?;
    println!(
        "Captured a {bytes}-byte frame, shared allocation {allocation_bytes} bytes, handle type {handle_type}."
    );

    let started = Instant::now();
    let imported = reply.import_frame(device)?;
    let import_ms = milliseconds(started.elapsed());
    println!("Imported the D3D12 buffer in {import_ms:.3} ms.");

    let (gpu, gpu_features, first_gpu) =
        measure(model, device, || imported.copy_to_gpu(bytes, device))?;
    let (ram, ram_features, first_ram) = measure(model, device, || ram_frame(capture, device))?;
    let differing_pixel_bytes = gpu.not_equal(ram).int().sum().into_scalar::<i32>();
    ensure!(
        differing_pixel_bytes == 0,
        "{differing_pixel_bytes} frame bytes differ"
    );
    let mut max_cnn_diff = check_features(&gpu_features, &ram_features)?;
    println!(
        "Compared {bytes} input bytes on GPU and 288 features. Max feature error: {max_cnn_diff:e}."
    );

    let mut gpu_samples = Vec::with_capacity(SAMPLES);
    let mut ram_samples = Vec::with_capacity(SAMPLES);
    for index in 0..(WARMUP + SAMPLES) {
        let direct = || measure(model, device, || imported.copy_to_gpu(bytes, device));
        let mut baseline = || measure(model, device, || ram_frame(capture, device));
        let ((_, gpu_features, gpu), (_, ram_features, ram)) = if index % 2 == 0 {
            let gpu = direct()?;
            (gpu, baseline()?)
        } else {
            let ram = baseline()?;
            (direct()?, ram)
        };
        max_cnn_diff = max_cnn_diff.max(check_features(&gpu_features, &ram_features)?);
        if index >= WARMUP {
            gpu_samples.push(gpu);
            ram_samples.push(ram);
        }
    }
    Ok(json!({
        "status": "verified",
        "scenario": SCENARIO, "frame_sequence": reply.hip_sequence,
        "frame_bytes": bytes, "allocation_bytes": allocation_bytes, "handle_type": handle_type,
        "differing_frame_bytes": differing_pixel_bytes, "cnn_features": 288,
        "max_cnn_absolute_difference": max_cnn_diff, "import_once_ms": import_ms,
        "producer": {"capture_to_ready_ms": reply.ready_ms, "preprocess_ms": reply.prepare_ms,
                     "synchronization": reply.sync},
        "warmup_pairs_after_first_transfer": WARMUP, "sample_pairs": SAMPLES,
        "scope": "One fixed preprocessed game frame. D3D12 was ready before GPU copy; RAM samples include on-demand D3D12 readback and local TCP. End-to-features includes reading 288 scalars for verification.",
        "gpu": { "first": first_gpu, "transfer_ms": summarize(&gpu_samples, |s| s.transfer_ms),
                 "to_features_ms": summarize(&gpu_samples, |s| s.to_features_ms), "samples": gpu_samples },
        "ram": { "first": first_ram, "transfer_ms": summarize(&ram_samples, |s| s.transfer_ms),
                 "to_features_ms": summarize(&ram_samples, |s| s.to_features_ms), "samples": ram_samples },
    }))
}

pub fn run(
    weights: &Path,
    device: &Device,
    mut args: impl Iterator<Item = OsString>,
) -> Result<()> {
    let runtime = PathBuf::from(args.next().context("capture runtime path is required")?);
    let game = PathBuf::from(args.next().context("game executable is required")?);
    let output = PathBuf::from(args.next().context("probe output directory is required")?);
    ensure!(args.next().is_none(), "unexpected HIP probe arguments");
    let state = TrainingState::load(weights, device, 61)?;
    let model = state.policy.valid();
    let report_path = output.join("hip-frame-probe.json");
    ensure!(
        !report_path.exists(),
        "choose a new output directory for the HIP probe"
    );
    let mut capture = Capture::open(&runtime, &game, &output, CaptureMode::Probe, device)?;
    let result = run_probe(&mut capture, &model, device);
    let closed = capture.finish();
    match result {
        Ok(mut report) => {
            closed?;
            report["checkpoint"] = json!(state.update);
            report["device"] = json!(format!("{device:?}"));
            write_json(&report_path, &report)?;
            println!("HIP frame probe results: {}", report_path.display());
            Ok(())
        }
        Err(error) => {
            write_json(
                &report_path,
                &json!({"status": "failed", "error": format!("{error:#}")}),
            )?;
            Err(error)
        }
    }
}
