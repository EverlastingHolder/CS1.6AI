use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use serde_json::json;
use windows::Win32::Media::{timeBeginPeriod, timeEndPeriod};
use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};

use crate::backbuffer_source::BackbufferSource;
use crate::gpu_device::GraphicsDevice;
use crate::gpu_inference::GpuCnnModel;
use crate::gpu_preprocess::GpuPreprocessor;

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

fn percentile(samples: &[f64], fraction: f64) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[((sorted.len() - 1) as f64 * fraction).ceil() as usize]
}

pub fn run(mut arguments: impl Iterator<Item = String>) -> Result<()> {
    let pid: u32 = arguments.next().context("missing capture PID")?.parse()?;
    let model = PathBuf::from(arguments.next().context("missing CNN model path")?);
    let runtime = PathBuf::from(arguments.next().context("missing ONNX Runtime DLL path")?);
    let report = PathBuf::from(arguments.next().context("missing report path")?);
    ensure!(
        arguments.next().is_none(),
        "unexpected CNN benchmark argument"
    );

    let graphics = GraphicsDevice::open(0)?;
    let mut cnn = GpuCnnModel::open(&model, &runtime, &graphics.device, &graphics.queue)?;
    let mut preprocess = GpuPreprocessor::new(
        &graphics.device,
        &graphics.queue,
        GpuCnnModel::WIDTH as usize,
        GpuCnnModel::HEIGHT as usize,
    )?;
    let mut source = BackbufferSource::open(pid, &graphics.device, &graphics.queue)?;
    let _timer = CaptureTimer::start()?;
    source.start(4)?;
    let warmup = source
        .next(Duration::from_secs(15))?
        .context("timed out waiting for the first GPU frame")?;
    let input = preprocess.prepare_center_crop_flipped(
        &warmup.texture,
        warmup.source_width,
        warmup.source_height,
    )?;
    let _ = cnn.encode(input)?;

    let mut qpc_frequency = 0;
    unsafe { QueryPerformanceFrequency(&mut qpc_frequency) }?;
    ensure!(qpc_frequency > 0, "invalid QPC frequency");
    let mut stage_ms = Vec::new();
    let mut age_ms = Vec::new();
    let mut last_sequence = warmup.sequence;
    let mut last_swap_count = warmup.swap_count;
    let mut last_features = None;
    let start = Instant::now();
    let duration = Duration::from_secs(9);
    while start.elapsed() < duration {
        let frame = source
            .next(Duration::from_secs(2))?
            .context("timed out waiting for a fresh GPU frame")?;
        ensure!(
            frame.sequence > last_sequence,
            "capture returned a duplicate frame"
        );
        ensure!(
            frame.source_width == warmup.source_width
                && frame.source_height == warmup.source_height,
            "the game changed its render dimensions during the benchmark"
        );
        let encode_started = Instant::now();
        let input = preprocess.prepare_center_crop_flipped(
            &frame.texture,
            frame.source_width,
            frame.source_height,
        )?;
        last_features = Some(cnn.encode(input)?);
        stage_ms.push(encode_started.elapsed().as_secs_f64() * 1000.0);
        let mut finished_qpc = 0;
        unsafe { QueryPerformanceCounter(&mut finished_qpc) }?;
        ensure!(
            frame.ready_qpc > 0 && frame.ready_qpc <= finished_qpc,
            "invalid capture timestamp"
        );
        age_ms.push((finished_qpc - frame.ready_qpc) as f64 * 1000.0 / qpc_frequency as f64);
        last_sequence = frame.sequence;
        last_swap_count = frame.swap_count;
    }
    let elapsed = start.elapsed().as_secs_f64();
    let features =
        last_features.context("no CNN features were produced in the measurement interval")?;
    let count = stage_ms.len();
    let published = last_sequence - warmup.sequence;
    let swaps = last_swap_count.saturating_sub(warmup.swap_count);
    let result = json!({
        "mode": "cs_opengl_backbuffer_to_directml_cnn",
        "adapter": graphics.name,
        "source_pid": pid,
        "render_size": [warmup.source_width, warmup.source_height],
        "cnn_input_size": [GpuCnnModel::WIDTH, GpuCnnModel::HEIGHT],
        "gpu_preprocess": "center_crop_floor_1_5_each_side_resize_y_flip",
        "feature_count": features.len(),
        "features_last": features.as_slice(),
        "elapsed_seconds": elapsed,
        "game_swaps": swaps,
        "published_frames": published,
        "cnn_frames": count,
        "game_swap_fps": swaps as f64 / elapsed,
        "published_fps": published as f64 / elapsed,
        "cnn_fps": count as f64 / elapsed,
        "prepare_and_cnn_ms_p50": percentile(&stage_ms, 0.50),
        "prepare_and_cnn_ms_p95": percentile(&stage_ms, 0.95),
        "capture_to_cnn_ms_p50": percentile(&age_ms, 0.50),
        "capture_to_cnn_ms_p95": percentile(&age_ms, 0.95),
        "frame_pixels_on_cpu": false,
    });
    fs::write(&report, serde_json::to_vec_pretty(&result)?)
        .with_context(|| format!("writing {}", report.display()))?;
    println!(
        "CNN processed {count} frames at {:.2} FPS. Report: {}",
        count as f64 / elapsed,
        report.display()
    );
    Ok(())
}
