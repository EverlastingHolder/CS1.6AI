mod archive_visibility_replay;
mod backbuffer_source;
mod capture;
mod aim_policy_backbuffer;
mod cnn_backbuffer;
mod controller;
mod frame_pipeline;
mod gdi_capture;
mod gpu_capture;
mod gpu_device;
mod gpu_dxgi;
mod gpu_inference;
mod gpu_preprocess;
mod inference;
mod pursuit;
mod record;
mod tactical;
mod torso_continuity;
mod unified_action;
mod unified_trigger_rule;
mod visual_fire;
mod window;

use anyhow::{Context, Result, bail, ensure};
use controller::{Action, FramePolicy, Settings};
use frame_pipeline::FramePipeline;
use gpu_capture::{CAPTURE_API, GpuCapture, GpuCapturedFrame};
use gpu_device::GraphicsDevice;
use gpu_dxgi::DxgiGpuCapture;
use gpu_inference::{FireHead, GpuFrameModel};
use gpu_preprocess::GpuPreprocessor;
use inference::{Detection, OnnxModel};
use pursuit::{AimPursuitConfig, AimPursuitPolicy};
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::io::{self, BufRead, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tactical::{TacticalConfig, TacticalPolicy};
use unified_action::{ForwardShotPrep, UnifiedAction, decode as decode_unified_action};
use unified_trigger_rule::{TriggerInput, UnifiedTriggerRule};
use visual_fire::{FireDecision, VisualFirePolicy};
use window::{InputController, MouseButtonEdge, WindowTarget};
use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
};

struct Options {
    target: WindowTarget,
    model: PathBuf,
    ort_dll: PathBuf,
    device: i32,
    gpu_frames: bool,
    gpu_window: bool,
    cpu_inference: bool,
    gdi_capture: bool,
    benchmark: Option<Duration>,
    settings: Settings,
    learn_fire: bool,
    policy_seed: Option<u64>,
    no_input_delays: bool,
    aim_pursuit: Option<AimPursuitConfig>,
    tactical: Option<TacticalConfig>,
    trace_native: Option<PathBuf>,
    trace_shot_clock: Option<PathBuf>,
    unified_policy: bool,
    unified_no_fire: bool,
    unified_rule_fire: bool,
    unified_forward_shot_prep: bool,
}

impl Options {
    fn parse() -> Result<Option<Self>> {
        let mut args = std::env::args().skip(1);
        let mut values = HashMap::new();
        let mut gpu_frames = false;
        let mut gpu_window = false;
        let mut cpu_inference = false;
        let mut gdi_capture = false;
        let mut learn_fire = false;
        let mut unified_policy = false;
        let mut unified_no_fire = false;
        let mut no_input_delays = false;
        let mut pursuit_file = None;
        let mut tactical_file = None;
        while let Some(key) = args.next() {
            if key == "--help" {
                println!(
                    "duel-vision --window HWND --pid PID --model FILE --ort-dll DLL [--device 0] [--bench-ms 10000] [--gpu-frames [--gpu-window] | --cpu-inference [--gdi-capture]] [--unified-policy [--unified-no-fire] | --learn-fire [--policy-seed N] | --aim-pursuit FILE | --tactical FILE [--learn-fire [--policy-seed N]]] [--no-input-delays] [--trace-native DIR] [--trace-shot-clock DIR]"
                );
                println!("duel-vision replay-visibility INPUT.json OUTPUT.json");
                return Ok(None);
            }
            if key == "--gpu-frames" {
                ensure!(!gpu_frames, "Duplicate option --gpu-frames");
                gpu_frames = true;
                continue;
            }
            if key == "--gpu-window" {
                ensure!(!gpu_window, "Duplicate option --gpu-window");
                gpu_window = true;
                continue;
            }
            if key == "--cpu-inference" {
                ensure!(!cpu_inference, "Duplicate option --cpu-inference");
                cpu_inference = true;
                continue;
            }
            if key == "--gdi-capture" {
                ensure!(!gdi_capture, "Duplicate option --gdi-capture");
                gdi_capture = true;
                continue;
            }
            if key == "--learn-fire" {
                ensure!(!learn_fire, "Duplicate option --learn-fire");
                learn_fire = true;
                continue;
            }
            if key == "--unified-policy" {
                ensure!(!unified_policy, "Duplicate option --unified-policy");
                unified_policy = true;
                continue;
            }
            if key == "--unified-no-fire" {
                ensure!(!unified_no_fire, "Duplicate option --unified-no-fire");
                unified_no_fire = true;
                continue;
            }
            if key == "--aim-pursuit" {
                ensure!(pursuit_file.is_none(), "Duplicate option --aim-pursuit");
                pursuit_file = Some(PathBuf::from(
                    args.next().context("Missing value for --aim-pursuit")?,
                ));
                continue;
            }
            if key == "--tactical" {
                ensure!(!tactical_file.is_some(), "Duplicate option --tactical");
                tactical_file = Some(PathBuf::from(
                    args.next().context("Missing value for --tactical")?,
                ));
                continue;
            }
            if key == "--no-input-delays" {
                ensure!(!no_input_delays, "Duplicate option --no-input-delays");
                no_input_delays = true;
                continue;
            }
            ensure!(key.starts_with("--"), "Expected an option name, got {key}");
            let value = args
                .next()
                .with_context(|| format!("Missing value for {key}"))?;
            ensure!(
                values.insert(key.clone(), value).is_none(),
                "Duplicate option {key}"
            );
        }
        let mut take = |key: &str| {
            values
                .remove(key)
                .with_context(|| format!("Missing option {key}"))
        };
        let hwnd = take("--window")?.parse().context("Invalid window handle")?;
        let pid: u32 = take("--pid")?.parse().context("Invalid process ID")?;
        let target = WindowTarget::from_hwnd(hwnd)?;
        ensure!(
            target.pid == pid,
            "Window does not belong to the selected process"
        );
        let model = PathBuf::from(take("--model")?);
        let ort_dll = PathBuf::from(take("--ort-dll")?);
        let device = values
            .remove("--device")
            .unwrap_or_else(|| "0".into())
            .parse()
            .context("Invalid GPU adapter index")?;
        let policy_seed = values
            .remove("--policy-seed")
            .map(|value| value.parse::<u64>())
            .transpose()
            .context("Invalid policy seed")?;
        let benchmark = values
            .remove("--bench-ms")
            .map(|v| v.parse::<u64>().map(Duration::from_millis))
            .transpose()
            .context("Invalid benchmark duration")?;
        let trace_native = values.remove("--trace-native").map(PathBuf::from);
        let trace_shot_clock = values.remove("--trace-shot-clock").map(PathBuf::from);
        let unified_rule_fire =
            unified_policy && matches!(std::env::var("CS16_UNIFIED_RULE_FIRE").as_deref(), Ok("1"));
        let unified_forward_shot_prep = unified_policy
            && matches!(
                std::env::var("CS16_UNIFIED_FORWARD_SHOT_PREP").as_deref(),
                Ok("1")
            );
        ensure!(
            !unified_forward_shot_prep || !unified_rule_fire && !unified_no_fire,
            "Forward shot preparation requires the unified model trigger"
        );
        if let Some(duration) = benchmark {
            ensure!(
                duration >= Duration::from_secs(1),
                "Benchmark duration must be at least one second"
            );
        }
        let mut settings = Settings::default();
        for (option, field) in [
            ("--confidence", &mut settings.confidence),
            ("--min-width", &mut settings.width_min),
            ("--horizontal-gate", &mut settings.horizontal_gate),
            ("--vertical-gate", &mut settings.vertical_gate),
            ("--mouse-yaw", &mut settings.mouse_yaw),
            ("--mouse-pitch", &mut settings.mouse_pitch),
            ("--focal", &mut settings.focal),
        ] {
            if let Some(value) = values.remove(option) {
                *field = value.parse().with_context(|| format!("Invalid {option}"))?;
                ensure!(
                    field.is_finite() && *field > 0.0 && *field <= 1.0,
                    "Out of range {option}"
                );
            }
        }
        if let Some(option) = values.keys().next() {
            bail!("Unknown option {option}");
        }
        ensure!(
            !gpu_window || gpu_frames,
            "--gpu-window requires --gpu-frames"
        );
        ensure!(
            !unified_no_fire || unified_policy,
            "--unified-no-fire requires --unified-policy"
        );
        ensure!(
            !unified_policy
                || (gpu_frames
                    && !gpu_window
                    && !cpu_inference
                    && !learn_fire
                    && pursuit_file.is_none()
                    && tactical_file.is_none()),
            "--unified-policy requires native DXGI --gpu-frames and conflicts with pursuit, tactical, CPU inference, GPU window capture, and learn-fire"
        );
        ensure!(
            !learn_fire || gpu_frames,
            "--learn-fire requires --gpu-frames"
        );
        ensure!(
            !cpu_inference || (!gpu_frames && !gpu_window && !learn_fire),
            "--cpu-inference conflicts with --gpu-frames, --gpu-window, and --learn-fire"
        );
        ensure!(
            !gdi_capture || cpu_inference,
            "--gdi-capture requires --cpu-inference"
        );
        let aim_pursuit = pursuit_file
            .map(|path| -> Result<AimPursuitConfig> {
                let contents = std::fs::read_to_string(&path)
                    .with_context(|| format!("reading aim-pursuit config {}", path.display()))?;
                let value: Value =
                    serde_json::from_str(&contents).context("parsing aim-pursuit config JSON")?;
                AimPursuitConfig::from_json(&value)
            })
            .transpose()?;
        let tactical = tactical_file
            .map(|path| -> Result<TacticalConfig> {
                let contents = std::fs::read_to_string(&path)
                    .with_context(|| format!("reading tactical config {}", path.display()))?;
                let value: Value =
                    serde_json::from_str(&contents).context("parsing tactical config JSON")?;
                TacticalConfig::from_json(&value)
            })
            .transpose()?;
        ensure!(
            tactical
                .as_ref()
                .is_none_or(|config| config.aim_mouse_timing.is_none())
                || (gpu_frames && !gpu_window),
            "tactical aim_mouse_timing requires native DXGI --gpu-frames"
        );
        ensure!(
            !(aim_pursuit.is_some() && learn_fire)
                && !(aim_pursuit.is_some() && tactical.is_some()),
            "--aim-pursuit cannot be combined with --learn-fire or --tactical"
        );
        ensure!(
            !(tactical.is_some() && learn_fire && no_input_delays),
            "--tactical --learn-fire cannot be combined with --no-input-delays"
        );
        ensure!(
            aim_pursuit.is_none() || gpu_frames || cpu_inference,
            "--aim-pursuit requires --gpu-frames or --cpu-inference for fresh-frame operation"
        );
        ensure!(
            tactical.is_none() || gpu_frames || cpu_inference,
            "--tactical requires --gpu-frames or --cpu-inference for fresh-frame operation"
        );
        ensure!(
            learn_fire || policy_seed.is_none(),
            "--policy-seed requires --learn-fire"
        );
        ensure!(
            trace_native.is_none()
                || (gpu_frames
                    && !gpu_window
                    && benchmark.is_none()
                    && (tactical.is_some() || unified_policy)),
            "--trace-native requires a non-benchmark native DXGI --gpu-frames --tactical or --unified-policy session"
        );
        ensure!(
            trace_shot_clock.is_none()
                || (gpu_frames
                    && !gpu_window
                    && tactical.is_some()
                    && learn_fire
                    && benchmark.is_none()
                    && trace_native.is_none()),
            "--trace-shot-clock requires a non-benchmark native DXGI --gpu-frames --tactical --learn-fire session and cannot be combined with --trace-native"
        );
        Ok(Some(Self {
            target,
            model,
            ort_dll,
            device,
            gpu_frames,
            gpu_window,
            cpu_inference,
            gdi_capture,
            benchmark,
            settings,
            learn_fire,
            policy_seed,
            no_input_delays,
            aim_pursuit,
            tactical,
            trace_native,
            trace_shot_clock,
            unified_policy,
            unified_no_fire,
            unified_rule_fire,
            unified_forward_shot_prep,
        }))
    }
}

struct ObservedFrame {
    size: (u32, u32),
    present_time: i64,
    skipped: u32,
    processing_ms: f32,
    detection: Detection,
    fire_head: Option<FireHead>,
    cover_scores: Option<[f32; 2]>,
    visibility_scores: Option<[f32; 2]>,
    aim_point: Option<[f32; 3]>,
    policy_action: Option<[f32; 9]>,
}

struct VideoMemoryPath {
    model: GpuFrameModel,
    preprocess: GpuPreprocessor,
    capture: GpuCaptureSource,
    adapter_name: String,
}

enum GpuCaptureSource {
    Desktop(DxgiGpuCapture),
    Window(GpuCapture),
}

impl GpuCaptureSource {
    fn capture_fresh(&mut self, timeout: Duration) -> Result<GpuCapturedFrame> {
        match self {
            Self::Desktop(source) => source.capture_fresh(timeout),
            Self::Window(source) => source.capture_fresh(timeout),
        }
    }

    fn backend(&self) -> &'static str {
        match self {
            Self::Desktop(_) => gpu_dxgi::CAPTURE_API,
            Self::Window(_) => CAPTURE_API,
        }
    }
}

enum VisionPath {
    SystemMemory {
        capture: FramePipeline,
        model: OnnxModel,
        provider: &'static str,
    },
    VideoMemory(Box<VideoMemoryPath>),
}

impl VisionPath {
    fn open(options: &Options) -> Result<Self> {
        if options.gpu_frames {
            let gpu = GraphicsDevice::open(options.device)?;
            let model =
                GpuFrameModel::open(&options.model, &options.ort_dll, &gpu.device, &gpu.queue)?;
            ensure!(
                !options.learn_fire || model.has_fire_head(),
                "--learn-fire requires model outputs `fire_features` [1,6] and `fire_logit` [1,1]"
            );
            ensure!(
                !options.unified_policy || model.has_policy_action(),
                "--unified-policy requires model output `policy_action` [1,9]"
            );
            let (width, height) = model.input_size();
            ensure!(
                !options.unified_policy || (width, height) == (2560, 1440),
                "--unified-policy requires native model input dimensions 2560x1440"
            );
            let preprocess = GpuPreprocessor::new(&gpu.device, &gpu.queue, width, height)?;
            let capture = if options.gpu_window {
                GpuCaptureSource::Window(GpuCapture::new(options.target, &gpu.device, &gpu.queue)?)
            } else {
                GpuCaptureSource::Desktop(DxgiGpuCapture::new(
                    options.target,
                    &gpu.device,
                    &gpu.queue,
                )?)
            };
            Ok(Self::VideoMemory(Box::new(VideoMemoryPath {
                model,
                preprocess,
                capture,
                adapter_name: gpu.name,
            })))
        } else {
            let mut model = if options.cpu_inference {
                OnnxModel::open_cpu(&options.model, &options.ort_dll)?
            } else {
                OnnxModel::open(&options.model, options.device, &options.ort_dll)?
            };
            let (width, height) = model.input_size();
            let black = vec![0; width * height * 4];
            for _ in 0..8 {
                model.predict(&black, width, height)?;
            }
            Ok(Self::SystemMemory {
                capture: FramePipeline::new(options.target, options.gdi_capture),
                model,
                provider: if options.cpu_inference {
                    "CPU"
                } else {
                    "DirectML"
                },
            })
        }
    }

    fn start(&self) {
        if let Self::SystemMemory { capture, .. } = self {
            capture.start();
        }
    }

    fn stop(&self) {
        if let Self::SystemMemory { capture, .. } = self {
            capture.stop();
        }
    }

    fn input_size(&self) -> (usize, usize) {
        match self {
            Self::SystemMemory { model, .. } => model.input_size(),
            Self::VideoMemory(path) => path.model.input_size(),
        }
    }

    fn backend(&self) -> &'static str {
        match self {
            Self::SystemMemory { capture, .. } => capture.backend(),
            Self::VideoMemory(path) => path.capture.backend(),
        }
    }

    fn adapter_name(&self) -> Option<&str> {
        match self {
            Self::SystemMemory { .. } => None,
            Self::VideoMemory(path) => Some(&path.adapter_name),
        }
    }

    fn is_video_memory(&self) -> bool {
        matches!(self, Self::VideoMemory(_))
    }

    fn is_native_dxgi(&self) -> bool {
        matches!(self, Self::VideoMemory(path) if matches!(&path.capture, GpuCaptureSource::Desktop(_)))
    }

    fn provider(&self) -> &'static str {
        match self {
            Self::SystemMemory { provider, .. } => provider,
            Self::VideoMemory(_) => "DirectML",
        }
    }

    fn has_cover_head(&self) -> bool {
        match self {
            Self::SystemMemory { .. } => false,
            Self::VideoMemory(path) => path.model.has_cover_head(),
        }
    }

    fn has_visibility_head(&self) -> bool {
        match self {
            Self::SystemMemory { .. } => false,
            Self::VideoMemory(path) => path.model.has_visibility_head(),
        }
    }

    fn has_policy_action(&self) -> bool {
        match self {
            Self::SystemMemory { .. } => false,
            Self::VideoMemory(path) => path.model.has_policy_action(),
        }
    }

    fn check_visibility_config(&self, config: &TacticalConfig) -> Result<()> {
        if config.requires_visibility_head() {
            ensure!(
                self.is_native_dxgi()
                    && self.input_size() == (2560, 1440)
                    && self.has_cover_head()
                    && self.has_visibility_head(),
                "visibility contact mode requires native 2560x1440 DXGI with cover_scores and visibility_scores"
            );
        }
        Ok(())
    }

    fn has_aim_point_head(&self) -> bool {
        match self {
            Self::SystemMemory { .. } => false,
            Self::VideoMemory(path) => path.model.has_aim_point_head(),
        }
    }

    fn read_trace_frame(&mut self) -> Result<Vec<u8>> {
        if let Self::VideoMemory(path) = self {
            if let GpuCaptureSource::Desktop(capture) = &mut path.capture {
                return capture.last_frame_bgra();
            }
        }
        bail!("Native frame trace requires DXGI video-memory capture")
    }

    fn next(&mut self) -> Result<ObservedFrame> {
        let (
            size,
            present_time,
            accumulated_frames,
            started,
            detection,
            fire_head,
            cover_scores,
            visibility_scores,
            aim_point,
            policy_action,
        ) = match self {
            Self::SystemMemory { capture, model, .. } => {
                let frame = capture.next_frame()?;
                let started = Instant::now();
                let detection =
                    model.predict(&frame.bgra, frame.width as usize, frame.height as usize)?;
                (
                    (frame.width, frame.height),
                    frame.last_present_time,
                    frame.accumulated_frames,
                    started,
                    detection,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            }
            Self::VideoMemory(path) => {
                let frame = path.capture.capture_fresh(Duration::from_secs(2))?;
                let started = Instant::now();
                let input = path
                    .preprocess
                    .prepare(&frame.texture, frame.width, frame.height)?;
                let prediction = path.model.predict(input)?;
                (
                    (frame.width, frame.height),
                    frame.last_present_time,
                    frame.accumulated_frames,
                    started,
                    prediction.detection,
                    prediction.fire_head,
                    prediction.cover_scores,
                    prediction.visibility_scores,
                    prediction.aim_point,
                    prediction.policy_action,
                )
            }
        };
        Ok(ObservedFrame {
            size,
            present_time,
            skipped: accumulated_frames.saturating_sub(1),
            processing_ms: started.elapsed().as_secs_f32() * 1000.0,
            detection,
            fire_head,
            cover_scores,
            visibility_scores,
            aim_point,
            policy_action,
        })
    }
}

struct NativeFrameTrace {
    manifest: PathBuf,
    stream: BufWriter<File>,
    last_accepted: Option<bool>,
}

struct UnifiedNativeTrace {
    manifest: PathBuf,
    frames: BufWriter<File>,
    inputs: BufWriter<File>,
    last_accepted: Option<bool>,
    last_attack: Option<bool>,
    features_only: bool,
}

impl UnifiedNativeTrace {
    fn open(root: &Path, qpc_frequency_hz: i64) -> Result<Self> {
        fs::create_dir_all(root).context("creating unified native trace root")?;
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .context("reading trace creation time")?
            .as_nanos();
        let directory =
            fs::canonicalize(root)?.join(format!("round-{}-{stamp}", std::process::id()));
        fs::create_dir(&directory).context("creating unified trace round directory")?;
        let manifest = directory.join("frames.jsonl");
        let features_only = std::env::var("CS16_TRACE_FEATURES_ONLY").as_deref() == Ok("1");
        fs::write(
            directory.join("manifest.json"),
            serde_json::to_vec_pretty(&json!({
                "schema": "cs16-unified-native-v1", "qpc_frequency_hz": qpc_frequency_hz,
                "pixel_format": "BGRA8", "width": 2560, "height": 1440,
                "frames": "frames.jsonl", "inputs": "inputs.jsonl", "features_only": features_only,
                "detection_coordinates": "normalized center x/y and normalized width/height",
                "mouse_coordinates": "signed mouse counts; normalized fields divide by frame width/height"
            }))?,
        )?;
        Ok(Self {
            frames: BufWriter::new(File::create(&manifest)?),
            inputs: BufWriter::new(File::create(directory.join("inputs.jsonl"))?),
            manifest,
            last_accepted: None,
            last_attack: None,
            features_only,
        })
    }

    fn record(
        &mut self,
        vision: &mut VisionPath,
        frame: &ObservedFrame,
        index: usize,
        elapsed_s: f64,
        accepted: bool,
        post_inference_qpc: i64,
        logits: [f32; 9],
        selected: UnifiedAction,
        applied: UnifiedAction,
        input_before_qpc: i64,
        input_after_qpc: i64,
        edge: Option<MouseButtonEdge>,
    ) -> Result<()> {
        ensure!(
            frame.size == (2560, 1440),
            "Unified trace requires native 2560x1440"
        );
        let accepted_changed = self.last_accepted != Some(accepted);
        let attack_changed = self.last_attack != Some(applied.attack);
        let save_pixels = if self.features_only {
            index == 0
        } else {
            index < 32 || index % 12 == 0 || accepted_changed || attack_changed || edge.is_some()
        };
        let pixel_file = if save_pixels {
            let bytes = vision.read_trace_frame()?;
            ensure!(
                bytes.len() == 2560 * 1440 * 4,
                "Incomplete BGRA trace frame"
            );
            let filename = format!("{index:06}.bgra");
            fs::write(self.manifest.with_file_name(&filename), bytes)
                .context("writing unified native pixels")?;
            Some(filename)
        } else {
            None
        };
        let detection = frame.detection;
        let forward = if applied.forward {
            1
        } else if applied.backward {
            -1
        } else {
            0
        };
        let strafe = if applied.right {
            1
        } else if applied.left {
            -1
        } else {
            0
        };
        let selected_forward = if selected.forward {
            1
        } else if selected.backward {
            -1
        } else {
            0
        };
        let selected_strafe = if selected.right {
            1
        } else if selected.left {
            -1
        } else {
            0
        };
        let events = [
            (accepted_changed && accepted).then_some("detection_acquired"),
            (accepted_changed && !accepted).then_some("detection_lost"),
            (attack_changed && applied.attack).then_some("attack_requested"),
            edge.map(|button| {
                if button.pressed {
                    "attack_pressed"
                } else {
                    "attack_released"
                }
            }),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
        serde_json::to_writer(
            &mut self.frames,
            &json!({
                "frame_index": index, "present_qpc": frame.present_time,
                "post_inference_qpc": post_inference_qpc, "input_before_qpc": input_before_qpc,
                "input_after_qpc": input_after_qpc, "time_s": elapsed_s,
                "width": 2560, "height": 1440, "accepted": accepted, "events": events,
                "pixel_file": pixel_file,
                "detection": {"x": detection.x, "y": detection.y, "width": detection.width,
                              "height": detection.height, "confidence": detection.confidence},
                "fire_features": frame.fire_head.map(|head| json!({"features": head.features, "logit": head.logit})),
                "policy_action_logits": logits,
                "selected_action": {"x": selected.x, "y": selected.y,
                    "x_normalized": selected.x as f32 / 2560.0, "y_normalized": selected.y as f32 / 1440.0,
                    "forward": selected_forward, "strafe": selected_strafe, "attack": selected.attack},
                "sent_action": {"forward": forward, "strafe": strafe},
                "applied_action": {"x": applied.x, "y": applied.y, "forward": forward,
                    "strafe": strafe, "attack": applied.attack},
                "button_edge": edge.map(|button| json!({"pressed": button.pressed,
                    "before_qpc": button.before_qpc, "after_qpc": button.after_qpc,
                    "inserted": button.inserted})),
            }),
        )?;
        self.frames.write_all(b"\n")?;
        serde_json::to_writer(
            &mut self.inputs,
            &json!({
                "frame_index": index, "qpc": input_before_qpc, "input_after_qpc": input_after_qpc,
                "forward": forward, "strafe": strafe, "mouse_x": applied.x, "mouse_y": applied.y,
                "attack": applied.attack,
                "attack_edge": edge.map(|button| json!({"pressed": button.pressed,
                    "before_qpc": button.before_qpc, "after_qpc": button.after_qpc,
                    "inserted": button.inserted})),
            }),
        )?;
        self.inputs.write_all(b"\n")?;
        self.last_accepted = Some(accepted);
        self.last_attack = Some(applied.attack);
        Ok(())
    }

    fn record_round_release(
        &mut self,
        before_qpc: i64,
        after_qpc: i64,
        edge: Option<MouseButtonEdge>,
    ) -> Result<()> {
        serde_json::to_writer(
            &mut self.inputs,
            &json!({
                "event": "round_release", "qpc": before_qpc, "input_after_qpc": after_qpc,
                "forward": 0, "strafe": 0, "attack": false,
                "attack_edge": edge.map(|button| json!({"pressed": button.pressed,
                    "before_qpc": button.before_qpc, "after_qpc": button.after_qpc,
                    "inserted": button.inserted})),
            }),
        )?;
        self.inputs.write_all(b"\n")?;
        Ok(())
    }
}

impl NativeFrameTrace {
    fn open(root: &Path) -> Result<Self> {
        fs::create_dir_all(root).context("creating native-frame trace root")?;
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .context("reading the trace creation time")?
            .as_nanos();
        let directory =
            fs::canonicalize(root)?.join(format!("round-{}-{stamp}", std::process::id()));
        fs::create_dir(&directory).context("creating native-frame round directory")?;
        let manifest = directory.join("frames.jsonl");
        Ok(Self {
            stream: BufWriter::new(File::create(&manifest)?),
            manifest,
            last_accepted: None,
        })
    }

    fn record(
        &mut self,
        vision: &mut VisionPath,
        frame: &ObservedFrame,
        index: usize,
        elapsed: f64,
        accepted: bool,
        action: &Action,
    ) -> Result<()> {
        ensure!(
            frame.size == (2560, 1440),
            "Trace requires native 2560x1440"
        );
        let d = frame.detection;
        // Save pixels at confidence transitions as well as periodic context.
        // The input texture remains acquired until the next VisionPath::next.
        let save_pixels = index < 32 || index % 12 == 0 || self.last_accepted != Some(accepted);
        self.last_accepted = Some(accepted);
        let pixel_file = if save_pixels {
            let bytes = vision.read_trace_frame()?;
            ensure!(
                bytes.len() == 2560 * 1440 * 4,
                "Incomplete BGRA trace frame"
            );
            let filename = format!("{index:06}.bgra");
            let destination = self.manifest.with_file_name(&filename);
            fs::write(&destination, bytes).context("writing traced native pixels")?;
            Some(filename)
        } else {
            None
        };
        serde_json::to_writer(
            &mut self.stream,
            &json!({
                "frame_index": index, "present_time": frame.present_time, "time_s": elapsed,
                "width": frame.size.0, "height": frame.size.1,
                "accepted": accepted, "pixel_file": pixel_file,
                "detection": {"x": d.x, "y": d.y, "width": d.width, "height": d.height,
                              "confidence": d.confidence},
                "aim_point": frame.aim_point.map(|[x, y, confidence]| json!({
                    "x": x, "y": y, "confidence": confidence
                })),
                "visibility_scores": frame.visibility_scores,
                "action": {"x": action.x, "y": action.y, "forward": action.forward,
                           "strafe": action.strafe},
            }),
        )?;
        self.stream.write_all(b"\n")?;
        Ok(())
    }
}

struct ShotClockTrace {
    directory: PathBuf,
    shots: BufWriter<File>,
    inputs: BufWriter<File>,
    recent_mouse: VecDeque<Value>,
    pending_mouse: Option<Value>,
}

impl ShotClockTrace {
    fn open(root: &Path, frequency_hz: i64) -> Result<Self> {
        fs::create_dir_all(root).context("creating shot-clock trace root")?;
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .context("reading shot-clock trace creation time")?
            .as_nanos();
        let directory =
            fs::canonicalize(root)?.join(format!("round-{}-{stamp}", std::process::id()));
        fs::create_dir(&directory).context("creating shot-clock round directory")?;
        fs::write(
            directory.join("manifest.json"),
            serde_json::to_vec_pretty(&json!({
                "schema": "cs16-shot-clock-v1", "qpc_frequency_hz": frequency_hz,
                "pixel_format": "BGRA8", "width": 2560, "height": 1440,
                "shots": "shots.jsonl", "inputs": "inputs.jsonl"
            }))?,
        )?;
        Ok(Self {
            shots: BufWriter::new(File::create(directory.join("shots.jsonl"))?),
            inputs: BufWriter::new(File::create(directory.join("inputs.jsonl"))?),
            directory,
            recent_mouse: VecDeque::new(),
            pending_mouse: None,
        })
    }

    fn record_mouse(&mut self, before_qpc: i64, after_qpc: i64, dx: i32, dy: i32) -> Result<()> {
        if dx == 0 && dy == 0 {
            return Ok(());
        }
        let event = json!({"type":"mouse_move", "before_qpc":before_qpc,
            "after_qpc":after_qpc, "dx":dx, "dy":dy});
        self.pending_mouse = Some(event);
        Ok(())
    }

    fn flush_pending_mouse(&mut self) -> Result<()> {
        if let Some(event) = self.pending_mouse.take() {
            self.write_input(&event)?;
            self.recent_mouse.push_back(event);
        }
        while self.recent_mouse.len() > 8 {
            self.recent_mouse.pop_front();
        }
        Ok(())
    }

    fn record_edge(&mut self, edge: MouseButtonEdge, decision_id: Option<u64>) -> Result<()> {
        self.write_input(&json!({"type":"button_edge", "button":"left",
            "pressed":edge.pressed, "before_qpc":edge.before_qpc,
            "after_qpc":edge.after_qpc, "inserted":edge.inserted,
            "decision_id":decision_id}))
    }

    fn record_shot(
        &mut self,
        vision: &mut VisionPath,
        decision: &FireDecision,
        frame_index: usize,
        present_qpc: i64,
        post_inference_qpc: i64,
        requested_qpc: i64,
        dx: i32,
        dy: i32,
        press_edge: Option<MouseButtonEdge>,
    ) -> Result<()> {
        ensure!(
            vision.is_native_dxgi(),
            "Shot-clock trace requires DXGI frames"
        );
        let pixel_file = if press_edge.is_some_and(|edge| edge.pressed && edge.inserted == 1) {
            let pixels = vision.read_trace_frame()?;
            ensure!(
                pixels.len() == 2560 * 1440 * 4,
                "Incomplete BGRA shot frame"
            );
            let filename = format!("shot-{:06}.bgra", decision.decision);
            fs::write(self.directory.join(&filename), pixels)
                .context("writing shot-request BGRA pixels")?;
            Some(filename)
        } else {
            None
        };
        let edge = press_edge.map(|e| {
            json!({"before_qpc":e.before_qpc,
            "after_qpc":e.after_qpc, "inserted":e.inserted})
        });
        let value = json!({
            "decision_id": decision.decision,
            "frame_index": frame_index,
            "last_present_time_qpc": present_qpc,
            "post_inference_qpc": post_inference_qpc,
            "request_qpc": requested_qpc,
            "aim_mouse_dx": dx, "aim_mouse_dy": dy,
            "press_edge": edge,
            "press_sent": press_edge.is_some_and(|e| e.inserted == 1),
            "frame_bgra": pixel_file,
            "preceding_mouse_commands": self.recent_mouse,
            "probability": decision.probability,
            "features": decision.features,
        });
        serde_json::to_writer(&mut self.shots, &value)?;
        self.shots.write_all(b"\n")?;
        self.shots.flush()?;
        Ok(())
    }

    fn write_input(&mut self, value: &Value) -> Result<()> {
        serde_json::to_writer(&mut self.inputs, value)?;
        self.inputs.write_all(b"\n")?;
        self.inputs.flush()?;
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        self.shots.flush()?;
        self.inputs.flush()?;
        Ok(())
    }
}

#[derive(Default)]
struct Metrics {
    cycle_ms: Vec<f32>,
    inference_ms: Vec<f32>,
    skipped_frames: u64,
    fire_requests: usize,
    first_fire_request_s: Option<f64>,
    last_mouse_command_s: Option<f64>,
    mouse_intervals_ms: Vec<f32>,
    mouse_steps_deg: Vec<f32>,
    first_present: Option<i64>,
    last_present: i64,
    capture_size: Option<(u32, u32)>,
    last_detection: Option<Detection>,
    decisions: Vec<Value>,
    tactical_decisions: Vec<Value>,
    mouse_timing: Vec<Value>,
    unified_actions: UnifiedActionCounts,
    unified_selected_actions: UnifiedActionCounts,
}

#[derive(Default)]
struct UnifiedActionCounts {
    forward_frames: usize,
    backward_frames: usize,
    left_frames: usize,
    right_frames: usize,
    mouse_x_frames: usize,
    mouse_y_frames: usize,
    attack_frames: usize,
}

impl UnifiedActionCounts {
    fn record(&mut self, action: UnifiedAction) {
        self.forward_frames += usize::from(action.forward);
        self.backward_frames += usize::from(action.backward);
        self.left_frames += usize::from(action.left);
        self.right_frames += usize::from(action.right);
        self.mouse_x_frames += usize::from(action.x != 0);
        self.mouse_y_frames += usize::from(action.y != 0);
        self.attack_frames += usize::from(action.attack);
    }

    fn json(&self) -> Value {
        json!({
            "forward_frames": self.forward_frames,
            "backward_frames": self.backward_frames,
            "left_frames": self.left_frames,
            "right_frames": self.right_frames,
            "mouse_x_frames": self.mouse_x_frames,
            "mouse_y_frames": self.mouse_y_frames,
            "attack_frames": self.attack_frames,
        })
    }
}

#[derive(Clone, Copy)]
struct SentMouseCommand {
    qpc: i64,
    x: i32,
    y: i32,
}

fn pending_mouse_commands(
    commands: &VecDeque<SentMouseCommand>,
    present_qpc: i64,
) -> ([i64; 2], usize) {
    let mut units = [0i64; 2];
    let mut count = 0;
    for command in commands.iter().filter(|command| command.qpc > present_qpc) {
        units[0] += i64::from(command.x);
        units[1] += i64::from(command.y);
        count += 1;
    }
    (units, count)
}

fn qpc_now() -> Result<i64> {
    let mut value = 0i64;
    // SAFETY: QPC writes one i64 to the valid output pointer.
    unsafe { QueryPerformanceCounter(&mut value) }?;
    Ok(value)
}

fn qpc_frequency() -> Result<i64> {
    let mut value = 0i64;
    // SAFETY: QPF writes one i64 to the valid output pointer.
    unsafe { QueryPerformanceFrequency(&mut value) }?;
    ensure!(
        value > 0,
        "QueryPerformanceFrequency returned a nonpositive rate"
    );
    Ok(value)
}

fn apply_unified_no_fire(mut selected: UnifiedAction, disabled: bool) -> UnifiedAction {
    if disabled {
        selected.attack = false;
    }
    selected
}

fn percentile(values: &[f32], q: f32) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f32::total_cmp);
    let index = ((sorted.len() - 1) as f32 * q).round() as usize;
    Some(sorted[index])
}

fn emit(value: Value) -> Result<()> {
    let mut output = io::stdout().lock();
    serde_json::to_writer(&mut output, &value)?;
    output.write_all(b"\n")?;
    output.flush()?;
    Ok(())
}

fn decision_json(decision: FireDecision, mouse_x: i32, mouse_y: i32, forward: bool) -> Value {
    json!({
        "decision": decision.decision,
        "elapsed_s": decision.elapsed_s,
        "features": decision.features,
        "shoot": decision.shoot,
        "probability": decision.probability,
        "frame_present": decision.frame_present,
        "mouse_x": mouse_x,
        "mouse_y": mouse_y,
        "forward": forward,
    })
}

fn drive(
    vision: &mut VisionPath,
    input: &mut InputController,
    options: &Options,
    commands: Option<&Receiver<String>>,
) -> Result<bool> {
    let settings = options.settings;
    let benchmark = options.benchmark;
    let learn_fire = options.learn_fire;
    let mut pursuit = options.aim_pursuit.map(AimPursuitPolicy::new);
    let mut tactical = options.tactical.clone().map(TacticalPolicy::new);
    let mut policy = FramePolicy::new(settings).with_no_input_delays(options.no_input_delays);
    let mut fire_policy = VisualFirePolicy::new(options.policy_seed.unwrap_or(0x5EED_5EED))
        .with_no_input_delays(options.no_input_delays);
    let mut metrics = Metrics::default();
    let mut unified_trigger_rule = UnifiedTriggerRule::default();
    let mut forward_shot_prep = ForwardShotPrep::default();
    let mouse_timing_enabled = benchmark.is_none()
        && tactical
            .as_ref()
            .is_some_and(|policy| policy.config().aim_mouse_timing.is_some());
    ensure!(
        !mouse_timing_enabled || vision.is_native_dxgi(),
        "tactical aim_mouse_timing requires native DXGI --gpu-frames"
    );
    let timing_qpc_frequency = mouse_timing_enabled.then(qpc_frequency).transpose()?;
    let shot_qpc_frequency = options
        .trace_shot_clock
        .as_ref()
        .map(|_| qpc_frequency())
        .transpose()?;
    let unified_qpc_frequency = (options.unified_policy && options.trace_native.is_some())
        .then(qpc_frequency)
        .transpose()?;
    let mut shot_trace = options
        .trace_shot_clock
        .as_deref()
        .zip(shot_qpc_frequency)
        .map(|(root, frequency)| ShotClockTrace::open(root, frequency))
        .transpose()?;
    let mut sent_mouse_commands = VecDeque::<SentMouseCommand>::new();
    let mut last_timing_present = None;
    let mut last_decision_qpc = None;
    let mut last_sent_qpc = None;
    let mut active_shot_decision = None;
    let mut last_unified_decision: Option<Instant> = None;
    let mut frame_trace = options
        .trace_native
        .as_deref()
        .filter(|_| !options.unified_policy)
        .map(NativeFrameTrace::open)
        .transpose()?;
    let mut unified_trace = options
        .trace_native
        .as_deref()
        .filter(|_| options.unified_policy)
        .zip(unified_qpc_frequency)
        .map(|(root, frequency)| UnifiedNativeTrace::open(root, frequency))
        .transpose()?;
    let started = Instant::now();
    let mut should_exit = false;
    loop {
        if benchmark.is_some_and(|duration| started.elapsed() >= duration) {
            break;
        }
        if let Some(commands) = commands {
            match commands.try_recv() {
                Ok(command) if command == "stop" => break,
                Ok(command) if command == "quit" => {
                    should_exit = true;
                    break;
                }
                Ok(command) => bail!("Unexpected command during play: {command}"),
                Err(TryRecvError::Disconnected) => {
                    should_exit = true;
                    break;
                }
                Err(TryRecvError::Empty) => {}
            }
        }
        let cycle_started = Instant::now();
        let frame = vision.next()?;
        let post_inference_qpc = (shot_trace.is_some() || unified_trace.is_some())
            .then(qpc_now)
            .transpose()?;
        let (decision_qpc, pending_units, pending_count, pending_turn_deg) = if mouse_timing_enabled
        {
            let present_qpc = frame.present_time;
            ensure!(
                present_qpc > 0,
                "DXGI frame has a nonpositive LastPresentTime QPC"
            );
            ensure!(
                last_timing_present.is_none_or(|last| present_qpc > last),
                "DXGI LastPresentTime QPC did not increase monotonically"
            );
            last_timing_present = Some(present_qpc);
            let decision_qpc = qpc_now()?;
            ensure!(
                decision_qpc > present_qpc
                    && last_sent_qpc.is_none_or(|last| decision_qpc > last)
                    && last_decision_qpc.is_none_or(|last| decision_qpc > last),
                "decision QPC is not monotonic after the frame present QPC"
            );
            last_decision_qpc = Some(decision_qpc);
            sent_mouse_commands.retain(|command| command.qpc > present_qpc);
            let (pending_units, pending_count) =
                pending_mouse_commands(&sent_mouse_commands, present_qpc);
            (
                Some(decision_qpc),
                pending_units,
                pending_count,
                [
                    pending_units[0] as f32 * settings.mouse_yaw,
                    pending_units[1] as f32 * settings.mouse_pitch,
                ],
            )
        } else {
            (None, [0, 0], 0, [0.0; 2])
        };
        ensure!(
            *metrics.capture_size.get_or_insert(frame.size) == frame.size,
            "Capture dimensions changed during the measurement"
        );
        metrics.first_present.get_or_insert(frame.present_time);
        metrics.last_present = frame.present_time;
        metrics.inference_ms.push(frame.processing_ms);
        metrics.skipped_frames += u64::from(frame.skipped);
        metrics.last_detection = Some(frame.detection);
        if benchmark.is_none() {
            let elapsed_s = started.elapsed().as_secs_f64();
            let now = elapsed_s as f32;
            let mut timing_adjustment = None;
            let unified_logits = if options.unified_policy {
                ensure!(
                    frame.size == (2560, 1440),
                    "--unified-policy requires native DXGI 2560x1440 frames"
                );
                Some(
                    frame
                        .policy_action
                        .context("unified model output `policy_action` is missing")?,
                )
            } else {
                None
            };
            let selected_unified_action = if let Some(output) = unified_logits {
                let decision_time = Instant::now();
                let dt = last_unified_decision
                    .replace(decision_time)
                    .map_or(0.01, |previous| {
                        decision_time.duration_since(previous).as_secs_f32()
                    });
                Some(decode_unified_action(
                    output,
                    dt,
                    settings.mouse_yaw,
                    settings.mouse_pitch,
                )?)
            } else {
                None
            };
            let unified_action = selected_unified_action.map(|action| {
                metrics.unified_selected_actions.record(action);
                let mut action = action;
                if options.unified_rule_fire {
                    action.attack = unified_trigger_rule.update(TriggerInput {
                        at: Duration::from_secs_f64(elapsed_s),
                        frame_size: frame.size,
                        detection: frame.detection,
                        confidence_gate: settings.confidence,
                    });
                }
                if options.unified_forward_shot_prep {
                    action = forward_shot_prep.apply(action, Duration::from_secs_f64(elapsed_s));
                }
                let action = apply_unified_no_fire(action, options.unified_no_fire);
                metrics.unified_actions.record(action);
                action
            });
            let mut action = if let Some(policy) = tactical.as_mut() {
                ensure!(
                    !policy.config().requires_visibility_head() || frame.size == (2560, 1440),
                    "visibility contact mode requires native 2560x1440 capture"
                );
                policy.set_visibility_scores(frame.visibility_scores);
                let pending_turn =
                    if policy.config().aim_mouse_timing.as_deref() == Some("compensate") {
                        pending_turn_deg
                    } else {
                        [0.0; 2]
                    };
                let action = policy.update_with_visual_aim_and_pending(
                    now,
                    frame.size.0 as f32 / frame.size.1 as f32,
                    settings.focal,
                    frame.detection,
                    settings.confidence,
                    settings.mouse_yaw,
                    settings.mouse_pitch,
                    frame.cover_scores,
                    frame.aim_point,
                    pending_turn,
                );
                timing_adjustment = policy.take_mouse_timing_adjustment();
                action
            } else if let Some(policy) = pursuit.as_mut() {
                policy.update(
                    now,
                    frame.size.0 as f32 / frame.size.1 as f32,
                    settings.focal,
                    frame.detection,
                    settings.confidence,
                    settings.mouse_yaw,
                    settings.mouse_pitch,
                )
            } else if learn_fire {
                policy.update_without_fire(
                    now,
                    frame.size.0 as f32 / frame.size.1 as f32,
                    frame.detection,
                )
            } else if let Some(unified) = unified_action {
                Action {
                    x: unified.x,
                    y: unified.y,
                    forward: unified.forward,
                    strafe: if unified.left {
                        -1
                    } else if unified.right {
                        1
                    } else {
                        0
                    },
                    attack: unified.attack,
                    ..Action::default()
                }
            } else {
                policy.update(
                    now,
                    frame.size.0 as f32 / frame.size.1 as f32,
                    frame.detection,
                )
            };
            if tactical.is_some() {
                ensure!(
                    !action.attack && !action.fire_request,
                    "Tactical policy must never issue a shooting action"
                );
            }
            let decision = if learn_fire {
                let step = if let Some(tactical) = tactical.as_ref() {
                    fire_policy.step_with_eligibility(
                        now,
                        elapsed_s,
                        tactical.learned_fire_eligible(frame.detection),
                        frame.fire_head,
                    )
                } else {
                    fire_policy.step(now, elapsed_s, &policy, frame.detection, frame.fire_head)
                };
                action.attack = step.attack;
                action.fire_request = step.fire_request;
                step.decision
            } else {
                None
            };
            if unified_action.is_none() && action.forward {
                input.key_down(0x57)?;
            } else if unified_action.is_none() {
                input.key_up(0x57)?;
            }
            let mut unified_edge = None;
            let unified_input_before_qpc = unified_action.map(|_| qpc_now()).transpose()?;
            let unified_input_result = if let Some(unified) = unified_action {
                (|| -> Result<()> {
                    if unified.forward {
                        input.key_down(0x57)?;
                    } else {
                        input.key_up(0x57)?;
                    }
                    if unified.backward {
                        input.key_down(0x53)?;
                    } else {
                        input.key_up(0x53)?;
                    }
                    if unified.left {
                        input.key_down(0x41)?;
                    } else {
                        input.key_up(0x41)?;
                    }
                    if unified.right {
                        input.key_down(0x44)?;
                    } else {
                        input.key_up(0x44)?;
                    }
                    Ok(())
                })()
            } else {
                Ok(())
            };
            if let Err(error) = unified_input_result {
                let input_after = qpc_now()?;
                if let (
                    Some(trace),
                    Some(logits),
                    Some(selected),
                    Some(applied),
                    Some(before),
                    Some(post),
                ) = (
                    unified_trace.as_mut(),
                    unified_logits,
                    selected_unified_action,
                    unified_action,
                    unified_input_before_qpc,
                    post_inference_qpc,
                ) {
                    let accepted = frame.detection.confidence >= settings.confidence
                        && frame.detection.width >= settings.width_min;
                    trace.record(
                        vision,
                        &frame,
                        metrics.cycle_ms.len(),
                        elapsed_s,
                        accepted,
                        post,
                        logits,
                        selected,
                        applied,
                        before,
                        input_after,
                        None,
                    )?;
                }
                return Err(error);
            }
            if unified_action.is_none() && (pursuit.is_some() || tactical.is_some()) {
                if action.strafe < 0 {
                    input.key_down(0x41)?;
                } else {
                    input.key_up(0x41)?;
                }
                if action.strafe > 0 {
                    input.key_down(0x44)?;
                } else {
                    input.key_up(0x44)?;
                }
            }
            if let Some(policy) = tactical.as_mut() {
                if let Some(decision) = policy.take_decision() {
                    metrics.tactical_decisions.push(decision);
                }
            }
            let sent_qpc = if mouse_timing_enabled && (action.x != 0 || action.y != 0) {
                let qpc = qpc_now()?;
                ensure!(
                    decision_qpc.is_some_and(|decision| qpc > decision)
                        && last_sent_qpc.is_none_or(|last| qpc > last),
                    "mouse send QPC did not increase monotonically"
                );
                Some(qpc)
            } else {
                None
            };
            if shot_trace.is_some() && (action.x != 0 || action.y != 0) {
                let before = qpc_now()?;
                input.relative_mouse(action.x, action.y)?;
                let after = qpc_now()?;
                shot_trace
                    .as_mut()
                    .unwrap()
                    .record_mouse(before, after, action.x, action.y)?;
            } else {
                if let Err(error) = input.relative_mouse(action.x, action.y) {
                    if unified_action.is_some() {
                        let input_after = qpc_now()?;
                        if let (
                            Some(trace),
                            Some(logits),
                            Some(selected),
                            Some(applied),
                            Some(before),
                            Some(post),
                        ) = (
                            unified_trace.as_mut(),
                            unified_logits,
                            selected_unified_action,
                            unified_action,
                            unified_input_before_qpc,
                            post_inference_qpc,
                        ) {
                            let accepted = frame.detection.confidence >= settings.confidence
                                && frame.detection.width >= settings.width_min;
                            trace.record(
                                vision,
                                &frame,
                                metrics.cycle_ms.len(),
                                elapsed_s,
                                accepted,
                                post,
                                logits,
                                selected,
                                applied,
                                before,
                                input_after,
                                None,
                            )?;
                        }
                    }
                    return Err(error);
                }
            }
            if let Some(qpc) = sent_qpc {
                sent_mouse_commands.push_back(SentMouseCommand {
                    qpc,
                    x: action.x,
                    y: action.y,
                });
                last_sent_qpc = Some(qpc);
            }
            if let Some(policy) = tactical.as_mut() {
                policy.record_sent_mouse(
                    action.x,
                    action.y,
                    settings.mouse_yaw,
                    settings.mouse_pitch,
                );
            }
            if mouse_timing_enabled {
                let adjustment = timing_adjustment.unwrap_or_default();
                metrics.mouse_timing.push(json!({
                    "present_qpc": frame.present_time,
                    "decision_qpc": decision_qpc,
                    "sent_qpc": sent_qpc,
                    "eligible": adjustment.eligible,
                    "candidate_x": if timing_adjustment.is_some() { adjustment.candidate_x } else { action.x },
                    "candidate_y": if timing_adjustment.is_some() { adjustment.candidate_y } else { action.y },
                    "pending_x": pending_units[0],
                    "pending_y": pending_units[1],
                    "pending_count": pending_count,
                    "correction_x_deg": pending_turn_deg[0],
                    "correction_y_deg": pending_turn_deg[1],
                    "applied_correction_x_deg": adjustment.applied_x_deg,
                    "applied_correction_y_deg": adjustment.applied_y_deg,
                    "sent_x": sent_qpc.map_or(0, |_| action.x),
                    "sent_y": sent_qpc.map_or(0, |_| action.y),
                }));
            }
            if action.x != 0 || action.y != 0 {
                let sent_s = started.elapsed().as_secs_f64();
                if let Some(last_s) = metrics.last_mouse_command_s.replace(sent_s) {
                    metrics
                        .mouse_intervals_ms
                        .push(((sent_s - last_s) * 1000.0) as f32);
                }
                let yaw = action.x as f32 * settings.mouse_yaw;
                let pitch = action.y as f32 * settings.mouse_pitch;
                metrics.mouse_steps_deg.push(yaw.hypot(pitch));
            }
            let current_decision_id = decision.as_ref().filter(|d| d.shoot).map(|d| d.decision);
            if let Some(id) = current_decision_id {
                active_shot_decision = Some(id);
            }
            let requested_qpc = if shot_trace.is_some() && current_decision_id.is_some() {
                Some(qpc_now()?)
            } else {
                None
            };
            let button_edge = if unified_trace.is_some() {
                match input.attack_timed(action.attack) {
                    Ok(edge) => {
                        unified_edge = edge;
                        edge
                    }
                    Err(error) => {
                        let input_after = qpc_now()?;
                        let trace_result = if let (
                            Some(trace),
                            Some(logits),
                            Some(selected),
                            Some(applied),
                            Some(before),
                            Some(post),
                        ) = (
                            unified_trace.as_mut(),
                            unified_logits,
                            selected_unified_action,
                            unified_action,
                            unified_input_before_qpc,
                            post_inference_qpc,
                        ) {
                            let accepted = frame.detection.confidence >= settings.confidence
                                && frame.detection.width >= settings.width_min;
                            trace.record(
                                vision,
                                &frame,
                                metrics.cycle_ms.len(),
                                elapsed_s,
                                accepted,
                                post,
                                logits,
                                selected,
                                applied,
                                before,
                                input_after,
                                None,
                            )
                        } else {
                            Ok(())
                        };
                        trace_result?;
                        return Err(error);
                    }
                }
            } else if shot_trace.is_some() {
                input.attack_timed(action.attack)?
            } else {
                input.attack(action.attack)?;
                None
            };
            let unified_input_after_qpc = unified_action.map(|_| qpc_now()).transpose()?;
            if let Some(trace) = shot_trace.as_mut() {
                trace.flush_pending_mouse()?;
            }
            if let (Some(trace), Some(edge)) = (shot_trace.as_mut(), button_edge) {
                let edge_decision = if edge.pressed {
                    current_decision_id
                } else {
                    active_shot_decision
                };
                trace.record_edge(edge, edge_decision)?;
                if !edge.pressed {
                    active_shot_decision = None;
                }
            }
            if let (Some(trace), Some(decision), Some(request_qpc), Some(post_qpc)) = (
                shot_trace.as_mut(),
                decision.as_ref().filter(|d| d.shoot),
                requested_qpc,
                post_inference_qpc,
            ) {
                trace.record_shot(
                    vision,
                    decision,
                    metrics.cycle_ms.len(),
                    frame.present_time,
                    post_qpc,
                    request_qpc,
                    action.x,
                    action.y,
                    button_edge.filter(|edge| edge.pressed),
                )?;
            }
            if action.fire_request {
                metrics.fire_requests += 1;
                metrics
                    .first_fire_request_s
                    .get_or_insert_with(|| started.elapsed().as_secs_f64());
            }
            if let Some(decision) = decision {
                metrics
                    .decisions
                    .push(decision_json(decision, action.x, action.y, action.forward));
            }
            if let Some(trace) = frame_trace.as_mut() {
                let accepted = tactical
                    .as_ref()
                    .context("Native frame trace requires tactical detection state")?
                    .detector_accepted();
                trace.record(
                    vision,
                    &frame,
                    metrics.cycle_ms.len(),
                    elapsed_s,
                    accepted,
                    &action,
                )?;
            }
            if let Some(trace) = unified_trace.as_mut() {
                let accepted = frame.detection.confidence >= settings.confidence
                    && frame.detection.width >= settings.width_min;
                trace.record(
                    vision,
                    &frame,
                    metrics.cycle_ms.len(),
                    elapsed_s,
                    accepted,
                    post_inference_qpc.context("unified trace missing post-inference QPC")?,
                    unified_logits.context("unified trace missing policy logits")?,
                    selected_unified_action.context("unified trace missing selected action")?,
                    unified_action.context("unified trace missing applied action")?,
                    unified_input_before_qpc.context("unified trace missing input-before QPC")?,
                    unified_input_after_qpc.context("unified trace missing input-after QPC")?,
                    unified_edge,
                )?;
            }
            if button_edge.is_some_and(|edge| edge.inserted != 1) {
                bail!("SendInput did not insert the mouse button edge");
            }
        }
        metrics
            .cycle_ms
            .push(cycle_started.elapsed().as_secs_f32() * 1000.0);
    }
    let elapsed = started.elapsed().as_secs_f64();
    if let Some(trace) = shot_trace.as_mut() {
        if let Some(edge) = input.release_all_timed()? {
            trace.record_edge(edge, active_shot_decision)?;
        }
        trace.flush()?;
    } else if let Some(trace) = unified_trace.as_mut() {
        let before_qpc = qpc_now()?;
        let edge = input.release_all_timed()?;
        let after_qpc = qpc_now()?;
        trace.record_round_release(before_qpc, after_qpc, edge)?;
        trace.frames.flush()?;
        trace.inputs.flush()?;
    } else {
        input.release_all()?;
    }
    if let Some(trace) = frame_trace.as_mut() {
        trace.stream.flush()?;
    }
    let frames = metrics.cycle_ms.len();
    let last_detection = metrics
        .last_detection
        .map(|d| [d.x, d.y, d.width, d.height, d.confidence]);
    let mut round_result = json!({
        "event": if benchmark.is_some() { "benchmark" } else { "round" },
        "provider": vision.provider(),
        "capture_api": vision.backend(),
        "frames_in_vram": vision.is_video_memory(),
        "adapter_name": vision.adapter_name(),
        "capture_size": metrics.capture_size,
        "input_size": vision.input_size(),
        "frames": frames,
        "skipped_frames": metrics.skipped_frames,
        "first_present": metrics.first_present,
        "last_present": metrics.last_present,
        "elapsed_s": elapsed,
        "fresh_fps": frames as f64 / elapsed,
        "capture_inference_median_ms": percentile(&metrics.cycle_ms, 0.50),
        "capture_inference_p95_ms": percentile(&metrics.cycle_ms, 0.95),
        "inference_median_ms": percentile(&metrics.inference_ms, 0.50),
        "inference_p95_ms": percentile(&metrics.inference_ms, 0.95),
        "detector_frames": policy.detector_frames,
        "centered_frames": policy.centered_frames,
        "max_confidence": policy.max_confidence,
        "no_input_delays": options.no_input_delays,
        "fire_requests": metrics.fire_requests,
        "first_fire_request_s": metrics.first_fire_request_s,
        "mouse_command_count": metrics.mouse_steps_deg.len(),
        "mouse_interval_min_ms": metrics.mouse_intervals_ms.iter().copied().reduce(f32::min),
        "mouse_interval_median_ms": percentile(&metrics.mouse_intervals_ms, 0.50),
        "requested_turn_median_deg": percentile(&metrics.mouse_steps_deg, 0.50),
        "last_detection": last_detection,
        "decisions": metrics.decisions,
        "tactical_decisions": metrics.tactical_decisions,
        "mouse_timing": timing_qpc_frequency.map(|frequency_hz| json!({
            "frequency_hz": frequency_hz,
            "frames": metrics.mouse_timing,
        })),
        "cover_head": vision.has_cover_head(),
        "visibility_head": vision.has_visibility_head(),
        "aim_point_head": vision.has_aim_point_head(),
        "frame_trace": frame_trace.as_ref().map(|trace| &trace.manifest)
            .or_else(|| unified_trace.as_ref().map(|trace| &trace.manifest)),
        "detector_continuation_frames": tactical.as_ref()
            .map_or(0, TacticalPolicy::detector_continuation_frames),
        "aim_pursuit": pursuit.as_ref().map(|policy| policy.config().json()),
        "tactical": tactical.as_ref().map(|policy| policy.config().json()),
    });
    round_result["policy_action_head"] = json!(vision.has_policy_action());
    round_result["policy_action_output"] =
        json!(vision.has_policy_action().then_some("policy_action"));
    round_result["unified_policy"] = json!(options.unified_policy);
    round_result["unified_no_fire"] = json!(options.unified_no_fire);
    round_result["unified_rule_fire"] = json!(options.unified_rule_fire);
    round_result["unified_rule_fire_taps"] = if options.unified_rule_fire {
        json!(unified_trigger_rule.taps())
    } else {
        Value::Null
    };
    round_result["unified_rule_fire_eligible_frames"] = if options.unified_rule_fire {
        json!(unified_trigger_rule.eligible_frames())
    } else {
        Value::Null
    };
    round_result["unified_model_actions"] = if options.unified_policy {
        metrics.unified_actions.json()
    } else {
        Value::Null
    };
    round_result["unified_selected_actions"] = options
        .unified_policy
        .then(|| metrics.unified_selected_actions.json())
        .unwrap_or(Value::Null);
    round_result["unified_forward_shot_prep"] = json!(options.unified_forward_shot_prep);
    if let Some(trace) = shot_trace.as_ref() {
        round_result["shot_clock_trace"] = json!(trace.directory);
    }
    emit(round_result)?;
    Ok(should_exit)
}

fn main() -> Result<()> {
    let mut arguments = std::env::args().skip(1);
    match arguments.next().as_deref() {
        Some("record") => {
            let _ = unsafe {
                SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
            };
            return record::run(arguments);
        }
        Some("replay-visibility") => return archive_visibility_replay::run(arguments),
        Some("aim-cnn-backbuffer") => return cnn_backbuffer::run(arguments),
        Some("aim-policy-backbuffer") => return aim_policy_backbuffer::run(arguments),
        Some("aim-ppo-backbuffer") => return aim_policy_backbuffer::run_ppo(arguments),
        _ => {}
    }

    let Some(options) = Options::parse()? else {
        return Ok(());
    };
    let _ = unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
    let mut vision = VisionPath::open(&options)?;
    if let Some(config) = options.tactical.as_ref() {
        vision.check_visibility_config(config)?;
    }
    let mut input = InputController::new(options.target);
    if options.benchmark.is_some() {
        vision.start();
        let warmup_frames = if options.gpu_frames { 8 } else { 1 };
        for _ in 0..warmup_frames {
            vision.next()?;
        }
        drive(&mut vision, &mut input, &options, None)?;
        return Ok(());
    }
    if options.gpu_frames {
        for _ in 0..8 {
            vision.next()?;
        }
    }
    emit(json!({
        "event": "ready", "provider": vision.provider(), "device": options.device,
        "input_size": vision.input_size(), "frames_in_vram": vision.is_video_memory(),
        "learn_fire": options.learn_fire,
        "cover_head": vision.has_cover_head(),
        "visibility_head": vision.has_visibility_head(),
        "aim_point_head": vision.has_aim_point_head(),
        "trace_native": options.trace_native.is_some(),
        "no_input_delays": options.no_input_delays,
        "policy_action_head": vision.has_policy_action(),
        "policy_action_output": vision.has_policy_action().then_some("policy_action"),
        "unified_policy": options.unified_policy,
        "unified_no_fire": options.unified_no_fire,
        "aim_pursuit": options.aim_pursuit.map(AimPursuitConfig::json),
        "tactical": options.tactical.as_ref().map(TacticalConfig::json),
    }))?;
    let (sender, commands) = mpsc::channel();
    std::thread::spawn(move || {
        for line in io::stdin().lock().lines().map_while(|line| line.ok()) {
            if sender.send(line).is_err() {
                break;
            }
        }
    });
    let mut options = options;
    for command in &commands {
        match command.as_str() {
            "play" => {
                vision.start();
                let result = drive(&mut vision, &mut input, &options, Some(&commands));
                vision.stop();
                if result.is_err() {
                    let _ = input.release_all();
                }
                if result? {
                    break;
                }
            }
            "quit" => break,
            command if command.starts_with("config ") => {
                ensure!(
                    options.aim_pursuit.is_some(),
                    "config command requires startup --aim-pursuit mode"
                );
                let value: Value = serde_json::from_str(command[7..].trim())
                    .context("parsing runtime aim-pursuit config JSON")?;
                let config = AimPursuitConfig::from_json(&value)?;
                options.aim_pursuit = Some(config);
                emit(json!({"event":"configured", "aim_pursuit": config.json()}))?;
            }
            command if command.starts_with("tactical-config ") => {
                ensure!(
                    options.tactical.is_some(),
                    "tactical-config command requires startup --tactical mode"
                );
                let value: Value = serde_json::from_str(command[16..].trim())
                    .context("parsing runtime tactical config JSON")?;
                let config = TacticalConfig::from_json(&value)?;
                vision.check_visibility_config(&config)?;
                ensure!(
                    config.aim_mouse_timing.is_none() || vision.is_native_dxgi(),
                    "tactical aim_mouse_timing requires native DXGI --gpu-frames"
                );
                options.tactical = Some(config.clone());
                emit(json!({"event":"configured", "tactical": config.json()}))?;
            }
            _ => bail!("Expected play, quit, or config <json>, got {command}"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod mouse_timing_tests {
    use super::*;

    #[test]
    fn pending_mouse_units_use_strict_present_timestamp_order() {
        let commands = VecDeque::from([
            SentMouseCommand {
                qpc: 100,
                x: 7,
                y: -2,
            },
            SentMouseCommand {
                qpc: 101,
                x: 3,
                y: 4,
            },
        ]);
        assert_eq!(pending_mouse_commands(&commands, 100), ([3, 4], 1));
        assert_eq!(pending_mouse_commands(&commands, 101), ([0, 0], 0));
    }
}

#[cfg(test)]
mod unified_trace_tests {
    use super::*;

    #[test]
    fn no_fire_trace_can_keep_model_selection_separate_from_applied_attack() {
        let selected = UnifiedAction {
            attack: true,
            x: 3,
            y: -2,
            ..UnifiedAction::default()
        };
        let applied = apply_unified_no_fire(selected, true);
        assert!(selected.attack);
        assert!(!applied.attack);
        assert_eq!((selected.x, selected.y), (applied.x, applied.y));
    }
}

#[cfg(test)]
mod visibility_replay_tests {
    use super::*;

    #[test]
    #[ignore = "requires the local DirectML adapter and prepared archived frames"]
    fn archived_visibility_replay() -> Result<()> {
        let manifest = std::env::var_os("CS16_VISIBILITY_REPLAY")
            .context("CS16_VISIBILITY_REPLAY must name the archived replay input")?;
        let input: Value = serde_json::from_reader(File::open(&manifest)?)?;
        let gpu = GraphicsDevice::open(0)?;
        let ort = Path::new(input["ort"].as_str().context("Missing ORT path")?);
        let path = Path::new(
            input["model"]
                .as_str()
                .context("Missing combined graph path")?,
        );
        let combined = GpuFrameModel::open(path, ort, &gpu.device, &gpu.queue)?;
        ensure!(
            combined.input_size() == (2560, 1440)
                && combined.has_cover_head()
                && combined.has_fire_head()
                && combined.has_visibility_head()
        );

        let minimum_clearance = input["thresholds"]["minimum_clearance"]
            .as_f64()
            .context("Missing clearance threshold")?;
        let minimum_margin = input["thresholds"]["minimum_margin"]
            .as_f64()
            .context("Missing visibility margin")?;
        let rows = input["rows"].as_array().context("Missing archived rows")?;
        let mut decisions = Vec::new();
        for row in rows {
            let cover: [f32; 2] = serde_json::from_value(row["clearance"].clone())?;
            let visibility: [f32; 2] = serde_json::from_value(row["visibility"].clone())?;
            let labels: [u8; 2] = serde_json::from_value(row["labels"].clone())?;
            ensure!(
                labels == [1, 0] || labels == [0, 1],
                "Expected an unequal side label"
            );
            let matched = row["frame_target_matches"]
                .as_bool()
                .context("Missing target match")?;
            let chosen = matched
                .then(|| {
                    tactical::select_visibility_side(
                        Some(cover),
                        Some(visibility),
                        minimum_clearance,
                        minimum_margin,
                    )
                })
                .flatten();
            let clearance_side = if cover[0] > cover[1] {
                Some(1)
            } else if cover[1] > cover[0] {
                Some(2)
            } else {
                None
            };
            let preserved = if labels[0] == 1 { 1 } else { 2 };
            decisions.push(json!({
                "scenario": row["scenario"], "index": row["index"],
                "frame_target_matches": matched, "chosen_side": chosen, "clearance_side": clearance_side,
                "preserving_side": preserved, "visibility": visibility, "cover": cover,
                "chosen_side_preserves_view": chosen.map(|side| side == preserved),
            }));
        }
        let output = Path::new(&manifest).with_file_name("replay-policy.json");
        serde_json::to_writer_pretty(
            File::create(output)?,
            &json!({
                "gpu_model_opened": true, "native_size": [2560, 1440],
                "adapter": gpu.name, "minimum_clearance": minimum_clearance, "minimum_margin": minimum_margin,
                "archive_frames": decisions.len(), "decisions": decisions,
            }),
        )?;
        Ok(())
    }
}
