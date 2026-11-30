//! ONNX inference for the visual detector using DirectML or CPU.
//!
//! The input frame is packed BGRA8 (`width × height × 4`). Returned coordinates
//! and dimensions are normalized to the original frame, matching the Python
//! detector's public contract.

use anyhow::{Context, Result, anyhow, ensure};
use fast_image_resize::{
    FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
    images::{Image, ImageRef},
};
use ort::{
    environment::Environment,
    ep::{CPU, DirectML, ExecutionProvider},
    session::{Session, builder::GraphOptimizationLevel},
    value::{TensorElementType, TensorRef, ValueType},
};
use std::path::Path;

const OUTPUT_STRIDE: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Detection {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub confidence: f32,
}

/// Reusable ONNX Runtime session backed only by the selected execution provider.
pub struct OnnxModel {
    // Keep the Environment alive until after Session is dropped.
    session: Session,
    _environment: Environment,
    input_width: usize,
    input_height: usize,
    input_nchw: Vec<f32>,
    resized_bgra: Vec<u8>,
    resizer: Resizer,
    resize_options: ResizeOptions,
}

impl OnnxModel {
    /// Load the ORT runtime DLL, build a DirectML-only session, and load weights.
    ///
    /// `device` is the DirectML adapter index. An unsupported DirectML build or
    /// model graph fails during session creation; CPU fallback is disabled.
    pub fn open(model: &Path, device: i32, ort_dll: &Path) -> Result<Self> {
        ensure!(device >= 0, "DirectML device index must be non-negative");
        let environment = ort::init_from(ort_dll)
            .with_context(|| format!("loading ONNX Runtime from {}", ort_dll.display()))?
            .build()
            .context("initializing ONNX Runtime environment")?;

        ensure!(
            DirectML::is_available().context("checking DirectML provider availability")?,
            "this ONNX Runtime build does not provide DirectML"
        );
        let session = Session::builder(&environment)
            .context("creating ONNX session builder")?
            .with_execution_providers([DirectML::default()
                .with_device_id(device)
                .build()
                .error_on_failure()])
            .map_err(|error| anyhow!("registering DirectML execution provider: {error}"))?
            .with_disable_cpu_fallback()
            .map_err(|error| anyhow!("disabling CPU execution fallback: {error}"))?
            .with_memory_pattern(false)
            .map_err(|error| anyhow!("disabling memory pattern optimization: {error}"))?
            .with_parallel_execution(false)
            .map_err(|error| anyhow!("setting sequential execution: {error}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|error| anyhow!("setting graph optimization: {error}"))?
            .with_intra_threads(1)
            .map_err(|error| anyhow!("setting inference thread count: {error}"))?
            .commit_from_file(model)
            .with_context(|| format!("loading ONNX model {}", model.display()))?;

        Self::from_session(session, environment)
    }

    /// Load ONNX Runtime and build a CPU-only session for validation on systems
    /// where DirectML is unavailable.
    pub fn open_cpu(model: &Path, ort_dll: &Path) -> Result<Self> {
        let environment = ort::init_from(ort_dll)
            .with_context(|| format!("loading ONNX Runtime from {}", ort_dll.display()))?
            .build()
            .context("initializing ONNX Runtime environment")?;
        let session = Session::builder(&environment)
            .context("creating ONNX session builder")?
            .with_execution_providers([CPU::default().build().error_on_failure()])
            .map_err(|error| anyhow!("registering CPU execution provider: {error}"))?
            .with_memory_pattern(false)
            .map_err(|error| anyhow!("disabling memory pattern optimization: {error}"))?
            .with_parallel_execution(false)
            .map_err(|error| anyhow!("setting sequential execution: {error}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|error| anyhow!("setting graph optimization: {error}"))?
            .with_intra_threads(1)
            .map_err(|error| anyhow!("setting inference thread count: {error}"))?
            .commit_from_file(model)
            .with_context(|| format!("loading ONNX model {}", model.display()))?;

        Self::from_session(session, environment)
    }

    fn from_session(session: Session, environment: Environment) -> Result<Self> {
        ensure!(session.inputs().len() == 1, "expected one model input");
        ensure!(
            session.outputs().len() == 2,
            "expected heatmap and geometry outputs"
        );

        let input_shape = match session.inputs()[0].dtype() {
            ValueType::Tensor {
                ty: TensorElementType::Float32,
                shape,
                ..
            } => shape,
            dtype => return Err(anyhow!("expected float32 model input, got {dtype:?}")),
        };
        ensure!(
            input_shape.len() == 4,
            "expected NCHW model input, got {input_shape:?}"
        );
        ensure!(
            input_shape[0] == 1 && input_shape[1] == 3,
            "expected model input [1, 3, H, W], got {input_shape:?}"
        );
        ensure!(
            input_shape[2] > 0 && input_shape[3] > 0,
            "model input dimensions must be fixed and positive, got {input_shape:?}"
        );
        let input_height = usize::try_from(input_shape[2]).context("invalid model input height")?;
        let input_width = usize::try_from(input_shape[3]).context("invalid model input width")?;
        ensure!(
            input_width % OUTPUT_STRIDE == 0 && input_height % OUTPUT_STRIDE == 0,
            "model input dimensions must be divisible by output stride {OUTPUT_STRIDE}, got {input_width}x{input_height}"
        );
        let input_elements = input_width
            .checked_mul(input_height)
            .and_then(|pixels| pixels.checked_mul(3))
            .context("model input dimensions overflow addressable memory")?;

        Ok(Self {
            session,
            _environment: environment,
            input_width,
            input_height,
            input_nchw: vec![0.0; input_elements],
            resized_bgra: vec![0; input_width * input_height * 4],
            resizer: Resizer::new(),
            resize_options: ResizeOptions {
                algorithm: ResizeAlg::SuperSampling(FilterType::Bilinear, 2),
                cropping: Default::default(),
                mul_div_alpha: false,
            },
        })
    }

    /// Model input dimensions as (width, height).
    pub fn input_size(&self) -> (usize, usize) {
        (self.input_width, self.input_height)
    }

    /// Convert a packed BGRA8 frame into the model's NCHW float input and infer.
    pub fn predict(&mut self, bgra: &[u8], width: usize, height: usize) -> Result<Detection> {
        ensure!(width > 0 && height > 0, "frame dimensions must be non-zero");
        let expected_len = width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(4))
            .context("frame dimensions overflow addressable memory")?;
        ensure!(
            bgra.len() == expected_len,
            "BGRA frame byte length does not match dimensions"
        );

        // ONNX input is planar RGB. Capture supplies BGRA; alpha is ignored.
        // Full-resolution frames can bypass the SIMD resizer and intermediate image.
        let plane = self.input_width * self.input_height;
        if width == self.input_width && height == self.input_height {
            write_nchw_rgb(bgra, &mut self.input_nchw, plane);
        } else {
            let width_u32 = u32::try_from(width).context("frame width exceeds resizer limit")?;
            let height_u32 = u32::try_from(height).context("frame height exceeds resizer limit")?;
            let source = ImageRef::new(width_u32, height_u32, bgra, PixelType::U8x4)
                .context("wrapping borrowed BGRA frame")?;
            let mut destination = Image::from_slice_u8(
                self.input_width as u32,
                self.input_height as u32,
                &mut self.resized_bgra,
                PixelType::U8x4,
            )
            .context("wrapping reusable resized-frame buffer")?;
            self.resizer
                .resize(&source, &mut destination, Some(&self.resize_options))
                .context("SIMD resizing BGRA frame")?;
            write_nchw_rgb(destination.buffer(), &mut self.input_nchw, plane);
        }

        let input = TensorRef::from_array_view((
            [1usize, 3, self.input_height, self.input_width],
            self.input_nchw.as_slice(),
        ))
        .context("wrapping preprocessed NCHW input tensor")?;
        let outputs = self
            .session
            .run(ort::inputs![input])
            .context("running ONNX inference")?;
        let (heatmap_shape, heatmap) = outputs[0]
            .try_extract_tensor::<f32>()
            .context("reading heatmap output")?;
        let (geometry_shape, geometry) = outputs[1]
            .try_extract_tensor::<f32>()
            .context("reading geometry output")?;
        let heatmap_width = self.input_width / OUTPUT_STRIDE;
        let heatmap_height = self.input_height / OUTPUT_STRIDE;
        ensure!(
            **heatmap_shape == [1, 1, heatmap_height as i64, heatmap_width as i64],
            "unexpected heatmap shape: {heatmap_shape:?}"
        );
        ensure!(
            **geometry_shape == [1, 4, heatmap_height as i64, heatmap_width as i64],
            "unexpected geometry shape: {geometry_shape:?}"
        );
        ensure!(
            heatmap.len() == heatmap_width * heatmap_height
                && geometry.len() == 4 * heatmap_width * heatmap_height,
            "model outputs have unexpected lengths"
        );

        let (peak_index, &peak_logit) = heatmap
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .context("empty heatmap output")?;
        ensure!(peak_logit.is_finite(), "heatmap contains no finite peak");
        let cell_y = peak_index / heatmap_width;
        let cell_x = peak_index % heatmap_width;
        let offset_y = cell_y * heatmap_width + cell_x;
        let offset_x = offset_y;
        let center_x = sigmoid(geometry[offset_x]);
        let center_y = sigmoid(geometry[heatmap_width * heatmap_height + offset_y]);
        let box_width = geometry[2 * heatmap_width * heatmap_height + offset_y]
            .clamp(-12.0, 0.0)
            .exp();
        let box_height = geometry[3 * heatmap_width * heatmap_height + offset_y]
            .clamp(-12.0, 0.0)
            .exp();

        Ok(Detection {
            x: ((cell_x as f32 + center_x) / heatmap_width as f32).clamp(0.0, 1.0),
            y: ((cell_y as f32 + center_y) / heatmap_height as f32).clamp(0.0, 1.0),
            width: box_width.clamp(0.0, 1.0),
            height: box_height.clamp(0.0, 1.0),
            confidence: sigmoid(peak_logit),
        })
    }
}

fn write_nchw_rgb(bgra: &[u8], output: &mut [f32], plane: usize) {
    for (pixel, bgra) in bgra.chunks_exact(4).enumerate() {
        output[pixel] = bgra[2] as f32 / 255.0;
        output[plane + pixel] = bgra[1] as f32 / 255.0;
        output[2 * plane + pixel] = bgra[0] as f32 / 255.0;
    }
}

fn sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}
