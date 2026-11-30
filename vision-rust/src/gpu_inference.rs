//! DirectML inference from a GPU-resident, packed FP32 NCHW input buffer.
//!
//! Preprocessing owns buffer writes and must order them on the same D3D12
//! command queue supplied here. This module never maps or copies the input to
//! CPU memory; only compact detector and optional auxiliary-head outputs are read.

use anyhow::{Context, Result, anyhow, ensure};
use ort::{
    AsPointer,
    ep::directml::{self, DMLResource},
    error::Error as OrtError,
    memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType},
    session::{Session, builder::GraphOptimizationLevel},
    value::{Tensor, TensorElementType, TensorRefMut, ValueType},
};
use std::ffi::c_void;
use std::path::Path;
use windows::{
    Win32::{
        AI::MachineLearning::DirectML::{
            DML_CREATE_DEVICE_FLAG_NONE, DML_CREATE_DEVICE_FLAGS, DML_FEATURE_LEVEL,
            DML_FEATURE_LEVEL_1_0, IDMLDevice,
        },
        Foundation::{FreeLibrary, HMODULE},
        Graphics::Direct3D12::{
            D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_BUFFER, ID3D12Device, ID3D12Resource,
        },
        System::LibraryLoader::{
            GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
            LoadLibraryExW,
        },
    },
    core::{GUID, HRESULT, HSTRING, Interface, PCWSTR, s},
};

use crate::inference::Detection;

const OUTPUT_STRIDE: usize = 4;

struct DirectMlLibrary(HMODULE);

impl DirectMlLibrary {
    fn open(ort_dll: &Path) -> Result<Self> {
        let path = ort_dll.with_file_name("DirectML.dll");
        let path = path
            .canonicalize()
            .with_context(|| format!("finding {}", path.display()))?;
        let path = HSTRING::from(path.as_os_str());
        // Explicitly use the runtime paired with ONNX Runtime. The copy in
        // System32 may predate the DirectML operators in the installed provider.
        let module = unsafe {
            LoadLibraryExW(
                PCWSTR(path.as_ptr()),
                None,
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
            )
        }
        .context("loading the DirectML runtime paired with ONNX Runtime")?;
        Ok(Self(module))
    }

    fn create_device(&self, device: &ID3D12Device) -> Result<IDMLDevice> {
        type CreateDevice = unsafe extern "system" fn(
            *mut c_void,
            DML_CREATE_DEVICE_FLAGS,
            DML_FEATURE_LEVEL,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT;
        let symbol = unsafe { GetProcAddress(self.0, s!("DMLCreateDevice1")) }
            .context("finding DMLCreateDevice1")?;
        // SAFETY: The named DirectML export has the documented signature.
        let create = unsafe { std::mem::transmute::<_, CreateDevice>(symbol) };
        let mut raw = std::ptr::null_mut();
        unsafe {
            create(
                device.as_raw(),
                DML_CREATE_DEVICE_FLAG_NONE,
                DML_FEATURE_LEVEL_1_0,
                &IDMLDevice::IID,
                &mut raw,
            )
        }
        .ok()
        .context("creating the DirectML device on the shared D3D12 queue")?;
        ensure!(!raw.is_null(), "DirectML returned a null device");
        // SAFETY: Success provided an owned IDMLDevice reference.
        Ok(unsafe { IDMLDevice::from_raw(raw) })
    }
}

impl Drop for DirectMlLibrary {
    fn drop(&mut self) {
        let _ = unsafe { FreeLibrary(self.0) };
    }
}

fn open_directml_session(
    model: &Path,
    ort_dll: &Path,
    device: &ID3D12Device,
    queue: &windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue,
) -> Result<(
    Session,
    ort::environment::Environment,
    IDMLDevice,
    DirectMlLibrary,
)> {
    let library = DirectMlLibrary::open(ort_dll)?;
    let environment = ort::init_from(ort_dll)
        .with_context(|| format!("loading ONNX Runtime from {}", ort_dll.display()))?
        .build()
        .context("initializing ONNX Runtime environment")?;
    let dml_device = library.create_device(device)?;
    let builder = Session::builder(&environment).context("creating ONNX session builder")?;
    let dml_api = directml::api().context("loading ONNX Runtime DirectML API")?;
    // The preprocessor and ORT use the same adapter and ordered command queue.
    unsafe {
        OrtError::result_from_status((dml_api.SessionOptionsAppendExecutionProvider_DML1)(
            builder.ptr().cast_mut(),
            dml_device.as_raw().cast(),
            queue.as_raw().cast(),
        ))
    }
    .map_err(|error| anyhow!("registering DirectML on the supplied queue: {error}"))?;
    let session = builder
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
    Ok((session, environment, dml_device, library))
}

/// Fixed-shape encoder from the aim-hall CNN + GRU policy.
pub struct GpuCnnModel {
    session: Session,
    _environment: ort::environment::Environment,
    _device: IDMLDevice,
    _library: DirectMlLibrary,
}

impl GpuCnnModel {
    pub const WIDTH: u32 = 1280;
    pub const HEIGHT: u32 = 720;
    pub const FEATURES: usize = 288;

    pub fn open(
        model: &Path,
        ort_dll: &Path,
        device: &ID3D12Device,
        queue: &windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue,
    ) -> Result<Self> {
        let (session, environment, dml_device, library) =
            open_directml_session(model, ort_dll, device, queue)?;
        ensure!(
            session.inputs().len() == 1 && session.outputs().len() == 1,
            "expected one CNN input and one feature output"
        );
        ensure!(
            session.inputs()[0].name() == "rgb"
                && matches!(session.inputs()[0].dtype(),
            ValueType::Tensor {ty: TensorElementType::Float32, shape, ..}
                if shape.as_ref() == [1, 3, i64::from(Self::HEIGHT), i64::from(Self::WIDTH)]),
            "expected CNN input `rgb` with shape [1, 3, 720, 1280]"
        );
        ensure!(
            session.outputs()[0].name() == "features"
                && matches!(session.outputs()[0].dtype(),
            ValueType::Tensor {ty: TensorElementType::Float32, shape, ..}
                if shape.as_ref() == [1, Self::FEATURES as i64]),
            "expected CNN output `features` with shape [1, 288]"
        );
        Ok(Self {
            session,
            _environment: environment,
            _device: dml_device,
            _library: library,
        })
    }

    pub fn encode(&mut self, input: &ID3D12Resource) -> Result<[f32; Self::FEATURES]> {
        with_aim_rgb_tensor(input, |tensor| {
            let output = self
                .session
                .run(ort::inputs![tensor])
                .context("running CNN on DirectML")?;
            read_aim_output(&output[0], "CNN features")
        })
    }
}

fn with_aim_rgb_tensor<T>(
    input: &ID3D12Resource,
    run: impl FnOnce(TensorRefMut<'_, f32>) -> Result<T>,
) -> Result<T> {
    let width = GpuCnnModel::WIDTH as usize;
    let height = GpuCnnModel::HEIGHT as usize;
    let desc = unsafe { input.GetDesc() };
    let mut heap = Default::default();
    unsafe { input.GetHeapProperties(Some(&mut heap), None) }.context("querying CNN input heap")?;
    ensure!(
        desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
            && desc.Width >= (width * height * 3 * size_of::<f32>()) as u64
            && heap.Type == D3D12_HEAP_TYPE_DEFAULT,
        "expected a device-local CNN input buffer"
    );
    let allocation = unsafe { directml::resource_from_d3d(input.as_raw().cast()) }
        .context("wrapping the GPU CNN buffer")?;
    let memory = MemoryInfo::new(
        AllocationDevice::DIRECTML,
        0,
        AllocatorType::Device,
        MemoryType::Default,
    )
    .context("creating DirectML input memory descriptor")?;
    let tensor = unsafe {
        TensorRefMut::<f32>::from_raw(memory, *allocation, [1usize, 3, height, width].into())
    }
    .context("creating CNN device tensor")?;
    run(tensor)
}

fn read_aim_output<const N: usize>(value: &ort::value::DynValue, name: &str) -> Result<[f32; N]> {
    let (shape, values) = value
        .try_extract_tensor::<f32>()
        .with_context(|| format!("reading {name}"))?;
    ensure!(
        shape.as_ref() == [1, N as i64] && values.iter().all(|value| value.is_finite()),
        "invalid {name} output"
    );
    values
        .try_into()
        .map_err(|_| anyhow!("invalid {name} output length"))
}

/// One recurrent policy step on the same GPU as the prepared frame.
pub struct GpuAimPolicy {
    session: Session,
    _environment: ort::environment::Environment,
    _device: IDMLDevice,
    _library: DirectMlLibrary,
    hidden: [f32; Self::HIDDEN],
}

impl GpuAimPolicy {
    pub const WIDTH: u32 = GpuCnnModel::WIDTH;
    pub const HEIGHT: u32 = GpuCnnModel::HEIGHT;
    const ACTIONS: usize = 9;
    const HIDDEN: usize = 128;

    pub fn open(
        model: &Path,
        ort_dll: &Path,
        device: &ID3D12Device,
        queue: &windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue,
    ) -> Result<Self> {
        let (session, environment, dml_device, library) =
            open_directml_session(model, ort_dll, device, queue)?;
        let inputs = session.inputs();
        let outputs = session.outputs();
        ensure!(
            inputs.len() == 3 && outputs.len() == 2,
            "unexpected aim policy interface"
        );
        for (outlet, name, dims) in [
            (
                &inputs[0],
                "rgb",
                &[1, 3, i64::from(Self::HEIGHT), i64::from(Self::WIDTH)][..],
            ),
            (
                &inputs[1],
                "previous_action",
                &[1, Self::ACTIONS as i64][..],
            ),
            (&inputs[2], "hidden", &[1, Self::HIDDEN as i64][..]),
            (&outputs[0], "logits", &[1, Self::ACTIONS as i64][..]),
            (&outputs[1], "next_hidden", &[1, Self::HIDDEN as i64][..]),
        ] {
            ensure!(
                outlet.name() == name
                    && matches!(outlet.dtype(),
                    ValueType::Tensor { ty: TensorElementType::Float32, shape, .. } if shape.as_ref() == dims),
                "expected aim policy tensor {name} with shape {dims:?}"
            );
        }
        Ok(Self {
            session,
            _environment: environment,
            _device: dml_device,
            _library: library,
            hidden: [0.0; Self::HIDDEN],
        })
    }

    pub fn reset(&mut self) {
        self.hidden.fill(0.0);
    }

    pub fn infer(&mut self, input: &ID3D12Resource, previous_action: usize) -> Result<[f32; 9]> {
        ensure!(
            previous_action < Self::ACTIONS,
            "invalid previous aim action {previous_action}"
        );
        let mut one_hot = vec![0.0f32; Self::ACTIONS];
        one_hot[previous_action] = 1.0;
        let action = Tensor::from_array(([1, Self::ACTIONS], one_hot))?;
        let state = Tensor::from_array(([1, Self::HIDDEN], self.hidden.to_vec()))?;
        let (logits, hidden) = with_aim_rgb_tensor(input, |rgb| {
            let output = self
                .session
                .run(ort::inputs![rgb, action, state])
                .context("running CNN + GRU + actor on DirectML")?;
            Ok((
                read_aim_output(&output[0], "aim logits")?,
                read_aim_output(&output[1], "GRU state")?,
            ))
        })?;
        self.hidden = hidden;
        Ok(logits)
    }
}

/// A DirectML session consuming a preprocessed FP32 NCHW buffer on the GPU.
pub struct GpuFrameModel {
    // Keep ORT's environment alive while the session exists.
    session: Session,
    _environment: ort::environment::Environment,
    _dml_device: IDMLDevice,
    input_width: usize,
    input_height: usize,
    input_bytes: u64,
    detection_output: usize,
    fire_features_output: Option<usize>,
    fire_logit_output: Option<usize>,
    cover_scores_output: Option<usize>,
    aim_point_output: Option<usize>,
    visibility_scores_output: Option<usize>,
    policy_action_output: Option<usize>,
    _directml_library: DirectMlLibrary,
}

#[derive(Clone, Copy)]
pub struct FireHead {
    pub features: [f32; 6],
    pub logit: f32,
}

pub struct GpuPrediction {
    pub detection: Detection,
    pub fire_head: Option<FireHead>,
    pub cover_scores: Option<[f32; 2]>,
    pub aim_point: Option<[f32; 3]>,
    pub visibility_scores: Option<[f32; 2]>,
    pub policy_action: Option<[f32; 9]>,
}

impl GpuFrameModel {
    /// Load ORT and create a DirectML session bound to the caller's D3D12
    /// device and command queue. The model must accept one fixed `[1, 3, H, W]`
    /// FP32 input and return FP32 `[1, 6]` `detection`. Optionally the model
    /// may also return fire, `cover_scores` and `visibility_scores` `[1, 2]`,
    /// and `aim_point` `[1, 3]` outputs.
    pub fn open(
        model: &Path,
        ort_dll: &Path,
        device: &ID3D12Device,
        queue: &windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue,
    ) -> Result<Self> {
        let (session, environment, dml_device, directml_library) =
            open_directml_session(model, ort_dll, device, queue)?;

        ensure!(session.inputs().len() == 1, "expected one model input");
        let output_meta = session.outputs();
        ensure!(
            (1..=7).contains(&output_meta.len()),
            "unsupported model output count"
        );
        let detection_output = output_meta
            .iter()
            .position(|o| o.name() == "detection")
            .context("expected model output named `detection`")?;
        let fire_features_output = output_meta.iter().position(|o| o.name() == "fire_features");
        let fire_logit_output = output_meta.iter().position(|o| o.name() == "fire_logit");
        let cover_scores_output = output_meta.iter().position(|o| o.name() == "cover_scores");
        let aim_point_output = output_meta.iter().position(|o| o.name() == "aim_point");
        let visibility_scores_output = output_meta
            .iter()
            .position(|o| o.name() == "visibility_scores");
        let policy_action_output = output_meta
            .iter()
            .position(|o| o.name() == crate::unified_action::POLICY_ACTION_OUTPUT);
        let has_fire_head = fire_features_output.is_some() && fire_logit_output.is_some();
        ensure!(
            fire_features_output.is_some() == fire_logit_output.is_some(),
            "learned fire output requires both `fire_features` and `fire_logit`"
        );
        ensure!(
            output_meta.len()
                == 1 + if has_fire_head { 2 } else { 0 }
                    + usize::from(cover_scores_output.is_some())
                    + usize::from(aim_point_output.is_some())
                    + usize::from(visibility_scores_output.is_some())
                    + usize::from(policy_action_output.is_some()),
            "model contains an unsupported or unnamed output"
        );

        let (input_width, input_height) = match session.inputs()[0].dtype() {
            ValueType::Tensor {
                ty: TensorElementType::Float32,
                shape,
                ..
            } => {
                ensure!(
                    shape.len() == 4 && shape[0] == 1 && shape[1] == 3,
                    "expected FP32 NCHW input [1, 3, H, W], got {shape:?}"
                );
                ensure!(
                    shape[2] > 0 && shape[3] > 0,
                    "model input dimensions must be fixed and positive, got {shape:?}"
                );
                (
                    usize::try_from(shape[3]).context("invalid model input width")?,
                    usize::try_from(shape[2]).context("invalid model input height")?,
                )
            }
            dtype => return Err(anyhow!("expected FP32 model input, got {dtype:?}")),
        };
        ensure!(
            input_width % OUTPUT_STRIDE == 0 && input_height % OUTPUT_STRIDE == 0,
            "model input dimensions must be divisible by output stride {OUTPUT_STRIDE}"
        );
        ensure!(
            matches!(
                output_meta[detection_output].dtype(),
                ValueType::Tensor { ty: TensorElementType::Float32, shape, .. }
                    if shape.as_ref() == [1, 6]
            ),
            "expected FP32 detection output with shape [1, 6]"
        );
        if let Some(index) = fire_features_output {
            ensure!(
                matches!(output_meta[index].dtype(),
                ValueType::Tensor { ty: TensorElementType::Float32, shape, .. }
                    if shape.as_ref() == [1, 6]),
                "expected FP32 fire_features output with shape [1, 6]"
            );
        }
        if let Some(index) = fire_logit_output {
            ensure!(
                matches!(output_meta[index].dtype(),
                ValueType::Tensor { ty: TensorElementType::Float32, shape, .. }
                    if shape.as_ref() == [1, 1]),
                "expected FP32 fire_logit output with shape [1, 1]"
            );
        }
        if let Some(index) = cover_scores_output {
            ensure!(
                matches!(output_meta[index].dtype(),
                ValueType::Tensor { ty: TensorElementType::Float32, shape, .. }
                    if shape.as_ref() == [1, 2]),
                "expected FP32 cover_scores output with shape [1, 2]"
            );
        }
        if let Some(index) = aim_point_output {
            ensure!(
                matches!(output_meta[index].dtype(),
                ValueType::Tensor { ty: TensorElementType::Float32, shape, .. }
                    if shape.as_ref() == [1, 3]),
                "expected FP32 aim_point output with shape [1, 3]"
            );
        }
        if let Some(index) = visibility_scores_output {
            ensure!(
                matches!(output_meta[index].dtype(),
                ValueType::Tensor { ty: TensorElementType::Float32, shape, .. }
                    if shape.as_ref() == [1, 2]),
                "expected FP32 visibility_scores output with shape [1, 2]"
            );
        }
        if let Some(index) = policy_action_output {
            ensure!(
                matches!(output_meta[index].dtype(),
                ValueType::Tensor { ty: TensorElementType::Float32, shape, .. }
                    if shape.as_ref() == [1, 9]),
                "expected FP32 policy_action output with shape [1, 9]"
            );
        }

        let input_bytes = input_width
            .checked_mul(input_height)
            .and_then(|pixels| pixels.checked_mul(3))
            .and_then(|elements| elements.checked_mul(std::mem::size_of::<f32>()))
            .and_then(|bytes| u64::try_from(bytes).ok())
            .context("model input dimensions overflow addressable memory")?;

        Ok(Self {
            session,
            _environment: environment,
            _dml_device: dml_device,
            input_width,
            input_height,
            input_bytes,
            detection_output,
            fire_features_output,
            fire_logit_output,
            cover_scores_output,
            aim_point_output,
            visibility_scores_output,
            policy_action_output,
            _directml_library: directml_library,
        })
    }

    /// Model input dimensions as `(width, height)`.
    pub fn input_size(&self) -> (usize, usize) {
        (self.input_width, self.input_height)
    }

    pub fn has_fire_head(&self) -> bool {
        self.fire_features_output.is_some() && self.fire_logit_output.is_some()
    }

    pub fn has_cover_head(&self) -> bool {
        self.cover_scores_output.is_some()
    }

    pub fn has_aim_point_head(&self) -> bool {
        self.aim_point_output.is_some()
    }

    pub fn has_visibility_head(&self) -> bool {
        self.visibility_scores_output.is_some()
    }

    pub fn has_policy_action(&self) -> bool {
        self.policy_action_output.is_some()
    }

    /// Infer from a GPU-resident FP32 NCHW buffer and read back only the
    /// compact detection and optional fire, cover, aim-point, and visibility outputs.
    pub fn predict(&mut self, input: &ID3D12Resource) -> Result<GpuPrediction> {
        let desc = unsafe { input.GetDesc() };
        ensure!(
            desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER,
            "inference input must be a D3D12 buffer"
        );
        ensure!(
            desc.Width >= self.input_bytes,
            "input buffer is too small: need {} bytes, got {}",
            self.input_bytes,
            desc.Width
        );
        let mut heap_properties = Default::default();
        unsafe { input.GetHeapProperties(Some(&mut heap_properties), None) }
            .context("querying inference input heap properties")?;
        ensure!(
            heap_properties.Type == D3D12_HEAP_TYPE_DEFAULT,
            "inference input must reside in a default GPU heap"
        );

        // ORT wraps the caller's D3D12 resource in a DML allocation token. The
        // token and resource both remain alive through Session::run.
        let dml_allocation: DMLResource =
            unsafe { directml::resource_from_d3d(input.as_raw().cast()) }
                .context("wrapping D3D12 input as a DirectML allocation")?;
        let input_memory = MemoryInfo::new(
            AllocationDevice::DIRECTML,
            0,
            AllocatorType::Device,
            MemoryType::Default,
        )
        .context("creating DirectML input memory descriptor")?;
        let input_tensor = unsafe {
            TensorRefMut::<f32>::from_raw(
                input_memory,
                *dml_allocation,
                [1usize, 3, self.input_height, self.input_width].into(),
            )
        }
        .context("wrapping GPU input tensor for ONNX Runtime")?;
        let expected_output_count = 1
            + if self.has_fire_head() { 2 } else { 0 }
            + usize::from(self.has_cover_head())
            + usize::from(self.has_aim_point_head())
            + usize::from(self.has_visibility_head());
        let expected_output_count = expected_output_count + usize::from(self.has_policy_action());
        let outputs = self
            .session
            .run(ort::inputs![input_tensor])
            .context("running DirectML inference")?;
        ensure!(
            outputs.len() == expected_output_count,
            "unexpected inference output count"
        );
        let (shape, values) = outputs[self.detection_output]
            .try_extract_tensor::<f32>()
            .context("reading compact detection output")?;
        ensure!(
            **shape == [1, 6],
            "unexpected detection output shape: {shape:?}"
        );
        ensure!(
            values.len() == 6,
            "detection output must contain six values"
        );
        let detection_values: [f32; 6] = values
            .try_into()
            .map_err(|_| anyhow!("detection output must contain six values"))?;

        let fire_head = match (self.fire_features_output, self.fire_logit_output) {
            (Some(features_index), Some(logit_index)) => {
                let (shape, values) = outputs[features_index]
                    .try_extract_tensor::<f32>()
                    .context("reading compact fire feature output")?;
                ensure!(
                    **shape == [1, 6] && values.len() == 6,
                    "unexpected fire_features output shape"
                );
                ensure!(
                    values.iter().all(|value| value.is_finite()),
                    "fire_features contains non-finite values"
                );
                let features: [f32; 6] = values
                    .try_into()
                    .map_err(|_| anyhow!("fire_features output must contain six values"))?;
                let (shape, values) = outputs[logit_index]
                    .try_extract_tensor::<f32>()
                    .context("reading compact fire logit output")?;
                ensure!(
                    **shape == [1, 1] && values.len() == 1,
                    "unexpected fire_logit output shape"
                );
                ensure!(values[0].is_finite(), "fire_logit is non-finite");
                Some(FireHead {
                    features,
                    logit: values[0],
                })
            }
            (None, None) => None,
            _ => return Err(anyhow!("incomplete fire-head output pair")),
        };

        let cover_scores = if let Some(index) = self.cover_scores_output {
            let (shape, values) = outputs[index]
                .try_extract_tensor::<f32>()
                .context("reading compact cover score output")?;
            ensure!(
                **shape == [1, 2] && values.len() == 2,
                "unexpected cover_scores output shape"
            );
            ensure!(
                values
                    .iter()
                    .all(|value| value.is_finite() && (0.0..=1.0).contains(value)),
                "cover_scores must contain finite values in [0, 1]"
            );
            Some([values[0], values[1]])
        } else {
            None
        };

        let aim_point = if let Some(index) = self.aim_point_output {
            let (shape, values) = outputs[index]
                .try_extract_tensor::<f32>()
                .context("reading compact aim-point output")?;
            Some(validate_aim_point(&**shape, values)?)
        } else {
            None
        };

        let visibility_scores = if let Some(index) = self.visibility_scores_output {
            let (shape, values) = outputs[index]
                .try_extract_tensor::<f32>()
                .context("reading compact visibility score output")?;
            Some(validate_visibility_scores(&**shape, values)?)
        } else {
            None
        };

        let policy_action = if let Some(index) = self.policy_action_output {
            let (shape, values) = outputs[index]
                .try_extract_tensor::<f32>()
                .context("reading compact policy action output")?;
            ensure!(
                **shape == [1, 9] && values.len() == 9,
                "unexpected policy_action output shape"
            );
            ensure!(
                values.iter().all(|value| value.is_finite()),
                "policy_action contains non-finite values"
            );
            Some(
                values
                    .try_into()
                    .map_err(|_| anyhow!("policy_action output must contain nine values"))?,
            )
        } else {
            None
        };

        Ok(GpuPrediction {
            detection: decode_compact_detection(
                detection_values,
                self.input_width,
                self.input_height,
            )?,
            fire_head,
            cover_scores,
            aim_point,
            visibility_scores,
            policy_action,
        })
    }
}

pub(crate) fn decode_compact_detection(
    values: [f32; 6],
    input_width: usize,
    input_height: usize,
) -> Result<Detection> {
    let flat_index = values[0];
    ensure!(
        flat_index.is_finite() && flat_index >= 0.0 && flat_index.fract() == 0.0,
        "invalid flattened detection index {flat_index}"
    );
    let heatmap_width = input_width / OUTPUT_STRIDE;
    let heatmap_height = input_height / OUTPUT_STRIDE;
    let heatmap_cells = heatmap_width
        .checked_mul(heatmap_height)
        .context("heatmap dimensions overflow")?;
    ensure!(
        flat_index < heatmap_cells as f32,
        "flattened detection index {flat_index} exceeds heatmap size {heatmap_cells}"
    );
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "detection output contains non-finite values"
    );
    let index = flat_index as usize;
    let x = (index % heatmap_width) as f32 + sigmoid(values[2]);
    let y = (index / heatmap_width) as f32 + sigmoid(values[3]);
    Ok(Detection {
        x: (x / heatmap_width as f32).clamp(0.0, 1.0),
        y: (y / heatmap_height as f32).clamp(0.0, 1.0),
        width: values[4].clamp(-12.0, 0.0).exp().clamp(0.0, 1.0),
        height: values[5].clamp(-12.0, 0.0).exp().clamp(0.0, 1.0),
        confidence: sigmoid(values[1]),
    })
}

fn validate_visibility_scores(shape: &[i64], values: &[f32]) -> Result<[f32; 2]> {
    ensure!(
        shape == [1, 2] && values.len() == 2,
        "unexpected visibility_scores output shape"
    );
    ensure!(
        values
            .iter()
            .all(|value| value.is_finite() && (0.0..=1.0).contains(value)),
        "visibility_scores must contain finite values in [0, 1]"
    );
    Ok([values[0], values[1]])
}

fn validate_aim_point(shape: &[i64], values: &[f32]) -> Result<[f32; 3]> {
    ensure!(
        shape == [1, 3] && values.len() == 3,
        "unexpected aim_point output shape"
    );
    ensure!(
        values
            .iter()
            .all(|value| value.is_finite() && (0.0..=1.0).contains(value)),
        "aim_point must contain finite normalized x, y, and score values"
    );
    Ok([values[0], values[1], values[2]])
}

fn sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

#[cfg(test)]
mod tests {
    use super::validate_aim_point;

    #[test]
    fn aim_point_requires_exact_shape_and_normalized_finite_values() {
        assert_eq!(
            validate_aim_point(&[1, 3], &[0.2, 0.8, 0.95]).unwrap(),
            [0.2, 0.8, 0.95]
        );
        for (shape, values) in [
            (&[1, 2][..], &[0.2, 0.8][..]),
            (&[3][..], &[0.2, 0.8, 0.95][..]),
            (&[1, 3][..], &[0.2, 0.8][..]),
            (&[1, 3][..], &[-0.01, 0.8, 0.95][..]),
            (&[1, 3][..], &[0.2, 1.01, 0.95][..]),
            (&[1, 3][..], &[0.2, f32::NAN, 0.95][..]),
        ] {
            assert!(validate_aim_point(shape, values).is_err());
        }
    }
}
