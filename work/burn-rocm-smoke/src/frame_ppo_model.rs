use std::{collections::BTreeMap, fs, path::Path};

use burn::{
    module::{Module, Param},
    nn::{
        Gru, GruConfig, Linear, LinearConfig, PaddingConfig2d, Relu,
        conv::{Conv2d, Conv2dConfig},
        pool::AdaptiveAvgPool2dConfig,
    },
    tensor::{DType, Device, Int, Tensor, TensorCreationOptions, TensorData},
};
use serde::{Deserialize, Serialize};

pub(super) const H: usize = 720;
pub(super) const W: usize = 1280;
pub(super) const CNN: usize = 288;
pub(super) const CNN_PADDINGS: [usize; 3] = [2, 1, 1];
pub(super) const CNN_STRIDE: [usize; 2] = [2, 2];
pub(super) const CNN_POOL: [usize; 2] = [2, 3];
const HIDDEN: usize = 128;
const ACTIONS: usize = 9;
const EMBED: usize = 8;

/// One packed BGRA8 observation resident on ROCm, with one byte per channel.
pub type GpuFrame = Tensor<1, Int>;

#[derive(Module, Debug)]
pub struct Policy {
    pub conv1: Conv2d,
    pub conv2: Conv2d,
    pub conv3: Conv2d,
    relu: Relu,
    pool: burn::nn::pool::AdaptiveAvgPool2d,
    pub embedding: Param<Tensor<2>>,
    pub gru: Gru,
    pub actor: Linear,
    pub critic: Linear,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorEntry {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Parity {
    pub previous: Vec<i32>,
    pub logits: Vec<f32>,
    pub values: Vec<f32>,
    pub hidden: Vec<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Checkpoint {
    pub update: u64,
    pub tensors: BTreeMap<String, TensorEntry>,
    #[serde(default)]
    pub parity: Option<Parity>,
}

impl Policy {
    pub fn new(device: &Device) -> Self {
        let conv = |channels, kernel, pad| {
            Conv2dConfig::new(channels, [kernel, kernel])
                .with_stride(CNN_STRIDE)
                .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
                .init(device)
        };
        Self {
            conv1: conv([3, 16], 5, CNN_PADDINGS[0]),
            conv2: conv([16, 32], 3, CNN_PADDINGS[1]),
            conv3: conv([32, 48], 3, CNN_PADDINGS[2]),
            relu: Relu::new(),
            pool: AdaptiveAvgPool2dConfig::new(CNN_POOL).init(),
            embedding: Param::from_tensor(Tensor::zeros([ACTIONS, EMBED], device)),
            gru: GruConfig::new(CNN + EMBED, HIDDEN, true)
                .with_reset_after(true)
                .init(device),
            actor: LinearConfig::new(HIDDEN, ACTIONS).init(device),
            critic: LinearConfig::new(HIDDEN, 1).init(device),
        }
    }

    /// Uploads packed BGRA8; channel selection, float conversion and normalization run on device.
    pub fn encode_bgra(&self, frames: &[Vec<u8>], device: &Device) -> Tensor<2> {
        assert!(!frames.is_empty(), "at least one frame is required");
        assert!(
            frames.iter().all(|f| f.len() == H * W * 4),
            "each frame must be 1280x720 BGRA8"
        );
        let packed: Vec<i32> = frames.iter().flatten().map(|&x| x as i32).collect();
        let bgra =
            Tensor::<4, Int>::from_data(TensorData::new(packed, [frames.len(), H, W, 4]), device)
                .float();
        let r = bgra.clone().slice([0..frames.len(), 0..H, 0..W, 2..3]);
        let g = bgra.clone().slice([0..frames.len(), 0..H, 0..W, 1..2]);
        let b = bgra.slice([0..frames.len(), 0..H, 0..W, 0..1]);
        let rgb = Tensor::cat(vec![r, g, b], 3)
            .permute([0, 3, 1, 2])
            .div_scalar(255.0);
        let x = self.relu.forward(self.conv1.forward(rgb));
        let x = self.relu.forward(self.conv2.forward(x));
        let x = self.relu.forward(self.conv3.forward(x));
        self.pool.forward(x).reshape([frames.len(), CNN])
    }

    /// Upload one frame as packed BGRA8, retaining the four-byte pixel format on device.
    pub fn upload_bgra(frame: Vec<u8>, device: &Device) -> GpuFrame {
        assert_eq!(frame.len(), H * W * 4, "frame must be 1280x720 BGRA8");
        // A flat allocation avoids HIP's pitched copy of 921,600 four-byte rows.
        let data = TensorData::from_bytes_vec(frame, [H * W * 4], DType::U8);
        Tensor::from_data(
            data,
            TensorCreationOptions::new(device.clone()).with_dtype(DType::U8),
        )
    }

    /// Convert resident BGRA8 tensors to normalized RGB and encode them with the CNN.
    pub fn encode_gpu_bgra(&self, frames: &[GpuFrame], _device: &Device) -> Tensor<2> {
        assert!(!frames.is_empty(), "at least one frame is required");
        assert!(
            frames
                .iter()
                .all(|frame| { frame.dims() == [H * W * 4] && frame.dtype() == DType::U8 }),
            "each resident frame must be 1280x720 BGRA8"
        );
        let packed = Tensor::cat(frames.to_vec(), 0);
        let packed = if let Some(strategy) = self.conv1.weight.val().gradient_checkpointing_strategy() {
            packed.autodiff().with_gradient_checkpointing_strategy(strategy).float()
        } else {
            packed.float()
        };
        let count = frames.len();
        let packed = packed.reshape([count, H, W, 4]);
        let r = packed.clone().slice([0..count, 0..H, 0..W, 2..3]);
        let g = packed.clone().slice([0..count, 0..H, 0..W, 1..2]);
        let b = packed.slice([0..count, 0..H, 0..W, 0..1]);
        let rgb = Tensor::cat(vec![r, g, b], 3)
            .permute([0, 3, 1, 2])
            .div_scalar(255.0);
        let x = self.relu.forward(self.conv1.forward(rgb));
        let x = self.relu.forward(self.conv2.forward(x));
        let x = self.relu.forward(self.conv3.forward(x));
        self.pool.forward(x).reshape([count, CNN])
    }

    pub fn heads(
        &self,
        features: Tensor<3>,
        previous: Tensor<2, Int>,
        hidden: Option<Tensor<2>>,
    ) -> (Tensor<3>, Tensor<2>, Tensor<2>) {
        self.heads_with_gru(features, previous, hidden, false)
    }

    pub fn heads_with_gru(
        &self,
        features: Tensor<3>,
        previous: Tensor<2, Int>,
        hidden: Option<Tensor<2>>,
        batched_gru: bool,
    ) -> (Tensor<3>, Tensor<2>, Tensor<2>) {
        let [batch, time, width] = features.shape().dims();
        assert_eq!(width, CNN, "CNN feature width must be 288");
        assert_eq!(
            previous.shape().dims(),
            [batch, time],
            "previous-action indices must be [B,T]"
        );
        let action = self
            .embedding
            .val()
            .select(0, previous.reshape([batch * time]));
        let recurrent_input = Tensor::cat(vec![features.reshape([batch * time, CNN]), action], 1)
            .reshape([batch, time, CNN + EMBED]);
        let sequence = if batched_gru && time > 1 {
            self.batched_gru(recurrent_input, hidden)
        } else {
            self.gru.forward(recurrent_input, hidden)
        };
        let logits = self
            .actor
            .forward(sequence.clone().reshape([batch * time, HIDDEN]))
            .reshape([batch, time, ACTIONS]);
        let values = self
            .critic
            .forward(sequence.clone().reshape([batch * time, HIDDEN]))
            .reshape([batch, time]);
        let last = sequence
            .slice([0..batch, time - 1..time, 0..HIDDEN])
            .reshape([batch, HIDDEN]);
        (logits, values, last)
    }

    fn batched_gru(&self, input: Tensor<3>, hidden: Option<Tensor<2>>) -> Tensor<3> {
        let gru = &self.gru;
        let [batch, time, input_width] = input.dims();
        let gates = [&gru.update_gate, &gru.reset_gate, &gru.new_gate];
        let input_weight = Tensor::cat(gates.map(|gate| gate.input_transform.weight.val()).to_vec(), 1);
        let hidden_weight = Tensor::cat(gates.map(|gate| gate.hidden_transform.weight.val()).to_vec(), 1);
        let input_biases: Option<Vec<_>> = gates
            .iter()
            .map(|gate| gate.input_transform.bias.as_ref().map(|bias| bias.val()))
            .collect();
        let hidden_biases: Option<Vec<_>> = gates
            .iter()
            .map(|gate| gate.hidden_transform.bias.as_ref().map(|bias| bias.val()))
            .collect();
        let (Some(input_biases), Some(hidden_biases)) = (input_biases, hidden_biases) else {
            return gru.forward(input, hidden);
        };
        if !gru.reset_after {
            return gru.forward(input, hidden);
        }
        let device = input.device();
        let input_bias = Tensor::cat(input_biases, 0).unsqueeze::<2>();
        let hidden_bias = Tensor::cat(hidden_biases, 0).unsqueeze::<2>();
        let projected = (input.reshape([batch * time, input_width]).matmul(input_weight) + input_bias)
            .reshape([batch, time, 3 * HIDDEN]);
        let mut hidden = hidden.unwrap_or_else(|| Tensor::zeros([batch, HIDDEN], &device));
        let mut sequence = Vec::with_capacity(time);
        for input_step in projected.iter_dim(1) {
            let input_step = input_step.squeeze_dim::<2>(1);
            let projected_hidden = hidden.clone().matmul(hidden_weight.clone()) + hidden_bias.clone();
            let update = gru.gate_activation.forward(
                input_step.clone().slice([0..batch, 0..HIDDEN])
                    + projected_hidden.clone().slice([0..batch, 0..HIDDEN]),
            );
            let reset = gru.gate_activation.forward(
                input_step.clone().slice([0..batch, HIDDEN..2 * HIDDEN])
                    + projected_hidden.clone().slice([0..batch, HIDDEN..2 * HIDDEN]),
            );
            let candidate = gru.hidden_activation.forward(
                input_step.slice([0..batch, 2 * HIDDEN..3 * HIDDEN])
                    + reset * projected_hidden.slice([0..batch, 2 * HIDDEN..3 * HIDDEN]),
            );
            hidden = candidate * update.clone().neg().add_scalar(1.0) + update * hidden;
            if let Some(clip) = gru.clip {
                hidden = hidden.clamp(-clip, clip);
            }
            sequence.push(hidden.clone().unsqueeze_dim::<3>(1));
        }
        Tensor::cat(sequence, 1)
    }

    pub fn load(path: impl AsRef<Path>, device: &Device) -> Result<(Self, u64), String> {
        let checkpoint: Checkpoint =
            serde_json::from_slice(&fs::read(&path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        let mut model = Self::new(device);
        model.assign(&checkpoint.tensors, device)?;
        Ok((model, checkpoint.update))
    }

    pub fn save(&self, path: impl AsRef<Path>, update: u64) -> Result<(), String> {
        let mut tensors = BTreeMap::new();
        self.export_into(&mut tensors);
        let device = self.embedding.val().device();
        let features = self
            .encode_bgra(&parity_frames(), &device)
            .reshape([1, 2, CNN]);
        let previous = Tensor::<2, Int>::from_data(TensorData::new(vec![0, 3], [1, 2]), &device);
        let (logits, values, hidden) = self.heads(features, previous, None);
        let parity = Parity {
            previous: vec![0, 3],
            logits: logits
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| e.to_string())?,
            values: values
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| e.to_string())?,
            hidden: hidden
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| e.to_string())?,
        };
        let checkpoint = Checkpoint {
            update,
            tensors,
            parity: Some(parity),
        };
        fs::write(
            path,
            serde_json::to_vec(&checkpoint).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())
    }

    pub fn check_parity(path: impl AsRef<Path>, device: &Device) -> Result<f32, String> {
        let checkpoint: Checkpoint =
            serde_json::from_slice(&fs::read(&path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        let expected = checkpoint
            .parity
            .ok_or("checkpoint has no parity reference")?;
        let frames = parity_frames();
        let model = Self::load(path, device)?.0;
        let features = model.encode_bgra(&frames, device).reshape([1, 2, CNN]);
        let previous =
            Tensor::<2, Int>::from_data(TensorData::new(expected.previous.clone(), [1, 2]), device);
        let (logits, values, hidden) = model.heads(features, previous, None);
        let mut got = logits
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| e.to_string())?;
        got.extend(
            values
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| e.to_string())?,
        );
        got.extend(
            hidden
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| e.to_string())?,
        );
        let mut want = expected.logits;
        want.extend(expected.values);
        want.extend(expected.hidden);
        if got.len() != want.len() {
            return Err(format!(
                "parity size mismatch: {} vs {}",
                got.len(),
                want.len()
            ));
        }
        if !got.iter().chain(&want).all(|value| value.is_finite()) {
            return Err("parity reference or Burn output contains a non-finite value".into());
        }
        let max_error = got
            .iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if !max_error.is_finite() || max_error > 3.0e-3 {
            return Err(format!("parity max_abs={max_error:.6e} exceeds 3e-3"));
        }
        Ok(max_error)
    }

    fn assign(&mut self, src: &BTreeMap<String, TensorEntry>, d: &Device) -> Result<(), String> {
        set_conv(&mut self.conv1, src, "encoder.0", d)?;
        set_conv(&mut self.conv2, src, "encoder.2", d)?;
        set_conv(&mut self.conv3, src, "encoder.4", d)?;
        self.embedding = Param::from_tensor(tensor::<2>(
            src,
            "previous_action_embedding.weight",
            [ACTIONS, EMBED],
            d,
        )?);
        set_linear(&mut self.actor, src, "actor", d)?;
        set_linear(&mut self.critic, src, "critic", d)?;
        let names = [("r", 0), ("z", 1), ("n", 2)];
        for (gate, chunk) in names {
            let input = tensor::<2>(src, "recurrent.weight_ih_l0", [3 * HIDDEN, CNN + EMBED], d)?
                .slice([chunk * HIDDEN..(chunk + 1) * HIDDEN, 0..CNN + EMBED])
                .swap_dims(0, 1);
            let hidden = tensor::<2>(src, "recurrent.weight_hh_l0", [3 * HIDDEN, HIDDEN], d)?
                .slice([chunk * HIDDEN..(chunk + 1) * HIDDEN, 0..HIDDEN])
                .swap_dims(0, 1);
            let bias_ih = tensor::<1>(src, "recurrent.bias_ih_l0", [3 * HIDDEN], d)?
                .slice([chunk * HIDDEN..(chunk + 1) * HIDDEN]);
            let bias_hh = tensor::<1>(src, "recurrent.bias_hh_l0", [3 * HIDDEN], d)?
                .slice([chunk * HIDDEN..(chunk + 1) * HIDDEN]);
            let controller = match gate {
                "r" => &mut self.gru.reset_gate,
                "z" => &mut self.gru.update_gate,
                _ => &mut self.gru.new_gate,
            };
            controller.input_transform.weight = Param::from_tensor(input);
            controller.hidden_transform.weight = Param::from_tensor(hidden);
            controller.input_transform.bias = Some(Param::from_tensor(bias_ih));
            controller.hidden_transform.bias = Some(Param::from_tensor(bias_hh));
        }
        Ok(())
    }

    fn export_into(&self, out: &mut BTreeMap<String, TensorEntry>) {
        export_conv(out, "encoder.0", &self.conv1);
        export_conv(out, "encoder.2", &self.conv2);
        export_conv(out, "encoder.4", &self.conv3);
        export_param(
            out,
            "previous_action_embedding.weight",
            self.embedding.val(),
        );
        export_linear(out, "actor", &self.actor);
        export_linear(out, "critic", &self.critic);
        for (gate, controller) in [
            ("r", &self.gru.reset_gate),
            ("z", &self.gru.update_gate),
            ("n", &self.gru.new_gate),
        ] {
            let start = match gate {
                "r" => 0,
                "z" => HIDDEN,
                _ => 2 * HIDDEN,
            };
            export_gate_weight(
                out,
                "recurrent.weight_ih_l0",
                controller.input_transform.weight.val().clone(),
                start,
            );
            export_gate_weight(
                out,
                "recurrent.weight_hh_l0",
                controller.hidden_transform.weight.val().clone(),
                start,
            );
            export_gate_bias(
                out,
                "recurrent.bias_ih_l0",
                controller
                    .input_transform
                    .bias
                    .as_ref()
                    .unwrap()
                    .val()
                    .clone(),
                start,
            );
            export_gate_bias(
                out,
                "recurrent.bias_hh_l0",
                controller
                    .hidden_transform
                    .bias
                    .as_ref()
                    .unwrap()
                    .val()
                    .clone(),
                start,
            );
        }
    }
}

fn tensor<const D: usize>(
    src: &BTreeMap<String, TensorEntry>,
    key: &str,
    shape: [usize; D],
    d: &Device,
) -> Result<Tensor<D>, String> {
    let item = src
        .get(key)
        .ok_or_else(|| format!("missing tensor {key}"))?;
    if item.shape != shape || item.data.len() != shape.iter().product::<usize>() {
        return Err(format!("bad shape for {key}: {:?}", item.shape));
    }
    Ok(Tensor::from_data(
        TensorData::new(item.data.clone(), shape),
        d,
    ))
}
fn set_conv(
    layer: &mut Conv2d,
    s: &BTreeMap<String, TensorEntry>,
    key: &str,
    d: &Device,
) -> Result<(), String> {
    let shape = layer.weight.shape().dims();
    layer.weight = Param::from_tensor(tensor(s, &format!("{key}.weight"), shape, d)?);
    layer.bias = Some(Param::from_tensor(tensor(
        s,
        &format!("{key}.bias"),
        [shape[0]],
        d,
    )?));
    Ok(())
}
fn set_linear(
    layer: &mut Linear,
    s: &BTreeMap<String, TensorEntry>,
    key: &str,
    d: &Device,
) -> Result<(), String> {
    let [i, o] = layer.weight.shape().dims();
    layer.weight =
        Param::from_tensor(tensor::<2>(s, &format!("{key}.weight"), [o, i], d)?.swap_dims(0, 1));
    layer.bias = Some(Param::from_tensor(tensor::<1>(
        s,
        &format!("{key}.bias"),
        [o],
        d,
    )?));
    Ok(())
}
fn export_param<const D: usize>(out: &mut BTreeMap<String, TensorEntry>, key: &str, t: Tensor<D>) {
    let shape = t.shape().dims::<D>().to_vec();
    let data = t.into_data().try_to_vec::<f32>().expect("tensor data");
    out.insert(key.into(), TensorEntry { shape, data });
}
fn export_conv(out: &mut BTreeMap<String, TensorEntry>, key: &str, c: &Conv2d) {
    export_param(out, &format!("{key}.weight"), c.weight.val().clone());
    export_param(
        out,
        &format!("{key}.bias"),
        c.bias.as_ref().unwrap().val().clone(),
    );
}
fn export_linear(out: &mut BTreeMap<String, TensorEntry>, key: &str, l: &Linear) {
    export_param(
        out,
        &format!("{key}.weight"),
        l.weight.val().clone().swap_dims(0, 1),
    );
    export_param(
        out,
        &format!("{key}.bias"),
        l.bias.as_ref().unwrap().val().clone(),
    );
}
fn export_gate_weight(
    out: &mut BTreeMap<String, TensorEntry>,
    key: &str,
    t: Tensor<2>,
    start: usize,
) {
    let data = t
        .swap_dims(0, 1)
        .into_data()
        .try_to_vec::<f32>()
        .expect("tensor data");
    let cols = if key.contains("weight_ih") {
        CNN + EMBED
    } else {
        HIDDEN
    };
    let target = out.entry(key.into()).or_insert_with(|| TensorEntry {
        shape: vec![3 * HIDDEN, cols],
        data: vec![0.0; 3 * HIDDEN * cols],
    });
    target.data[start * cols..(start + HIDDEN) * cols].copy_from_slice(&data);
}
fn export_gate_bias(
    out: &mut BTreeMap<String, TensorEntry>,
    key: &str,
    t: Tensor<1>,
    start: usize,
) {
    let data = t.into_data().try_to_vec::<f32>().expect("tensor data");
    let target = out.entry(key.into()).or_insert_with(|| TensorEntry {
        shape: vec![3 * HIDDEN],
        data: vec![0.0; 3 * HIDDEN],
    });
    target.data[start..start + HIDDEN].copy_from_slice(&data);
}

/// Deterministic synthetic BGRA8 frames shared with Export-BurnAimWeights.py.
pub fn parity_frames() -> Vec<Vec<u8>> {
    (0..2)
        .map(|frame| {
            let mut v = Vec::with_capacity(H * W * 4);
            for y in 0..H {
                for x in 0..W {
                    let base = (frame * 19 + y * 7 + x * 13) & 255;
                    v.extend_from_slice(&[
                        ((base + 31) & 255) as u8,
                        ((base + 73) & 255) as u8,
                        ((base + 127) & 255) as u8,
                        255,
                    ]);
                }
            }
            v
        })
        .collect()
}
