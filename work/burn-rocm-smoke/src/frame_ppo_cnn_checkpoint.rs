//! Checkpoint a whole 720p CNN block as a single Burn autodiff operation.

use burn::backend::{
    Autodiff, AutodiffBackend, Backend, FloatDType, Rocm, Scalar,
    autodiff::{
        checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
        grads::Gradients,
        ops::{Backward, Ops, OpsKind},
    },
    ops::{ConvOptions, FloatTensorOps},
    tensor::{FloatTensor, IntTensor},
};
use burn::tensor::Tensor;

use super::frame_ppo_model::{
    CNN, CNN_PADDINGS, CNN_POOL, CNN_STRIDE, GpuFrame, H, Policy, W,
};

type RocmAutodiff = Autodiff<Rocm>;

fn forward<B: Backend>(frames: Vec<IntTensor<B>>, params: [FloatTensor<B>; 6]) -> FloatTensor<B> {
    let count = frames.len();
    let packed = B::int_cat(frames, 0);
    let packed = B::float_reshape(B::int_into_float(packed, FloatDType::F32), [count, H, W, 4].into());
    let rgb = [2usize, 1, 0].map(|channel| {
        B::float_slice(
            packed.clone(),
            &[ (0..count).into(), (0..H).into(), (0..W).into(), (channel..channel + 1).into() ],
        )
    });
    let rgb = B::float_permute(B::float_cat(Vec::from(rgb), 3), &[0, 3, 1, 2]);
    let mut x = B::float_div_scalar(rgb, Scalar::from(255.0f32));
    let [w1, b1, w2, b2, w3, b3] = params;
    for ((weight, bias), padding) in [(w1, b1), (w2, b2), (w3, b3)].into_iter().zip(CNN_PADDINGS) {
        let options = ConvOptions::new_with_padding(
            CNN_STRIDE, [(padding, padding); 2], [1, 1], 1,
        );
        x = B::relu(B::conv2d(x, weight, Some(bias), options));
    }
    B::float_reshape(B::adaptive_avg_pool2d(x, CNN_POOL), [count, CNN].into())
}

#[derive(Debug)]
struct CnnBackward;

impl Backward<Rocm, 6> for CnnBackward {
    type State = (Vec<IntTensor<Rocm>>, [FloatTensor<Rocm>; 6]);

    fn backward(
        self,
        ops: Ops<Self::State, 6>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let upstream = grads.consume::<Rocm>(&ops.node);
        let (frames, params) = ops.state;
        // Fresh leaves keep the recompute on a separate tape from the outer backward.
        let leaves = params.map(|param| {
            RocmAutodiff::float_set_require_grad(RocmAutodiff::from_inner(param), true)
        });
        let features = forward::<RocmAutodiff>(frames, leaves.clone());
        let objective = RocmAutodiff::float_sum(RocmAutodiff::float_mul(
            features,
            RocmAutodiff::from_inner(upstream),
        ));
        let mut recomputed = RocmAutodiff::backward(objective);
        for (parent, leaf) in ops.parents.into_iter().zip(leaves) {
            if let Some(parent) = parent {
                let gradient = RocmAutodiff::grad_remove(&leaf, &mut recomputed)
                    .expect("rematerialized CNN must produce all parameter gradients");
                grads.register::<Rocm>(parent.id, gradient);
            }
        }
    }
}

fn checkpoint_cnn(
    frames: Vec<IntTensor<Rocm>>,
    params: [FloatTensor<RocmAutodiff>; 6],
) -> FloatTensor<RocmAutodiff> {
    let prepared = CnnBackward
        .prepare::<NoCheckpointing>(params.each_ref().map(|param| param.node()))
        .compute_bound()
        .stateful();
    let params = params.map(|param| param.into_primitive());
    match prepared {
        OpsKind::Tracked(prep) => {
            let output = forward::<Rocm>(frames.clone(), params.clone());
            prep.finish((frames, params), output)
        }
        OpsKind::UnTracked(prep) => prep.finish(forward::<Rocm>(frames, params)),
    }
}

pub fn encode(policy: &Policy, frames: &[GpuFrame]) -> Tensor<2> {
    let layers = [&policy.conv1, &policy.conv2, &policy.conv3];
    let [[w1, b1], [w2, b2], [w3, b3]] = layers.map(|layer| {
        let weight = layer.weight.val().try_into_primitive::<RocmAutodiff>()
            .expect("CNN checkpoint needs ROCm autodiff weights");
        let bias = layer.bias.as_ref().expect("CNN checkpoint requires biases").val()
            .try_into_primitive::<RocmAutodiff>()
            .expect("CNN checkpoint needs ROCm autodiff biases");
        [weight, bias]
    });
    // Save handles to the resident frames so checkpoints do not retain a second packed copy.
    let frames = frames.iter().cloned()
        .map(|frame| frame.try_into_primitive::<Rocm>().expect("CNN checkpoint needs ROCm frames"))
        .collect();
    Tensor::from_primitive::<RocmAutodiff>(checkpoint_cnn(frames, [w1, b1, w2, b2, w3, b3]))
}
