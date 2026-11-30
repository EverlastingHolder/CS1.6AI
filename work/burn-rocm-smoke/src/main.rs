use burn::{
    module::Module,
    nn::{
        PaddingConfig2d,
        conv::{Conv2d, Conv2dConfig},
        pool::AdaptiveAvgPool2dConfig,
        Gru, GruConfig, Linear, LinearConfig, Relu,
    },
    optim::{AdamConfig, GradientsParams},
    tensor::{Device, Distribution, Tensor},
};

const BATCH: usize = 1;
const SEQUENCE: usize = 2;
const HEIGHT: usize = 720;
const WIDTH: usize = 1280;
const ACTION_FEATURES: usize = 8;
const CNN_FEATURES: usize = 48 * 2 * 3;
const HIDDEN: usize = 128;

#[derive(Module, Debug)]
struct Policy {
    conv1: Conv2d,
    conv2: Conv2d,
    conv3: Conv2d,
    relu: Relu,
    pool: burn::nn::pool::AdaptiveAvgPool2d,
    gru: Gru,
    head: Linear,
}

impl Policy {
    fn new(device: &Device) -> Self {
        let conv = |channels, kernel| {
            Conv2dConfig::new(channels, [kernel, kernel])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Same)
                .init(device)
        };
        Self {
            conv1: conv([3, 16], 5),
            conv2: conv([16, 32], 3),
            conv3: conv([32, 48], 3),
            relu: Relu::new(),
            pool: AdaptiveAvgPool2dConfig::new([2, 3]).init(),
            gru: GruConfig::new(CNN_FEATURES + ACTION_FEATURES, HIDDEN, true).init(device),
            head: LinearConfig::new(HIDDEN, 3).init(device),
        }
    }

    fn forward(
        &self,
        images: Tensor<4>,
        previous_action: Tensor<3>,
    ) -> Tensor<2> {
        let features = self.relu.forward(self.conv1.forward(images));
        let features = self.relu.forward(self.conv2.forward(features));
        let features = self.relu.forward(self.conv3.forward(features));
        let features = self.pool.forward(features).reshape([BATCH * SEQUENCE, CNN_FEATURES]);
        let features = features.reshape([BATCH, SEQUENCE, CNN_FEATURES]);
        let sequence_input = Tensor::cat(vec![features, previous_action], 2);
        let recurrent = self.gru.forward(sequence_input, None);
        self.head
            .forward(recurrent.reshape([BATCH * SEQUENCE, HIDDEN]))
    }
}

fn main() {
    // ROCm is explicit: there is no CPU or alternate-backend fallback.
    let device = Device::rocm(0).autodiff();

    println!("backend=ROCm device={device:?} dtype=f32");
    println!(
        "images=[{BATCH},{SEQUENCE},3,{HEIGHT},{WIDTH}] action=[{BATCH},{SEQUENCE},{ACTION_FEATURES}] cnn_pool=[{BATCH},{SEQUENCE},48,2,3] gru_input=[{BATCH},{SEQUENCE},{}] hidden={HIDDEN}",
        CNN_FEATURES + ACTION_FEATURES
    );

    run_training_step(device);
}

fn run_training_step(device: Device) {
    let model = Policy::new(&device);
    let images = Tensor::<4>::random(
        [BATCH * SEQUENCE, 3, HEIGHT, WIDTH],
        Distribution::Default,
        &device,
    );
    let previous_action = Tensor::<3>::random(
        [BATCH, SEQUENCE, ACTION_FEATURES],
        Distribution::Default,
        &device,
    );
    let targets = Tensor::<2>::random(
        [BATCH * SEQUENCE, 3],
        Distribution::Default,
        &device,
    );

    let cnn_before = model.conv1.weight.val().clone();
    let gru_before = model.gru.update_gate.input_transform.weight.val().clone();

    let prediction = model.forward(images, previous_action);
    println!("prediction_shape={:?}", prediction.shape().dims::<2>());
    let loss = (prediction - targets).powf_scalar(2.0).mean();
    let loss_value = loss.clone().into_scalar::<f32>();
    assert!(loss_value.is_finite(), "loss is not finite: {loss_value}");

    let gradients = GradientsParams::from_grads(loss.backward(), &model);
    let cnn_grad = gradients
        .get::<4>(model.conv1.weight.id)
        .expect("CNN convolution has no gradient")
        .abs()
        .sum()
        .into_scalar::<f32>();
    let gru_grad = gradients
        .get::<2>(model.gru.update_gate.input_transform.weight.id)
        .expect("GRU has no gradient")
        .abs()
        .sum()
        .into_scalar::<f32>();
    assert!(cnn_grad.is_finite() && cnn_grad > 0.0, "CNN gradient is zero/non-finite: {cnn_grad}");
    assert!(gru_grad.is_finite() && gru_grad > 0.0, "GRU gradient is zero/non-finite: {gru_grad}");

    let mut optimizer = AdamConfig::new().init();
    let updated = optimizer.step(1.0e-3, model, gradients);
    let cnn_change = (updated.conv1.weight.val().clone() - cnn_before)
        .abs()
        .sum()
        .into_scalar::<f32>();
    let gru_change = (updated.gru.update_gate.input_transform.weight.val().clone() - gru_before)
        .abs()
        .sum()
        .into_scalar::<f32>();
    assert!(cnn_change.is_finite() && cnn_change > 0.0, "CNN weights did not change: {cnn_change}");
    assert!(gru_change.is_finite() && gru_change > 0.0, "GRU weights did not change: {gru_change}");

    println!(
        "PASS loss={loss_value:.6} cnn_grad_l1={cnn_grad:.6e} gru_grad_l1={gru_grad:.6e} cnn_weight_delta_l1={cnn_change:.6e} gru_weight_delta_l1={gru_change:.6e}"
    );
}
