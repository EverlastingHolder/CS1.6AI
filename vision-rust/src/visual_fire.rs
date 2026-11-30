use crate::controller::FramePolicy;
use crate::gpu_inference::FireHead;
use crate::inference::Detection;

const DECISION_INTERVAL: f32 = 0.12;
const SHOT_COOLDOWN: f32 = 0.47;
const TAP_DURATION: f32 = 0.024;

#[derive(Clone)]
pub struct FireDecision {
    pub decision: u64,
    pub elapsed_s: f64,
    pub features: [f32; 6],
    pub shoot: bool,
    pub probability: f64,
    pub frame_present: bool,
}

pub struct FireStep {
    pub attack: bool,
    pub fire_request: bool,
    pub decision: Option<FireDecision>,
}

/// Seedable Bernoulli policy for the learned fire head. Aim and movement stay
/// in `FramePolicy`; this policy only chooses whether to request a single tap.
pub struct VisualFirePolicy {
    rng: SplitMix64,
    decision_id: u64,
    next_decision: f32,
    next_shot: f32,
    attack_until: f32,
    no_input_delays: bool,
}

impl VisualFirePolicy {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: SplitMix64(seed),
            decision_id: 0,
            next_decision: 0.0,
            next_shot: 0.0,
            attack_until: 0.0,
            no_input_delays: false,
        }
    }

    /// Disable decision, shot-cooldown, and tap-duration delays for experiments.
    /// In this mode every eligible fresh frame can choose fire again.
    pub fn with_no_input_delays(mut self, enabled: bool) -> Self {
        self.no_input_delays = enabled;
        self
    }

    pub fn step(
        &mut self,
        now: f32,
        elapsed_s: f64,
        frame_policy: &FramePolicy,
        detection: Detection,
        head: Option<FireHead>,
    ) -> FireStep {
        let eligible = frame_policy.learned_fire_candidate(now, detection);
        self.step_with_eligibility(now, elapsed_s, eligible, head)
    }

    /// Use an explicitly computed per-frame gate when another controller owns
    /// aim and movement (for example, tactical direct-detection eligibility).
    /// Cooldowns and tap timing remain identical to `step`.
    pub fn step_with_eligibility(
        &mut self,
        now: f32,
        elapsed_s: f64,
        eligible: bool,
        head: Option<FireHead>,
    ) -> FireStep {
        let mut decision = None;
        let mut fire_request = false;
        if let Some(head) = head
            && (self.no_input_delays || (now >= self.next_decision && now >= self.next_shot))
            && eligible
        {
            if !self.no_input_delays {
                // Throttle decisions even if captures run above 100 FPS. Sampling
                // only with a visible, nearby target avoids creating blind-fire
                // negatives in the training trace.
                self.next_decision = now + DECISION_INTERVAL;
            }
            let probability = sigmoid(f64::from(head.logit));
            let shoot = self.rng.unit_f64() < probability;
            let id = self.decision_id;
            self.decision_id = self.decision_id.saturating_add(1);
            if shoot && !self.no_input_delays {
                self.next_shot = now + SHOT_COOLDOWN;
                self.attack_until = now + TAP_DURATION;
            }
            if shoot {
                fire_request = true;
            }
            decision = Some(FireDecision {
                decision: id,
                elapsed_s,
                features: head.features,
                shoot,
                probability,
                frame_present: true,
            });
        }
        FireStep {
            attack: if self.no_input_delays {
                fire_request
            } else {
                now < self.attack_until
            },
            fire_request,
            decision,
        }
    }
}

fn sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

/// Small dependency-free SplitMix64 generator, with stable behavior for a
/// supplied seed across runs and platforms.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    fn unit_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}
