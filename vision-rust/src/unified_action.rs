use anyhow::{Result, ensure};
use std::time::Duration;

pub const POLICY_ACTION_OUTPUT: &str = "policy_action";
pub const YAW_LIMIT_DEG: f32 = 30.0;
pub const PITCH_LIMIT_DEG: f32 = 15.0;

#[derive(Clone, Copy, Debug, Default)]
pub struct UnifiedAction {
    pub backward: bool,
    pub forward: bool,
    pub left: bool,
    pub right: bool,
    pub attack: bool,
    pub x: i32,
    pub y: i32,
}

const FORWARD_RELEASE_BEFORE_SHOT: Duration = Duration::from_millis(120);

#[derive(Default)]
pub struct ForwardShotPrep {
    released_at: Option<Duration>,
}

impl ForwardShotPrep {
    pub fn apply(&mut self, mut action: UnifiedAction, at: Duration) -> UnifiedAction {
        if action.forward && !action.attack {
            self.released_at = None;
        } else {
            let released_at = *self.released_at.get_or_insert(at);
            if action.forward {
                action.forward = false;
                action.attack = at.saturating_sub(released_at) >= FORWARD_RELEASE_BEFORE_SHOT;
            }
        }
        action
    }
}

/// Decode action logits and per-100ms yaw/pitch deltas into one frame action.
pub fn decode(
    values: [f32; 9],
    dt_s: f32,
    mouse_yaw: f32,
    mouse_pitch: f32,
) -> Result<UnifiedAction> {
    ensure!(
        values.iter().all(|value| value.is_finite()),
        "policy_action contains non-finite values"
    );
    ensure!(
        dt_s.is_finite() && dt_s > 0.0,
        "policy action interval must be finite and positive"
    );
    ensure!(
        mouse_yaw.is_finite() && mouse_yaw > 0.0,
        "mouse yaw sensitivity must be finite and positive"
    );
    ensure!(
        mouse_pitch.is_finite() && mouse_pitch > 0.0,
        "mouse pitch sensitivity must be finite and positive"
    );

    let movement = choose_axis([values[0], values[1], values[2]]);
    let strafe = choose_axis([values[3], values[4], values[5]]);
    let interval_scale = dt_s.min(0.03) / 0.1;
    let yaw = (values[6] * interval_scale).clamp(-YAW_LIMIT_DEG, YAW_LIMIT_DEG);
    let pitch = (values[7] * interval_scale).clamp(-PITCH_LIMIT_DEG, PITCH_LIMIT_DEG);
    Ok(UnifiedAction {
        backward: movement == 0,
        forward: movement == 2,
        left: strafe == 0,
        right: strafe == 2,
        attack: values[8] > 0.0,
        x: (yaw / mouse_yaw).round() as i32,
        y: (pitch / mouse_pitch).round() as i32,
    })
}

/// Class indices are [negative, neutral, positive]. Neutral wins any tie.
fn choose_axis(logits: [f32; 3]) -> usize {
    let maximum = logits.into_iter().fold(f32::NEG_INFINITY, f32::max);
    if logits[1] == maximum {
        1
    } else if logits[0] == maximum {
        0
    } else {
        2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_each_model_action_and_converts_both_aim_axes() {
        let action = decode(
            [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 4.0, -2.0, 1.0],
            0.03,
            0.1,
            0.1,
        )
        .unwrap();
        assert!(!action.backward);
        assert!(action.forward);
        assert!(action.right);
        assert!(!action.left);
        assert!(action.attack);
        assert_eq!((action.x, action.y), (12, -6));
    }

    #[test]
    fn neutral_logits_release_axes_and_nonpositive_fire_logit_releases_attack() {
        let action = decode([0.0; 9], 0.1, 0.1, 0.1).unwrap();
        assert!(!action.backward && !action.forward);
        assert!(!action.left && !action.right);
        assert!(!action.attack);
        assert_eq!((action.x, action.y), (0, 0));
    }

    #[test]
    fn model_can_choose_backward_and_left_on_the_next_frame() {
        let forward = decode(
            [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0],
            0.01,
            0.01,
            0.01,
        )
        .unwrap();
        let reverse = decode(
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0],
            0.01,
            0.01,
            0.01,
        )
        .unwrap();
        assert!(forward.forward && forward.right);
        assert!(reverse.backward && reverse.left);
    }

    #[test]
    fn ties_choose_idle_and_never_fire() {
        let action = decode([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0], 0.1, 0.1, 0.1).unwrap();
        assert!(!action.backward && !action.forward);
        assert!(!action.left && !action.right);
        assert!(!action.attack);
    }

    #[test]
    fn angular_deltas_are_scaled_by_interval_and_clamped() {
        let action = decode(
            [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1000.0, -1000.0, -1.0],
            0.03,
            0.2,
            0.2,
        )
        .unwrap();
        assert_eq!((action.x, action.y), (150, -75));
    }

    #[test]
    fn releases_forward_before_fire_and_preserves_the_other_axes() {
        let mut prep = ForwardShotPrep::default();
        let model = UnifiedAction {
            forward: true,
            left: true,
            attack: true,
            x: 7,
            y: -3,
            ..UnifiedAction::default()
        };
        let waiting = prep.apply(model, Duration::from_millis(10));
        assert!(!waiting.forward && !waiting.attack);
        assert!(waiting.left && (waiting.x, waiting.y) == (7, -3));
        assert!(!prep.apply(model, Duration::from_millis(129)).attack);
        let settled = prep.apply(model, Duration::from_millis(130));
        assert!(!settled.forward && settled.attack);
        let no_fire = UnifiedAction {
            attack: false,
            ..model
        };
        let resumed = prep.apply(no_fire, Duration::from_millis(140));
        assert!(resumed.forward && !resumed.attack);
        assert!(!prep.apply(model, Duration::from_millis(150)).attack);
    }
}
