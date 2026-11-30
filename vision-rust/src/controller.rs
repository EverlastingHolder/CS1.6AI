use crate::inference::Detection;

#[derive(Clone, Copy)]
pub struct Settings {
    pub confidence: f32,
    pub width_min: f32,
    pub horizontal_gate: f32,
    pub vertical_gate: f32,
    pub mouse_yaw: f32,
    pub mouse_pitch: f32,
    pub focal: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            confidence: 0.56,
            width_min: 0.0105,
            horizontal_gate: 0.24,
            vertical_gate: 0.28,
            mouse_yaw: 0.012744,
            mouse_pitch: 0.01274,
            focal: 2.0 / 3.0,
        }
    }
}

#[derive(Default)]
pub struct Action {
    pub x: i32,
    pub y: i32,
    pub forward: bool,
    /// -1 holds A, 1 holds D, and 0 releases both.
    pub strafe: i8,
    pub attack: bool,
    pub fire_request: bool,
}

pub struct FramePolicy {
    settings: Settings,
    no_input_delays: bool,
    last_seen: f32,
    moving_until: f32,
    next_turn: f32,
    last_turn: f32,
    next_shot: f32,
    attack_until: f32,
    scan_bearing: f32,
    aligned_since: Option<(f32, f32)>,
    pub detector_frames: usize,
    pub centered_frames: usize,
    pub max_confidence: f32,
}

impl FramePolicy {
    pub fn new(settings: Settings) -> Self {
        Self {
            settings,
            no_input_delays: false,
            last_seen: 0.0,
            moving_until: 0.0,
            next_turn: 0.0,
            last_turn: f32::NEG_INFINITY,
            next_shot: 0.0,
            attack_until: 0.0,
            scan_bearing: 0.0,
            aligned_since: None,
            detector_frames: 0,
            centered_frames: 0,
            max_confidence: 0.0,
        }
    }

    /// Remove controller-side waits for experiments that act once per fresh
    /// frame. Spatial detection and aiming gates remain in effect.
    pub fn with_no_input_delays(mut self, no_input_delays: bool) -> Self {
        self.no_input_delays = no_input_delays;
        self
    }

    pub fn update(&mut self, now: f32, aspect: f32, detection: Detection) -> Action {
        self.update_inner(now, aspect, detection, true)
    }

    /// Run the usual aim and movement controller while leaving fire selection
    /// to the optional visual policy. The regular `update` path is unchanged.
    pub fn update_without_fire(&mut self, now: f32, aspect: f32, detection: Detection) -> Action {
        self.update_inner(now, aspect, detection, false)
    }

    /// A deliberately loose pilot gate: there must still be a detected target,
    /// and its center must be near the crosshair. The regular mode also waits
    /// for the movement and turn cooldowns; no-delay mode skips those waits.
    pub fn learned_fire_candidate(&self, now: f32, detection: Detection) -> bool {
        detection.confidence >= self.settings.confidence
            && detection.width >= self.settings.width_min * 0.75
            && (detection.x - 0.5).abs() <= 0.13
            && (detection.y - 0.5).abs() <= 0.17
            && (self.no_input_delays || (now >= self.moving_until && now - self.last_turn >= 0.035))
    }

    fn update_inner(
        &mut self,
        now: f32,
        aspect: f32,
        detection: Detection,
        allow_fire: bool,
    ) -> Action {
        self.max_confidence = self.max_confidence.max(detection.confidence);
        let mut action = Action {
            attack: allow_fire && !self.no_input_delays && now < self.attack_until,
            ..Action::default()
        };
        if allow_fire && action.attack {
            return action;
        }
        if detection.confidence < self.settings.confidence {
            self.seek(now, &mut action);
            return action;
        }

        self.detector_frames += 1;
        self.last_seen = now;
        self.scan_bearing = 0.0;
        let dx = detection.x - 0.5;
        let dy = detection.y - 0.5;
        let in_range = detection.width >= self.settings.width_min;
        action.forward = !in_range && dx.abs() < 0.13;
        if action.forward {
            self.moving_until = now + 0.15;
        }
        let centered = dx.abs() <= (self.settings.horizontal_gate * detection.width).max(0.0010)
            && dy.abs() <= (self.settings.vertical_gate * detection.height).max(0.0030);
        if !centered {
            self.aligned_since = None;
            if self.no_input_delays || now >= self.next_turn {
                let yaw = (dx * aspect / self.settings.focal).atan().to_degrees();
                let pitch = (dy / self.settings.focal).atan().to_degrees();
                self.turn(
                    now,
                    &mut action,
                    (yaw * 0.70).clamp(-17.0, 17.0),
                    (pitch * 0.70).clamp(-9.0, 9.0),
                );
            }
            return action;
        }

        self.centered_frames += 1;
        if self.no_input_delays {
            action.attack = allow_fire && in_range;
            action.fire_request = action.attack;
            return action;
        }
        let (first_aligned, opening_x) = *self.aligned_since.get_or_insert((now, dx));
        if (opening_x - dx).abs() > 0.22 * detection.width {
            self.aligned_since = Some((now, dx));
            return action;
        }
        if allow_fire
            && in_range
            && now >= self.moving_until
            && now >= self.next_shot
            && now - self.last_turn >= 0.055
            && now - first_aligned >= 0.043
        {
            self.next_shot = now + 0.47;
            self.attack_until = now + 0.024;
            self.aligned_since = None;
            action.attack = true;
            action.fire_request = true;
        }
        action
    }

    fn seek(&mut self, now: f32, action: &mut Action) {
        self.aligned_since = None;
        let since_sight = now - self.last_seen;
        if !self.no_input_delays && since_sight < 0.24 {
            return;
        }
        let desired = if since_sight < 3.0 {
            58.0 * (std::f32::consts::TAU * (since_sight - 0.24) / 2.8).sin()
        } else {
            78.0 * (since_sight - 3.0)
        };
        if self.no_input_delays || now >= self.next_turn {
            let yaw = (desired - self.scan_bearing).clamp(-10.0, 10.0);
            self.turn(now, action, yaw, 0.0);
            self.scan_bearing += yaw;
        }
        action.forward = ((self.scan_bearing + 180.0).rem_euclid(360.0) - 180.0).abs() < 27.0
            && (self.no_input_delays || since_sight % 1.45 < 0.95);
        if action.forward {
            self.moving_until = now + 0.15;
        }
    }

    fn turn(&mut self, now: f32, action: &mut Action, yaw: f32, pitch: f32) {
        action.x = (yaw / self.settings.mouse_yaw).round() as i32;
        action.y = (pitch / self.settings.mouse_pitch).round() as i32;
        if action.x != 0 || action.y != 0 {
            self.last_turn = now;
            self.next_turn = now + 0.037;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(confidence: f32, x: f32) -> Detection {
        Detection {
            confidence,
            x,
            y: 0.5,
            width: 0.022,
            height: 0.08,
        }
    }

    #[test]
    fn only_fires_after_confirmed_alignment() {
        let mut policy = FramePolicy::new(Settings::default());
        assert!(!policy.update(0.0, 16.0 / 9.0, target(0.95, 0.5)).attack);
        assert!(!policy.update(0.03, 16.0 / 9.0, target(0.95, 0.5)).attack);
        assert!(
            policy
                .update(0.05, 16.0 / 9.0, target(0.95, 0.5))
                .fire_request
        );
        assert!(policy.update(0.06, 16.0 / 9.0, target(0.1, 0.4)).attack);
        assert!(!policy.update(0.08, 16.0 / 9.0, target(0.1, 0.4)).attack);
    }

    #[test]
    fn aims_at_offset_target_and_does_not_fire() {
        let mut policy = FramePolicy::new(Settings::default());
        let action = policy.update(0.0, 16.0 / 9.0, target(0.95, 0.54));
        assert!(action.x > 0);
        assert!(!action.attack);
    }

    #[test]
    fn no_input_delays_aims_on_each_fresh_frame_and_uses_spatial_fire_state() {
        let mut policy = FramePolicy::new(Settings::default()).with_no_input_delays(true);
        let first = policy.update(0.0, 16.0 / 9.0, target(0.95, 0.54));
        let second = policy.update(0.01, 16.0 / 9.0, target(0.95, 0.54));
        assert!(first.x > 0);
        assert!(second.x > 0);
        assert!(policy.learned_fire_candidate(0.01, target(0.95, 0.54)));

        let firing = policy.update(0.02, 16.0 / 9.0, target(0.95, 0.5));
        assert!(firing.attack);
        assert!(firing.fire_request);
        let shifted = policy.update(0.03, 16.0 / 9.0, target(0.95, 0.505));
        assert!(shifted.attack);
        let released = policy.update(0.04, 16.0 / 9.0, target(0.1, 0.5));
        assert!(!released.attack);
    }

    #[test]
    fn no_input_delays_starts_search_and_run_without_initial_wait() {
        let mut policy = FramePolicy::new(Settings::default()).with_no_input_delays(true);
        let action = policy.update(0.0, 16.0 / 9.0, target(0.1, 0.5));
        assert!(action.forward);
    }
}
