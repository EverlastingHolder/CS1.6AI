use crate::inference::Detection;
use std::time::Duration;

const TAP_LENGTH: Duration = Duration::from_millis(22);
const TAP_GAP: Duration = Duration::from_millis(350);

pub struct TriggerInput {
    pub at: Duration,
    pub frame_size: (u32, u32),
    pub detection: Detection,
    pub confidence_gate: f32,
}

#[derive(Default)]
pub struct UnifiedTriggerRule {
    tap_started: Option<Duration>,
    last_tap: Option<Duration>,
    taps: usize,
    eligible_frames: usize,
}

impl UnifiedTriggerRule {
    pub fn update(&mut self, input: TriggerInput) -> bool {
        let (width, height) = input.frame_size;
        let d = input.detection;
        let eligible = width > 0
            && height > 0
            && d.confidence.is_finite()
            && d.confidence >= input.confidence_gate
            && d.x.is_finite()
            && d.y.is_finite()
            && d.width.is_finite()
            && d.height.is_finite()
            && d.width >= 0.0
            && d.height >= 0.0
            && (d.height * height as f32) >= (40.0 * height as f32 / 1440.0)
            && (d.x - 0.5).abs() <= d.width * 0.5
            && (d.y - 0.5).abs() <= d.height * 0.5;

        if eligible {
            self.eligible_frames += 1;
        }

        if let Some(started) = self.tap_started {
            if input.at.saturating_sub(started) < TAP_LENGTH {
                return true;
            }
            self.tap_started = None;
        }

        let cooldown_ready = self
            .last_tap
            .is_none_or(|last| input.at.saturating_sub(last) >= TAP_GAP);
        if eligible && cooldown_ready {
            self.tap_started = Some(input.at);
            self.last_tap = Some(input.at);
            self.taps += 1;
            true
        } else {
            false
        }
    }

    pub fn taps(&self) -> usize {
        self.taps
    }

    pub fn eligible_frames(&self) -> usize {
        self.eligible_frames
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn input(time_ms: u64) -> TriggerInput {
        TriggerInput {
            at: Duration::from_millis(time_ms),
            frame_size: (2560, 1440),
            detection: Detection {
                x: 0.5,
                y: 0.5,
                width: 0.08,
                height: 0.08,
                confidence: 0.8,
            },
            confidence_gate: 0.25,
        }
    }

    #[test]
    fn valid_contact_fires_immediately_with_one_tap_and_cooldown() {
        let mut rule = UnifiedTriggerRule::default();
        assert!(rule.update(input(0)));
        assert!(rule.update(input(10)));
        assert!(!rule.update(input(22)));
        assert!(!rule.update(input(349)));
        assert!(rule.update(input(350)));
        assert_eq!(rule.taps(), 2);
    }

    #[test]
    fn weak_off_center_and_too_short_detections_are_rejected() {
        let mut rule = UnifiedTriggerRule::default();
        let mut weak = input(0);
        weak.detection.confidence = 0.1;
        assert!(!rule.update(weak));
        let mut off_center = input(10);
        off_center.detection.x = 0.8;
        assert!(!rule.update(off_center));
        let mut short = input(20);
        short.detection.height = 0.02;
        assert!(!rule.update(short));
        assert!(rule.update(input(30)));
        assert_eq!(rule.eligible_frames(), 1);
    }

    #[test]
    fn forty_pixel_minimum_scales_with_capture_height() {
        let mut rule = UnifiedTriggerRule::default();
        let mut below = input(0);
        below.frame_size = (1280, 720);
        below.detection.height = 0.02;
        assert!(!rule.update(below));
        let mut meets_minimum = input(10);
        meets_minimum.frame_size = (1280, 720);
        meets_minimum.detection.height = 0.03;
        assert!(rule.update(meets_minimum));
    }
}
