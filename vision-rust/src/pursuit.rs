use anyhow::{Result, ensure};
use serde_json::{Value, json};

use crate::controller::Action;
use crate::inference::Detection;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AimPursuitConfig {
    pub aim_gain: f32,
    pub vertical_bias: f32,
    pub lead: f32,
    pub scan_speed: f32,
}

impl AimPursuitConfig {
    pub fn from_json(value: &Value) -> Result<Self> {
        let object = value
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("aim-pursuit config must be a JSON object"))?;
        let expected = ["aim_gain", "vertical_bias", "lead", "scan_speed"];
        ensure!(
            object.len() == expected.len(),
            "aim-pursuit config must contain exactly aim_gain, vertical_bias, lead, scan_speed"
        );
        for key in object.keys() {
            ensure!(
                expected.contains(&key.as_str()),
                "unknown aim-pursuit key {key}"
            );
        }
        let number = |key: &str| -> Result<f32> {
            let value = object
                .get(key)
                .and_then(Value::as_f64)
                .ok_or_else(|| anyhow::anyhow!("aim-pursuit {key} must be a number"))?
                as f32;
            ensure!(value.is_finite(), "aim-pursuit {key} must be finite");
            Ok(value)
        };
        let config = Self {
            aim_gain: number("aim_gain")?,
            vertical_bias: number("vertical_bias")?,
            lead: number("lead")?,
            scan_speed: number("scan_speed")?,
        };
        ensure!(
            (0.2..=0.9).contains(&config.aim_gain),
            "aim_gain must be in 0.2..=0.9"
        );
        ensure!(
            (-0.4..=0.4).contains(&config.vertical_bias),
            "vertical_bias must be in -0.4..=0.4"
        );
        ensure!(
            (0.0..=0.25).contains(&config.lead),
            "lead must be in 0..=0.25"
        );
        ensure!(
            (45.0..=160.0).contains(&config.scan_speed),
            "scan_speed must be in 45..=160"
        );
        Ok(config)
    }

    pub fn json(self) -> Value {
        json!({
            "aim_gain": self.aim_gain,
            "vertical_bias": self.vertical_bias,
            "lead": self.lead,
            "scan_speed": self.scan_speed,
        })
    }
}

pub struct AimPursuitPolicy {
    config: AimPursuitConfig,
    last_seen: Option<(f32, f32)>, // time and horizontal bearing in degrees
    bearing_velocity: f32,
    residual_bearing: Option<f32>,
    last_commanded_yaw: f32,
    last_update: Option<f32>,
    was_missing: bool,
    scan_bearing: f32,
    scan_direction: f32,
    next_strafe_change: f32,
}

impl AimPursuitPolicy {
    pub fn new(config: AimPursuitConfig) -> Self {
        Self {
            config,
            last_seen: None,
            bearing_velocity: 0.0,
            residual_bearing: None,
            last_commanded_yaw: 0.0,
            last_update: None,
            was_missing: false,
            scan_bearing: 0.0,
            scan_direction: 1.0,
            next_strafe_change: 0.0,
        }
    }

    pub fn config(&self) -> AimPursuitConfig {
        self.config
    }

    pub fn update(
        &mut self,
        now: f32,
        aspect: f32,
        focal: f32,
        detection: Detection,
        confidence_gate: f32,
        mouse_yaw: f32,
        mouse_pitch: f32,
    ) -> Action {
        let mut action = Action::default();
        let dt = self
            .last_update
            .map(|last| (now - last).clamp(0.0, 0.25))
            .unwrap_or(0.0);
        self.last_update = Some(now);
        let seen = detection.confidence >= confidence_gate;
        if seen {
            if self.was_missing {
                self.bearing_velocity = 0.0;
            }
            self.was_missing = false;
            let dx = detection.x - 0.5;
            let bearing = (dx * aspect / focal).atan().to_degrees();
            if let Some((previous_time, previous_bearing)) = self.last_seen {
                let observed_dt = now - previous_time;
                if observed_dt > 0.001 {
                    // Camera rotation changes screen bearing in the opposite direction.
                    self.bearing_velocity =
                        ((bearing - previous_bearing + self.last_commanded_yaw) / observed_dt)
                            .clamp(-120.0, 120.0);
                }
            }
            self.last_seen = Some((now, bearing));
            self.residual_bearing = None;
            self.last_commanded_yaw = 0.0;
            self.scan_bearing = 0.0;
            let dy = detection.y + self.config.vertical_bias * detection.height - 0.5;
            let yaw = (bearing * self.config.aim_gain).clamp(-17.0, 17.0);
            let pitch = ((dy / focal).atan().to_degrees() * self.config.aim_gain).clamp(-9.0, 9.0);
            action.x = (yaw / mouse_yaw).round() as i32;
            action.y = (pitch / mouse_pitch).round() as i32;
            self.last_commanded_yaw = action.x as f32 * mouse_yaw;
            // Close targets are strafed around even when perfectly centered; distant
            // targets are approached until their apparent width indicates range.
            if detection.width < 0.018 && dx.abs() < 0.22 {
                action.forward = true;
            } else {
                action.strafe = if now >= self.next_strafe_change {
                    self.scan_direction = -self.scan_direction;
                    self.next_strafe_change = now + 0.55;
                    self.scan_direction as i8
                } else {
                    self.scan_direction as i8
                };
            }
        } else {
            self.was_missing = true;
            let mut pursue = false;
            if let Some((seen_at, bearing)) = self.last_seen {
                let lost_for = (now - seen_at).max(0.0);
                if lost_for < 0.7 {
                    // On a miss, retain the last screen bearing and subtract each
                    // yaw command so the controller does not repeatedly turn by it.
                    if self.residual_bearing.is_none() {
                        // Lead is a prediction horizon: initialize the remembered
                        // bearing at the predicted target angle, then track only
                        // our own camera turns while the target remains occluded.
                        self.residual_bearing = Some(
                            (bearing + self.bearing_velocity * self.config.lead)
                                .clamp(-120.0, 120.0),
                        );
                    }
                    let residual = self.residual_bearing.unwrap_or(0.0) - self.last_commanded_yaw;
                    let yaw = (residual * self.config.aim_gain).clamp(-17.0, 17.0);
                    action.x = (yaw / mouse_yaw).round() as i32;
                    self.last_commanded_yaw = action.x as f32 * mouse_yaw;
                    // Store the bearing before this frame's action; the next miss
                    // will subtract this frame's command exactly once.
                    self.residual_bearing = Some(residual);
                    pursue = true;
                    action.forward = lost_for < 0.45 && residual.abs() <= 25.0;
                    action.strafe = self.scan_direction as i8;
                }
            }
            if !pursue {
                let step = self.config.scan_speed * dt;
                self.scan_bearing = (self.scan_bearing + step).rem_euclid(360.0);
                action.x = (step / mouse_yaw).round() as i32;
                self.last_commanded_yaw = action.x as f32 * mouse_yaw;
                action.forward = (self.scan_bearing % 180.0) < 35.0;
                if now >= self.next_strafe_change {
                    self.scan_direction = -self.scan_direction;
                    self.next_strafe_change = now + 0.55;
                }
            }
            if !action.forward {
                action.strafe = self.scan_direction as i8;
            }
        }
        action
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(x: f32, width: f32, confidence: f32) -> Detection {
        Detection {
            x,
            y: 0.5,
            width,
            height: 0.1,
            confidence,
        }
    }
    fn config() -> AimPursuitConfig {
        AimPursuitConfig {
            aim_gain: 0.5,
            vertical_bias: 0.0,
            lead: 0.1,
            scan_speed: 90.0,
        }
    }

    #[test]
    fn validates_config_ranges_and_shape() {
        let value = json!({"aim_gain":0.5,"vertical_bias":0.0,"lead":0.1,"scan_speed":90.0});
        assert!(AimPursuitConfig::from_json(&value).is_ok());
        assert!(
            AimPursuitConfig::from_json(
                &json!({"aim_gain":0.1,"vertical_bias":0.0,"lead":0.1,"scan_speed":90.0})
            )
            .is_err()
        );
        assert!(
            AimPursuitConfig::from_json(
                &json!({"aim_gain":0.5,"vertical_bias":0.0,"lead":0.1,"scan_speed":90.0,"x":1})
            )
            .is_err()
        );
    }

    #[test]
    fn tracks_and_moves_without_firing_even_when_centered() {
        let mut policy = AimPursuitPolicy::new(config());
        let action = policy.update(
            1.0,
            16.0 / 9.0,
            2.0 / 3.0,
            target(0.5, 0.03, 0.9),
            0.5,
            0.0127,
            0.0127,
        );
        assert_ne!(action.strafe, 0);
        assert!(!action.attack && !action.fire_request);
    }

    #[test]
    fn briefly_lost_target_is_pursued_then_scanned() {
        let mut policy = AimPursuitPolicy::new(config());
        policy.update(
            1.0,
            16.0 / 9.0,
            2.0 / 3.0,
            target(0.7, 0.03, 0.9),
            0.5,
            0.0127,
            0.0127,
        );
        let pursuit = policy.update(
            1.05,
            16.0 / 9.0,
            2.0 / 3.0,
            target(0.5, 0.0, 0.0),
            0.5,
            0.0127,
            0.0127,
        );
        assert!(pursuit.x > 0);
        let scan = policy.update(
            1.8,
            16.0 / 9.0,
            2.0 / 3.0,
            target(0.5, 0.0, 0.0),
            0.5,
            0.0127,
            0.0127,
        );
        assert_ne!(scan.x, 0);
        assert!(scan.forward || scan.strafe != 0);
    }
}
