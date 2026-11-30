//! Carry a confirmed torso landmark through a short, isolated point jump.

pub const MAX_AGE_S: f32 = 0.065;

#[derive(Clone, Copy)]
struct Anchor {
    at: f32,
    point: [f32; 2],
    body: [f32; 2],
    height: f32,
    linked: bool,
}

#[derive(Default)]
pub struct TorsoContinuity {
    anchor: Option<Anchor>,
    camera_turn: [f32; 2],
    last_turn: [f32; 2],
}

#[derive(Clone, Copy)]
pub struct CarriedPoint {
    pub angles: [f32; 2],
    pub age_s: f32,
    pub residual_deg: f32,
}

impl TorsoContinuity {
    pub fn observe(
        &mut self,
        now: f32,
        point: [f32; 2],
        body: [f32; 2],
        height: f32,
    ) -> Option<CarriedPoint> {
        let mut linked = false;
        if let Some(previous) = self.anchor {
            let age = now - previous.at;
            if (0.0..=MAX_AGE_S).contains(&age)
                && age > 0.0
                && (0.45..=2.3).contains(&(height / previous.height))
            {
                let body_residual = self.residual(previous.body, body);
                if body_residual[0].abs() <= 1.25 + 80.0 * age
                    && body_residual[1].abs() <= 2.5 + 125.0 * age
                {
                    let residual = self.residual(previous.point, point);
                    let residual_deg = residual[0].hypot(residual[1]);
                    linked = residual_deg <= 0.75 + 75.0 * age;
                    if previous.linked && !linked {
                        let allowance = 30.0 * age;
                        return Some(CarriedPoint {
                            angles: std::array::from_fn(|axis| {
                                point[axis] - residual[axis]
                                    + residual[axis].clamp(-allowance, allowance)
                            }),
                            age_s: age,
                            residual_deg,
                        });
                    }
                }
            }
        }
        self.anchor = Some(Anchor {
            at: now,
            point,
            body,
            height,
            linked,
        });
        self.camera_turn = [0.0; 2];
        self.last_turn = [0.0; 2];
        None
    }

    pub fn note_turn(&mut self, now: f32, turn: [f32; 2]) {
        if self
            .anchor
            .is_some_and(|anchor| now - anchor.at > MAX_AGE_S)
        {
            *self = Self::default();
        }
        if self.anchor.is_some() {
            for (total, delta) in self.camera_turn.iter_mut().zip(turn) {
                *total += delta;
            }
            self.last_turn = turn;
        }
    }

    fn residual(&self, previous: [f32; 2], current: [f32; 2]) -> [f32; 2] {
        std::array::from_fn(|axis| {
            let compensated = previous[axis] - self.camera_turn[axis];
            // The latest command may still be in transit when the frame is read.
            let before_latest = compensated + self.last_turn[axis];
            current[axis]
                - current[axis].clamp(
                    compensated.min(before_latest),
                    compensated.max(before_latest),
                )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agrees_with_partial_or_full_camera_turn() {
        for fraction in [0.0, 0.5, 1.0] {
            let mut track = TorsoContinuity::default();
            assert!(track.observe(0.01, [5.0, 2.0], [5.0, 2.0], 0.1).is_none());
            track.note_turn(0.01, [2.0, -1.0]);
            let point = [5.0 - 2.0 * fraction, 2.0 + fraction];
            assert!(track.observe(0.02, point, point, 0.1).is_none());
            assert!(track.anchor.unwrap().linked);
        }
    }

    #[test]
    fn rejects_isolated_pose_jump_without_extending_anchor_lifetime() {
        let mut track = TorsoContinuity::default();
        track.observe(0.01, [1.0, -2.0], [1.0, -1.0], 0.1);
        track.observe(0.02, [1.0, -2.0], [1.0, -1.0], 0.1);
        track.note_turn(0.02, [0.5, -0.4]);
        let carried = track.observe(0.033, [0.5, 3.0], [0.5, 0.8], 0.08).unwrap();
        assert!((carried.angles[0] - 0.5).abs() < 0.01);
        assert!(carried.angles[1] < -1.1 && carried.residual_deg > 4.0);
        assert_eq!(track.anchor.unwrap().at, 0.02);
        assert!(track.observe(0.087, [0.4, 3.0], [0.4, 0.8], 0.08).is_none());
        assert!(!track.anchor.unwrap().linked);
    }

    #[test]
    fn changed_box_cannot_keep_old_point() {
        let mut track = TorsoContinuity::default();
        track.observe(0.01, [1.0, -2.0], [1.0, -1.0], 0.1);
        track.observe(0.02, [1.0, -2.0], [1.0, -1.0], 0.1);
        assert!(
            track
                .observe(0.03, [-14.0, 3.0], [-15.0, 0.8], 0.08)
                .is_none()
        );
        assert!(!track.anchor.unwrap().linked);
    }
}
