use anyhow::{Result, ensure};
use serde_json::{Value, json};

use crate::controller::Action;
use crate::inference::Detection;
use crate::torso_continuity::TorsoContinuity;

const CONTEXT_NAMES: [&str; 7] = [
    "visible_left",
    "visible_center",
    "visible_right",
    "visible_far",
    "last_seen_left",
    "last_seen_right",
    "unseen",
];
const CHOICE_PERIOD_MIN: f32 = 0.60;
const CHOICE_PERIOD_MAX: f32 = 0.70;
const LOST_GRACE_SECONDS: f32 = 0.11;
const RECENT_SIGHT_SECONDS: f32 = 0.85;
const MAX_SCAN_BEARING_DEG: f32 = 32.0;
const COVER_MIN_CLEARANCE: f32 = 0.50;
const COVER_MIN_MARGIN: f32 = 0.25;
const TRACKING_SETTLE_LOSS_REARM_SECONDS: f32 = 0.220;
const TRACKING_SETTLE_MAX_SECONDS: f32 = 0.180;
const ASSOCIATION_STRONG_AGE_SECONDS: f32 = 0.075;
const ASSOCIATION_MAX_DT_SECONDS: f32 = 0.060;

/// Context-specific action choices. A null entry explores uniformly when
/// `explore` is enabled, otherwise it uses the context's baseline action.
#[derive(Clone)]
pub struct TacticalConfig {
    pub explore: bool,
    pub seed: u64,
    pub choices: [Option<u8>; 7],
    pub aim_mode: Option<String>,
    pub aim_choices: Option<[Option<u8>; 7]>,
    pub lateral_first: Option<bool>,
    pub aim_response_hz: Option<f64>,
    pub cover_confirm_frames: Option<u8>,
    pub recent_loss_recovery_ms: Option<u16>,
    pub recovery_keep_motion: Option<bool>,
    pub detector_continuation_floor: Option<f64>,
    pub weak_track: Option<WeakTrackConfig>,
    pub opening_exit: Option<OpeningExitConfig>,
    pub tracking_settle_deg: Option<f64>,
    pub tracking_handoff: Option<TrackingHandoffConfig>,
    pub target_association: Option<TargetAssociationConfig>,
    pub visual_aim_confidence: Option<f64>,
    pub visual_aim_continuity: Option<bool>,
    pub aim_mouse_timing: Option<String>,
    pub movement_pulse: Option<MovementPulseConfig>,
    pub wide_search: Option<WideSearchConfig>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MouseTimingAdjustment {
    pub eligible: bool,
    pub candidate_x: i32,
    pub candidate_y: i32,
    pub applied_x_deg: f32,
    pub applied_y_deg: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct TrackingHandoffConfig {
    pub error_deg: f64,
    pub max_ms: u16,
    pub continuation_floor: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
pub struct WideSearchConfig {
    pub delay_s: f64,
    pub speed_deg_s: f64,
    pub sweep_deg: f64,
}

#[derive(Clone, Debug)]
pub enum MovementPulseConfig {
    Random {
        seconds: f64,
    },
    Forward {
        seconds: f64,
        probability: f64,
    },
    Learned {
        seconds: f64,
        weights: [[f64; 8]; 4],
        minimum_gain: f64,
    },
    Opening {
        seconds: f64,
        choice: OpeningExitConfig,
    },
    ContactForced {
        seconds: f64,
        action: u8,
    },
    ContactLearned {
        seconds: f64,
        weights: [[f64; 8]; 4],
        minimum_gain: f64,
    },
    ContactVisibility {
        seconds: f64,
        minimum_clearance: f64,
        minimum_margin: f64,
    },
}

impl MovementPulseConfig {
    fn seconds(&self) -> f32 {
        match self {
            Self::Random { seconds }
            | Self::Forward { seconds, .. }
            | Self::Learned { seconds, .. }
            | Self::Opening { seconds, .. }
            | Self::ContactForced { seconds, .. }
            | Self::ContactLearned { seconds, .. }
            | Self::ContactVisibility { seconds, .. } => *seconds as f32,
        }
    }
}

#[derive(Clone, Copy)]
struct MovementPulseAction {
    action: u8,
    forward: bool,
    strafe: i8,
}

#[derive(Clone, Copy, Debug)]
pub struct TargetAssociationConfig {
    pub maximum_error_deg: f64,
    pub weak_confidence: f64,
    pub confirmation_frames: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct WeakTrackConfig {
    pub floor: f64,
    pub window_ms: u16,
    pub maximum_error_deg: f64,
}

#[derive(Clone, Debug)]
pub enum OpeningExitConfig {
    Forced {
        action: u8,
    },
    Passage {
        stop_on_contact: Option<bool>,
    },
    Learned {
        values: [[f64; 3]; 3],
        minimum_gain: f64,
    },
}

impl TacticalConfig {
    pub fn requires_visibility_head(&self) -> bool {
        matches!(
            self.movement_pulse.as_ref(),
            Some(MovementPulseConfig::ContactVisibility { .. })
        )
    }

    pub fn from_json(value: &Value) -> Result<Self> {
        let object = value
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("tactical config must be a JSON object"))?;
        let expected = [
            "explore",
            "seed",
            "choices",
            "aim_mode",
            "aim_choices",
            "lateral_first",
            "aim_response_hz",
            "cover_confirm_frames",
            "recent_loss_recovery_ms",
            "recovery_keep_motion",
            "detector_continuation_floor",
            "weak_track",
            "opening_exit",
            "tracking_settle_deg",
            "tracking_handoff",
            "target_association",
            "visual_aim_confidence",
            "visual_aim_continuity",
            "aim_mouse_timing",
            "movement_pulse",
            "wide_search",
        ];
        ensure!(
            object.keys().all(|key| expected.contains(&key.as_str()))
                && ["explore", "seed", "choices"]
                    .iter()
                    .all(|key| object.contains_key(*key)),
            "tactical config must contain explore, seed, choices and only known optional fields"
        );
        let explore = object
            .get("explore")
            .and_then(Value::as_bool)
            .ok_or_else(|| anyhow::anyhow!("tactical explore must be a boolean"))?;
        let seed = object
            .get("seed")
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow::anyhow!("tactical seed must be an unsigned integer"))?;
        let rows = object
            .get("choices")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow::anyhow!("tactical choices must be an array"))?;
        ensure!(
            rows.len() == CONTEXT_NAMES.len(),
            "tactical choices needs seven context rows"
        );

        let mut choices = [None; 7];
        for (index, value) in rows.iter().enumerate() {
            choices[index] = if value.is_null() {
                None
            } else {
                let choice = value.as_u64().ok_or_else(|| {
                    anyhow::anyhow!("tactical choices must be null or an integer")
                })?;
                ensure!(choice <= 3, "tactical action choices must be in 0..=3");
                Some(choice as u8)
            };
        }
        let aim_mode = object
            .get("aim_mode")
            .map(|value| {
                value
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| anyhow::anyhow!("tactical aim_mode must be a string"))
            })
            .transpose()?;
        if let Some(mode) = &aim_mode {
            ensure!(
                ["linked", "direct", "lead", "explore"].contains(&mode.as_str()),
                "tactical aim_mode must be linked, direct, lead, or explore"
            );
        }
        let aim_choices = object
            .get("aim_choices")
            .map(|value| {
                let rows = value
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("tactical aim_choices must be an array"))?;
                ensure!(
                    rows.len() == CONTEXT_NAMES.len(),
                    "tactical aim_choices needs seven context rows"
                );
                let mut choices = [None; 7];
                for (index, value) in rows.iter().enumerate() {
                    choices[index] = if value.is_null() {
                        None
                    } else {
                        let choice = value.as_u64().ok_or_else(|| {
                            anyhow::anyhow!("tactical aim_choices must be null, 0, or 1")
                        })?;
                        ensure!(choice <= 1, "tactical aim choices must be 0 or 1");
                        Some(choice as u8)
                    };
                }
                Ok::<_, anyhow::Error>(choices)
            })
            .transpose()?;
        let lateral_first = object
            .get("lateral_first")
            .map(|value| {
                value
                    .as_bool()
                    .ok_or_else(|| anyhow::anyhow!("tactical lateral_first must be a boolean"))
            })
            .transpose()?;
        let aim_response_hz = object
            .get("aim_response_hz")
            .map(|value| {
                let rate = value
                    .as_f64()
                    .ok_or_else(|| anyhow::anyhow!("tactical aim_response_hz must be a number"))?;
                ensure!(
                    (1.0..=100.0).contains(&rate),
                    "tactical aim_response_hz must be within 1..=100"
                );
                Ok::<_, anyhow::Error>(rate)
            })
            .transpose()?;
        let cover_confirm_frames = object
            .get("cover_confirm_frames")
            .map(|value| {
                let frames = value.as_u64().ok_or_else(|| {
                    anyhow::anyhow!("tactical cover_confirm_frames must be an integer")
                })?;
                ensure!(
                    (2..=12).contains(&frames),
                    "tactical cover_confirm_frames must be within 2..=12"
                );
                Ok::<_, anyhow::Error>(frames as u8)
            })
            .transpose()?;
        let recent_loss_recovery_ms = object
            .get("recent_loss_recovery_ms")
            .map(|value| {
                let duration = value.as_u64().ok_or_else(|| {
                    anyhow::anyhow!("tactical recent_loss_recovery_ms must be an integer")
                })?;
                ensure!(
                    (120..=800).contains(&duration),
                    "tactical recent_loss_recovery_ms must be within 120..=800"
                );
                Ok::<_, anyhow::Error>(duration as u16)
            })
            .transpose()?;
        let recovery_keep_motion = object
            .get("recovery_keep_motion")
            .map(|value| {
                value.as_bool().ok_or_else(|| {
                    anyhow::anyhow!("tactical recovery_keep_motion must be a boolean")
                })
            })
            .transpose()?;
        ensure!(
            recovery_keep_motion.is_none() || recent_loss_recovery_ms.is_some(),
            "tactical recovery_keep_motion requires recent_loss_recovery_ms"
        );
        let detector_continuation_floor = object
            .get("detector_continuation_floor")
            .map(|value| {
                let score = value.as_f64().ok_or_else(|| {
                    anyhow::anyhow!("tactical detector_continuation_floor must be a number")
                })?;
                ensure!(
                    score > 0.0 && score <= 1.0,
                    "tactical detector_continuation_floor must be within (0,1]"
                );
                Ok::<_, anyhow::Error>(score)
            })
            .transpose()?;
        let weak_track = object.get("weak_track").map(parse_weak_track).transpose()?;
        let opening_exit = object
            .get("opening_exit")
            .map(parse_opening_exit)
            .transpose()?;
        let tracking_settle_deg = object
            .get("tracking_settle_deg")
            .map(|value| {
                let threshold = value
                    .as_f64()
                    .filter(|number| number.is_finite())
                    .ok_or_else(|| {
                        anyhow::anyhow!("tactical tracking_settle_deg must be a finite number")
                    })?;
                ensure!(
                    threshold > 0.0 && threshold <= 45.0,
                    "tactical tracking_settle_deg must be within (0,45]"
                );
                Ok::<_, anyhow::Error>(threshold)
            })
            .transpose()?;
        let tracking_handoff = object
            .get("tracking_handoff")
            .map(parse_tracking_handoff)
            .transpose()?;
        let target_association = object
            .get("target_association")
            .map(parse_target_association)
            .transpose()?;
        let visual_aim_confidence = object
            .get("visual_aim_confidence")
            .map(|value| {
                let confidence = value
                    .as_f64()
                    .filter(|number| number.is_finite())
                    .ok_or_else(|| {
                        anyhow::anyhow!("tactical visual_aim_confidence must be finite")
                    })?;
                ensure!(
                    (0.0..=1.0).contains(&confidence),
                    "tactical visual_aim_confidence must be within 0..=1"
                );
                Ok::<_, anyhow::Error>(confidence)
            })
            .transpose()?;
        let visual_aim_continuity = object
            .get("visual_aim_continuity")
            .map(|value| {
                value.as_bool().ok_or_else(|| {
                    anyhow::anyhow!("tactical visual_aim_continuity must be a boolean")
                })
            })
            .transpose()?;
        let aim_mouse_timing = object
            .get("aim_mouse_timing")
            .map(|value| {
                let mode = value
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("tactical aim_mouse_timing must be a string"))?;
                ensure!(
                    ["observe", "compensate"].contains(&mode),
                    "tactical aim_mouse_timing must be observe or compensate"
                );
                Ok::<_, anyhow::Error>(mode.to_owned())
            })
            .transpose()?;
        ensure!(
            visual_aim_continuity != Some(true) || visual_aim_confidence.is_some(),
            "tactical visual_aim_continuity requires visual_aim_confidence"
        );
        let movement_pulse = object
            .get("movement_pulse")
            .map(parse_movement_pulse)
            .transpose()?;
        let wide_search = object
            .get("wide_search")
            .map(parse_wide_search)
            .transpose()?;
        ensure!(
            target_association.is_none() || detector_continuation_floor.is_none(),
            "tactical target_association cannot be combined with detector_continuation_floor"
        );
        ensure!(
            target_association.is_none() || weak_track.is_none(),
            "tactical target_association cannot be combined with weak_track"
        );
        ensure!(
            detector_continuation_floor.is_none() || weak_track.is_none(),
            "tactical detector_continuation_floor cannot be combined with weak_track"
        );
        ensure!(
            !matches!(&opening_exit, Some(OpeningExitConfig::Learned { .. }))
                || (!explore && choices[6] != Some(0)),
            "tactical learned opening_exit requires a non-exploring unseen baseline action from 1..=3"
        );
        ensure!(
            tracking_handoff.is_none()
                || (tracking_settle_deg.is_none() && movement_pulse.is_none()),
            "tactical tracking_handoff cannot be combined with tracking_settle_deg or movement_pulse"
        );
        ensure!(
            tracking_settle_deg.is_none()
                || !matches!(
                    movement_pulse.as_ref(),
                    Some(
                        MovementPulseConfig::ContactForced { .. }
                            | MovementPulseConfig::ContactLearned { .. }
                            | MovementPulseConfig::ContactVisibility { .. }
                    )
                ),
            "contact tactical movement_pulse cannot be combined with tracking_settle_deg"
        );
        ensure!(
            tracking_handoff.is_none_or(|config| config.continuation_floor.is_none())
                || (detector_continuation_floor.is_none()
                    && target_association.is_none()
                    && weak_track.is_none()),
            "tactical tracking_handoff continuation_floor requires an independent detector gate"
        );
        Ok(Self {
            explore,
            seed,
            choices,
            aim_mode,
            aim_choices,
            lateral_first,
            aim_response_hz,
            cover_confirm_frames,
            recent_loss_recovery_ms,
            recovery_keep_motion,
            detector_continuation_floor,
            weak_track,
            opening_exit,
            tracking_settle_deg,
            tracking_handoff,
            target_association,
            visual_aim_confidence,
            visual_aim_continuity,
            aim_mouse_timing,
            movement_pulse,
            wide_search,
        })
    }

    pub fn json(&self) -> Value {
        let mut value = json!({
            "explore": self.explore,
            "seed": self.seed,
            "choices": self.choices,
        });
        if let Some(mode) = &self.aim_mode {
            value["aim_mode"] = json!(mode);
        }
        if let Some(choices) = &self.aim_choices {
            value["aim_choices"] = json!(choices);
        }
        if let Some(lateral_first) = self.lateral_first {
            value["lateral_first"] = json!(lateral_first);
        }
        if let Some(rate) = self.aim_response_hz {
            value["aim_response_hz"] = json!(rate);
        }
        if let Some(frames) = self.cover_confirm_frames {
            value["cover_confirm_frames"] = json!(frames);
        }
        if let Some(window) = self.recent_loss_recovery_ms {
            value["recent_loss_recovery_ms"] = json!(window);
        }
        if let Some(keep) = self.recovery_keep_motion {
            value["recovery_keep_motion"] = json!(keep);
        }
        if let Some(floor) = self.detector_continuation_floor {
            value["detector_continuation_floor"] = json!(floor);
        }
        if let Some(config) = self.weak_track {
            value["weak_track"] = json!({
                "floor": config.floor,
                "window_ms": config.window_ms,
                "maximum_error_deg": config.maximum_error_deg
            });
        }
        if let Some(opening_exit) = &self.opening_exit {
            value["opening_exit"] = match opening_exit {
                OpeningExitConfig::Forced { action } => json!({"action": action}),
                OpeningExitConfig::Passage { .. } => json!("passage"),
                OpeningExitConfig::Learned {
                    values,
                    minimum_gain,
                } => {
                    json!({"values": values, "minimum_gain": minimum_gain})
                }
            };
        }
        if let Some(threshold) = self.tracking_settle_deg {
            value["tracking_settle_deg"] = json!(threshold);
        }
        if let Some(config) = self.tracking_handoff {
            value["tracking_handoff"] = json!({
                "error_deg": config.error_deg,
                "max_ms": config.max_ms
            });
            if let Some(floor) = config.continuation_floor {
                value["tracking_handoff"]["continuation_floor"] = json!(floor);
            }
        }
        if let Some(association) = self.target_association {
            value["target_association"] = json!({
                "maximum_error_deg": association.maximum_error_deg,
                "weak_confidence": association.weak_confidence,
                "confirmation_frames": association.confirmation_frames
            });
        }
        if let Some(confidence) = self.visual_aim_confidence {
            value["visual_aim_confidence"] = json!(confidence);
        }
        if let Some(enabled) = self.visual_aim_continuity {
            value["visual_aim_continuity"] = json!(enabled);
        }
        if let Some(mode) = &self.aim_mouse_timing {
            value["aim_mouse_timing"] = json!(mode);
        }
        if let Some(config) = &self.movement_pulse {
            value["movement_pulse"] = movement_pulse_json(config);
        }
        if let Some(config) = self.wide_search {
            value["wide_search"] = json!({
                "delay_s": config.delay_s,
                "speed_deg_s": config.speed_deg_s,
                "sweep_deg": config.sweep_deg
            });
        }
        value
    }
}

fn parse_tracking_handoff(value: &Value) -> Result<TrackingHandoffConfig> {
    let object = value
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("tactical tracking_handoff must be an object"))?;
    ensure!(
        object.contains_key("error_deg")
            && object.contains_key("max_ms")
            && object
                .keys()
                .all(|key| matches!(key.as_str(), "error_deg" | "max_ms" | "continuation_floor")),
        "tactical tracking_handoff requires error_deg, max_ms and optionally continuation_floor"
    );
    let error_deg = object["error_deg"]
        .as_f64()
        .filter(|number| number.is_finite())
        .ok_or_else(|| anyhow::anyhow!("tactical tracking_handoff error_deg must be finite"))?;
    ensure!(
        error_deg > 0.0 && error_deg <= 30.0,
        "tactical tracking_handoff error_deg must be within (0,30]"
    );
    let max_ms = object["max_ms"]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("tactical tracking_handoff max_ms must be an integer"))?;
    ensure!(
        (20..=250).contains(&max_ms),
        "tactical tracking_handoff max_ms must be within 20..=250"
    );
    let continuation_floor = object
        .get("continuation_floor")
        .map(|value| {
            value
                .as_f64()
                .filter(|floor| *floor > 0.0 && *floor <= 1.0)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "tactical tracking_handoff continuation_floor must be within (0,1]"
                    )
                })
        })
        .transpose()?;
    Ok(TrackingHandoffConfig {
        error_deg,
        max_ms: max_ms as u16,
        continuation_floor,
    })
}

fn parse_wide_search(value: &Value) -> Result<WideSearchConfig> {
    let object = value
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("tactical wide_search must be an object"))?;
    ensure!(
        object.len() == 3
            && object.contains_key("delay_s")
            && object.contains_key("speed_deg_s")
            && object.contains_key("sweep_deg"),
        "tactical wide_search must contain exactly delay_s, speed_deg_s, and sweep_deg"
    );
    let finite = |key: &str| -> Result<f64> {
        object[key]
            .as_f64()
            .filter(|number| number.is_finite())
            .ok_or_else(|| anyhow::anyhow!("tactical wide_search {key} must be finite"))
    };
    let delay_s = finite("delay_s")?;
    let speed_deg_s = finite("speed_deg_s")?;
    let sweep_deg = finite("sweep_deg")?;
    ensure!(
        (0.0..=30.0).contains(&delay_s),
        "wide_search delay_s must be within 0..=30"
    );
    ensure!(
        (1.0..=720.0).contains(&speed_deg_s),
        "wide_search speed_deg_s must be within 1..=720"
    );
    ensure!(
        (1.0..=720.0).contains(&sweep_deg),
        "wide_search sweep_deg must be within 1..=720"
    );
    Ok(WideSearchConfig {
        delay_s,
        speed_deg_s,
        sweep_deg,
    })
}

fn parse_target_association(value: &Value) -> Result<TargetAssociationConfig> {
    let object = value
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("tactical target_association must be an object"))?;
    ensure!(
        object.len() == 3
            && object.contains_key("maximum_error_deg")
            && object.contains_key("weak_confidence")
            && object.contains_key("confirmation_frames"),
        "tactical target_association must contain exactly maximum_error_deg, weak_confidence, and confirmation_frames"
    );
    let maximum_error_deg = object["maximum_error_deg"]
        .as_f64()
        .filter(|number| number.is_finite())
        .ok_or_else(|| anyhow::anyhow!("target_association maximum_error_deg must be finite"))?;
    ensure!(
        (0.05..=15.0).contains(&maximum_error_deg),
        "target_association maximum_error_deg must be within 0.05..=15"
    );
    let weak_confidence = object["weak_confidence"]
        .as_f64()
        .filter(|number| number.is_finite())
        .ok_or_else(|| anyhow::anyhow!("target_association weak_confidence must be finite"))?;
    ensure!(
        weak_confidence > 0.0 && weak_confidence <= 1.0,
        "target_association weak_confidence must be within (0,1]"
    );
    let confirmation_frames = object["confirmation_frames"].as_u64().ok_or_else(|| {
        anyhow::anyhow!("target_association confirmation_frames must be an integer")
    })?;
    ensure!(
        (2..=12).contains(&confirmation_frames),
        "target_association confirmation_frames must be within 2..=12"
    );
    Ok(TargetAssociationConfig {
        maximum_error_deg,
        weak_confidence,
        confirmation_frames: confirmation_frames as u8,
    })
}

fn parse_weak_track(value: &Value) -> Result<WeakTrackConfig> {
    let object = value
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("tactical weak_track must be an object"))?;
    ensure!(
        object.len() == 3
            && object.contains_key("floor")
            && object.contains_key("window_ms")
            && object.contains_key("maximum_error_deg"),
        "tactical weak_track must contain exactly floor, window_ms, and maximum_error_deg"
    );
    let floor = object["floor"]
        .as_f64()
        .filter(|number| number.is_finite())
        .ok_or_else(|| anyhow::anyhow!("weak_track floor must be finite"))?;
    ensure!(
        floor > 0.0 && floor <= 1.0,
        "weak_track floor must be within (0,1]"
    );
    let window_ms = object["window_ms"]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("weak_track window_ms must be an integer"))?;
    ensure!(
        (1..=110).contains(&window_ms),
        "weak_track window_ms must be within 1..=110"
    );
    let maximum_error_deg = object["maximum_error_deg"]
        .as_f64()
        .filter(|number| number.is_finite())
        .ok_or_else(|| anyhow::anyhow!("weak_track maximum_error_deg must be finite"))?;
    ensure!(
        (0.05..=15.0).contains(&maximum_error_deg),
        "weak_track maximum_error_deg must be within 0.05..=15"
    );
    Ok(WeakTrackConfig {
        floor,
        window_ms: window_ms as u16,
        maximum_error_deg,
    })
}

fn interval_zero_distance(first: f32, second: f32) -> f32 {
    let low = first.min(second);
    let high = first.max(second);
    if low > 0.0 {
        low
    } else if high < 0.0 {
        -high
    } else {
        0.0
    }
}

fn target_angles(x: f32, y: f32, height: f32, aspect: f32, focal: f32) -> (f32, f32) {
    let (safe_aspect, safe_focal) = aim_projection(aspect, focal);
    let offset_x = x.clamp(0.0, 1.0) - 0.5;
    let offset_y = y.clamp(0.0, 1.0) - height.clamp(0.001, 1.0) * 0.20 - 0.5;
    (
        (offset_x * safe_aspect / safe_focal).atan().to_degrees(),
        (offset_y / safe_focal).atan().to_degrees(),
    )
}

fn aim_projection(aspect: f32, focal: f32) -> (f32, f32) {
    let safe_aspect = if aspect.is_finite() {
        aspect.clamp(0.1, 5.0)
    } else {
        16.0 / 9.0
    };
    let safe_focal = if focal.is_finite() && focal > 0.05 {
        focal
    } else {
        2.0 / 3.0
    };
    (safe_aspect, safe_focal)
}

fn bounded_same_direction_correction(angle_deg: f32, pending_deg: f32) -> f32 {
    if angle_deg.is_finite()
        && pending_deg.is_finite()
        && angle_deg != 0.0
        && pending_deg.signum() == angle_deg.signum()
    {
        pending_deg.signum() * pending_deg.abs().min(angle_deg.abs()).min(5.0)
    } else {
        0.0
    }
}

fn parse_opening_exit(value: &Value) -> Result<OpeningExitConfig> {
    let object = value
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("tactical opening_exit must be an object"))?;
    if object.len() == 1 && object.contains_key("action") {
        let action = object["action"]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("tactical opening_exit action must be an integer"))?;
        ensure!(
            (1..=3).contains(&action),
            "tactical opening_exit action must be 1, 2, or 3"
        );
        return Ok(OpeningExitConfig::Forced {
            action: action as u8,
        });
    }
    ensure!(
        object.len() == 2 && object.contains_key("values") && object.contains_key("minimum_gain"),
        "tactical opening_exit must contain action or values and minimum_gain"
    );
    let rows = object["values"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("tactical opening_exit values must be a 3x3 array"))?;
    ensure!(
        rows.len() == 3,
        "tactical opening_exit values must be a 3x3 array"
    );
    let mut values = [[0.0; 3]; 3];
    for (row_index, row) in rows.iter().enumerate() {
        let row = row
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("tactical opening_exit values must be a 3x3 array"))?;
        ensure!(
            row.len() == 3,
            "tactical opening_exit values must be a 3x3 array"
        );
        for (column_index, item) in row.iter().enumerate() {
            values[row_index][column_index] = item
                .as_f64()
                .filter(|number| number.is_finite())
                .ok_or_else(|| {
                    anyhow::anyhow!("tactical opening_exit values must be finite numbers")
                })?;
        }
    }
    let minimum_gain = object["minimum_gain"]
        .as_f64()
        .filter(|number| number.is_finite())
        .ok_or_else(|| {
            anyhow::anyhow!("tactical opening_exit minimum_gain must be a finite number")
        })?;
    ensure!(
        minimum_gain >= 0.0,
        "tactical opening_exit minimum_gain must be nonnegative"
    );
    Ok(OpeningExitConfig::Learned {
        values,
        minimum_gain,
    })
}

/// A frame-driven no-fire controller with a small, logged action vocabulary.
pub struct TacticalPolicy {
    config: TacticalConfig,
    random_state: u64,
    movement_random_state: u64,
    movement_pulse_next_at: f32,
    movement_pulse_action: Option<MovementPulseAction>,
    movement_pulse_reason: Option<&'static str>,
    movement_pulse_until: Option<f32>,
    contact_direct_frames: u8,
    contact_pulse_checked: bool,
    opening_movement_pulse_checked: bool,
    opening_movement_pulse_until: Option<f32>,
    active_choice: Option<u8>,
    active_family: Option<bool>,
    cover_sight_frames: Option<u8>,
    direct_sight_streak: u8,
    recovering_target: bool,
    last_visible_motion: (bool, i8),
    last_commanded_strafe: i8,
    recovery_continued_motion: bool,
    opening_exit_checked: bool,
    weak_track_armed: bool,
    last_strong_detection_at: Option<f32>,
    last_accepted_detection_xy: Option<[f32; 2]>,
    detector_accepted: bool,
    detector_continuation_frames: u32,
    direct_fire_frame: bool,
    association_previous: Option<AssociationSample>,
    association_streak: u8,
    association_strong_at: Option<f32>,
    association_residual_deg: Option<f32>,
    association_status: Option<&'static str>,
    next_choice_at: f32,
    last_update: Option<f32>,
    last_seen_at: Option<f32>,
    last_bearing: f32,
    residual_bearing: Option<f32>,
    bearing_velocity: f32,
    pitch_velocity: f32,
    last_target_pitch: f32,
    last_commanded_yaw: f32,
    last_commanded_pitch: f32,
    camera_yaw_since_last_detection: f32,
    camera_pitch_since_last_detection: f32,
    active_aim_method: String,
    scan_bearing: f32,
    scan_direction: f32,
    last_x: f32,
    last_y: f32,
    last_width: f32,
    last_height: f32,
    last_confidence: f32,
    loss_since: Option<f32>,
    current_context: usize,
    pending_decision: Option<Value>,
    torso_continuity: TorsoContinuity,
    tracking_settle_started_at: Option<f32>,
    tracking_settle_attempted: bool,
    tracking_settle_direct_frames: u8,
    tracking_handoff_started_at: Option<f32>,
    tracking_handoff_side: i8,
    tracking_handoff_attempted: bool,
    wide_search: Option<WideSearchState>,
    mouse_timing_adjustment: Option<MouseTimingAdjustment>,
    visibility_scores: Option<[f32; 2]>,
}

struct WideSearchState {
    started_at: f32,
    swept_deg: f32,
    direction: f32,
    cue: &'static str,
    complete: bool,
    paused: bool,
    direct_since: Option<f32>,
}

#[derive(Clone, Copy)]
struct AssociationSample {
    time: f32,
    yaw: f32,
    pitch: f32,
    height: f32,
}

impl TacticalPolicy {
    pub fn new(config: TacticalConfig) -> Self {
        let random_state = if config.seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            config.seed
        };
        let movement_random_state = (config.seed ^ 0xd1b5_4a32_d192_ed03).max(1);
        Self {
            config,
            random_state,
            movement_random_state,
            movement_pulse_next_at: f32::NEG_INFINITY,
            movement_pulse_action: None,
            movement_pulse_reason: None,
            movement_pulse_until: None,
            contact_direct_frames: 0,
            contact_pulse_checked: false,
            opening_movement_pulse_checked: false,
            opening_movement_pulse_until: None,
            active_choice: None,
            active_family: None,
            cover_sight_frames: None,
            direct_sight_streak: 0,
            recovering_target: false,
            last_visible_motion: (false, 0),
            last_commanded_strafe: 0,
            recovery_continued_motion: false,
            opening_exit_checked: false,
            weak_track_armed: false,
            last_strong_detection_at: None,
            last_accepted_detection_xy: None,
            detector_accepted: false,
            detector_continuation_frames: 0,
            direct_fire_frame: false,
            association_previous: None,
            association_streak: 0,
            association_strong_at: None,
            association_residual_deg: None,
            association_status: None,
            next_choice_at: f32::NEG_INFINITY,
            last_update: None,
            last_seen_at: None,
            last_bearing: 0.0,
            residual_bearing: None,
            bearing_velocity: 0.0,
            pitch_velocity: 0.0,
            last_target_pitch: 0.0,
            last_commanded_yaw: 0.0,
            last_commanded_pitch: 0.0,
            camera_yaw_since_last_detection: 0.0,
            camera_pitch_since_last_detection: 0.0,
            active_aim_method: "direct".to_owned(),
            scan_bearing: 0.0,
            scan_direction: 1.0,
            last_x: 0.5,
            last_y: 0.5,
            last_width: 0.0,
            last_height: 0.0,
            last_confidence: 0.0,
            loss_since: None,
            current_context: 6,
            pending_decision: None,
            torso_continuity: TorsoContinuity::default(),
            tracking_settle_started_at: None,
            tracking_settle_attempted: false,
            tracking_settle_direct_frames: 0,
            tracking_handoff_started_at: None,
            tracking_handoff_side: 0,
            tracking_handoff_attempted: false,
            wide_search: None,
            mouse_timing_adjustment: None,
            visibility_scores: None,
        }
    }

    pub fn config(&self) -> &TacticalConfig {
        &self.config
    }

    /// Supplies visibility-head outputs for the next policy update only.
    pub fn set_visibility_scores(&mut self, scores: Option<[f32; 2]>) {
        self.visibility_scores = scores;
    }

    pub fn take_mouse_timing_adjustment(&mut self) -> Option<MouseTimingAdjustment> {
        self.mouse_timing_adjustment.take()
    }

    /// Keeps camera-motion memory aligned with the command actually sent.
    pub fn record_sent_mouse(&mut self, x: i32, y: i32, mouse_yaw: f32, mouse_pitch: f32) {
        self.last_commanded_yaw = x as f32 * safe_mouse_step(mouse_yaw);
        self.last_commanded_pitch = y as f32 * safe_mouse_step(mouse_pitch);
    }

    /// Return the most recent experiment record once. Records are emitted when
    /// the action choice changes, not for every nearly identical video frame.
    pub fn take_decision(&mut self) -> Option<Value> {
        self.pending_decision.take()
    }

    pub fn detector_accepted(&self) -> bool {
        self.detector_accepted
    }

    pub fn detector_continuation_frames(&self) -> u32 {
        self.detector_continuation_frames
    }

    /// True only for a fresh, strong, directly accepted observation that is
    /// close enough to the crosshair to make a learned tap plausible. The
    /// 5%-of-frame margin (plus 20% of the box size) tolerates imperfect aim
    /// and box localization without allowing blind shots across the screen.
    pub fn learned_fire_eligible(&self, detection: Detection) -> bool {
        if !self.direct_fire_frame
            || !detection.x.is_finite()
            || !detection.y.is_finite()
            || !detection.width.is_finite()
            || !detection.height.is_finite()
            || detection.width <= 0.0
            || detection.height <= 0.0
        {
            return false;
        }
        let margin_x = 0.05 + detection.width * 0.20;
        let margin_y = 0.05 + detection.height * 0.20;
        (0.5 - detection.x).abs() <= detection.width * 0.5 + margin_x
            && (0.5 - detection.y).abs() <= detection.height * 0.5 + margin_y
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
        self.update_with_cover(
            now,
            aspect,
            focal,
            detection,
            confidence_gate,
            mouse_yaw,
            mouse_pitch,
            None,
        )
    }

    pub fn update_with_cover(
        &mut self,
        now: f32,
        aspect: f32,
        focal: f32,
        detection: Detection,
        confidence_gate: f32,
        mouse_yaw: f32,
        mouse_pitch: f32,
        cover: Option<[f32; 2]>,
    ) -> Action {
        self.update_with_visual_aim(
            now,
            aspect,
            focal,
            detection,
            confidence_gate,
            mouse_yaw,
            mouse_pitch,
            cover,
            None,
        )
    }

    pub fn update_with_visual_aim(
        &mut self,
        now: f32,
        aspect: f32,
        focal: f32,
        detection: Detection,
        confidence_gate: f32,
        mouse_yaw: f32,
        mouse_pitch: f32,
        cover: Option<[f32; 2]>,
        visual_aim: Option<[f32; 3]>,
    ) -> Action {
        self.update_with_visual_aim_and_pending(
            now,
            aspect,
            focal,
            detection,
            confidence_gate,
            mouse_yaw,
            mouse_pitch,
            cover,
            visual_aim,
            [0.0; 2],
        )
    }

    pub fn update_with_visual_aim_and_pending(
        &mut self,
        now: f32,
        aspect: f32,
        focal: f32,
        detection: Detection,
        confidence_gate: f32,
        mouse_yaw: f32,
        mouse_pitch: f32,
        cover: Option<[f32; 2]>,
        visual_aim: Option<[f32; 3]>,
        pending_camera_turn: [f32; 2],
    ) -> Action {
        self.mouse_timing_adjustment = None;
        let visibility_scores = self.visibility_scores.take();
        let now = if now.is_finite() {
            now
        } else {
            self.last_update.unwrap_or(0.0)
        };
        let contact_pulse_ended = self
            .movement_pulse_until
            .is_some_and(|expires_at| now >= expires_at);
        let expired_contact_pulse_action = if contact_pulse_ended {
            self.movement_pulse_action.take().map(|pulse| pulse.action)
        } else {
            None
        };
        if contact_pulse_ended {
            self.movement_pulse_until = None;
            self.movement_pulse_reason = None;
        }
        let mut opening_pulse_end_reason = None;
        let mut expired_opening_pulse_action = if self
            .opening_movement_pulse_until
            .is_some_and(|expires_at| now >= expires_at)
        {
            self.opening_movement_pulse_until = None;
            self.movement_pulse_reason = None;
            opening_pulse_end_reason = Some("deadline");
            self.movement_pulse_action.take().map(|pulse| pulse.action)
        } else {
            None
        };
        let elapsed_between_frames = self.last_update.map(|last| (now - last).clamp(0.0, 0.10));
        let dt = elapsed_between_frames.unwrap_or(0.0);
        self.last_update = Some(now);

        let new_frame = elapsed_between_frames.is_none_or(|elapsed| elapsed > 0.0);
        let (continued_detection, provisional_detection, association_event) = self
            .accept_detector_candidate(now, detection, confidence_gate, aspect, focal, new_frame);
        let valid_detection = self.detector_accepted;
        let cover_confirmation = self.confirm_cover_sight(
            now,
            elapsed_between_frames.is_some_and(|elapsed| elapsed > 0.0),
            valid_detection,
        );
        let expired = cover_confirmation.is_some_and(|event| event.0 == "expired");
        let tentative = valid_detection && (self.cover_sight_frames.is_some() || expired);
        let directly_seen = valid_detection && !tentative;
        if directly_seen
            && !provisional_detection
            && self.opening_movement_pulse_until.is_some()
            && matches!(
                self.config.movement_pulse.as_ref(),
                Some(MovementPulseConfig::Opening {
                    choice: OpeningExitConfig::Passage {
                        stop_on_contact: Some(true)
                    },
                    ..
                })
            )
        {
            self.opening_movement_pulse_until = None;
            self.movement_pulse_reason = None;
            expired_opening_pulse_action =
                self.movement_pulse_action.take().map(|pulse| pulse.action);
            opening_pulse_end_reason = Some("contact");
        }
        let previous_seen_at = self.last_seen_at;
        let target_recovery = self.update_target_recovery(
            now,
            elapsed_between_frames.is_none_or(|elapsed| elapsed > 0.0),
            directly_seen,
        );
        self.direct_fire_frame = new_frame
            && directly_seen
            && detection.confidence.is_finite()
            && detection.confidence >= confidence_gate
            && !continued_detection
            && !provisional_detection
            && !self.recovering_target
            && target_recovery.is_none();
        let mut observation_camera_yaw_since_last_detection = Value::Null;
        if directly_seen && new_frame && self.config.weak_track.is_some() {
            let (yaw, pitch) =
                target_angles(detection.x, detection.y, detection.height, aspect, focal);
            self.weak_track_armed = self.last_seen_at.is_some_and(|last_seen| {
                let age = now - last_seen;
                let height_ratio = detection.height / self.last_height.max(0.001);
                let yaw_error = interval_zero_distance(
                    yaw - self.last_bearing + self.camera_yaw_since_last_detection,
                    yaw - self.last_bearing + self.camera_yaw_since_last_detection
                        - self.last_commanded_yaw,
                );
                let pitch_error = interval_zero_distance(
                    pitch - self.last_target_pitch + self.camera_pitch_since_last_detection,
                    pitch - self.last_target_pitch + self.camera_pitch_since_last_detection
                        - self.last_commanded_pitch,
                );
                age > 0.0
                    && age <= ASSOCIATION_STRONG_AGE_SECONDS
                    && (0.45..=2.3).contains(&height_ratio)
                    && yaw_error.hypot(pitch_error)
                        <= self.config.weak_track.unwrap().maximum_error_deg as f32
            });
        }
        let mut weak_track_event = None;
        if directly_seen {
            let safe_aspect = if aspect.is_finite() {
                aspect.clamp(0.1, 5.0)
            } else {
                16.0 / 9.0
            };
            let safe_focal = if focal.is_finite() && focal > 0.05 {
                focal
            } else {
                2.0 / 3.0
            };
            let x = detection.x.clamp(0.0, 1.0);
            let y = detection.y.clamp(0.0, 1.0);
            let width = detection.width.clamp(0.001, 1.0);
            let height = detection.height.clamp(0.001, 1.0);
            let bearing = (((x - 0.5) * safe_aspect) / safe_focal).atan().to_degrees();
            let target_pitch = ((((y - height * 0.20) - 0.5) / safe_focal).atan()).to_degrees();
            let camera_yaw_since_last_detection = self.camera_yaw_since_last_detection;
            let camera_pitch_since_last_detection = self.camera_pitch_since_last_detection;
            observation_camera_yaw_since_last_detection = json!(camera_yaw_since_last_detection);
            if let Some(last_seen) = self.last_seen_at {
                let observed_dt = now - last_seen;
                if observed_dt > 0.003 && observed_dt < 0.75 {
                    let alpha = (observed_dt / (0.060 + observed_dt)).clamp(0.0, 1.0);
                    let bearing_velocity = ((bearing - self.last_bearing
                        + camera_yaw_since_last_detection)
                        / observed_dt)
                        .clamp(-100.0, 100.0);
                    let pitch_velocity = ((target_pitch - self.last_target_pitch
                        + camera_pitch_since_last_detection)
                        / observed_dt)
                        .clamp(-60.0, 60.0);
                    self.bearing_velocity += alpha * (bearing_velocity - self.bearing_velocity);
                    self.pitch_velocity += alpha * (pitch_velocity - self.pitch_velocity);
                } else {
                    self.bearing_velocity = 0.0;
                    self.pitch_velocity = 0.0;
                }
            } else {
                self.bearing_velocity = 0.0;
                self.pitch_velocity = 0.0;
            }
            self.last_x = x;
            self.last_y = y;
            self.last_width = width;
            self.last_height = height;
            self.last_confidence = detection.confidence;
            self.last_seen_at = Some(now);
            self.last_bearing = bearing;
            self.residual_bearing = None;
            self.last_target_pitch = target_pitch;
            self.loss_since = None;
            self.scan_bearing = 0.0;
            self.last_commanded_yaw = 0.0;
            self.last_commanded_pitch = 0.0;
            self.camera_yaw_since_last_detection = 0.0;
            self.camera_pitch_since_last_detection = 0.0;
        } else if self.loss_since.is_none() {
            self.loss_since = Some(now);
        }
        let weak_track_candidate = self.config.weak_track.and_then(|config| {
            if directly_seen
                || !new_frame
                || !self.weak_track_armed
                || !detection.confidence.is_finite()
                || detection.confidence < config.floor as f32
                || detection.confidence >= confidence_gate
                || !detection.x.is_finite()
                || !detection.y.is_finite()
                || !detection.width.is_finite()
                || !detection.height.is_finite()
                || detection.width <= 0.0
                || detection.height <= 0.0
            {
                return None;
            }
            let age = self.last_seen_at.map(|time| now - time)?;
            if age <= 0.0 || age > config.window_ms as f32 / 1000.0 {
                return None;
            }
            let (yaw, pitch) =
                target_angles(detection.x, detection.y, detection.height, aspect, focal);
            let yaw_error = interval_zero_distance(
                yaw - self.last_bearing + self.camera_yaw_since_last_detection,
                yaw - self.last_bearing + self.camera_yaw_since_last_detection
                    - self.last_commanded_yaw,
            );
            let pitch_error = interval_zero_distance(
                pitch - self.last_target_pitch + self.camera_pitch_since_last_detection,
                pitch - self.last_target_pitch + self.camera_pitch_since_last_detection
                    - self.last_commanded_pitch,
            );
            let height_ratio = detection.height / self.last_height.max(0.001);
            let residual = yaw_error.hypot(pitch_error);
            ((0.45..=2.3).contains(&height_ratio) && residual <= config.maximum_error_deg as f32)
                .then_some((age, residual))
        });

        // A brief detector miss holds the last confirmed observation for a
        // moment. This prevents a one-frame confidence dip from flipping plans.
        let lost_for = self
            .last_seen_at
            .map(|time| (now - time).max(0.0))
            .unwrap_or(f32::INFINITY);
        if !directly_seen {
            self.residual_bearing = if lost_for <= RECENT_SIGHT_SECONDS {
                let expected = self
                    .residual_bearing
                    .unwrap_or(self.last_bearing + self.bearing_velocity * lost_for.min(0.15));
                Some((expected - self.last_commanded_yaw).clamp(-45.0, 45.0))
            } else {
                None
            };
        }
        let grace_seen = !directly_seen && lost_for <= LOST_GRACE_SECONDS;
        let seen = directly_seen || grace_seen;
        let context = if seen {
            self.visible_context()
        } else if lost_for <= RECENT_SIGHT_SECONDS {
            if self.last_bearing < -4.0 {
                4
            } else if self.last_bearing > 4.0 {
                5
            } else {
                6
            }
        } else {
            6
        };
        let family = seen;
        let family_changed = self
            .active_family
            .is_some_and(|previous| previous != family);
        let must_choose = !self.recovering_target
            && (self.active_choice.is_none() || family_changed || now >= self.next_choice_at);
        self.current_context = context;
        let passage = if must_choose
            && context == 6
            && !self.config.explore
            && self.config.choices[context].is_none()
        {
            cover.and_then(passage_choice)
        } else {
            None
        };
        let first_choice = must_choose && !self.opening_exit_checked;
        let mut opening_exit_decision = None;
        if must_choose {
            if first_choice {
                self.opening_exit_checked = true;
            }
            let configured_choice = self.config.choices[context];
            let ordinary_choice = configured_choice.or(passage).unwrap_or_else(|| {
                if self.config.explore {
                    self.sample_choice()
                } else {
                    self.baseline_choice(context)
                }
            });
            let mut choice = ordinary_choice;
            if first_choice && context == 6 && valid_cover(cover) {
                if let Some(opening_exit) = &self.config.opening_exit {
                    let baseline_action = ordinary_choice;
                    let (source, action, values, applied) = match opening_exit {
                        OpeningExitConfig::Forced { action } => ("forced", *action, None, true),
                        OpeningExitConfig::Passage { .. } => {
                            ("passage", baseline_action, None, false)
                        }
                        OpeningExitConfig::Learned {
                            values,
                            minimum_gain,
                        } => {
                            let [left, right] = cover.unwrap();
                            let expected = values.map(|[bias, left_weight, right_weight]| {
                                bias + left_weight * f64::from(left)
                                    + right_weight * f64::from(right)
                            });
                            if expected.iter().all(|value| value.is_finite()) {
                                let baseline_value = expected[(baseline_action - 1) as usize];
                                let mut best_action = baseline_action;
                                for action in 1..=3 {
                                    if expected[(action - 1) as usize]
                                        > expected[(best_action - 1) as usize]
                                    {
                                        best_action = action as u8;
                                    }
                                }
                                let gain = expected[(best_action - 1) as usize] - baseline_value;
                                let applied = gain.is_finite() && gain > *minimum_gain;
                                ("learned", best_action, Some(expected), applied)
                            } else {
                                ("learned", baseline_action, None, false)
                            }
                        }
                    };
                    if applied {
                        choice = action;
                    }
                    opening_exit_decision = Some(json!({
                        "source": source,
                        "action": action,
                        "baseline_action": baseline_action,
                        "values": values,
                        "applied": applied
                    }));
                }
            }
            let passage_used = passage == Some(choice);
            self.active_choice = Some(choice);
            self.active_family = Some(family);
            if !seen && (choice == 1 || choice == 2) {
                self.scan_direction = if choice == 1 { -1.0 } else { 1.0 };
            }
            let duration =
                CHOICE_PERIOD_MIN + self.random_unit() * (CHOICE_PERIOD_MAX - CHOICE_PERIOD_MIN);
            self.next_choice_at = now + duration;
            self.active_aim_method = self.choose_aim_method(context, choice);
            if (choice == 1 || choice == 2)
                && (passage_used
                    || opening_exit_decision
                        .as_ref()
                        .is_some_and(|decision| decision["applied"] == true))
                && self.config.cover_confirm_frames.is_some()
            {
                self.cover_sight_frames = Some(0);
            }
        }
        let continue_motion = self.recovering_target
            && self.config.recovery_keep_motion == Some(true)
            && lost_for <= LOST_GRACE_SECONDS;
        let recovery_motion_changed =
            self.recovering_target && self.recovery_continued_motion != continue_motion;
        self.recovery_continued_motion = continue_motion;
        let choice = if continue_motion {
            match self.last_visible_motion {
                (_, -1) => 1,
                (_, 1) => 2,
                (true, _) => 0,
                _ => 3,
            }
        } else if self.recovering_target {
            3
        } else {
            self.active_choice.unwrap_or(0)
        };

        let active_aim_method = self.active_aim_method.clone();
        let mut point = visual_aim.filter(|[x, y, score]| {
            active_aim_method == "direct"
                && self
                    .config
                    .visual_aim_confidence
                    .is_some_and(|gate| f64::from(*score) >= gate)
                && [*x, *y, *score]
                    .iter()
                    .all(|value| (0.0..=1.0).contains(value))
        });
        let use_continuity = self.config.visual_aim_continuity == Some(true);
        let mut torso_event = None;
        if use_continuity
            && new_frame
            && directly_seen
            && !continued_detection
            && !provisional_detection
            && !self.recovering_target
            && let Some([x, y, score]) = point
        {
            let (safe_aspect, safe_focal) = aim_projection(aspect, focal);
            let observed_angles = [
                (((x - 0.5) * safe_aspect) / safe_focal).atan().to_degrees(),
                ((y - 0.5) / safe_focal).atan().to_degrees(),
            ];
            torso_event = self.torso_continuity.observe(
                now,
                observed_angles,
                [self.last_bearing, self.last_target_pitch],
                self.last_height,
            );
            if let Some(carried) = torso_event {
                point = Some([
                    (0.5 + carried.angles[0].to_radians().tan() * safe_focal / safe_aspect)
                        .clamp(0.0, 1.0),
                    (0.5 + carried.angles[1].to_radians().tan() * safe_focal).clamp(0.0, 1.0),
                    score,
                ]);
            }
        }
        let (mut action, mut aim_point) = if self.recovering_target && !provisional_detection {
            let (mut action, point) = self.recovery_fixation(lost_for, dt, mouse_yaw, mouse_pitch);
            if continue_motion {
                (action.forward, action.strafe) = self.last_visible_motion;
            }
            (action, point)
        } else if tentative || provisional_detection {
            let (mut mouse, point, _, _) = self.visible_fixation(
                [detection.x, detection.y, detection.height],
                "direct",
                elapsed_between_frames.unwrap_or(0.010),
                aspect,
                focal,
                mouse_yaw,
                mouse_pitch,
                None,
                [0.0; 2],
            );
            if provisional_detection {
                mouse[0] = ((mouse[0] as f32 * safe_mouse_step(mouse_yaw)).clamp(-2.0, 2.0)
                    / safe_mouse_step(mouse_yaw))
                .round() as i32;
                mouse[1] = ((mouse[1] as f32 * safe_mouse_step(mouse_pitch)).clamp(-2.0, 2.0)
                    / safe_mouse_step(mouse_pitch))
                .round() as i32;
            }
            self.scan_bearing = 0.0;
            (
                Action {
                    x: mouse[0],
                    y: mouse[1],
                    strafe: match choice {
                        1 => -1,
                        2 => 1,
                        _ => 0,
                    },
                    ..Action::default()
                },
                point,
            )
        } else if seen {
            let timing_eligible = directly_seen
                && !continued_detection
                && !provisional_detection
                && !self.recovering_target
                && active_aim_method == "direct";
            let (action, point, candidate, applied) = self.visible_action(
                choice,
                &active_aim_method,
                elapsed_between_frames.unwrap_or(0.010),
                aspect,
                focal,
                mouse_yaw,
                mouse_pitch,
                point,
                if timing_eligible && self.config.aim_mouse_timing.as_deref() == Some("compensate")
                {
                    pending_camera_turn
                } else {
                    [0.0; 2]
                },
            );
            if timing_eligible && self.config.aim_mouse_timing.is_some() {
                self.mouse_timing_adjustment = Some(MouseTimingAdjustment {
                    eligible: true,
                    candidate_x: candidate[0],
                    candidate_y: candidate[1],
                    applied_x_deg: applied[0],
                    applied_y_deg: applied[1],
                });
            }
            (action, point)
        } else {
            self.hidden_action(choice, lost_for, dt, mouse_yaw)
        };
        if grace_seen && !self.recovering_target && !provisional_detection {
            // On a detector gap keep the last fixation rather than sending the
            // same stale correction again on each frame.
            action.x = 0;
            action.y = 0;
            self.last_commanded_yaw = 0.0;
            self.last_commanded_pitch = 0.0;
            aim_point = json!({"basis": "hold_fixation", "age_seconds": lost_for});
        }
        let mut tracking_settle_event = None;
        if let Some(threshold) = self.config.tracking_settle_deg {
            let threshold = threshold as f32;
            if directly_seen {
                if new_frame {
                    let gap = previous_seen_at.map(|last| (now - last).max(0.0));
                    if gap.is_some_and(|seconds| seconds >= TRACKING_SETTLE_LOSS_REARM_SECONDS) {
                        self.tracking_settle_attempted = false;
                        self.tracking_settle_direct_frames = 1;
                    } else {
                        self.tracking_settle_direct_frames =
                            (self.tracking_settle_direct_frames + 1).min(3);
                    }
                }
            } else {
                self.tracking_settle_direct_frames = 0;
                if self
                    .loss_since
                    .is_some_and(|start| now - start >= TRACKING_SETTLE_LOSS_REARM_SECONDS)
                {
                    self.tracking_settle_attempted = false;
                }
            }

            if let Some(started_at) = self.tracking_settle_started_at {
                let error = self.last_bearing.hypot(self.last_target_pitch);
                let elapsed = (now - started_at).max(0.0);
                let reason = if !directly_seen {
                    Some("visibility_lost")
                } else if error <= threshold * 0.5 {
                    Some("within_hysteresis")
                } else if elapsed >= TRACKING_SETTLE_MAX_SECONDS {
                    Some("timeout")
                } else {
                    None
                };
                if let Some(reason) = reason {
                    self.tracking_settle_started_at = None;
                    tracking_settle_event = Some(json!({
                        "status": "released", "reason": reason, "threshold_deg": threshold,
                        "error_deg": directly_seen.then_some(error), "elapsed_s": elapsed,
                        "elapsed_ms": elapsed * 1000.0
                    }));
                } else {
                    action.forward = false;
                    action.strafe = 0;
                }
            } else if directly_seen
                && new_frame
                && self.tracking_settle_direct_frames >= 3
                && !self.tracking_settle_attempted
                && (action.forward || action.strafe != 0)
            {
                let error = self.last_bearing.hypot(self.last_target_pitch);
                if error > threshold {
                    self.tracking_settle_attempted = true;
                    self.tracking_settle_started_at = Some(now);
                    action.forward = false;
                    action.strafe = 0;
                    tracking_settle_event = Some(json!({
                        "status": "started", "reason": "contact_settling", "threshold_deg": threshold,
                        "error_deg": error, "elapsed_s": 0.0, "elapsed_ms": 0.0
                    }));
                }
            }
        }
        let mut movement_pulse_event = contact_pulse_ended.then(|| json!({
            "mode": "contact", "status": "ended", "applied": true,
            "seconds": self.config.movement_pulse.as_ref().map_or(0.0, MovementPulseConfig::seconds),
            "action": expired_contact_pulse_action.unwrap_or_else(|| movement_action_id(action.forward, action.strafe)),
            "ordinary_action": movement_action_id(action.forward, action.strafe),
            "reason": "Истёк срок импульса при подтверждённом контакте."
        }));
        if new_frame
            && !self.contact_pulse_checked
            && matches!(
                self.config.movement_pulse.as_ref(),
                Some(
                    MovementPulseConfig::ContactForced { .. }
                        | MovementPulseConfig::ContactLearned { .. }
                        | MovementPulseConfig::ContactVisibility { .. }
                )
            )
        {
            let strong_direct_frame = directly_seen
                && !continued_detection
                && !provisional_detection
                && !tentative
                && !self.recovering_target
                && valid_cover(cover);
            self.contact_direct_frames = if strong_direct_frame {
                self.contact_direct_frames.saturating_add(1).min(3)
            } else {
                0
            };
            if self.contact_direct_frames >= 3 {
                self.contact_pulse_checked = true;
                let baseline = movement_action_id(action.forward, action.strafe);
                let ordinary_diagonal = action.forward && action.strafe != 0;
                let features = movement_pulse_features(
                    directly_seen,
                    lost_for,
                    self.last_bearing,
                    self.residual_bearing,
                    self.last_height,
                    self.bearing_velocity,
                    cover,
                );
                let (candidate, scores, applied, reason) = match self
                    .config
                    .movement_pulse
                    .as_ref()
                    .unwrap()
                {
                    MovementPulseConfig::ContactForced { action, .. } => (
                        *action,
                        None,
                        true,
                        "Применил заданное действие после трёх прямых кадров контакта и подтверждения укрытия.",
                    ),
                    MovementPulseConfig::ContactLearned {
                        weights,
                        minimum_gain,
                        ..
                    } => {
                        let scores = weights.map(|row| {
                            row.iter()
                                .zip(features)
                                .map(|(weight, feature)| *weight * f64::from(feature))
                                .sum::<f64>()
                        });
                        let mut best = baseline as usize;
                        for action_id in 0..4 {
                            if scores[action_id] > scores[best] {
                                best = action_id;
                            }
                        }
                        let gain = scores[best] - scores[baseline as usize];
                        if ordinary_diagonal {
                            (
                                baseline,
                                Some(scores),
                                false,
                                "Обычное движение диагональное; сохраняю его без подмены.",
                            )
                        } else if !gain.is_finite() || gain <= *minimum_gain {
                            (
                                baseline,
                                Some(scores),
                                false,
                                "Оценка не превышает обычное действие на заданный порог; сохраняю обычное движение.",
                            )
                        } else {
                            (
                                best as u8,
                                Some(scores),
                                true,
                                "Выбрал действие по ожидаемым значениям на подтверждённом контакте.",
                            )
                        }
                    }
                    MovementPulseConfig::ContactVisibility {
                        minimum_clearance,
                        minimum_margin,
                        ..
                    } => {
                        let selected = select_visibility_side(
                            cover,
                            visibility_scores,
                            *minimum_clearance,
                            *minimum_margin,
                        );
                        let selected_differs = selected.is_some_and(|side| side != baseline);
                        let applied = selected_differs && !ordinary_diagonal;
                        let candidate = if applied { selected.unwrap() } else { baseline };
                        let reason = if visibility_scores.is_none() {
                            "Нет свежих оценок видимости; сохраняю обычное движение."
                        } else if !valid_cover(cover) {
                            "Оценки укрытия отсутствуют или некорректны; сохраняю обычное движение."
                        } else if cover.is_some_and(|scores| {
                            f64::from(scores[0]) < *minimum_clearance
                                || f64::from(scores[1]) < *minimum_clearance
                        }) {
                            "Одна из сторон не достигает порога запаса укрытия; сохраняю обычное движение."
                        } else if selected.is_none() {
                            "Преимущество видимости не превышает порог; сохраняю обычное движение."
                        } else if ordinary_diagonal {
                            "Обычное движение диагональное; сохраняю его без подмены."
                        } else if !selected_differs {
                            "Выбранная сторона совпадает с обычным действием; сохраняю его."
                        } else {
                            "Выбрал сторону по оценкам видимости при достаточном запасе укрытия."
                        };
                        (candidate, None, applied, reason)
                    }
                    _ => unreachable!("contact mode checked above"),
                };
                if applied {
                    let (forward, strafe) = movement_id_action(candidate);
                    self.movement_pulse_action = Some(MovementPulseAction {
                        action: candidate,
                        forward,
                        strafe,
                    });
                    self.movement_pulse_reason = Some(reason);
                    self.movement_pulse_until =
                        Some(now + self.config.movement_pulse.as_ref().unwrap().seconds());
                    action.forward = forward;
                    action.strafe = strafe;
                }
                let mut contact_event = json!({
                    "mode": "contact", "status": "started", "applied": applied,
                    "action": if applied { candidate } else { baseline },
                    "ordinary_action": baseline, "ordinary_diagonal": ordinary_diagonal,
                    "features": features, "scores": scores,
                    "seconds": self.config.movement_pulse.as_ref().unwrap().seconds(),
                    "reason": reason
                });
                if let Some(MovementPulseConfig::ContactVisibility {
                    minimum_clearance,
                    minimum_margin,
                    ..
                }) = self.config.movement_pulse.as_ref()
                {
                    contact_event["visibility_scores"] = json!(visibility_scores);
                    contact_event["cover_scores"] = json!(cover);
                    contact_event["minimum_clearance"] = json!(minimum_clearance);
                    contact_event["minimum_margin"] = json!(minimum_margin);
                }
                movement_pulse_event = Some(contact_event);
            }
        }
        if new_frame
            && let Some(config) = self.config.movement_pulse.clone()
            && !matches!(
                &config,
                MovementPulseConfig::Opening { .. }
                    | MovementPulseConfig::ContactForced { .. }
                    | MovementPulseConfig::ContactLearned { .. }
                    | MovementPulseConfig::ContactVisibility { .. }
            )
            && now >= self.movement_pulse_next_at
        {
            let baseline = movement_action_id(action.forward, action.strafe);
            let ordinary_diagonal = action.forward && action.strafe != 0;
            let enough_signal = directly_seen || lost_for <= 0.8 || valid_cover(cover);
            let forward_control_eligible = !action.forward && !ordinary_diagonal && enough_signal;
            let features = movement_pulse_features(
                directly_seen,
                lost_for,
                self.last_bearing,
                self.residual_bearing,
                self.last_height,
                self.bearing_velocity,
                cover,
            );
            let (candidate, values, applied, reason) = match &config {
                MovementPulseConfig::Random { .. } => {
                    let candidate = self.movement_sample_choice();
                    (
                        candidate,
                        None,
                        true,
                        "Случайное движение для сбора результата действия.",
                    )
                }
                MovementPulseConfig::Forward { probability, .. } => {
                    let sample = self.movement_random_unit();
                    if forward_control_eligible && sample < *probability {
                        (
                            0,
                            None,
                            true,
                            "Контрольный выбор шага вперёд по заданной вероятности при подтверждённом сигнале.",
                        )
                    } else if !forward_control_eligible {
                        let reason = if ordinary_diagonal {
                            "Обычное движение сочетает шаг вперёд и вбок."
                        } else if action.forward {
                            "Обычное движение уже идёт вперёд."
                        } else {
                            "Цель давно не наблюдалась и свободный проход не оценён."
                        };
                        (baseline, None, false, reason)
                    } else {
                        (
                            baseline,
                            None,
                            false,
                            "Случайный выбор контрольного шага вперёд не сработал.",
                        )
                    }
                }
                MovementPulseConfig::Learned {
                    weights,
                    minimum_gain,
                    ..
                } => {
                    let values = weights.map(|row| {
                        row.iter()
                            .zip(features)
                            .map(|(weight, feature)| *weight * f64::from(feature))
                            .sum::<f64>()
                    });
                    let mut best = 0;
                    for action_id in 1..4 {
                        if values[action_id] > values[best] {
                            best = action_id;
                        }
                    }
                    let gain = values[best] - values[baseline as usize];
                    if ordinary_diagonal {
                        (
                            baseline,
                            Some(values),
                            false,
                            "Обычное движение сочетает шаг вперёд и вбок, поэтому сохраняю его без подмены оценки.",
                        )
                    } else if !enough_signal {
                        (
                            baseline,
                            Some(values),
                            false,
                            "Цель давно не наблюдалась и свободный проход не оценён. Сохраняю обычное движение.",
                        )
                    } else if !gain.is_finite() || gain <= *minimum_gain {
                        (
                            baseline,
                            Some(values),
                            false,
                            "Оценка нового движения не превышает обычное на заданную величину. Сохраняю обычное движение.",
                        )
                    } else {
                        let reason = if directly_seen {
                            "Сравнил ожидаемые результаты шагов по положению и движению видимой цели."
                        } else if lost_for <= 0.8 {
                            "Сравнил ожидаемые результаты шагов по последнему наблюдению цели."
                        } else {
                            "Сравнил ожидаемые результаты шагов по запасу свободного прохода слева и справа."
                        };
                        (best as u8, Some(values), true, reason)
                    }
                }
                MovementPulseConfig::Opening { .. } => unreachable!("opening handled separately"),
                MovementPulseConfig::ContactForced { .. }
                | MovementPulseConfig::ContactLearned { .. }
                | MovementPulseConfig::ContactVisibility { .. } => {
                    unreachable!("contact handled separately")
                }
            };
            self.movement_pulse_next_at = now + config.seconds();
            if applied {
                let (forward, strafe) = movement_id_action(candidate);
                self.movement_pulse_action = Some(MovementPulseAction {
                    action: candidate,
                    forward,
                    strafe,
                });
                self.movement_pulse_reason = Some(reason);
            } else {
                self.movement_pulse_action = None;
                self.movement_pulse_reason = None;
            }
            if let Some(pulse) = self.movement_pulse_action {
                action.forward = pulse.forward;
                action.strafe = pulse.strafe;
            }
            let actual = self
                .movement_pulse_action
                .map_or(baseline, |pulse| pulse.action);
            movement_pulse_event = Some(json!({
                "mode": match &config {
                    MovementPulseConfig::Random { .. } => "random",
                    MovementPulseConfig::Forward { .. } => "forward",
                    MovementPulseConfig::Learned { .. } => "learned",
                    MovementPulseConfig::Opening { .. } => "opening",
                    MovementPulseConfig::ContactForced { .. } | MovementPulseConfig::ContactLearned { .. } | MovementPulseConfig::ContactVisibility { .. } => "contact",
                },
                "seconds": config.seconds(),
                "action": actual,
                "motion": movement_action_name(actual),
                "ordinary_action": baseline,
                "ordinary_diagonal": ordinary_diagonal,
                "eligible": forward_control_eligible,
                "probability": match &config {
                    MovementPulseConfig::Forward { probability, .. } => Some(*probability),
                    _ => None,
                },
                "features": features,
                "values": values,
                "applied": applied,
                "remaining_seconds": if applied { config.seconds() } else { 0.0 },
                "reason": reason
            }));
        } else if let Some(pulse) = self.movement_pulse_action {
            action.forward = pulse.forward;
            action.strafe = pulse.strafe;
        }
        if new_frame
            && !self.opening_movement_pulse_checked
            && let Some(MovementPulseConfig::Opening {
                seconds,
                choice: pulse_choice,
            }) = self.config.movement_pulse.clone()
        {
            self.opening_movement_pulse_checked = true;
            let ordinary_action = choice;
            let fresh_hidden_start = context == 6
                && previous_seen_at.is_none()
                && !directly_seen
                && !tentative
                && !provisional_detection
                && valid_cover(cover);
            let eligible = fresh_hidden_start
                && match &pulse_choice {
                    OpeningExitConfig::Passage { .. } => {
                        matches!(ordinary_action, 1 | 2)
                            && cover.and_then(passage_choice) == Some(ordinary_action)
                    }
                    _ => (1..=3).contains(&ordinary_action),
                };
            let (candidate_action, values, applied, reason) = if !eligible {
                (
                    ordinary_action,
                    None,
                    false,
                    "Первое решение раунда не подходит для импульса: цель уже наблюдалась, видна или не подтверждён свободный проход и боковой выбор.",
                )
            } else {
                match pulse_choice {
                    OpeningExitConfig::Forced { action } => (
                        action,
                        None,
                        true,
                        "Заданное боковое действие применено для первого выхода по кадру без видимой цели.",
                    ),
                    OpeningExitConfig::Passage { .. } => (
                        ordinary_action,
                        None,
                        true,
                        "Обычный боковой шаг совпадает с проходом; импульс задаёт только его длительность.",
                    ),
                    OpeningExitConfig::Learned {
                        values,
                        minimum_gain,
                    } => {
                        let [left, right] = cover.unwrap();
                        let scores = values.map(|[bias, left_weight, right_weight]| {
                            bias + left_weight * f64::from(left) + right_weight * f64::from(right)
                        });
                        let mut best_action = ordinary_action;
                        if scores.iter().all(|score| score.is_finite()) {
                            for action_id in 1..=3 {
                                if scores[(action_id - 1) as usize]
                                    > scores[(best_action - 1) as usize]
                                {
                                    best_action = action_id as u8;
                                }
                            }
                            let gain = scores[(best_action - 1) as usize]
                                - scores[(ordinary_action - 1) as usize];
                            let applied = gain.is_finite() && gain > minimum_gain;
                            (
                                best_action,
                                Some(scores),
                                applied,
                                if applied {
                                    "Оценка по текущему кадру выбрала боковое действие с преимуществом выше порога."
                                } else {
                                    "Оценка по текущему кадру не превысила обычное действие на заданный порог; сохраняю обычное движение."
                                },
                            )
                        } else {
                            (
                                ordinary_action,
                                Some(scores),
                                false,
                                "Оценки боковых действий не конечны; сохраняю обычное движение.",
                            )
                        }
                    }
                }
            };
            if eligible && applied {
                let (forward, strafe) = movement_id_action(candidate_action);
                self.movement_pulse_action = Some(MovementPulseAction {
                    action: candidate_action,
                    forward,
                    strafe,
                });
                self.movement_pulse_reason = Some(reason);
                self.opening_movement_pulse_until = Some(now + seconds as f32);
                action.forward = forward;
                action.strafe = strafe;
            }
            movement_pulse_event = Some(json!({
                "mode": "opening",
                "status": if eligible && applied { "started" } else { "skipped" },
                "action": if eligible && applied { candidate_action } else { ordinary_action },
                "motion": movement_action_name(if eligible && applied { candidate_action } else { ordinary_action }),
                "ordinary_action": ordinary_action,
                "applied": eligible && applied,
                "seconds": if eligible && applied { seconds } else { 0.0 },
                "remain": if eligible && applied { seconds } else { 0.0 },
                "remaining_seconds": if eligible && applied { seconds } else { 0.0 },
                "scores": values,
                "cover_scores": cover,
                "reason": reason
            }));
        } else if let Some(action_id) = expired_opening_pulse_action {
            let ordinary_action = choice;
            let mut event = json!({
                "mode": "opening",
                "status": "ended",
                "action": action_id,
                "ordinary_action": ordinary_action,
                "applied": true,
                "seconds": self.config.movement_pulse.as_ref().map_or(0.0, MovementPulseConfig::seconds),
                "remain": 0.0,
                "remaining_seconds": 0.0,
                "scores": Value::Null,
                "reason": if opening_pulse_end_reason == Some("contact") {
                    "Цель прямо подтверждена; завершаю импульс и возвращаю обычное движение."
                } else {
                    "Краткий импульс завершён; возвращаю обычное движение."
                }
            });
            if matches!(
                self.config.movement_pulse.as_ref(),
                Some(MovementPulseConfig::Opening {
                    choice: OpeningExitConfig::Passage { .. },
                    ..
                })
            ) {
                event["end_reason"] = json!(opening_pulse_end_reason.unwrap_or("deadline"));
            }
            movement_pulse_event = Some(event);
        }
        let mut tracking_handoff_event = None;
        if new_frame && let Some(config) = self.config.tracking_handoff {
            let threshold = config.error_deg as f32;
            let clearance = if valid_cover(cover) {
                cover.map(|scores| {
                    if self.tracking_handoff_started_at.is_some() {
                        scores[if self.tracking_handoff_side > 0 { 1 } else { 0 }]
                    } else {
                        scores[if self.last_commanded_strafe > 0 { 1 } else { 0 }]
                    }
                })
            } else {
                None
            };
            if directly_seen
                && !provisional_detection
                && previous_seen_at
                    .is_some_and(|last| now - last >= TRACKING_SETTLE_LOSS_REARM_SECONDS)
                && self.tracking_handoff_started_at.is_none()
            {
                self.tracking_handoff_attempted = false;
            }
            if let Some(started_at) = self.tracking_handoff_started_at {
                let elapsed = (now - started_at).max(0.0);
                let bearing_error = directly_seen.then_some(self.last_bearing.abs());
                let side_clearance = clearance;
                let reason = if !directly_seen || provisional_detection {
                    Some("visibility_lost")
                } else if bearing_error.is_some_and(|error| error <= threshold * 0.5) {
                    Some("within_hysteresis")
                } else if side_clearance.is_none_or(|score| score < COVER_MIN_CLEARANCE) {
                    Some("clearance_lost")
                } else if elapsed * 1000.0 >= f32::from(config.max_ms) {
                    Some("deadline")
                } else {
                    None
                };
                if let Some(reason) = reason {
                    self.tracking_handoff_started_at = None;
                    tracking_handoff_event = Some(json!({
                        "status": "released", "reason": reason,
                        "error_deg": bearing_error, "elapsed_s": elapsed,
                        "side": self.tracking_handoff_side,
                        "cover_clearance": side_clearance,
                        "max_ms": config.max_ms, "threshold_deg": config.error_deg
                    }));
                } else {
                    action.forward = false;
                    action.strafe = self.tracking_handoff_side;
                }
            } else if !self.tracking_handoff_attempted
                && new_frame
                && directly_seen
                && !provisional_detection
                && cover_confirmation.is_some_and(|(status, _, _)| status == "confirmed")
                && action.forward
                && action.strafe == 0
                && matches!(self.last_commanded_strafe, -1 | 1)
                && clearance.is_some_and(|score| score >= COVER_MIN_CLEARANCE)
                && self.last_bearing.abs() > threshold
            {
                let side = self.last_commanded_strafe;
                self.tracking_handoff_started_at = Some(now);
                self.tracking_handoff_side = side;
                self.tracking_handoff_attempted = true;
                action.forward = false;
                action.strafe = side;
                tracking_handoff_event = Some(json!({
                    "status": "started", "reason": "confirmed_cover_tracking",
                    "error_deg": self.last_bearing.abs(), "elapsed_s": 0.0,
                    "side": side, "cover_clearance": clearance,
                    "max_ms": config.max_ms, "threshold_deg": config.error_deg
                }));
            }
        }
        let mut wide_search_event = None;
        if let Some(config) = self.config.wide_search {
            if new_frame {
                if directly_seen {
                    if let Some(state) = &mut self.wide_search {
                        let direct_since = *state.direct_since.get_or_insert(now);
                        if now - direct_since >= 0.12 {
                            wide_search_event = Some(wide_search_record(
                                "reset",
                                state,
                                "continuous_direct_visibility",
                                config.sweep_deg as f32,
                            ));
                            self.wide_search = None;
                        }
                    }
                } else if let Some(state) = &mut self.wide_search {
                    state.direct_since = None;
                }
            }
            let detection_pauses_search =
                directly_seen || tentative || provisional_detection || grace_seen;
            let wide_search_ready = if self.last_seen_at.is_some() {
                lost_for >= config.delay_s as f32
            } else {
                now >= config.delay_s as f32
            };
            if self.wide_search.is_none() && !detection_pauses_search && wide_search_ready {
                let (direction, cue) = wide_search_direction(
                    cover,
                    self.last_seen_at,
                    self.last_bearing,
                    self.scan_direction,
                );
                let state = WideSearchState {
                    started_at: now,
                    swept_deg: 0.0,
                    direction,
                    cue,
                    complete: false,
                    paused: false,
                    direct_since: None,
                };
                wide_search_event = Some(wide_search_record(
                    "started",
                    &state,
                    cue,
                    config.sweep_deg as f32,
                ));
                self.wide_search = Some(state);
            }
            if let Some(state) = &mut self.wide_search {
                if detection_pauses_search {
                    if !state.paused {
                        state.paused = true;
                        if wide_search_event.is_none() {
                            wide_search_event = Some(wide_search_record(
                                "paused",
                                state,
                                "target_observed",
                                config.sweep_deg as f32,
                            ));
                        }
                    }
                } else {
                    let was_complete = state.complete;
                    if state.paused {
                        state.paused = false;
                        if wide_search_event.is_none() {
                            wide_search_event = Some(wide_search_record(
                                "resumed",
                                state,
                                "target_lost_again",
                                config.sweep_deg as f32,
                            ));
                        }
                    }
                    if !state.complete {
                        action.x = 0;
                    }
                    if !state.complete && new_frame {
                        let mouse_step = safe_mouse_step(mouse_yaw).abs();
                        let remaining = (config.sweep_deg as f32 - state.swept_deg).max(0.0);
                        let requested =
                            (config.speed_deg_s as f32 * dt / mouse_step).round() as u32;
                        let available = (remaining / mouse_step).floor() as u32;
                        let counts = requested.min(available);
                        action.x = (state.direction * counts as f32).round() as i32;
                        let commanded = (action.x as f32 * mouse_step).abs();
                        state.swept_deg += commanded;
                        if state.swept_deg >= config.sweep_deg as f32 - 1e-4
                            || (config.sweep_deg as f32 - state.swept_deg) < mouse_step
                        {
                            state.complete = true;
                            if wide_search_event.is_none() {
                                wide_search_event = Some(wide_search_record(
                                    "completed",
                                    state,
                                    "sweep_budget_reached",
                                    config.sweep_deg as f32,
                                ));
                            }
                        }
                    } else if was_complete {
                        action.x = 0;
                    }
                    let method = if state.complete {
                        "wide_sweep_complete"
                    } else {
                        "wide_sweep"
                    };
                    if !state.complete {
                        aim_point = json!({
                            "basis": "search_sector",
                            "method": method,
                            "direction": if state.direction < 0.0 { "left" } else { "right" },
                            "direction_cue": state.cue,
                            "offset_deg": state.swept_deg * state.direction,
                            "turn_deg": action.x as f32 * safe_mouse_step(mouse_yaw),
                            "swept_deg": state.swept_deg,
                            "limit_deg": config.sweep_deg,
                            "elapsed_s": (now - state.started_at).max(0.0)
                        });
                    } else {
                        aim_point = json!({
                            "basis": "search_sector",
                            "method": method,
                            "direction": if state.direction < 0.0 { "left" } else { "right" },
                            "direction_cue": state.cue,
                            "offset_deg": state.swept_deg * state.direction,
                            "turn_deg": action.x as f32 * safe_mouse_step(mouse_yaw),
                            "swept_deg": state.swept_deg,
                            "limit_deg": config.sweep_deg,
                            "elapsed_s": (now - state.started_at).max(0.0)
                        });
                    }
                }
            }
        }
        if let Some((strong_age_s, residual_deg)) = weak_track_candidate
            && !self.recovering_target
        {
            let (mouse, mut point, _, _) = self.visible_fixation(
                [detection.x, detection.y, detection.height],
                "direct",
                elapsed_between_frames.unwrap_or(0.010),
                aspect,
                focal,
                mouse_yaw,
                mouse_pitch,
                None,
                [0.0; 2],
            );
            action.x = mouse[0];
            action.y = mouse[1];
            point["source"] = json!("weak_track");
            aim_point = point;
            weak_track_event = Some(json!({
                "confidence": detection.confidence,
                "strong_age_s": strong_age_s,
                "residual_deg": residual_deg,
                "reason": "weak_candidate_near_recent_strong_detection"
            }));
        }
        action.attack = false;
        action.fire_request = false;
        if directly_seen {
            self.last_visible_motion = (action.forward, action.strafe);
        }
        self.last_commanded_strafe = action.strafe;
        let commanded_yaw = action.x as f32 * safe_mouse_step(mouse_yaw);
        let commanded_pitch = action.y as f32 * safe_mouse_step(mouse_pitch);
        self.last_commanded_yaw = commanded_yaw;
        self.last_commanded_pitch = commanded_pitch;
        self.camera_yaw_since_last_detection += commanded_yaw;
        self.camera_pitch_since_last_detection += commanded_pitch;
        if use_continuity {
            self.torso_continuity
                .note_turn(now, [commanded_yaw, commanded_pitch]);
        }
        let torso_event = torso_event.filter(|_| aim_point["source"] == "visual_torso");
        if torso_event.is_some() {
            aim_point["source"] = json!("transported_torso");
        }

        if must_choose
            || cover_confirmation.is_some()
            || target_recovery.is_some()
            || recovery_motion_changed
            || tracking_settle_event.is_some()
            || tracking_handoff_event.is_some()
            || association_event.is_some()
            || movement_pulse_event.is_some()
            || wide_search_event.is_some()
            || weak_track_event.is_some()
            || torso_event.is_some()
        {
            let mut reason = self.explanation(context, choice, &aim_point, &self.active_aim_method);
            if let Some((status, _, _)) = target_recovery {
                match status {
                    "started" if continue_motion => reason = "Цель только что пропала. Сохраняю прежнее движение на короткий пропуск и направляю прицел по последнему наблюдению.".to_owned(),
                    "started" => reason = "Цель только что пропала после нескольких кадров сопровождения. Удерживаю позицию и направляю прицел по её последнему движению.".to_owned(),
                    "reacquired" => reason.push_str(" Цель снова видна после краткой потери."),
                    _ => reason.push_str(" Цель не вернулась за время удержания направления."),
                }
            }
            if recovery_motion_changed && !continue_motion {
                reason = "Рамка не вернулась после короткого пропуска. Останавливаю шаг и продолжаю проверять последнее направление.".to_owned();
            }
            if let Some((status, _, _)) = cover_confirmation {
                match status {
                    "awaiting" => {
                        let side = if choice == 1 {
                            "влево"
                        } else {
                            "вправо"
                        };
                        reason = format!(
                            "Пока рамка видна кратко. Прицел реагирует на неё, шаг {side} продолжает выбранный выход."
                        );
                    }
                    "unconfirmed" => {
                        let side = if choice == 1 {
                            "влево"
                        } else {
                            "вправо"
                        };
                        reason = format!(
                            "Рамка исчезла до подтверждения. Продолжаю выбранный выход {side} и проверяю сектор."
                        );
                    }
                    "confirmed" => {
                        reason.push_str(" Рамка подтверждена на последовательных кадрах.")
                    }
                    _ => reason.push_str(" Предыдущий боковой выход завершён."),
                }
            }
            if let Some(side) = passage.filter(|side| *side == choice) {
                let direction = if side == 1 {
                    "слева"
                } else {
                    "справа"
                };
                reason.push_str(&format!(" По изображению модель оценивает свободный проход {direction} как более длинный."));
            }
            if let Some(opening) = &opening_exit_decision {
                let action = opening["action"].as_u64().unwrap_or(3);
                let applied = opening["applied"] == true;
                let movement = match action {
                    1 => "шаг влево",
                    2 => "шаг вправо",
                    _ => "остановку",
                };
                let source = opening["source"].as_str().unwrap_or("learned");
                if applied {
                    reason.push_str(&format!(
                        " Для первого выхода {} выбрано движение: {movement}.",
                        if source == "forced" {
                            "применено заданное вмешательство"
                        } else {
                            "оценка вариантов"
                        }
                    ));
                } else {
                    reason.push_str(&format!(" Оценка первого выхода предложила {movement}, но выигрыш недостаточен; оставляю обычный выбор."));
                }
            }
            if continued_detection && aim_point["basis"] == "screen_normalized" {
                reason.push_str(" Слабая рамка близка к предыдущей, поэтому продолжаю наведение.");
            }
            if aim_point["source"] == "visual_torso" {
                reason.push_str(" Наведение использует принятую моделью точку верхней части туловища на текущем кадре.");
            }
            if aim_point["method"] == "wide_sweep" {
                reason = format!(
                    "Цель не обнаружена {:.2} с. Камера выполняет широкий обзор на {:.0}° со скоростью {:.0}°/с, сохраняя выбранное движение.",
                    lost_for,
                    aim_point["limit_deg"].as_f64().unwrap_or_default(),
                    self.config
                        .wide_search
                        .map_or(0.0, |search| search.speed_deg_s)
                );
            } else if aim_point["method"] == "wide_sweep_complete" {
                reason = "Цель не обнаружена после полного широкого обзора. Камера удерживает достигнутое направление, выбранное движение продолжается.".to_owned();
            }
            if weak_track_event.is_some() {
                reason.push_str(" Уверенная рамка была подтверждена двумя близкими кадрами; слабую рамку наведения допускаю только рядом с последним наблюдением.");
            }
            let camera_yaw_since_last_detection = if directly_seen {
                observation_camera_yaw_since_last_detection
            } else {
                json!(self.camera_yaw_since_last_detection)
            };
            let aim_method = match aim_point["basis"].as_str().unwrap_or_default() {
                "screen_normalized" if tentative || provisional_detection => "direct",
                "screen_normalized" => self.active_aim_method.as_str(),
                "last_observed_bearing" => "memory",
                "search_sector" if aim_point["method"] == "wide_sweep" => "wide_search",
                "search_sector" => "sector",
                "hold_fixation" => "fixation",
                _ => "direct",
            };
            if let Some(event) = &tracking_settle_event {
                let movement = match (action.forward, action.strafe) {
                    (true, -1) => "движение: вперёд и шаг влево",
                    (true, 1) => "движение: вперёд и шаг вправо",
                    (true, _) => "движение: вперёд",
                    (false, -1) => "движение: шаг влево",
                    (false, 1) => "движение: шаг вправо",
                    _ => "движение остановлено",
                };
                let why = match event["reason"].as_str().unwrap_or_default() {
                    "contact_settling" => format!(
                        "Угловая ошибка {:.2}° превышает порог {:.2}°. Приостанавливаю движение и корректирую прицел по текущей рамке к верхней части цели.",
                        event["error_deg"].as_f64().unwrap_or_default(),
                        event["threshold_deg"].as_f64().unwrap_or_default()
                    ),
                    "within_hysteresis" => format!(
                        "Угловая ошибка снизилась до половины порога {:.2}°. Возобновляю выбранное движение.",
                        event["threshold_deg"].as_f64().unwrap_or_default()
                    ),
                    "visibility_lost" => {
                        "Прямая видимость цели потеряна. Завершаю краткую остановку движения."
                            .to_owned()
                    }
                    "timeout" => "Прошло 180 мс. Завершаю краткую остановку движения.".to_owned(),
                    _ => "Обновлено сопровождение движения.".to_owned(),
                };
                let actual_motion =
                    if event["status"] == "released" && (action.forward || action.strafe != 0) {
                        format!(" {movement}.")
                    } else {
                        String::new()
                    };
                reason = format!("{why}{actual_motion} Камера продолжает корректировать прицел.");
            }
            if let Some(event) = &tracking_handoff_event {
                let side = if event["side"] == -1 {
                    "влево"
                } else {
                    "вправо"
                };
                reason = if event["status"] == "started" {
                    format!(
                        "После подтверждения цели сохраняю фактический шаг {side} и временно убираю движение вперёд: ошибка по горизонтали {:.2}° выше порога {:.2}°, запас прохода {:.2}. Камера продолжает обычное наведение.",
                        event["error_deg"].as_f64().unwrap_or_default(),
                        event["threshold_deg"].as_f64().unwrap_or_default(),
                        event["cover_clearance"].as_f64().unwrap_or_default()
                    )
                } else {
                    let why = match event["reason"].as_str().unwrap_or_default() {
                        "visibility_lost" => "Прямая видимость цели потеряна",
                        "within_hysteresis" => "Ошибка наведения опустилась до половины порога",
                        "clearance_lost" => "Запас прохода на выбранной стороне стал недостаточным",
                        "deadline" => "Истёк срок бокового сопровождения",
                        _ => "Боковое сопровождение завершено",
                    };
                    format!(
                        "{why}. Возвращаю обычное движение; камера продолжает обычное наведение."
                    )
                };
            }
            if let (Some(pulse), Some(pulse_reason)) =
                (self.movement_pulse_action, self.movement_pulse_reason)
            {
                reason.push_str(&format!(
                    " Фактическое движение в активном импульсе: {}. {pulse_reason}",
                    movement_action_name(pulse.action)
                ));
            }
            let mut decision = json!({
                "time_s": now,
                "context": context,
                "context_name": CONTEXT_NAMES[context],
                "action": choice,
                "reason": reason,
                "observation": {
                "direct_detection": valid_detection,
                    "detector_continuation": continued_detection,
                    "tentative_detection": tentative.then(|| json!({
                        "x": detection.x, "y": detection.y, "confidence": detection.confidence
                    })),
                    "visibility_memory": grace_seen || (!seen && lost_for <= RECENT_SIGHT_SECONDS),
                    "bbox_x": if seen { json!(self.last_x) } else { Value::Null },
                    "bbox_y": if seen { json!(self.last_y) } else { Value::Null },
                    "bbox_width": if seen { json!(self.last_width) } else { Value::Null },
                    "bbox_height": if seen { json!(self.last_height) } else { Value::Null },
                    "target_side": seen.then(|| match self.horizontal_context() {
                        0 => "left",
                        2 => "right",
                        _ => "center",
                    }),
                    "confidence": if seen { json!(self.last_confidence) } else { Value::Null },
                    "last_bearing_deg": self.last_seen_at.map(|_| self.last_bearing),
                    "lost_seconds": if lost_for.is_finite() { json!(lost_for) } else { Value::Null },
                    "bearing_velocity_deg_s": self.last_seen_at.map(|_| self.bearing_velocity),
                    "camera_yaw_since_last_detection_deg": camera_yaw_since_last_detection,
                    "choice_expires_s": self.next_choice_at
                },
                "cover_scores": cover,
                "cover_used": passage == Some(choice),
                "cover_confirmation": cover_confirmation.map(|(status, observed_frames, required_frames)| json!({
                    "status": status, "observed_frames": observed_frames, "required_frames": required_frames
                })),
                "target_recovery": target_recovery.map(|(status, gap_seconds, window_ms)| json!({
                    "status": status, "gap_seconds": gap_seconds, "window_ms": window_ms
                })),
                "recovery_continues_motion": continue_motion,
                "aim_method": aim_method,
                "aim_point": aim_point,
                "mouse_x": action.x,
                "mouse_y": action.y,
                "forward": action.forward,
                "strafe": action.strafe
            });
            if let Some(event) = tracking_settle_event {
                decision["tracking_settle"] = event;
            }
            if let Some(event) = tracking_handoff_event {
                decision["tracking_handoff"] = event;
            }
            if let Some(event) = association_event {
                decision["target_association"] = event;
            }
            if let Some(event) = movement_pulse_event {
                decision["movement_pulse"] = event;
            }
            if let Some(event) = wide_search_event {
                decision["wide_search"] = event;
            }
            if let Some(event) = weak_track_event {
                decision["weak_track"] = event;
            }
            if let Some(carried) = torso_event {
                decision["torso_continuity"] = json!({
                    "anchor_age_s": carried.age_s,
                    "residual_deg": carried.residual_deg,
                    "raw_point": visual_aim,
                });
                if let Some(reason) = decision["reason"].as_str() {
                    decision["reason"] = json!(format!(
                        "{reason} Новая точка сместилась на {:.2}° с учётом поворота камеры. Рамка согласуется с предыдущей, поэтому кратко сохраняю точку корпуса.",
                        carried.residual_deg
                    ));
                }
            }
            if first_choice {
                decision["opening_exit"] = opening_exit_decision.unwrap_or(Value::Null);
            }
            self.pending_decision = Some(decision);
        }
        action
    }

    fn accept_detector_candidate(
        &mut self,
        now: f32,
        detection: Detection,
        confidence_gate: f32,
        aspect: f32,
        focal: f32,
        new_frame: bool,
    ) -> (bool, bool, Option<Value>) {
        let usable = detection.confidence.is_finite()
            && detection.x.is_finite()
            && detection.y.is_finite()
            && detection.width.is_finite()
            && detection.height.is_finite()
            && detection.width > 0.0
            && detection.height > 0.0;
        let strong = usable && detection.confidence >= confidence_gate;
        if let Some(config) = self.config.target_association {
            if !new_frame {
                self.detector_accepted = false;
                return (false, false, None);
            }
            let floor = (config.weak_confidence as f32).min(confidence_gate);
            let eligible = usable && detection.confidence >= floor;
            let safe_aspect = if aspect.is_finite() {
                aspect.clamp(0.1, 5.0)
            } else {
                16.0 / 9.0
            };
            let safe_focal = if focal.is_finite() && focal > 0.05 {
                focal
            } else {
                2.0 / 3.0
            };
            let x = detection.x.clamp(0.0, 1.0);
            let height = detection.height.clamp(0.001, 1.0);
            let yaw = (((x - 0.5) * safe_aspect) / safe_focal).atan().to_degrees();
            let pitch = ((((detection.y.clamp(0.0, 1.0) - height * 0.20) - 0.5) / safe_focal)
                .atan())
            .to_degrees();
            let previous = self.association_previous;
            let mut residual = None;
            let dt = previous
                .map(|sample| now - sample.time)
                .unwrap_or(f32::INFINITY);
            let height_ratio = previous.map(|sample| height / sample.height).unwrap_or(0.0);
            let linked = eligible
                && previous.is_some_and(|sample| {
                    dt > 0.0
                        && dt <= ASSOCIATION_MAX_DT_SECONDS
                        && (0.5..=2.0).contains(&height_ratio)
                        && {
                            let yaw_residual = interval_zero_distance(
                                yaw - sample.yaw,
                                yaw - sample.yaw + self.last_commanded_yaw,
                            );
                            let pitch_residual = interval_zero_distance(
                                pitch - sample.pitch,
                                pitch - sample.pitch + self.last_commanded_pitch,
                            );
                            let error = yaw_residual.hypot(pitch_residual);
                            residual = Some(error);
                            error <= config.maximum_error_deg as f32
                        }
                });
            if eligible {
                self.association_streak = if linked {
                    self.association_streak
                        .saturating_add(1)
                        .min(config.confirmation_frames)
                } else {
                    1
                };
                if strong {
                    self.association_strong_at = Some(now);
                } else if !linked {
                    self.association_strong_at = None;
                }
                self.association_previous = Some(AssociationSample {
                    time: now,
                    yaw,
                    pitch,
                    height,
                });
                self.association_residual_deg = residual;
            } else {
                self.association_streak = 0;
                self.association_strong_at = None;
                self.association_previous = None;
                self.association_residual_deg = None;
            }
            let strong_age = self.association_strong_at.map(|time| (now - time).max(0.0));
            let confirmed = self.association_streak >= config.confirmation_frames
                && strong_age.is_some_and(|age| age <= ASSOCIATION_STRONG_AGE_SECONDS);
            let status = if confirmed {
                "confirmed"
            } else if eligible {
                "provisional"
            } else if usable {
                "rejected"
            } else {
                "lost"
            };
            let broke_chain = eligible && !linked && previous.is_some();
            let event = (self.association_status != Some(status) || broke_chain).then(|| {
                json!({
                    "status": status,
                    "streak": self.association_streak,
                    "residual_deg": self.association_residual_deg,
                    "strong_age_s": strong_age
                })
            });
            self.association_status = Some(status);
            self.detector_accepted = confirmed;
            return (false, eligible && strong && !confirmed, event);
        }
        let mut continued = false;
        let handoff = self
            .config
            .tracking_handoff
            .filter(|config| config.continuation_floor.is_some());
        let global_floor = self.config.detector_continuation_floor;
        if let Some(floor) = global_floor.or(handoff.and_then(|config| config.continuation_floor)) {
            if strong {
                self.last_strong_detection_at = Some(now);
            } else {
                let within_handoff = handoff.is_some_and(|config| {
                    self.tracking_handoff_started_at.is_some_and(|start| {
                        let elapsed_ms = (now - start) * 1000.0;
                        (0.0..f32::from(config.max_ms)).contains(&elapsed_ms)
                    })
                });
                continued = (global_floor.is_some() || within_handoff)
                    && usable
                    && detection.confidence >= floor as f32
                    && self
                        .last_strong_detection_at
                        .is_some_and(|last| (0.0..=0.060).contains(&(now - last)))
                    && self.last_accepted_detection_xy.is_some_and(|[x, y]| {
                        (detection.x - x).abs() <= 0.027 && (detection.y - y).abs() <= 0.04
                    });
            }
            self.last_accepted_detection_xy =
                (strong || continued).then_some([detection.x, detection.y]);
        }
        self.detector_accepted = strong || continued;
        if continued {
            self.detector_continuation_frames += 1;
        }
        (continued, false, None)
    }

    fn update_target_recovery(
        &mut self,
        now: f32,
        new_frame: bool,
        directly_seen: bool,
    ) -> Option<(&'static str, f32, u16)> {
        let window_ms = self.config.recent_loss_recovery_ms?;
        if !new_frame {
            return None;
        }
        let gap = self.last_seen_at.map(|last| (now - last).max(0.0));
        if directly_seen {
            self.direct_sight_streak = if gap.is_some_and(|seconds| seconds <= 0.075) {
                (self.direct_sight_streak + 1).min(3)
            } else {
                1
            };
            if self.recovering_target {
                self.recovering_target = false;
                return gap.map(|seconds| {
                    let status = if seconds < f32::from(window_ms) / 1000.0 {
                        "reacquired"
                    } else {
                        "expired"
                    };
                    (status, seconds, window_ms)
                });
            }
            return None;
        }

        let was_tracked = self.direct_sight_streak == 3;
        self.direct_sight_streak = 0;
        let gap = gap?;
        let within_window = gap < f32::from(window_ms) / 1000.0;
        if self.recovering_target && !within_window {
            self.recovering_target = false;
            return Some(("expired", gap, window_ms));
        }
        if !self.recovering_target && was_tracked && within_window && gap <= 0.075 {
            self.recovering_target = true;
            self.active_choice = None;
            return Some(("started", gap, window_ms));
        }
        None
    }

    fn recovery_fixation(
        &mut self,
        lost_for: f32,
        dt: f32,
        mouse_yaw: f32,
        mouse_pitch: f32,
    ) -> (Action, Value) {
        // Advance the last observation only briefly. Subtract camera commands so
        // the same remembered bearing does not turn the camera on every frame.
        let prediction_seconds = lost_for.min(0.12);
        let yaw = self.last_bearing + self.bearing_velocity.clamp(-45.0, 45.0) * prediction_seconds
            - self.camera_yaw_since_last_detection;
        let pitch = self.last_target_pitch
            + self.pitch_velocity.clamp(-25.0, 25.0) * prediction_seconds
            - self.camera_pitch_since_last_detection;
        let gain = 1.0 - (-14.0 * dt).exp();
        self.scan_bearing = 0.0;
        (
            Action {
                x: ((yaw * gain).clamp(-3.0, 3.0) / safe_mouse_step(mouse_yaw)).round() as i32,
                y: ((pitch * gain).clamp(-2.0, 2.0) / safe_mouse_step(mouse_pitch)).round() as i32,
                ..Action::default()
            },
            json!({
                "basis": "last_observed_bearing", "bearing_deg": yaw, "pitch_deg": pitch,
                "age_seconds": lost_for, "prediction_seconds": prediction_seconds
            }),
        )
    }

    fn confirm_cover_sight(
        &mut self,
        now: f32,
        new_frame: bool,
        detected: bool,
    ) -> Option<(&'static str, u8, u8)> {
        let required = self.config.cover_confirm_frames?;
        let observed = self.cover_sight_frames?;
        if now >= self.next_choice_at {
            self.cover_sight_frames = None;
            return Some(("expired", observed, required));
        }
        if !new_frame {
            return None;
        }
        if !detected {
            self.cover_sight_frames = Some(0);
            return (observed > 0).then_some(("unconfirmed", observed, required));
        }
        let observed = observed + 1;
        if observed >= required {
            self.cover_sight_frames = None;
            return Some(("confirmed", observed, required));
        }
        self.cover_sight_frames = Some(observed);
        (observed == 1).then_some(("awaiting", observed, required))
    }

    fn visible_context(&self) -> usize {
        let horizontal = self.horizontal_context();
        if self.config.lateral_first == Some(true) && horizontal != 1 {
            return horizontal;
        }
        let previous = self.current_context;
        let far_threshold = if previous == 3 { 0.029 } else { 0.025 };
        if self.last_width < far_threshold {
            return 3;
        }
        horizontal
    }

    fn horizontal_context(&self) -> usize {
        let previous = self.current_context;
        if previous == 0 && self.last_x < 0.42 {
            return 0;
        }
        if previous == 2 && self.last_x > 0.58 {
            return 2;
        }
        if self.last_x < 0.36 {
            0
        } else if self.last_x > 0.64 {
            2
        } else {
            1
        }
    }

    fn baseline_choice(&self, context: usize) -> u8 {
        match context {
            // Far target: close distance while tracking directly.
            3 => 0,
            // Close and centered: hold position and track directly.
            1 if self.last_width >= 0.08 => 3,
            // Off-center targets: strafe toward the side opposite the target
            // to add movement without losing the direct camera correction.
            0 => 2,
            2 => 1,
            // A recent left/right observation gets a short check/peek in that
            // direction; unseen uses a hold with a bounded camera check.
            4 => 1,
            5 => 2,
            _ => 3,
        }
    }

    fn choose_aim_method(&mut self, context: usize, movement_choice: u8) -> String {
        let configured = self
            .config
            .aim_choices
            .as_ref()
            .and_then(|choices| choices[context]);
        let mode = self.config.aim_mode.as_deref().unwrap_or("linked");
        let method = if let Some(choice) = configured {
            if choice == 1 { "lead" } else { "direct" }
        } else {
            match mode {
                "direct" => "direct",
                "lead" => "lead",
                "explore" => {
                    if self.next_random() & 1 == 0 {
                        "direct"
                    } else {
                        "lead"
                    }
                }
                _ => {
                    if movement_choice == 1 || movement_choice == 2 {
                        "lead"
                    } else {
                        "direct"
                    }
                }
            }
        };
        method.to_owned()
    }

    fn visible_action(
        &mut self,
        choice: u8,
        aim_method: &str,
        dt: f32,
        aspect: f32,
        focal: f32,
        mouse_yaw: f32,
        mouse_pitch: f32,
        visual_aim: Option<[f32; 3]>,
        pending_camera_turn: [f32; 2],
    ) -> (Action, Value, [i32; 2], [f32; 2]) {
        let (mouse, point, candidate, applied) = self.visible_fixation(
            [self.last_x, self.last_y, self.last_height],
            aim_method,
            dt,
            aspect,
            focal,
            mouse_yaw,
            mouse_pitch,
            visual_aim,
            pending_camera_turn,
        );
        let forward = match choice {
            0 => self.last_width < 0.08 && self.last_x > 0.34 && self.last_x < 0.66,
            1 | 2 => self.last_width < 0.05,
            _ => false,
        };
        let strafe = match choice {
            1 => -1,
            2 => 1,
            _ => 0,
        };
        self.scan_bearing = 0.0;
        (
            Action {
                x: mouse[0],
                y: mouse[1],
                forward,
                strafe,
                ..Action::default()
            },
            point,
            candidate,
            applied,
        )
    }

    fn visible_fixation(
        &self,
        aim_box: [f32; 3],
        aim_method: &str,
        dt: f32,
        aspect: f32,
        focal: f32,
        mouse_yaw: f32,
        mouse_pitch: f32,
        visual_aim: Option<[f32; 3]>,
        pending_camera_turn: [f32; 2],
    ) -> ([i32; 2], Value, [i32; 2], [f32; 2]) {
        let [box_x, box_y, height] = aim_box.map(|value| value.clamp(0.0, 1.0));
        let upper_torso = box_y - height.max(0.001) * 0.20;
        let safe_aspect = if aspect.is_finite() {
            aspect.clamp(0.1, 5.0)
        } else {
            16.0 / 9.0
        };
        let safe_focal = if focal.is_finite() && focal > 0.05 {
            focal
        } else {
            2.0 / 3.0
        };
        // Aim above the detector-box center, toward the upper torso. Predict
        // only from recent observed image motion and compensate our own turns.
        let lead = 0.075;
        let target_x = (box_x + self.bearing_velocity * lead / 57.29578 * safe_focal / safe_aspect)
            .clamp(0.02, 0.98);
        let target_y =
            (upper_torso + self.pitch_velocity * lead / 57.29578 * safe_focal).clamp(0.05, 0.95);
        let aim_bearing = (((target_x - 0.5) * safe_aspect) / safe_focal)
            .atan()
            .to_degrees();
        let aim_pitch = (((target_y - 0.5) / safe_focal).atan()).to_degrees();
        let (direct_x, direct_y) = visual_aim
            .map(|[x, y, _]| (x, y))
            .unwrap_or((box_x, upper_torso.clamp(0.05, 0.95)));
        let direct_bearing = (((direct_x - 0.5) * safe_aspect) / safe_focal)
            .atan()
            .to_degrees();
        let direct_pitch = (((direct_y - 0.5) / safe_focal).atan()).to_degrees();
        let (mut bearing, mut pitch, aim_x, aim_y) = if aim_method == "lead" {
            (aim_bearing, aim_pitch, target_x, target_y)
        } else {
            (direct_bearing, direct_pitch, direct_x, direct_y)
        };
        let correction_gain = self
            .config
            .aim_response_hz
            .map_or(0.60, |rate| (1.0 - (-rate * f64::from(dt)).exp()) as f32);
        let candidate = [
            ((bearing * correction_gain).clamp(-12.0, 12.0) / safe_mouse_step(mouse_yaw)).round()
                as i32,
            ((pitch * correction_gain).clamp(-7.0, 7.0) / safe_mouse_step(mouse_pitch)).round()
                as i32,
        ];
        let mut applied = [0.0; 2];
        if aim_method == "direct" {
            for (axis, angle) in [&mut bearing, &mut pitch].into_iter().enumerate() {
                applied[axis] =
                    bounded_same_direction_correction(*angle, pending_camera_turn[axis]);
                *angle -= applied[axis];
            }
        }
        let yaw_delta = (bearing * correction_gain).clamp(-12.0, 12.0);
        let pitch_delta = (pitch * correction_gain).clamp(-7.0, 7.0);
        let mouse = [
            (yaw_delta / safe_mouse_step(mouse_yaw)).round() as i32,
            (pitch_delta / safe_mouse_step(mouse_pitch)).round() as i32,
        ];
        let mut aim_point = json!({"x": aim_x, "y": aim_y, "basis": "screen_normalized"});
        if let Some(rate) = self.config.aim_response_hz {
            aim_point["response_hz"] = json!(rate);
            aim_point["correction_gain"] = json!(correction_gain);
        }
        if let Some([_, _, confidence]) = visual_aim {
            aim_point["source"] = json!("visual_torso");
            aim_point["confidence"] = json!(confidence);
        }
        (mouse, aim_point, candidate, applied)
    }

    fn hidden_action(
        &mut self,
        choice: u8,
        lost_for: f32,
        dt: f32,
        mouse_yaw: f32,
    ) -> (Action, Value) {
        let mut action = Action::default();
        let mouse_step = safe_mouse_step(mouse_yaw);
        let aim_point = if let Some(bearing) = self
            .residual_bearing
            .filter(|_| choice == 0 && lost_for < 0.45)
        {
            action.x = (bearing * 0.48 / mouse_step).round() as i32;
            action.forward = lost_for < 0.35 && bearing.abs() < 22.0;
            // A sweep that follows this memory check starts at its actual gaze.
            self.scan_bearing = 0.0;
            json!({"bearing_deg": bearing, "basis": "last_observed_bearing", "age_seconds": lost_for})
        } else {
            let speed = match choice {
                0 => 32.0,
                1 => {
                    action.strafe = -1;
                    24.0
                }
                2 => {
                    action.strafe = 1;
                    24.0
                }
                _ => 10.0,
            };
            action.x = self.scan_step(dt, speed, mouse_step);
            json!({
                "basis": "search_sector",
                "offset_deg": self.scan_bearing,
                "turn_deg": action.x as f32 * mouse_step,
                "limit_deg": MAX_SCAN_BEARING_DEG
            })
        };
        (action, aim_point)
    }

    fn scan_step(&mut self, dt: f32, speed: f32, mouse_step: f32) -> i32 {
        let end = (self.scan_bearing + self.scan_direction * speed * dt.clamp(0.0, 0.1))
            .clamp(-MAX_SCAN_BEARING_DEG, MAX_SCAN_BEARING_DEG);
        let counts = ((end - self.scan_bearing) / mouse_step).round() as i32;
        self.scan_bearing += counts as f32 * mouse_step;
        if self.scan_bearing.abs() >= MAX_SCAN_BEARING_DEG - mouse_step.abs() / 2.0 {
            self.scan_direction = -self.scan_direction;
        }
        counts
    }

    fn explanation(
        &self,
        context: usize,
        choice: u8,
        aim_point: &Value,
        aim_method: &str,
    ) -> String {
        let basis = aim_point["basis"].as_str().unwrap_or_default();
        if basis == "hold_fixation" {
            return "Рамка цели кратко пропала. Камера удерживает последнюю точку взгляда."
                .to_owned();
        }
        if basis == "screen_normalized" {
            let location = match context {
                0 => "Цель видна слева",
                1 => "Цель видна ближе к центру",
                2 => "Цель видна справа",
                _ => "Детектор видит небольшую рамку",
            };
            let movement = match choice {
                0 => "приблизиться, пока цель остаётся ближе к центру",
                1 => "сместиться влево",
                2 => "сместиться вправо",
                _ => "удержать позицию",
            };
            let aiming = if aim_method == "lead" {
                "прицелиться с упреждением по наблюдаемой скорости цели"
            } else {
                "прицелиться в верхнюю часть рамки детектора"
            };
            format!("{location}. Выбрано {movement} и {aiming}.")
        } else {
            let last = if context == 4 {
                "последнее наблюдение было слева"
            } else if context == 5 {
                "последнее наблюдение было справа"
            } else {
                "последнее наблюдение отсутствует или устарело"
            };
            let plan = match choice {
                0 if basis == "last_observed_bearing" => {
                    "продвинуться вперёд при небольшом отклонении от пеленга"
                }
                0 => "продвинуться вперёд",
                1 => "сместиться влево",
                2 => "сместиться вправо",
                _ => "удержать позицию",
            };
            let aiming = if basis == "last_observed_bearing" {
                "проверить сохранённый пеленг"
            } else {
                "осмотреть ограниченный сектор камеры"
            };
            format!("Противник сейчас не обнаружен, {last}. Выбрано {plan} и {aiming}.")
        }
    }

    fn sample_choice(&mut self) -> u8 {
        (self.next_random() & 3) as u8
    }

    fn next_movement_random(&mut self) -> u64 {
        self.movement_random_state = self
            .movement_random_state
            .wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.movement_random_state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn movement_sample_choice(&mut self) -> u8 {
        (self.next_movement_random() & 3) as u8
    }

    fn movement_random_unit(&mut self) -> f64 {
        ((self.next_movement_random() >> 40) as f64) / ((1u32 << 24) as f64)
    }

    fn random_unit(&mut self) -> f32 {
        let value = self.next_random() >> 40;
        value as f32 / ((1u32 << 24) as f32)
    }

    fn next_random(&mut self) -> u64 {
        // SplitMix64 gives reproducible, seed-controlled exploration.
        self.random_state = self.random_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.random_state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }
}

fn passage_choice([left, right]: [f32; 2]) -> Option<u8> {
    if !(0.0..=1.0).contains(&left) || !(0.0..=1.0).contains(&right) {
        return None;
    }
    if left >= COVER_MIN_CLEARANCE && left - right >= COVER_MIN_MARGIN {
        Some(1)
    } else if right >= COVER_MIN_CLEARANCE && right - left >= COVER_MIN_MARGIN {
        Some(2)
    } else {
        None
    }
}

fn valid_cover(cover: Option<[f32; 2]>) -> bool {
    cover.is_some_and(|[left, right]| {
        left.is_finite()
            && right.is_finite()
            && (0.0..=1.0).contains(&left)
            && (0.0..=1.0).contains(&right)
    })
}

/// Selects the visibility-favored lateral action when both routes retain the
/// required cover clearance and the visibility advantage clears its margin.
pub(crate) fn select_visibility_side(
    cover: Option<[f32; 2]>,
    visibility: Option<[f32; 2]>,
    minimum_clearance: f64,
    minimum_margin: f64,
) -> Option<u8> {
    let [left_cover, right_cover] = cover?;
    let [left_visibility, right_visibility] = visibility?;
    if !minimum_clearance.is_finite()
        || !minimum_margin.is_finite()
        || !(0.0..=1.0).contains(&minimum_clearance)
        || minimum_margin <= 0.0
        || minimum_margin > 1.0
        || ![left_cover, right_cover, left_visibility, right_visibility]
            .into_iter()
            .all(|score| score.is_finite() && (0.0..=1.0).contains(&score))
        || f64::from(left_cover) < minimum_clearance
        || f64::from(right_cover) < minimum_clearance
    {
        return None;
    }
    let lead = f64::from(left_visibility) - f64::from(right_visibility);
    if lead > minimum_margin {
        Some(1)
    } else if lead < -minimum_margin {
        Some(2)
    } else {
        None
    }
}

fn wide_search_direction(
    cover: Option<[f32; 2]>,
    last_seen_at: Option<f32>,
    last_bearing: f32,
    search_direction: f32,
) -> (f32, &'static str) {
    if valid_cover(cover) {
        match passage_choice(cover.unwrap()) {
            Some(1) => return (-1.0, "cover_left_clearance"),
            Some(2) => return (1.0, "cover_right_clearance"),
            _ => {}
        }
    }
    if last_seen_at.is_some() && last_bearing.abs() >= 0.5 {
        return (last_bearing.signum(), "last_known_bearing");
    }
    (
        if search_direction < 0.0 { -1.0 } else { 1.0 },
        "existing_search_direction",
    )
}

fn wide_search_record(
    status: &str,
    state: &WideSearchState,
    reason: &str,
    limit_deg: f32,
) -> Value {
    json!({
        "status": status,
        "reason": reason,
        "direction": if state.direction < 0.0 { "left" } else { "right" },
        "direction_cue": state.cue,
        "swept_deg": state.swept_deg,
        "limit_deg": limit_deg
    })
}

fn parse_movement_pulse(value: &Value) -> Result<MovementPulseConfig> {
    let object = value
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("tactical movement_pulse must be an object"))?;
    let mode = object
        .get("mode")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("tactical movement_pulse mode must be a string"))?;
    let seconds = object
        .get("seconds")
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite())
        .ok_or_else(|| {
            anyhow::anyhow!("tactical movement_pulse seconds must be a finite number")
        })?;
    ensure!(
        (0.1..=2.0).contains(&seconds),
        "tactical movement_pulse seconds must be within 0.1..=2.0"
    );
    match mode {
        "random" => {
            ensure!(
                object.len() == 2 && object.contains_key("mode") && object.contains_key("seconds"),
                "random tactical movement_pulse only accepts mode and seconds"
            );
            Ok(MovementPulseConfig::Random { seconds })
        }
        "forward" => {
            ensure!(
                object.len() == 3
                    && object.contains_key("mode")
                    && object.contains_key("seconds")
                    && object.contains_key("probability"),
                "forward tactical movement_pulse requires mode, seconds and probability"
            );
            let probability = object["probability"]
                .as_f64()
                .filter(|value| value.is_finite())
                .ok_or_else(|| {
                    anyhow::anyhow!("tactical movement_pulse probability must be finite")
                })?;
            ensure!(
                (0.0..=1.0).contains(&probability),
                "tactical movement_pulse probability must be within 0..=1"
            );
            Ok(MovementPulseConfig::Forward {
                seconds,
                probability,
            })
        }
        "learned" => {
            ensure!(
                object.len() == 4
                    && object.contains_key("mode")
                    && object.contains_key("seconds")
                    && object.contains_key("weights")
                    && object.contains_key("minimum_gain"),
                "learned tactical movement_pulse requires mode, seconds, weights and minimum_gain"
            );
            let rows = object["weights"].as_array().ok_or_else(|| {
                anyhow::anyhow!("tactical movement_pulse weights must be four rows")
            })?;
            ensure!(
                rows.len() == 4,
                "tactical movement_pulse weights must have four action rows"
            );
            let mut weights = [[0.0; 8]; 4];
            for (action, row) in rows.iter().enumerate() {
                let values = row.as_array().ok_or_else(|| {
                    anyhow::anyhow!(
                        "each tactical movement_pulse weight row must have eight values"
                    )
                })?;
                ensure!(
                    values.len() == 8,
                    "each tactical movement_pulse weight row must have eight values"
                );
                for (feature, value) in values.iter().enumerate() {
                    weights[action][feature] = value
                        .as_f64()
                        .filter(|number| number.is_finite())
                        .ok_or_else(|| {
                        anyhow::anyhow!("tactical movement_pulse weights must be finite numbers")
                    })?;
                }
            }
            let minimum_gain = object["minimum_gain"]
                .as_f64()
                .filter(|number| number.is_finite())
                .ok_or_else(|| {
                    anyhow::anyhow!("tactical movement_pulse minimum_gain must be a finite number")
                })?;
            ensure!(
                minimum_gain >= 0.0,
                "tactical movement_pulse minimum_gain must be nonnegative"
            );
            Ok(MovementPulseConfig::Learned {
                seconds,
                weights,
                minimum_gain,
            })
        }
        "opening" => {
            ensure!(
                object.contains_key("choice"),
                "opening tactical movement_pulse requires mode, seconds and choice"
            );
            ensure!(
                (0.1..=0.7).contains(&seconds),
                "opening tactical movement_pulse seconds must be within 0.1..=0.7"
            );
            let choice = if object["choice"].as_str() == Some("passage") {
                ensure!(
                    (object.len() == 3 || object.len() == 4)
                        && object.keys().all(|key| matches!(
                            key.as_str(),
                            "mode" | "seconds" | "choice" | "stop_on_contact"
                        )),
                    "passage opening tactical movement_pulse only accepts stop_on_contact"
                );
                let stop_on_contact =
                    object
                        .get("stop_on_contact")
                        .map(|value| {
                            value.as_bool().ok_or_else(|| anyhow::anyhow!(
                            "passage tactical movement_pulse stop_on_contact must be a boolean"
                        ))
                        })
                        .transpose()?;
                OpeningExitConfig::Passage { stop_on_contact }
            } else {
                ensure!(
                    object.len() == 3
                        && object.contains_key("mode")
                        && object.contains_key("seconds"),
                    "opening tactical movement_pulse requires mode, seconds and choice"
                );
                parse_opening_exit(&object["choice"])?
            };
            Ok(MovementPulseConfig::Opening { seconds, choice })
        }
        "contact" => {
            ensure!(
                (0.1..=0.7).contains(&seconds),
                "contact tactical movement_pulse seconds must be within 0.1..=0.7"
            );
            ensure!(
                object.len() == 3
                    && object.contains_key("mode")
                    && object.contains_key("seconds")
                    && object.contains_key("choice"),
                "contact tactical movement_pulse requires mode, seconds and choice"
            );
            let choice = object["choice"].as_object().ok_or_else(|| {
                anyhow::anyhow!("contact tactical movement_pulse choice must be an object")
            })?;
            if choice.len() == 1 && choice.contains_key("action") {
                let action = choice["action"]
                    .as_u64()
                    .filter(|action| *action <= 3)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "contact tactical movement_pulse action must be within 0..=3"
                        )
                    })?;
                Ok(MovementPulseConfig::ContactForced {
                    seconds,
                    action: action as u8,
                })
            } else {
                if choice.len() == 1 && choice.contains_key("visibility") {
                    let visibility = choice["visibility"].as_object().ok_or_else(|| {
                        anyhow::anyhow!(
                            "contact movement_pulse visibility choice must be an object"
                        )
                    })?;
                    ensure!(
                        visibility.len() == 2
                            && visibility.contains_key("minimum_clearance")
                            && visibility.contains_key("minimum_margin"),
                        "contact movement_pulse visibility requires minimum_clearance and minimum_margin"
                    );
                    let minimum_clearance = visibility["minimum_clearance"]
                        .as_f64()
                        .filter(|number| number.is_finite())
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "contact movement_pulse minimum_clearance must be finite"
                            )
                        })?;
                    ensure!(
                        (0.0..=1.0).contains(&minimum_clearance),
                        "contact movement_pulse minimum_clearance must be within 0..=1"
                    );
                    let minimum_margin = visibility["minimum_margin"]
                        .as_f64()
                        .filter(|number| number.is_finite())
                        .ok_or_else(|| {
                            anyhow::anyhow!("contact movement_pulse minimum_margin must be finite")
                        })?;
                    ensure!(
                        minimum_margin > 0.0 && minimum_margin <= 1.0,
                        "contact movement_pulse minimum_margin must be within (0,1]"
                    );
                    return Ok(MovementPulseConfig::ContactVisibility {
                        seconds,
                        minimum_clearance,
                        minimum_margin,
                    });
                }
                ensure!(
                    choice.len() == 2
                        && choice.contains_key("weights")
                        && choice.contains_key("minimum_gain"),
                    "learned contact tactical movement_pulse choice requires weights and minimum_gain"
                );
                let rows = choice["weights"].as_array().ok_or_else(|| {
                    anyhow::anyhow!("contact movement_pulse weights must be four rows")
                })?;
                ensure!(
                    rows.len() == 4,
                    "contact movement_pulse weights must have four action rows"
                );
                let mut weights = [[0.0; 8]; 4];
                for (action, row) in rows.iter().enumerate() {
                    let values = row.as_array().ok_or_else(|| {
                        anyhow::anyhow!(
                            "each contact movement_pulse weight row must have eight values"
                        )
                    })?;
                    ensure!(
                        values.len() == 8,
                        "each contact movement_pulse weight row must have eight values"
                    );
                    for (feature, value) in values.iter().enumerate() {
                        weights[action][feature] = value
                            .as_f64()
                            .filter(|number| number.is_finite())
                            .ok_or_else(|| {
                                anyhow::anyhow!(
                                    "contact movement_pulse weights must be finite numbers"
                                )
                            })?;
                    }
                }
                let minimum_gain = choice["minimum_gain"]
                    .as_f64()
                    .filter(|number| number.is_finite() && *number >= 0.0)
                    .ok_or_else(|| anyhow::anyhow!(
                        "contact movement_pulse minimum_gain must be a nonnegative finite number"
                    ))?;
                Ok(MovementPulseConfig::ContactLearned {
                    seconds,
                    weights,
                    minimum_gain,
                })
            }
        }
        _ => anyhow::bail!(
            "tactical movement_pulse mode must be random, forward, learned, opening or contact"
        ),
    }
}

fn movement_pulse_json(config: &MovementPulseConfig) -> Value {
    match config {
        MovementPulseConfig::Random { seconds } => {
            json!({"mode": "random", "seconds": seconds})
        }
        MovementPulseConfig::Learned {
            seconds,
            weights,
            minimum_gain,
        } => json!({
            "mode": "learned", "seconds": seconds,
            "weights": weights, "minimum_gain": minimum_gain
        }),
        MovementPulseConfig::Forward {
            seconds,
            probability,
        } => json!({"mode": "forward", "seconds": seconds, "probability": probability}),
        MovementPulseConfig::Opening { seconds, choice } => {
            let (choice, stop_on_contact) = match choice {
                OpeningExitConfig::Forced { action } => (json!({"action": action}), None),
                OpeningExitConfig::Learned {
                    values,
                    minimum_gain,
                } => (
                    json!({"values": values, "minimum_gain": minimum_gain}),
                    None,
                ),
                OpeningExitConfig::Passage { stop_on_contact } => {
                    (json!("passage"), *stop_on_contact)
                }
            };
            let mut value = json!({"mode": "opening", "seconds": seconds, "choice": choice});
            if let Some(stop_on_contact) = stop_on_contact {
                value["stop_on_contact"] = json!(stop_on_contact);
            }
            value
        }
        MovementPulseConfig::ContactForced { seconds, action } => json!({
            "mode": "contact", "seconds": seconds, "choice": {"action": action}
        }),
        MovementPulseConfig::ContactLearned {
            seconds,
            weights,
            minimum_gain,
        } => json!({
            "mode": "contact", "seconds": seconds,
            "choice": {"weights": weights, "minimum_gain": minimum_gain}
        }),
        MovementPulseConfig::ContactVisibility {
            seconds,
            minimum_clearance,
            minimum_margin,
        } => json!({
            "mode": "contact", "seconds": seconds,
            "choice": {"visibility": {
                "minimum_clearance": minimum_clearance,
                "minimum_margin": minimum_margin
            }}
        }),
    }
}

fn movement_action_id(forward: bool, strafe: i8) -> u8 {
    match strafe {
        -1 => 1,
        1 => 2,
        _ if forward => 0,
        _ => 3,
    }
}

fn movement_id_action(action: u8) -> (bool, i8) {
    match action {
        0 => (true, 0),
        1 => (false, -1),
        2 => (false, 1),
        _ => (false, 0),
    }
}

fn movement_action_name(action: u8) -> &'static str {
    match action {
        0 => "шаг вперёд",
        1 => "шаг влево",
        2 => "шаг вправо",
        _ => "удержание позиции",
    }
}

fn movement_pulse_features(
    directly_seen: bool,
    lost_for: f32,
    last_bearing: f32,
    residual_bearing: Option<f32>,
    last_height: f32,
    bearing_velocity: f32,
    cover: Option<[f32; 2]>,
) -> [f32; 8] {
    let recent = lost_for.is_finite() && lost_for <= 0.8;
    let target_bearing = if directly_seen {
        last_bearing
    } else {
        residual_bearing.unwrap_or(last_bearing)
    };
    let bearing_feature = if directly_seen || recent {
        target_bearing.clamp(-45.0, 45.0) / 45.0
    } else {
        0.0
    };
    let height_feature = if directly_seen || recent {
        last_height.clamp(0.0, 0.3) / 0.3
    } else {
        0.0
    };
    let recency = if lost_for.is_finite() {
        1.0 - (lost_for / 0.8).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let velocity_feature = if directly_seen || recent {
        bearing_velocity.clamp(-180.0, 180.0) / 180.0
    } else {
        0.0
    };
    let [cover_left, cover_right] = if valid_cover(cover) {
        cover.unwrap()
    } else {
        [0.0, 0.0]
    };
    [
        1.0,
        if directly_seen { 1.0 } else { 0.0 },
        bearing_feature,
        height_feature,
        recency,
        velocity_feature,
        cover_left,
        cover_right,
    ]
}

fn safe_mouse_step(value: f32) -> f32 {
    if value.is_finite() && value.abs() > 1e-6 {
        value
    } else {
        0.01274
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aim_mouse_timing_is_strict_optional_and_round_trips() {
        let base = json!({
            "explore": false, "seed": 1, "choices": [null,null,null,null,null,null,null]
        });
        let omitted = TacticalConfig::from_json(&base).unwrap();
        assert_eq!(omitted.aim_mouse_timing, None);
        assert_eq!(omitted.json(), base);
        for mode in ["observe", "compensate"] {
            let mut value = base.clone();
            value["aim_mouse_timing"] = json!(mode);
            let parsed = TacticalConfig::from_json(&value).unwrap();
            assert_eq!(parsed.aim_mouse_timing.as_deref(), Some(mode));
            assert_eq!(parsed.json(), value);
        }
        for invalid in [json!("off"), json!(true), json!(null)] {
            let mut value = base.clone();
            value["aim_mouse_timing"] = invalid;
            assert!(TacticalConfig::from_json(&value).is_err());
        }
    }

    #[test]
    fn pending_turn_correction_never_reverses_and_is_bounded() {
        assert_eq!(bounded_same_direction_correction(2.0, 3.0), 2.0);
        assert_eq!(bounded_same_direction_correction(12.0, 9.0), 5.0);
        assert_eq!(bounded_same_direction_correction(2.0, -3.0), 0.0);
        assert_eq!(bounded_same_direction_correction(0.0, 3.0), 0.0);
    }

    #[test]
    fn mouse_timing_only_adjusts_direct_aim_and_preserves_movement() {
        let mut config = movement_pulse_base();
        config["aim_mouse_timing"] = json!("observe");
        let mut observe = TacticalPolicy::new(TacticalConfig::from_json(&config).unwrap());
        config["aim_mouse_timing"] = json!("compensate");
        let mut compensate = TacticalPolicy::new(TacticalConfig::from_json(&config).unwrap());
        let update = |policy: &mut TacticalPolicy, time, target| {
            policy.update_with_visual_aim_and_pending(
                time,
                16.0 / 9.0,
                2.0 / 3.0,
                target,
                0.5,
                0.01274,
                0.01274,
                None,
                None,
                [-3.0, -2.0],
            )
        };
        let target = detection(0.37, 0.44, 0.06, 0.9);
        let before = update(&mut observe, 1.0, target);
        let after = update(&mut compensate, 1.0, target);
        let control = observe.take_mouse_timing_adjustment().unwrap();
        let applied = compensate.take_mouse_timing_adjustment().unwrap();
        assert!(control.eligible && applied.eligible);
        assert_eq!(
            [before.x, before.y],
            [control.candidate_x, control.candidate_y]
        );
        assert_eq!(
            [before.x, before.y],
            [applied.candidate_x, applied.candidate_y]
        );
        assert_eq!([control.applied_x_deg, control.applied_y_deg], [0.0, 0.0]);
        assert_eq!([applied.applied_x_deg, applied.applied_y_deg], [-3.0, -2.0]);
        assert!(after.x.abs() < before.x.abs() && after.y.abs() < before.y.abs());
        assert_eq!(
            (after.forward, after.strafe),
            (before.forward, before.strafe)
        );
        assert!(!after.attack && !after.fire_request);
        let missing = detection(0.5, 0.5, 0.0, 0.0);
        for policy in [&mut observe, &mut compensate] {
            let grace = update(policy, 1.05, missing);
            assert_eq!([grace.x, grace.y], [0, 0]);
            assert!(policy.take_mouse_timing_adjustment().is_none());
        }
    }

    fn detection(x: f32, y: f32, width: f32, confidence: f32) -> Detection {
        Detection {
            x,
            y,
            width,
            height: 0.10,
            confidence,
        }
    }

    fn movement_pulse_base() -> Value {
        json!({
            "explore": false, "seed": 17, "choices": [null,null,null,null,null,null,null]
        })
    }

    fn tracking_handoff_policy(max_ms: u16) -> TacticalPolicy {
        let config = TacticalConfig::from_json(&json!({
            "explore": false, "seed": 17,
            "choices": [null,null,null,0,null,null,null],
            "cover_confirm_frames": 2,
            "tracking_handoff": {"error_deg": 5.0, "max_ms": max_ms}
        }))
        .unwrap();
        let mut policy = TacticalPolicy::new(config);
        // Arrange the state immediately before a real cover confirmation: the
        // ordinary visible action advances, and the previous actual command was
        // a left strafe.
        policy.active_choice = Some(0);
        policy.active_family = Some(true);
        policy.current_context = 3;
        policy.next_choice_at = 1.0;
        policy.cover_sight_frames = Some(1);
        policy.last_commanded_strafe = -1;
        policy.last_update = Some(0.09);
        policy
    }

    fn tracking_handoff_step(
        policy: &mut TacticalPolicy,
        now: f32,
        target_x: f32,
        cover: Option<[f32; 2]>,
    ) -> Action {
        policy.update_with_cover(
            now,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(target_x, 0.5, 0.01, 0.9),
            0.25,
            0.01276,
            0.01276,
            cover,
        )
    }

    #[test]
    fn tracking_handoff_config_is_strict_optional_and_roundtrips() {
        let legacy = json!({
            "explore": false, "seed": 17, "choices": [null,null,null,null,null,null,null]
        });
        assert_eq!(TacticalConfig::from_json(&legacy).unwrap().json(), legacy);
        let configured = json!({
            "explore": false, "seed": 17, "choices": [null,null,null,0,null,null,null],
            "tracking_handoff": {"error_deg": 5.0, "max_ms": 120}
        });
        assert_eq!(
            TacticalConfig::from_json(&configured).unwrap().json(),
            configured
        );
        let mut scoped = configured.clone();
        scoped["tracking_handoff"]["continuation_floor"] = json!(0.16);
        assert_eq!(TacticalConfig::from_json(&scoped).unwrap().json(), scoped);
        scoped["detector_continuation_floor"] = json!(0.16);
        assert!(TacticalConfig::from_json(&scoped).is_err());
        for invalid in [
            json!({"error_deg": 0.0, "max_ms": 120}),
            json!({"error_deg": 30.01, "max_ms": 120}),
            json!({"error_deg": "5", "max_ms": 120}),
            json!({"error_deg": 5.0, "max_ms": 19}),
            json!({"error_deg": 5.0, "max_ms": 251}),
            json!({"error_deg": 5.0, "max_ms": 120, "extra": true}),
            json!({"error_deg": 5.0, "max_ms": 120, "continuation_floor": 0.0}),
            json!([5.0, 120]),
        ] {
            let mut value = legacy.clone();
            value["tracking_handoff"] = invalid;
            assert!(TacticalConfig::from_json(&value).is_err());
        }
        let mut incompatible = configured.clone();
        incompatible["tracking_settle_deg"] = json!(4.0);
        assert!(TacticalConfig::from_json(&incompatible).is_err());
        incompatible = configured.clone();
        incompatible["movement_pulse"] = json!({"mode": "random", "seconds": 0.5});
        assert!(TacticalConfig::from_json(&incompatible).is_err());
    }

    #[test]
    fn tracking_handoff_keeps_camera_and_actual_side_then_releases_on_hysteresis() {
        let mut policy = tracking_handoff_policy(120);
        let ordinary_config = json!({
            "explore": false, "seed": 17,
            "choices": [null,null,null,0,null,null,null],
            "cover_confirm_frames": 2
        });
        let mut ordinary =
            TacticalPolicy::new(TacticalConfig::from_json(&ordinary_config).unwrap());
        ordinary.active_choice = Some(0);
        ordinary.active_family = Some(true);
        ordinary.current_context = 3;
        ordinary.next_choice_at = 1.0;
        ordinary.cover_sight_frames = Some(1);
        ordinary.last_commanded_strafe = -1;
        ordinary.last_update = Some(0.09);
        let handoff = tracking_handoff_step(&mut policy, 0.10, 0.55, Some([0.8, 0.2]));
        let baseline = ordinary.update_with_cover(
            0.10,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.55, 0.5, 0.01, 0.9),
            0.25,
            0.01276,
            0.01276,
            Some([0.8, 0.2]),
        );
        let started = policy.take_decision().unwrap();
        assert_eq!(started["cover_confirmation"]["status"], "confirmed");
        assert_eq!(started["tracking_handoff"]["status"], "started");
        assert_eq!(started["tracking_handoff"]["side"], -1);
        assert!(started["tracking_handoff"]["error_deg"].as_f64().unwrap() > 5.0);
        assert!(baseline.forward && baseline.strafe == 0);
        assert!(!handoff.forward && handoff.strafe == -1);
        assert_eq!((handoff.x, handoff.y), (baseline.x, baseline.y));
        assert_eq!(policy.last_commanded_strafe, -1);
        assert!(!handoff.attack && !handoff.fire_request);

        let released = tracking_handoff_step(&mut policy, 0.11, 0.5, Some([0.8, 0.2]));
        let event = policy.take_decision().unwrap();
        assert_eq!(event["tracking_handoff"]["status"], "released");
        assert_eq!(event["tracking_handoff"]["reason"], "within_hysteresis");
        assert!(released.forward && released.strafe == 0);
        assert!(!released.attack && !released.fire_request);
    }

    #[test]
    fn tracking_handoff_releases_immediately_on_visibility_clearance_or_deadline() {
        let mut lost = tracking_handoff_policy(120);
        tracking_handoff_step(&mut lost, 0.10, 0.55, Some([0.8, 0.2]));
        lost.take_decision();
        lost.update_with_cover(
            0.11,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.5, 0.5, 0.0, 0.0),
            0.25,
            0.01276,
            0.01276,
            Some([0.8, 0.2]),
        );
        assert_eq!(
            lost.take_decision().unwrap()["tracking_handoff"]["reason"],
            "visibility_lost"
        );

        let mut blocked = tracking_handoff_policy(120);
        tracking_handoff_step(&mut blocked, 0.10, 0.55, Some([0.8, 0.2]));
        blocked.take_decision();
        let action = tracking_handoff_step(&mut blocked, 0.11, 0.55, Some([0.4, 0.2]));
        assert_eq!(
            blocked.take_decision().unwrap()["tracking_handoff"]["reason"],
            "clearance_lost"
        );
        assert!(action.forward && action.strafe == 0);

        let mut timed = tracking_handoff_policy(20);
        tracking_handoff_step(&mut timed, 0.10, 0.55, Some([0.8, 0.2]));
        timed.take_decision();
        let action = tracking_handoff_step(&mut timed, 0.121, 0.55, Some([0.8, 0.2]));
        let event = timed.take_decision().unwrap()["tracking_handoff"].clone();
        assert_eq!(event["status"], "released");
        assert_eq!(event["reason"], "deadline");
        assert_eq!(event["max_ms"], 20);
        assert!(action.forward && action.strafe == 0);
        assert!(!action.attack && !action.fire_request);
    }

    #[test]
    fn weak_nearby_frame_continues_only_an_active_handoff() {
        let mut policy = tracking_handoff_policy(120);
        policy
            .config
            .tracking_handoff
            .as_mut()
            .unwrap()
            .continuation_floor = Some(0.16);
        tracking_handoff_step(&mut policy, 0.10, 0.55, Some([0.8, 0.2]));
        assert_eq!(
            policy.take_decision().unwrap()["tracking_handoff"]["status"],
            "started"
        );
        let weak_step = |policy: &mut TacticalPolicy, now, clearance| {
            policy.update_with_cover(
                now,
                16.0 / 9.0,
                2.0 / 3.0,
                detection(0.556, 0.5, 0.01, 0.204),
                0.25,
                0.01276,
                0.01276,
                Some([clearance, 0.2]),
            )
        };
        let continued = weak_step(&mut policy, 0.118, 0.8);
        assert!(!continued.forward && continued.strafe == -1 && continued.x != 0);
        assert!(!continued.attack && !continued.fire_request);
        assert_eq!(policy.detector_continuation_frames(), 1);

        let blocked = weak_step(&mut policy, 0.129, 0.4);
        assert!(blocked.forward && blocked.strafe == 0);
        assert_eq!(
            policy.take_decision().unwrap()["tracking_handoff"]["reason"],
            "clearance_lost"
        );
        weak_step(&mut policy, 0.14, 0.8);
        assert!(!policy.detector_accepted());
        assert_eq!(policy.detector_continuation_frames(), 2);
    }

    #[test]
    fn handoff_continuation_rejects_unrelated_or_stale_weak_observations() {
        for (time, x) in [(0.12, 0.70), (0.161, 0.55)] {
            let mut policy = tracking_handoff_policy(120);
            policy
                .config
                .tracking_handoff
                .as_mut()
                .unwrap()
                .continuation_floor = Some(0.16);
            tracking_handoff_step(&mut policy, 0.10, 0.55, Some([0.8, 0.2]));
            policy.take_decision();
            policy.update_with_cover(
                time,
                16.0 / 9.0,
                2.0 / 3.0,
                detection(x, 0.5, 0.01, 0.22),
                0.25,
                0.01276,
                0.01276,
                Some([0.8, 0.2]),
            );
            assert_eq!(
                policy.take_decision().unwrap()["tracking_handoff"]["reason"],
                "visibility_lost"
            );
            assert_eq!(policy.detector_continuation_frames(), 0);
        }
    }

    #[test]
    fn movement_pulse_config_is_strict_and_roundtrips() {
        let zero_weights = vec![vec![0.0; 8]; 4];
        let random = json!({"mode": "random", "seconds": 0.5});
        let forward = json!({"mode": "forward", "seconds": 0.5, "probability": 0.6});
        let learned = json!({
            "mode": "learned", "seconds": 0.5,
            "weights": [[1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0],
                        [0.0,0.0,-1.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]],
            "minimum_gain": 0.04
        });
        let opening_forced = json!({
            "mode": "opening", "seconds": 0.45, "choice": {"action": 2}
        });
        let opening_learned = json!({
            "mode": "opening", "seconds": 0.45,
            "choice": {"values": [[0.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]], "minimum_gain": 0.05}
        });
        let opening_passage = json!({
            "mode": "opening", "seconds": 0.45, "choice": "passage", "stop_on_contact": true
        });
        let opening_passage_fixed = json!({
            "mode": "opening", "seconds": 0.45, "choice": "passage"
        });
        let contact_forced = json!({
            "mode": "contact", "seconds": 0.32, "choice": {"action": 1}
        });
        let contact_learned = json!({
            "mode": "contact", "seconds": 0.32,
            "choice": {"weights": zero_weights, "minimum_gain": 0.03}
        });
        for pulse in [
            random,
            forward,
            learned,
            opening_forced,
            opening_learned,
            opening_passage,
            opening_passage_fixed,
            contact_forced,
            contact_learned,
        ] {
            let mut value = movement_pulse_base();
            value["movement_pulse"] = pulse.clone();
            let config = TacticalConfig::from_json(&value).unwrap();
            assert_eq!(config.json(), value);
        }

        let mut contact_with_settle = movement_pulse_base();
        contact_with_settle["tracking_settle_deg"] = json!(3.0);
        contact_with_settle["movement_pulse"] =
            json!({"mode": "contact", "seconds": 0.32, "choice": {"action": 1}});
        assert!(TacticalConfig::from_json(&contact_with_settle).is_err());
        let mut legacy_with_settle = contact_with_settle;
        legacy_with_settle["movement_pulse"] = json!({"mode": "random", "seconds": 0.5});
        assert!(TacticalConfig::from_json(&legacy_with_settle).is_ok());

        let mut invalid = movement_pulse_base();
        for pulse in [
            json!({"mode": "random", "seconds": 0.0}),
            json!({"mode": "random", "seconds": 2.1}),
            json!({"mode": "random", "seconds": 0.5, "extra": true}),
            json!({"mode": "forward", "seconds": 0.5}),
            json!({"mode": "forward", "seconds": 0.5, "probability": -0.01}),
            json!({"mode": "forward", "seconds": 0.5, "probability": 1.01}),
            json!({"mode": "forward", "seconds": 0.5, "probability": 0.5, "extra": true}),
            json!({"mode": "learned", "seconds": 0.5, "weights": [[0,0,0]], "minimum_gain": 0.1}),
            json!({"mode": "learned", "seconds": 0.5, "weights": [[0,0,0,0,0,0,0,0]], "minimum_gain": 0.1}),
            json!({"mode": "learned", "seconds": 0.5,
                  "weights": [[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],
                              [0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0]],
                  "minimum_gain": -0.1}),
            json!({"mode": "opening", "seconds": 0.45, "choice": {"action": 0}}),
            json!({"mode": "opening", "seconds": 0.45, "choice": "passage", "stop_on_contact": 1}),
            json!({"mode": "opening", "seconds": 0.45, "choice": {"action": 1}, "stop_on_contact": true}),
            json!({"mode": "random", "seconds": 0.5, "stop_on_contact": true}),
            json!({"mode": "opening", "seconds": 0.71, "choice": {"action": 1}}),
            json!({"mode": "opening", "seconds": 0.45, "choice": {"action": 1}, "extra": 1}),
            json!({"mode": "opening", "seconds": 0.45, "choice": {"values": [[0,0,0],[0,0,0],[0,0,0]], "minimum_gain": -1}}),
            json!({"mode": "contact", "seconds": 0.08, "choice": {"action": 1}}),
            json!({"mode": "contact", "seconds": 0.32, "choice": {"action": 4}}),
            json!({"mode": "contact", "seconds": 0.32, "choice": {"weights": vec![vec![0; 8]; 4], "minimum_gain": -0.1}}),
            json!({"mode": "other", "seconds": 0.5}),
        ] {
            invalid["movement_pulse"] = pulse;
            assert!(TacticalConfig::from_json(&invalid).is_err());
        }
    }

    #[test]
    fn opening_movement_pulse_is_one_shot_expires_and_never_fires() {
        let mut config = movement_pulse_base();
        config["choices"] = json!([null, null, null, null, null, null, 3]);
        config["movement_pulse"] = json!({
            "mode": "opening", "seconds": 0.45, "choice": {"action": 1}
        });
        let mut policy = TacticalPolicy::new(TacticalConfig::from_json(&config).unwrap());
        let hidden = detection(0.0, 0.0, 0.0, 0.0);
        let start = policy.update_with_cover(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            hidden,
            0.25,
            0.01276,
            0.01276,
            Some([0.8, 0.2]),
        );
        let started = policy.take_decision().unwrap()["movement_pulse"].clone();
        assert_eq!(started["mode"], "opening");
        assert_eq!(started["status"], "started");
        assert_eq!(started["action"], 1);
        assert_eq!(started["ordinary_action"], 3);
        assert_eq!(started["applied"], true);
        assert_eq!(started["seconds"], 0.45);
        assert!(!start.forward && start.strafe == -1);
        assert!(!start.attack && !start.fire_request);

        let active = policy.update_with_cover(
            0.20,
            16.0 / 9.0,
            2.0 / 3.0,
            hidden,
            0.25,
            0.01276,
            0.01276,
            Some([0.8, 0.2]),
        );
        assert!(!active.forward && active.strafe == -1);
        assert!(policy.take_decision().is_none());
        assert!(!active.attack && !active.fire_request);

        let ended = policy.update_with_cover(
            0.45,
            16.0 / 9.0,
            2.0 / 3.0,
            hidden,
            0.25,
            0.01276,
            0.01276,
            Some([0.8, 0.2]),
        );
        let ended_event = policy.take_decision().unwrap()["movement_pulse"].clone();
        assert_eq!(ended_event["status"], "ended");
        assert_eq!(ended_event["action"], 1);
        assert_eq!(ended_event["ordinary_action"], 3);
        assert_eq!(ended_event["remaining_seconds"], 0.0);
        assert!(!ended.forward && ended.strafe == 0);
        assert!(!ended.attack && !ended.fire_request);

        let ordinary = policy.update_with_cover(
            0.46,
            16.0 / 9.0,
            2.0 / 3.0,
            hidden,
            0.25,
            0.01276,
            0.01276,
            Some([0.8, 0.2]),
        );
        assert!(!ordinary.forward && ordinary.strafe == 0);
        assert!(policy.take_decision().is_none());
    }

    #[test]
    fn opening_movement_pulse_changes_only_movement_and_learned_choice_falls_back() {
        let mut left_config = movement_pulse_base();
        left_config["choices"] = json!([null, null, null, null, null, null, 3]);
        left_config["movement_pulse"] = json!({
            "mode": "opening", "seconds": 0.4, "choice": {"action": 1}
        });
        let mut right_config = left_config.clone();
        right_config["movement_pulse"]["choice"]["action"] = json!(2);
        let mut left = TacticalPolicy::new(TacticalConfig::from_json(&left_config).unwrap());
        let mut right = TacticalPolicy::new(TacticalConfig::from_json(&right_config).unwrap());
        let hidden = detection(0.0, 0.0, 0.0, 0.0);
        let left_action = left.update_with_cover(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            hidden,
            0.25,
            0.01276,
            0.01276,
            Some([0.8, 0.2]),
        );
        let right_action = right.update_with_cover(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            hidden,
            0.25,
            0.01276,
            0.01276,
            Some([0.8, 0.2]),
        );
        assert_eq!(
            (left_action.x, left_action.y),
            (right_action.x, right_action.y)
        );
        assert!(!left_action.forward && left_action.strafe == -1);
        assert!(!right_action.forward && right_action.strafe == 1);
        assert!(!left_action.attack && !left_action.fire_request);
        assert!(!right_action.attack && !right_action.fire_request);
        left.take_decision();
        right.take_decision();
        let left_next = left.update(0.2, 16.0 / 9.0, 2.0 / 3.0, hidden, 0.25, 0.01276, 0.01276);
        let right_next = right.update(0.2, 16.0 / 9.0, 2.0 / 3.0, hidden, 0.25, 0.01276, 0.01276);
        assert_eq!((left_next.x, left_next.y), (right_next.x, right_next.y));

        let mut learned_config = movement_pulse_base();
        learned_config["choices"] = json!([null, null, null, null, null, null, 2]);
        learned_config["movement_pulse"] = json!({
            "mode": "opening", "seconds": 0.4,
            "choice": {"values": [[0,0,0],[0,0,0],[0,0,0]], "minimum_gain": 0.0}
        });
        let mut learned = TacticalPolicy::new(TacticalConfig::from_json(&learned_config).unwrap());
        let ordinary = learned.update_with_cover(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            hidden,
            0.25,
            0.01276,
            0.01276,
            Some([0.8, 0.2]),
        );
        let event = learned.take_decision().unwrap()["movement_pulse"].clone();
        assert_eq!(event["status"], "skipped");
        assert_eq!(event["applied"], false);
        assert_eq!(event["ordinary_action"], 2);
        assert!(!ordinary.forward && ordinary.strafe == 1);
    }

    #[test]
    fn opening_movement_pulse_skips_a_visible_start() {
        let mut config = movement_pulse_base();
        config["choices"] = json!([null, null, null, null, null, null, 2]);
        config["movement_pulse"] = json!({
            "mode": "opening", "seconds": 0.4, "choice": {"action": 1}
        });
        let mut policy = TacticalPolicy::new(TacticalConfig::from_json(&config).unwrap());
        let visible = detection(0.4, 0.5, 0.1, 0.9);
        let action = policy.update_with_cover(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            visible,
            0.25,
            0.01276,
            0.01276,
            Some([0.8, 0.2]),
        );
        let event = policy.take_decision().unwrap()["movement_pulse"].clone();
        assert_eq!(event["status"], "skipped");
        assert_eq!(event["applied"], false);
        assert_eq!(event["ordinary_action"], 3);
        assert!(!action.attack && !action.fire_request);
    }

    #[test]
    fn opening_passage_waits_for_contact_when_fixed_and_stops_on_direct_contact_when_enabled() {
        let mut contact_config = movement_pulse_base();
        contact_config["choices"] = json!([null, null, null, null, null, null, 1]);
        contact_config["movement_pulse"] = json!({
            "mode": "opening", "seconds": 0.45, "choice": "passage", "stop_on_contact": true
        });
        let mut fixed_config = contact_config.clone();
        fixed_config["movement_pulse"] = json!({
            "mode": "opening", "seconds": 0.45, "choice": "passage"
        });
        let mut ordinary_config = movement_pulse_base();
        ordinary_config["choices"] = json!([null, null, null, null, null, null, 1]);

        let mut contact = TacticalPolicy::new(TacticalConfig::from_json(&contact_config).unwrap());
        let mut fixed = TacticalPolicy::new(TacticalConfig::from_json(&fixed_config).unwrap());
        let mut ordinary =
            TacticalPolicy::new(TacticalConfig::from_json(&ordinary_config).unwrap());
        let hidden = detection(0.0, 0.0, 0.0, 0.0);
        let visible = detection(0.52, 0.48, 0.12, 0.95);
        for policy in [&mut contact, &mut fixed, &mut ordinary] {
            let start = policy.update_with_cover(
                0.0,
                16.0 / 9.0,
                2.0 / 3.0,
                hidden,
                0.25,
                0.01276,
                0.01276,
                Some([0.8, 0.2]),
            );
            assert!(!start.forward && start.strafe == -1);
            policy.take_decision();
        }

        let stopped = contact.update_with_cover(
            0.20,
            16.0 / 9.0,
            2.0 / 3.0,
            visible,
            0.25,
            0.01276,
            0.01276,
            Some([0.8, 0.2]),
        );
        let contact_event = contact.take_decision().unwrap()["movement_pulse"].clone();
        assert_eq!(contact_event["status"], "ended");
        assert_eq!(contact_event["end_reason"], "contact");
        assert_eq!(contact_event["remaining_seconds"], 0.0);
        assert!(!stopped.attack && !stopped.fire_request);

        let still_pulsing = fixed.update_with_cover(
            0.20,
            16.0 / 9.0,
            2.0 / 3.0,
            visible,
            0.25,
            0.01276,
            0.01276,
            Some([0.8, 0.2]),
        );
        let fixed_event = fixed.take_decision().unwrap();
        assert_ne!(fixed_event["movement_pulse"]["status"], "ended");
        assert!(!still_pulsing.attack && !still_pulsing.fire_request);
        fixed.update_with_cover(
            0.45,
            16.0 / 9.0,
            2.0 / 3.0,
            visible,
            0.25,
            0.01276,
            0.01276,
            Some([0.8, 0.2]),
        );
        let deadline_event = fixed.take_decision().unwrap()["movement_pulse"].clone();
        assert_eq!(deadline_event["status"], "ended");
        assert_eq!(deadline_event["end_reason"], "deadline");
        assert_eq!(deadline_event["remaining_seconds"], 0.0);

        let ordinary_action = ordinary.update_with_cover(
            0.20,
            16.0 / 9.0,
            2.0 / 3.0,
            visible,
            0.25,
            0.01276,
            0.01276,
            Some([0.8, 0.2]),
        );
        assert_eq!(
            (stopped.x, stopped.y),
            (ordinary_action.x, ordinary_action.y)
        );
        assert_eq!(stopped.strafe, ordinary_action.strafe);
        assert_eq!(stopped.forward, ordinary_action.forward);
    }

    #[test]
    fn opening_passage_requires_asymmetric_cover_and_matching_ordinary_side() {
        let mut config = movement_pulse_base();
        config["choices"] = json!([null, null, null, null, null, null, 2]);
        config["movement_pulse"] = json!({
            "mode": "opening", "seconds": 0.4, "choice": "passage"
        });
        let mut mismatch = TacticalPolicy::new(TacticalConfig::from_json(&config).unwrap());
        let hidden = detection(0.0, 0.0, 0.0, 0.0);
        let action = mismatch.update_with_cover(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            hidden,
            0.25,
            0.01276,
            0.01276,
            Some([0.8, 0.2]),
        );
        let event = mismatch.take_decision().unwrap()["movement_pulse"].clone();
        assert_eq!(event["status"], "skipped");
        assert_eq!(event["ordinary_action"], 2);
        assert!(action.strafe == 1 && !action.forward);

        let mut symmetric_config = config;
        symmetric_config["choices"][6] = json!(1);
        let mut symmetric =
            TacticalPolicy::new(TacticalConfig::from_json(&symmetric_config).unwrap());
        let action = symmetric.update_with_cover(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            hidden,
            0.25,
            0.01276,
            0.01276,
            Some([0.6, 0.6]),
        );
        let event = symmetric.take_decision().unwrap()["movement_pulse"].clone();
        assert_eq!(event["status"], "skipped");
        assert_eq!(event["ordinary_action"], 1);
        assert!(!action.forward && action.strafe == -1);
    }

    #[test]
    fn movement_pulse_forward_control_respects_probability_gates_and_aim() {
        let mut baseline_config = movement_pulse_base();
        baseline_config["choices"] = json!([1, null, null, null, null, null, null]);
        let mut forward_zero_config = baseline_config.clone();
        forward_zero_config["movement_pulse"] =
            json!({"mode": "forward", "seconds": 0.5, "probability": 0.0});
        let mut forward_one_config = baseline_config.clone();
        forward_one_config["movement_pulse"] =
            json!({"mode": "forward", "seconds": 0.5, "probability": 1.0});

        let visible = detection(0.30, 0.5, 0.06, 0.9);
        let mut baseline =
            TacticalPolicy::new(TacticalConfig::from_json(&baseline_config).unwrap());
        let ordinary = baseline.update(0.0, 16.0 / 9.0, 2.0 / 3.0, visible, 0.25, 0.01276, 0.01276);
        let mut zero =
            TacticalPolicy::new(TacticalConfig::from_json(&forward_zero_config).unwrap());
        let unchanged = zero.update(0.0, 16.0 / 9.0, 2.0 / 3.0, visible, 0.25, 0.01276, 0.01276);
        let zero_event = zero.take_decision().unwrap()["movement_pulse"].clone();
        assert!(!ordinary.forward && ordinary.strafe != 0);
        assert_eq!(zero_event["mode"], "forward");
        assert_eq!(zero_event["eligible"], true);
        assert_eq!(zero_event["probability"], 0.0);
        assert_eq!(zero_event["values"], Value::Null);
        assert_eq!(zero_event["applied"], false);
        assert_eq!(zero_event["action"], zero_event["ordinary_action"]);
        assert_eq!(
            (unchanged.forward, unchanged.strafe),
            (ordinary.forward, ordinary.strafe)
        );
        assert_eq!((unchanged.x, unchanged.y), (ordinary.x, ordinary.y));
        assert!(!unchanged.attack && !unchanged.fire_request);

        let mut one = TacticalPolicy::new(TacticalConfig::from_json(&forward_one_config).unwrap());
        let overridden = one.update(0.0, 16.0 / 9.0, 2.0 / 3.0, visible, 0.25, 0.01276, 0.01276);
        let one_event = one.take_decision().unwrap()["movement_pulse"].clone();
        assert_eq!(one_event["eligible"], true);
        assert_eq!(one_event["probability"], 1.0);
        assert_eq!(one_event["applied"], true);
        assert_eq!(one_event["action"], 0);
        assert_eq!(one_event["ordinary_action"], 1);
        assert!(overridden.forward && overridden.strafe == 0);
        assert_eq!((overridden.x, overridden.y), (ordinary.x, ordinary.y));
        assert!(!overridden.attack && !overridden.fire_request);

        let mut gated_config = movement_pulse_base();
        gated_config["movement_pulse"] =
            json!({"mode": "forward", "seconds": 0.5, "probability": 1.0});
        let mut gated = TacticalPolicy::new(TacticalConfig::from_json(&gated_config).unwrap());
        let hidden = gated.update(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.0, 0.0, 0.0, 0.0),
            0.25,
            0.01276,
            0.01276,
        );
        let gate_event = gated.take_decision().unwrap()["movement_pulse"].clone();
        assert_eq!(gate_event["eligible"], false);
        assert_eq!(gate_event["applied"], false);
        assert_eq!(gate_event["action"], gate_event["ordinary_action"]);
        assert_eq!(gate_event["values"], Value::Null);
        assert!(!hidden.attack && !hidden.fire_request);

        let mut recent = TacticalPolicy::new(TacticalConfig::from_json(&gated_config).unwrap());
        recent.update(0.0, 16.0 / 9.0, 2.0 / 3.0, visible, 0.25, 0.01276, 0.01276);
        recent.take_decision();
        let lost = recent.update(
            0.5,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.0, 0.0, 0.0, 0.0),
            0.25,
            0.01276,
            0.01276,
        );
        let recent_event = recent.take_decision().unwrap()["movement_pulse"].clone();
        assert_eq!(recent_event["eligible"], true);
        assert_eq!(recent_event["applied"], true);
        assert!(lost.forward && lost.strafe == 0);
        assert!(!lost.attack && !lost.fire_request);

        let mut cover = TacticalPolicy::new(TacticalConfig::from_json(&gated_config).unwrap());
        let covered = cover.update_with_cover(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.0, 0.0, 0.0, 0.0),
            0.25,
            0.01276,
            0.01276,
            Some([0.8, 0.2]),
        );
        let cover_event = cover.take_decision().unwrap()["movement_pulse"].clone();
        assert_eq!(cover_event["eligible"], true);
        assert_eq!(cover_event["applied"], true);
        assert!(covered.forward && covered.strafe == 0);
        assert!(!covered.attack && !covered.fire_request);
    }

    #[test]
    fn contact_movement_pulse_waits_for_three_direct_frames_and_expires() {
        let mut control_config = movement_pulse_base();
        control_config["choices"] = json!([null, null, null, null, null, null, 3]);
        let mut pulse_config = control_config.clone();
        pulse_config["movement_pulse"] = json!({
            "mode": "contact", "seconds": 0.32, "choice": {"action": 1}
        });
        let mut control = TacticalPolicy::new(TacticalConfig::from_json(&control_config).unwrap());
        let mut pulse = TacticalPolicy::new(TacticalConfig::from_json(&pulse_config).unwrap());
        let visible = detection(0.30, 0.5, 0.06, 0.9);
        let cover = Some([0.8, 0.2]);
        for (index, time) in [0.0, 0.03, 0.06].into_iter().enumerate() {
            let ordinary = control.update_with_cover(
                time,
                16.0 / 9.0,
                2.0 / 3.0,
                visible,
                0.25,
                0.01276,
                0.01276,
                cover,
            );
            let acted = pulse.update_with_cover(
                time,
                16.0 / 9.0,
                2.0 / 3.0,
                visible,
                0.25,
                0.01276,
                0.01276,
                cover,
            );
            assert_eq!((acted.x, acted.y), (ordinary.x, ordinary.y));
            assert!(!acted.attack && !acted.fire_request);
            let event = pulse
                .take_decision()
                .and_then(|decision| decision.get("movement_pulse").cloned());
            if index < 2 {
                assert!(event.is_none());
                assert_eq!(
                    (acted.forward, acted.strafe),
                    (ordinary.forward, ordinary.strafe)
                );
            } else {
                let event = event.unwrap();
                assert_eq!(event["mode"], "contact");
                assert_eq!(event["status"], "started");
                assert_eq!(event["applied"], true);
                assert_eq!(event["action"], 1);
                assert!((event["seconds"].as_f64().unwrap() - 0.32).abs() < 1e-6);
                assert!(!acted.forward && acted.strafe == -1);
            }
            control.take_decision();
        }
        let before_deadline = pulse.update_with_cover(
            0.37,
            16.0 / 9.0,
            2.0 / 3.0,
            visible,
            0.25,
            0.01276,
            0.01276,
            cover,
        );
        assert!(!before_deadline.forward && before_deadline.strafe == -1);
        pulse.take_decision();
        let ordinary_after_deadline = control.update_with_cover(
            0.38,
            16.0 / 9.0,
            2.0 / 3.0,
            visible,
            0.25,
            0.01276,
            0.01276,
            cover,
        );
        let after_deadline = pulse.update_with_cover(
            0.38,
            16.0 / 9.0,
            2.0 / 3.0,
            visible,
            0.25,
            0.01276,
            0.01276,
            cover,
        );
        let end = pulse.take_decision().unwrap()["movement_pulse"].clone();
        assert_eq!(end["status"], "ended");
        assert_eq!(end["applied"], true);
        assert_eq!(end["action"], 1);
        assert_eq!(
            end["ordinary_action"],
            movement_action_id(
                ordinary_after_deadline.forward,
                ordinary_after_deadline.strafe
            )
        );
        assert_eq!(
            (after_deadline.forward, after_deadline.strafe),
            (
                ordinary_after_deadline.forward,
                ordinary_after_deadline.strafe
            )
        );
        assert!(!after_deadline.attack && !after_deadline.fire_request);
    }

    #[test]
    fn contact_visibility_choice_is_strict_and_round_trips() {
        let mut value = movement_pulse_base();
        value["movement_pulse"] = json!({
            "mode": "contact", "seconds": 0.32,
            "choice": {"visibility": {"minimum_clearance": 0.5, "minimum_margin": 0.05}}
        });
        let config = TacticalConfig::from_json(&value).unwrap();
        assert!(config.requires_visibility_head());
        assert_eq!(config.json(), value);
        assert_eq!(
            select_visibility_side(Some([0.5, 0.5]), Some([0.7, 0.6]), 0.5, 0.05),
            Some(1)
        );
        assert_eq!(
            select_visibility_side(Some([0.5, 0.5]), Some([0.7, 0.66]), 0.5, 0.05),
            None
        );
        assert_eq!(
            select_visibility_side(Some([0.4, 0.8]), Some([0.2, 0.9]), 0.5, 0.05),
            None
        );
        assert_eq!(
            select_visibility_side(Some([f32::NAN, 0.8]), Some([0.2, 0.9]), 0.5, 0.05),
            None
        );
        assert_eq!(
            select_visibility_side(Some([0.8, 0.8]), Some([0.2, f32::INFINITY]), 0.5, 0.05),
            None
        );

        for choice in [
            json!({"visibility": {"minimum_clearance": 0.5}}),
            json!({"visibility": {"minimum_clearance": 0.5, "minimum_margin": 0.0}}),
            json!({"visibility": {"minimum_clearance": 1.1, "minimum_margin": 0.05}}),
            json!({"visibility": {"minimum_clearance": "0.5", "minimum_margin": 0.05}}),
            json!({"visibility": {"minimum_clearance": 0.5, "minimum_margin": 0.05, "extra": true}}),
        ] {
            value["movement_pulse"]["choice"] = choice;
            assert!(TacticalConfig::from_json(&value).is_err());
        }
    }

    #[test]
    fn contact_visibility_uses_third_direct_frame_scores_and_never_fires() {
        let mut value = movement_pulse_base();
        value["choices"] = json!([1, 1, 1, 1, 1, 1, 1]);
        value["movement_pulse"] = json!({
            "mode": "contact", "seconds": 0.32,
            "choice": {"visibility": {"minimum_clearance": 0.5, "minimum_margin": 0.05}}
        });
        let mut policy = TacticalPolicy::new(TacticalConfig::from_json(&value).unwrap());
        value.as_object_mut().unwrap().remove("movement_pulse");
        let mut ordinary = TacticalPolicy::new(TacticalConfig::from_json(&value).unwrap());
        let visible = detection(0.30, 0.5, 0.06, 0.9);
        for (frame, time) in [0.0, 0.03].into_iter().enumerate() {
            policy.set_visibility_scores(Some([0.1, 0.9]));
            let action = policy.update_with_cover(
                time,
                16.0 / 9.0,
                2.0 / 3.0,
                visible,
                0.25,
                0.01276,
                0.01276,
                Some([0.8, 0.8]),
            );
            assert_eq!(policy.contact_direct_frames, (frame + 1) as u8);
            assert!(!action.attack && !action.fire_request);
            policy.take_decision();
            ordinary.update_with_cover(
                time,
                16.0 / 9.0,
                2.0 / 3.0,
                visible,
                0.25,
                0.01276,
                0.01276,
                Some([0.8, 0.8]),
            );
        }
        policy.set_visibility_scores(Some([0.2, 0.8]));
        let action = policy.update_with_cover(
            0.06,
            16.0 / 9.0,
            2.0 / 3.0,
            visible,
            0.25,
            0.01276,
            0.01276,
            Some([0.875, 0.6875]),
        );
        let baseline = ordinary.update_with_cover(
            0.06,
            16.0 / 9.0,
            2.0 / 3.0,
            visible,
            0.25,
            0.01276,
            0.01276,
            Some([0.875, 0.6875]),
        );
        let event = policy.take_decision().unwrap()["movement_pulse"].clone();
        assert_eq!(event["status"], "started");
        assert_eq!(event["ordinary_action"], 1);
        assert_eq!(event["action"], 2);
        assert_eq!(event["visibility_scores"], json!([0.2f32, 0.8f32]));
        assert_eq!(event["cover_scores"], json!([0.875, 0.6875]));
        assert_eq!(event["minimum_clearance"], 0.5);
        assert_eq!(event["minimum_margin"], 0.05);
        assert!(event["reason"].as_str().unwrap().contains("видимости"));
        assert!(!action.forward && action.strafe == 1);
        assert_eq!((action.x, action.y), (baseline.x, baseline.y));
        assert!(!action.attack && !action.fire_request);

        let hidden = policy.update_with_cover(
            0.08,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.0, 0.0, 0.0, 0.0),
            0.25,
            0.01276,
            0.01276,
            Some([0.8, 0.8]),
        );
        assert!(!hidden.attack && !hidden.fire_request);
    }

    #[test]
    fn contact_visibility_suppresses_small_leads_bad_cover_and_hidden_or_grace_frames() {
        let mut value = movement_pulse_base();
        value["choices"] = json!([1, 1, 1, 1, 1, 1, 1]);
        value["movement_pulse"] = json!({
            "mode": "contact", "seconds": 0.32,
            "choice": {"visibility": {"minimum_clearance": 0.5, "minimum_margin": 0.05}}
        });
        let visible = detection(0.30, 0.5, 0.06, 0.9);

        let mut stale = TacticalPolicy::new(TacticalConfig::from_json(&value).unwrap());
        stale.set_visibility_scores(Some([0.1, 0.9]));
        stale.update_with_cover(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            visible,
            0.25,
            0.01276,
            0.01276,
            Some([0.8, 0.8]),
        );
        stale.take_decision();
        for time in [0.03, 0.06] {
            stale.set_visibility_scores(None);
            let action = stale.update_with_cover(
                time,
                16.0 / 9.0,
                2.0 / 3.0,
                visible,
                0.25,
                0.01276,
                0.01276,
                Some([0.8, 0.8]),
            );
            assert!(!action.attack && !action.fire_request);
        }
        let stale_event = stale.take_decision().unwrap()["movement_pulse"].clone();
        assert_eq!(stale_event["applied"], false);
        assert_eq!(stale_event["visibility_scores"], Value::Null);
        assert_eq!(stale_event["action"], stale_event["ordinary_action"]);

        for cover in [Some([0.4, 0.8]), Some([0.8, 0.8])] {
            let mut policy = TacticalPolicy::new(TacticalConfig::from_json(&value).unwrap());
            for (index, time) in [0.0, 0.03, 0.06].into_iter().enumerate() {
                policy.set_visibility_scores((index == 2).then_some([0.70, 0.66]));
                let action = policy.update_with_cover(
                    time,
                    16.0 / 9.0,
                    2.0 / 3.0,
                    visible,
                    0.25,
                    0.01276,
                    0.01276,
                    cover,
                );
                assert!(!action.attack && !action.fire_request);
                if index < 2 {
                    policy.take_decision();
                }
            }
            let event = policy.take_decision().unwrap()["movement_pulse"].clone();
            assert_eq!(event["applied"], false);
            assert_eq!(event["action"], event["ordinary_action"]);
        }

        for third_frame in [
            detection(0.0, 0.0, 0.0, 0.0),
            detection(0.30, 0.5, 0.06, 0.20),
        ] {
            let mut policy = TacticalPolicy::new(TacticalConfig::from_json(&value).unwrap());
            for (index, time) in [0.0, 0.03].into_iter().enumerate() {
                policy.set_visibility_scores(Some([0.1, 0.9]));
                let action = policy.update_with_cover(
                    time,
                    16.0 / 9.0,
                    2.0 / 3.0,
                    visible,
                    0.25,
                    0.01276,
                    0.01276,
                    Some([0.8, 0.8]),
                );
                assert_eq!(policy.contact_direct_frames, (index + 1) as u8);
                assert!(!action.attack && !action.fire_request);
                policy.take_decision();
            }
            policy.set_visibility_scores(None);
            let action = policy.update_with_cover(
                0.06,
                16.0 / 9.0,
                2.0 / 3.0,
                third_frame,
                0.25,
                0.01276,
                0.01276,
                Some([0.8, 0.8]),
            );
            assert_eq!(policy.contact_direct_frames, 0);
            assert!(!policy.contact_pulse_checked);
            assert!(!action.attack && !action.fire_request);
            assert!(
                policy
                    .take_decision()
                    .is_none_or(|decision| decision.get("movement_pulse").is_none())
            );
        }
    }

    #[test]
    fn contact_movement_pulse_does_not_count_provisional_detector_frames() {
        let mut config = movement_pulse_base();
        config["target_association"] = json!({
            "maximum_error_deg": 2.0, "weak_confidence": 0.2, "confirmation_frames": 3
        });
        config["movement_pulse"] = json!({
            "mode": "contact", "seconds": 0.32, "choice": {"action": 2}
        });
        let mut policy = TacticalPolicy::new(TacticalConfig::from_json(&config).unwrap());
        let visible = detection(0.5, 0.5, 0.06, 0.9);
        for index in 0..5 {
            policy.update_with_cover(
                index as f32 * 0.03,
                16.0 / 9.0,
                2.0 / 3.0,
                visible,
                0.25,
                0.01276,
                0.01276,
                Some([0.8, 0.2]),
            );
            let decision = policy.take_decision();
            let pulse = decision
                .as_ref()
                .and_then(|decision| decision.get("movement_pulse"));
            if index < 4 {
                assert!(
                    pulse.is_none(),
                    "provisional frames must not start contact pulse"
                );
            } else {
                assert_eq!(pulse.unwrap()["status"], "started");
                assert_eq!(pulse.unwrap()["applied"], true);
            }
        }
    }

    #[test]
    fn movement_pulse_holds_random_move_until_interval_and_preserves_mouse_and_no_fire() {
        let baseline_config = movement_pulse_base();
        let mut pulse_config = movement_pulse_base();
        pulse_config["movement_pulse"] = json!({"mode": "random", "seconds": 0.5});
        let mut baseline =
            TacticalPolicy::new(TacticalConfig::from_json(&baseline_config).unwrap());
        let mut pulse = TacticalPolicy::new(TacticalConfig::from_json(&pulse_config).unwrap());
        let hidden = detection(0.0, 0.0, 0.0, 0.0);
        let seen = detection(0.72, 0.62, 0.1, 0.9);

        let original = baseline.update(0.0, 16.0 / 9.0, 2.0 / 3.0, hidden, 0.25, 0.01276, 0.01276);
        let randomized = pulse.update(0.0, 16.0 / 9.0, 2.0 / 3.0, hidden, 0.25, 0.01276, 0.01276);
        let first = pulse.take_decision().unwrap();
        let first_pulse = first["movement_pulse"].clone();
        assert_eq!(first_pulse["mode"], "random");
        assert_eq!(first_pulse["applied"], true);
        assert!(first_pulse["values"].is_null());
        assert_eq!(
            first_pulse["action"],
            movement_action_id(randomized.forward, randomized.strafe)
        );
        assert!(!randomized.attack && !randomized.fire_request);
        assert_eq!(
            (randomized.x, randomized.y),
            (original.x, original.y),
            "the movement pulse must not change camera commands"
        );

        let hidden_step = pulse.update(0.20, 16.0 / 9.0, 2.0 / 3.0, seen, 0.25, 0.01276, 0.01276);
        assert_eq!(
            (hidden_step.forward, hidden_step.strafe),
            (randomized.forward, randomized.strafe)
        );
        let intermediate_decision = pulse.take_decision();
        assert!(intermediate_decision.is_none_or(|row| row.get("movement_pulse").is_none()));
        assert!(!hidden_step.attack && !hidden_step.fire_request);

        let next = pulse.update(0.50, 16.0 / 9.0, 2.0 / 3.0, seen, 0.25, 0.01276, 0.01276);
        let event = pulse.take_decision().unwrap()["movement_pulse"].clone();
        assert_eq!(event["seconds"], 0.5);
        assert_eq!(
            (next.forward, next.strafe),
            movement_id_action(event["action"].as_u64().unwrap() as u8)
        );
        assert!(!next.attack && !next.fire_request);
    }

    #[test]
    fn movement_pulse_features_encode_visual_memory_and_cover_in_stable_order() {
        let direct = movement_pulse_features(true, 0.0, 30.0, None, 0.15, -90.0, Some([0.8, 0.2]));
        assert_eq!(direct, [1.0, 1.0, 2.0 / 3.0, 0.5, 1.0, -0.5, 0.8, 0.2]);
        let recent = movement_pulse_features(
            false,
            0.4,
            30.0,
            Some(-60.0),
            0.6,
            270.0,
            Some([f32::NAN, 1.0]),
        );
        assert_eq!(recent, [1.0, 0.0, -1.0, 1.0, 0.5, 1.0, 0.0, 0.0]);
        let stale = movement_pulse_features(false, 1.2, 30.0, Some(-60.0), 0.6, 270.0, None);
        assert_eq!(stale, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn movement_pulse_learned_choice_uses_gain_and_preserves_diagonal_baseline() {
        let weights = [
            [0.0; 8],
            [0.0; 8],
            [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0; 8],
        ];
        let mut value = movement_pulse_base();
        value["choices"] = json!([1, null, null, null, null, null, null]);
        value["movement_pulse"] = json!({
            "mode": "learned", "seconds": 0.5, "weights": weights, "minimum_gain": 0.04
        });
        let mut policy = TacticalPolicy::new(TacticalConfig::from_json(&value).unwrap());
        let diagonal = policy.update(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.30, 0.5, 0.03, 0.9),
            0.25,
            0.01276,
            0.01276,
        );
        let event = policy.take_decision().unwrap()["movement_pulse"].clone();
        assert!(diagonal.forward && diagonal.strafe == -1);
        assert_eq!(event["ordinary_diagonal"], true);
        assert_eq!(event["applied"], false);
        assert_eq!(event["action"], 1);
        assert!(
            event["reason"]
                .as_str()
                .unwrap()
                .contains("сочетает шаг вперёд и вбок")
        );

        let mut policy = TacticalPolicy::new(TacticalConfig::from_json(&value).unwrap());
        let action = policy.update(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.30, 0.5, 0.06, 0.9),
            0.25,
            0.01276,
            0.01276,
        );
        let event = policy.take_decision().unwrap()["movement_pulse"].clone();
        assert!(!action.forward && action.strafe == 1);
        assert_eq!(event["ordinary_action"], 1);
        assert_eq!(event["action"], 2);
        assert_eq!(event["applied"], true);
        assert_eq!(event["values"].as_array().unwrap().len(), 4);
        assert!(event["reason"].as_str().unwrap().contains("видимой цели"));
        assert!(!action.attack && !action.fire_request);

        let mut policy = TacticalPolicy::new(TacticalConfig::from_json(&value).unwrap());
        let action = policy.update_with_cover(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.0, 0.0, 0.0, 0.0),
            0.25,
            0.01276,
            0.01276,
            Some([0.8, 0.2]),
        );
        let event = policy.take_decision().unwrap()["movement_pulse"].clone();
        assert_eq!(event["applied"], true);
        assert!(
            event["reason"]
                .as_str()
                .unwrap()
                .contains("свободного прохода")
        );
        assert!(!action.attack && !action.fire_request);
    }

    #[test]
    fn tracking_settle_config_is_optional_strict_and_roundtrips() {
        let legacy = json!({
            "explore": false, "seed": 1, "choices": [null,null,null,null,null,null,null]
        });
        assert_eq!(TacticalConfig::from_json(&legacy).unwrap().json(), legacy);
        let configured = json!({
            "explore": false, "seed": 1, "choices": [null,null,2,null,null,null,null],
            "tracking_settle_deg": 4.75
        });
        assert_eq!(
            TacticalConfig::from_json(&configured).unwrap().json(),
            configured
        );
        for invalid in [
            json!(0.0),
            json!(-1.0),
            json!(45.01),
            json!("4"),
            Value::Null,
        ] {
            let mut value = legacy.clone();
            value["tracking_settle_deg"] = invalid;
            assert!(TacticalConfig::from_json(&value).is_err());
        }
    }

    #[test]
    fn tracking_settle_starts_after_three_frames_keeps_aim_and_stops_at_hysteresis() {
        let config = TacticalConfig::from_json(&json!({
            "explore": false, "seed": 1, "choices": [null,null,2,null,null,null,null],
            "aim_mode": "direct", "tracking_settle_deg": 5.0
        }))
        .unwrap();
        let mut policy = TacticalPolicy::new(config);
        let step = |policy: &mut TacticalPolicy, t, detection| {
            policy.update(t, 16.0 / 9.0, 2.0 / 3.0, detection, 0.25, 0.01276, 0.01276)
        };
        let off_center = detection(0.75, 0.52, 0.10, 0.9);
        for t in [0.0, 0.01] {
            let action = step(&mut policy, t, off_center);
            assert_eq!(action.strafe, 1);
            assert!(!action.attack && !action.fire_request);
            policy.take_decision();
        }
        let held = step(&mut policy, 0.02, off_center);
        assert_eq!(held.strafe, 0);
        assert!(!held.forward && held.x != 0);
        assert!(!held.attack && !held.fire_request);
        let start = policy.take_decision().unwrap();
        assert_eq!(start["tracking_settle"]["status"], "started");
        assert!(start["tracking_settle"]["error_deg"].as_f64().unwrap() > 5.0);
        assert_eq!(start["aim_point"]["basis"], "screen_normalized");
        assert_eq!(start["forward"], false);
        assert_eq!(start["strafe"], 0);

        let centered = step(&mut policy, 0.03, detection(0.50, 0.52, 0.10, 0.9));
        assert_eq!(centered.strafe, 1);
        assert!(!centered.attack && !centered.fire_request);
        let end = policy.take_decision().unwrap();
        assert_eq!(end["tracking_settle"]["status"], "released");
        assert_eq!(end["tracking_settle"]["reason"], "within_hysteresis");
        assert_eq!(end["tracking_settle"]["elapsed_ms"], 10.0);
        assert!((end["tracking_settle"]["elapsed_s"].as_f64().unwrap() - 0.01).abs() < 1e-7);
        assert_eq!(end["aim_method"], "direct");
        assert_eq!(end["forward"], false);
        assert_eq!(end["strafe"], 1);
        assert!(end["reason"].as_str().unwrap().contains("шаг вправо"));
    }

    #[test]
    fn tracking_settle_brief_loss_does_not_repeat_and_long_loss_rearms() {
        let config = TacticalConfig::from_json(&json!({
            "explore": false, "seed": 1, "choices": [null,null,2,null,null,null,null],
            "tracking_settle_deg": 5.0
        }))
        .unwrap();
        let mut policy = TacticalPolicy::new(config);
        let step = |policy: &mut TacticalPolicy, t, detection| {
            policy.update(t, 16.0 / 9.0, 2.0 / 3.0, detection, 0.25, 0.01276, 0.01276)
        };
        let seen = detection(0.75, 0.52, 0.10, 0.9);
        let hidden = detection(0.50, 0.50, 0.0, 0.0);
        for t in [0.0, 0.01, 0.02] {
            step(&mut policy, t, seen);
        }
        assert_eq!(
            policy.take_decision().unwrap()["tracking_settle"]["status"],
            "started"
        );
        let lost = step(&mut policy, 0.03, hidden);
        assert_eq!(lost.strafe, 1);
        assert_eq!(
            policy.take_decision().unwrap()["tracking_settle"]["reason"],
            "visibility_lost"
        );
        for t in [0.04, 0.05, 0.06] {
            step(&mut policy, t, seen);
            assert!(policy.take_decision().is_none());
        }

        step(&mut policy, 0.07, hidden);
        policy.take_decision();
        step(&mut policy, 0.30, hidden);
        policy.take_decision();
        for t in [0.31, 0.32] {
            step(&mut policy, t, seen);
            policy.take_decision();
        }
        let rearmed = step(&mut policy, 0.33, seen);
        assert_eq!(rearmed.strafe, 0);
        assert!(!rearmed.attack && !rearmed.fire_request);
        let event = policy.take_decision().unwrap();
        assert_eq!(event["tracking_settle"]["status"], "started");
        assert_eq!(event["tracking_settle"]["reason"], "contact_settling");
    }

    #[test]
    fn tracking_settle_releases_after_180_ms_without_disabling_camera_or_fire_guard() {
        let config = TacticalConfig::from_json(&json!({
            "explore": false, "seed": 1, "choices": [null,null,2,null,null,null,null],
            "tracking_settle_deg": 5.0
        }))
        .unwrap();
        let mut policy = TacticalPolicy::new(config);
        let step = |policy: &mut TacticalPolicy, t| {
            policy.update(
                t,
                16.0 / 9.0,
                2.0 / 3.0,
                detection(0.75, 0.52, 0.10, 0.9),
                0.25,
                0.01276,
                0.01276,
            )
        };
        for t in [0.0, 0.01] {
            step(&mut policy, t);
            policy.take_decision();
        }
        let start = step(&mut policy, 0.02);
        assert_eq!(start.strafe, 0);
        assert!(start.x != 0);
        assert!(!start.attack && !start.fire_request);
        assert_eq!(
            policy.take_decision().unwrap()["tracking_settle"]["status"],
            "started"
        );

        let still_held = step(&mut policy, 0.10);
        assert_eq!(still_held.strafe, 0);
        assert!(policy.take_decision().is_none());
        let released = step(&mut policy, 0.20);
        assert_eq!(released.strafe, 1);
        assert!(!released.attack && !released.fire_request);
        let event = policy.take_decision().unwrap()["tracking_settle"].clone();
        assert_eq!(event["status"], "released");
        assert_eq!(event["reason"], "timeout");
        assert!((event["elapsed_s"].as_f64().unwrap() - 0.18).abs() < 1e-6);
    }

    #[test]
    fn validates_seven_rows_and_no_fire_choice_range() {
        let value = json!({
            "explore": true,
            "seed": 42,
            "choices": [null, 0, 1, 2, 3, null, 0]
        });
        let config = TacticalConfig::from_json(&value).unwrap();
        assert_eq!(config.json(), value);
        assert!(
            TacticalConfig::from_json(&json!({
                "explore": true, "seed": 42, "choices": [null, 0, 1]
            }))
            .is_err()
        );
        assert!(
            TacticalConfig::from_json(&json!({
                "explore": true, "seed": 42, "choices": [null, 0, 1, 2, 4, null, 0]
            }))
            .is_err()
        );
    }

    #[test]
    fn opening_exit_json_is_strict_and_roundtrips() {
        for opening in [
            json!({"action": 1}),
            json!({"values": [[0.1, 1.0, 0.0], [0.2, 0.0, 1.0], [0.0, 0.0, 0.0]], "minimum_gain": 0.05}),
        ] {
            let config_value = json!({"explore": false, "seed": 7, "choices": [null,null,null,null,null,null,null], "opening_exit": opening});
            let config = TacticalConfig::from_json(&config_value).unwrap();
            assert_eq!(config.json(), config_value);
        }
        for opening in [
            json!({"action": 0}),
            json!({"action": 1, "extra": true}),
            json!({"values": [[0,0,0],[0,0,0]], "minimum_gain": 0}),
            json!({"values": [[0,0,0],[0,0,0],[0,0,"bad"]], "minimum_gain": 0}),
            json!({"values": [[0,0,0],[0,0,0],[0,0,0]], "minimum_gain": 0, "extra": true}),
            json!({"values": [[0,0,0],[0,0,0],[0,0,0]], "minimum_gain": -0.1}),
        ] {
            assert!(TacticalConfig::from_json(&json!({"explore": false, "seed": 7, "choices": [null,null,null,null,null,null,null], "opening_exit": opening})).is_err());
        }
    }

    #[test]
    fn opening_exit_is_one_shot_and_learned_fallback_keeps_passage_choice() {
        let config = TacticalConfig::from_json(&json!({
            "explore": false, "seed": 7, "choices": [null,null,null,null,null,null,null],
            "opening_exit": {"values": [[0,0,0], [0,1,0], [0,0,0]], "minimum_gain": 10.0}
        }))
        .unwrap();
        let mut policy = TacticalPolicy::new(config);
        let update = |policy: &mut TacticalPolicy, now, cover| {
            policy.update_with_cover(
                now,
                16.0 / 9.0,
                2.0 / 3.0,
                detection(0.0, 0.0, 0.0, 0.0),
                0.25,
                0.01276,
                0.01276,
                cover,
            )
        };
        update(&mut policy, 0.0, Some([0.9, 0.1]));
        let first = policy.take_decision().unwrap();
        assert_eq!(first["action"], 1);
        assert_eq!(first["opening_exit"]["baseline_action"], 1);
        assert_eq!(first["opening_exit"]["action"], 2);
        assert_eq!(first["opening_exit"]["applied"], false);
        update(&mut policy, 1.0, Some([0.1, 0.9]));
        let later = policy.take_decision().unwrap();
        assert!(later.get("opening_exit").is_none());
        assert_eq!(later["action"], 2);
    }

    #[test]
    fn forced_opening_exit_overrides_the_passage_and_confirms_only_its_lateral_step() {
        let config = TacticalConfig::from_json(&json!({
            "explore": false, "seed": 7, "choices": [null,null,null,null,null,null,null],
            "cover_confirm_frames": 3, "opening_exit": {"action": 2}
        }))
        .unwrap();
        let mut policy = TacticalPolicy::new(config);
        policy.update_with_cover(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.0, 0.0, 0.0, 0.0),
            0.25,
            0.01276,
            0.01276,
            Some([0.9, 0.1]),
        );
        let decision = policy.take_decision().unwrap();
        assert_eq!(decision["action"], 2);
        assert_eq!(decision["opening_exit"]["source"], "forced");
        assert_eq!(decision["opening_exit"]["applied"], true);
        assert_eq!(decision["cover_used"], false);
        assert!(decision["reason"].as_str().unwrap().contains("шаг вправо"));
        policy.update_with_cover(
            0.01,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.5, 0.5, 0.09, 0.9),
            0.25,
            0.01276,
            0.01276,
            Some([0.9, 0.1]),
        );
        let confirmation = policy.take_decision().unwrap();
        assert_eq!(confirmation["cover_confirmation"]["status"], "awaiting");
    }

    #[test]
    fn opening_exit_skips_missing_first_scores_and_first_non_unseen_context() {
        let config = TacticalConfig::from_json(&json!({
            "explore": false, "seed": 7, "choices": [null,null,null,null,null,null,null],
            "opening_exit": {"action": 1}
        }))
        .unwrap();
        let mut no_scores = TacticalPolicy::new(config.clone());
        no_scores.update_with_cover(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.0, 0.0, 0.0, 0.0),
            0.25,
            0.01276,
            0.01276,
            None,
        );
        let first = no_scores.take_decision().unwrap();
        assert!(first["opening_exit"].is_null());
        no_scores.update_with_cover(
            1.0,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.0, 0.0, 0.0, 0.0),
            0.25,
            0.01276,
            0.01276,
            Some([0.9, 0.1]),
        );
        assert!(
            no_scores
                .take_decision()
                .unwrap()
                .get("opening_exit")
                .is_none()
        );

        let mut visible_first = TacticalPolicy::new(config);
        visible_first.update_with_cover(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.5, 0.5, 0.09, 0.9),
            0.25,
            0.01276,
            0.01276,
            Some([0.9, 0.1]),
        );
        let first = visible_first.take_decision().unwrap();
        assert_ne!(first["context"], 6);
        assert!(first["opening_exit"].is_null());
        visible_first.update_with_cover(
            1.0,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.0, 0.0, 0.0, 0.0),
            0.25,
            0.01276,
            0.01276,
            Some([0.9, 0.1]),
        );
        assert!(
            visible_first
                .take_decision()
                .unwrap()
                .get("opening_exit")
                .is_none()
        );
    }

    #[test]
    fn lateral_context_precedes_a_small_box_when_enabled() {
        let cfg = TacticalConfig::from_json(&json!({
            "explore": false, "seed": 3, "choices": [null,null,null,null,null,null,null],
            "lateral_first": true
        }))
        .unwrap();
        for (x, expected) in [
            (0.28, "visible_left"),
            (0.50, "visible_far"),
            (0.72, "visible_right"),
        ] {
            let mut policy = TacticalPolicy::new(cfg.clone());
            let action = policy.update(
                0.0,
                16.0 / 9.0,
                2.0 / 3.0,
                detection(x, 0.5, 0.012, 0.9),
                0.25,
                0.01276,
                0.01276,
            );
            assert!(!action.attack && !action.fire_request);
            assert_eq!(policy.take_decision().unwrap()["context_name"], expected);
        }
    }

    #[test]
    fn visible_aim_response_is_configurable_and_depends_on_elapsed_time() {
        let mut value = json!({
            "explore": false, "seed": 1, "choices": [null,null,null,null,null,null,null],
            "aim_mode": "direct", "aim_response_hz": 12.0
        });
        let config = TacticalConfig::from_json(&value).unwrap();
        assert_eq!(config.json(), value);
        let aspect = 16.0 / 9.0;
        let focal = 2.0 / 3.0;
        let mouse_step = 0.01276;
        for frame_ms in [10, 20] {
            let mut policy = TacticalPolicy::new(config.clone());
            policy.update(
                0.0,
                aspect,
                focal,
                detection(0.50, 0.52, 0.10, 0.9),
                0.25,
                mouse_step,
                mouse_step,
            );
            let decision = policy.take_decision().unwrap();
            assert_eq!(decision["aim_point"]["response_hz"], 12.0);
            let mut error: f32 = 15.0;
            for elapsed in (frame_ms..=100).step_by(frame_ms as usize) {
                let x = 0.5 + error.to_radians().tan() * focal / aspect;
                let action = policy.update(
                    elapsed as f32 / 1000.0,
                    aspect,
                    focal,
                    detection(x, 0.52, 0.10, 0.9),
                    0.25,
                    mouse_step,
                    mouse_step,
                );
                assert!(action.x > 0);
                assert!(!action.attack && !action.fire_request);
                error -= action.x as f32 * mouse_step;
            }
            assert!((error - 15.0 * (-1.2_f32).exp()).abs() < 0.04, "{error}");
        }
        for invalid in [json!(0.0), json!(101.0), json!("12"), Value::Null] {
            value["aim_response_hz"] = invalid;
            assert!(TacticalConfig::from_json(&value).is_err());
        }
    }

    #[test]
    fn chooses_a_clear_visible_passage_only_with_a_decisive_score_gap() {
        let cfg = TacticalConfig::from_json(&json!({
            "explore": false, "seed": 1, "choices": [null,null,null,null,null,null,null]
        }))
        .unwrap();
        let hidden = detection(0.5, 0.5, 0.0, 0.0);
        for (scores, expected) in [
            ([0.9, 0.2], -1),
            ([0.36, 0.88], 1),
            ([0.9, 0.8], 0),
            ([0.4, 0.02], 0),
        ] {
            let mut policy = TacticalPolicy::new(cfg.clone());
            let action = policy.update_with_cover(
                0.0,
                16.0 / 9.0,
                2.0 / 3.0,
                hidden,
                0.25,
                0.01276,
                0.01276,
                Some(scores),
            );
            assert_eq!(action.strafe, expected);
            assert!(!action.attack && !action.fire_request);
            assert_eq!(policy.take_decision().unwrap()["cover_used"], expected != 0);
        }
    }

    #[test]
    fn cover_peek_aims_at_a_glimpse_without_reversing_before_confirmation() {
        let mut value = json!({
            "explore": false, "seed": 1, "choices": [null,null,null,null,null,null,null],
            "cover_confirm_frames": 3, "aim_mode": "direct", "lateral_first": true
        });
        let config = TacticalConfig::from_json(&value).unwrap();
        assert_eq!(config.json(), value);
        for invalid in [json!(1), json!(13), json!(3.5), Value::Null] {
            value["cover_confirm_frames"] = invalid;
            assert!(TacticalConfig::from_json(&value).is_err());
        }
        let mut policy = TacticalPolicy::new(config);
        let hidden = detection(0.50, 0.50, 0.0, 0.0);
        let target = detection(0.27, 0.50, 0.10, 0.28);
        let step = |policy: &mut TacticalPolicy, t, bbox| {
            policy.update_with_cover(
                t,
                16.0 / 9.0,
                2.0 / 3.0,
                bbox,
                0.25,
                0.01276,
                0.01276,
                Some([0.98, 0.45]),
            )
        };
        assert_eq!(step(&mut policy, 0.0, hidden).strafe, -1);
        assert_eq!(policy.take_decision().unwrap()["cover_used"], true);
        let glimpse = step(&mut policy, 0.10, target);
        assert_eq!(glimpse.strafe, -1);
        assert!(glimpse.x < 0 && !glimpse.attack && !glimpse.fire_request);
        let decision = policy.take_decision().unwrap();
        assert_eq!(decision["cover_confirmation"]["status"], "awaiting");
        assert_eq!(decision["aim_point"]["basis"], "screen_normalized");
        assert!(decision["observation"]["last_bearing_deg"].is_null());

        assert_eq!(step(&mut policy, 0.11, hidden).strafe, -1);
        let lost = policy.take_decision().unwrap();
        assert_eq!(lost["cover_confirmation"]["status"], "unconfirmed");
        assert_eq!(lost["cover_confirmation"]["observed_frames"], 1);
        assert_eq!(lost["context_name"], "unseen");

        assert_eq!(step(&mut policy, 0.20, target).strafe, -1);
        policy.take_decision();
        assert_eq!(step(&mut policy, 0.20, target).strafe, -1);
        assert_eq!(step(&mut policy, 0.21, target).strafe, -1);
        let confirmed = step(&mut policy, 0.22, target);
        assert_eq!(confirmed.strafe, 1);
        assert!(!confirmed.attack && !confirmed.fire_request);
        let decision = policy.take_decision().unwrap();
        assert_eq!(decision["cover_confirmation"]["status"], "confirmed");
        assert_eq!(decision["cover_confirmation"]["observed_frames"], 3);
        assert_eq!(decision["context_name"], "visible_left");
    }

    #[test]
    fn cover_confirmation_releases_when_the_selected_step_expires() {
        let config = TacticalConfig::from_json(&json!({
            "explore": false, "seed": 1, "choices": [null,null,null,null,null,null,null],
            "cover_confirm_frames": 5
        }))
        .unwrap();
        let mut policy = TacticalPolicy::new(config);
        let hidden = detection(0.50, 0.50, 0.0, 0.0);
        let step = |policy: &mut TacticalPolicy, t, bbox, cover| {
            policy.update_with_cover(
                t,
                16.0 / 9.0,
                2.0 / 3.0,
                bbox,
                0.25,
                0.01276,
                0.01276,
                cover,
            )
        };
        assert_eq!(step(&mut policy, 0.0, hidden, Some([0.20, 0.9])).strafe, 1);
        policy.take_decision();
        let newly_seen = detection(0.70, 0.50, 0.10, 0.28);
        let expired = step(&mut policy, 0.72, newly_seen, None);
        assert_eq!(expired.strafe, 0);
        assert!(expired.x > 0);
        let decision = policy.take_decision().unwrap();
        assert_eq!(decision["cover_confirmation"]["status"], "expired");
        assert_eq!(decision["cover_confirmation"]["required_frames"], 5);
        assert!(decision["observation"]["last_bearing_deg"].is_null());
    }

    #[test]
    fn recent_target_recovery_holds_position_and_accounts_for_previous_mouse_commands() {
        let mut value = json!({
            "explore": false, "seed": 1, "choices": [null,null,null,null,null,null,null],
            "aim_mode": "direct", "recent_loss_recovery_ms": 350, "cover_confirm_frames": 3
        });
        let config = TacticalConfig::from_json(&value).unwrap();
        assert_eq!(config.json(), value);
        for invalid in [json!(119), json!(801), json!(350.5), Value::Null] {
            value["recent_loss_recovery_ms"] = invalid;
            assert!(TacticalConfig::from_json(&value).is_err());
        }

        let mut policy = TacticalPolicy::new(config);
        let aspect = 16.0 / 9.0;
        let focal = 2.0 / 3.0;
        let step = 0.01276;
        let update = |policy: &mut TacticalPolicy, t, bbox| {
            policy.update_with_cover(t, aspect, focal, bbox, 0.25, step, step, Some([0.94, 0.30]))
        };
        let target_bearing = 30.0_f32;
        let mut camera_yaw = 0.0_f32;
        for t in [0.0, 0.01, 0.02] {
            let x = 0.5 + (target_bearing - camera_yaw).to_radians().tan() * focal / aspect;
            camera_yaw += update(&mut policy, t, detection(x, 0.52, 0.10, 0.9)).x as f32 * step;
            policy.take_decision();
        }
        let hidden = detection(0.50, 0.50, 0.0, 0.0);
        for tick in 3..=30 {
            let action = update(&mut policy, tick as f32 * 0.01, hidden);
            assert!(
                !action.forward && action.strafe == 0 && !action.attack && !action.fire_request
            );
            camera_yaw += action.x as f32 * step;
            if tick == 3 {
                let decision = policy.take_decision().unwrap();
                assert_eq!(decision["target_recovery"]["status"], "started");
                assert_eq!(decision["aim_point"]["basis"], "last_observed_bearing");
                assert_eq!(decision["cover_used"], false);
            } else {
                assert!(policy.take_decision().is_none());
            }
        }
        assert!((camera_yaw - target_bearing).abs() < 0.3, "{camera_yaw}");
        let seen = detection(0.50, 0.52, 0.10, 0.9);
        update(&mut policy, 0.31, seen);
        let decision = policy.take_decision().unwrap();
        assert_eq!(decision["target_recovery"]["status"], "reacquired");
        assert_eq!(decision["aim_point"]["basis"], "screen_normalized");
    }

    #[test]
    fn recent_target_recovery_needs_three_observations_and_expires() {
        let config = TacticalConfig::from_json(&json!({
            "explore": false, "seed": 1, "choices": [null,null,null,null,null,null,null],
            "recent_loss_recovery_ms": 350
        }))
        .unwrap();
        let mut policy = TacticalPolicy::new(config);
        let hidden = detection(0.50, 0.50, 0.0, 0.0);
        let seen = detection(0.50, 0.52, 0.10, 0.9);
        let update = |policy: &mut TacticalPolicy, t, bbox| {
            policy.update(t, 16.0 / 9.0, 2.0 / 3.0, bbox, 0.25, 0.01276, 0.01276)
        };
        update(&mut policy, 0.0, seen);
        policy.take_decision();
        update(&mut policy, 0.01, hidden);
        assert!(policy.take_decision().is_none());
        for t in [0.02, 0.03, 0.04] {
            update(&mut policy, t, seen);
            policy.take_decision();
        }
        update(&mut policy, 0.05, hidden);
        assert_eq!(
            policy.take_decision().unwrap()["target_recovery"]["status"],
            "started"
        );
        update(&mut policy, 0.40, hidden);
        let decision = policy.take_decision().unwrap();
        assert_eq!(decision["target_recovery"]["status"], "expired");
        assert_eq!(decision["aim_point"]["basis"], "search_sector");
    }

    #[test]
    fn short_recovery_can_keep_the_last_move_until_the_brief_gap_ends() {
        let config = TacticalConfig::from_json(&json!({
            "explore": false, "seed": 1, "choices": [null,null,null,null,null,null,null],
            "recent_loss_recovery_ms": 350, "recovery_keep_motion": true
        }))
        .unwrap();
        let mut policy = TacticalPolicy::new(config);
        let hidden = detection(0.50, 0.50, 0.0, 0.0);
        let seen = detection(0.50, 0.52, 0.012, 0.9);
        let update = |policy: &mut TacticalPolicy, t, bbox| {
            policy.update(t, 16.0 / 9.0, 2.0 / 3.0, bbox, 0.25, 0.01276, 0.01276)
        };
        for t in [0.00, 0.01, 0.02] {
            assert!(update(&mut policy, t, seen).forward);
            policy.take_decision();
        }
        let short = update(&mut policy, 0.03, hidden);
        assert!(short.forward && !short.attack && !short.fire_request);
        let event = policy.take_decision().unwrap();
        assert_eq!(event["target_recovery"]["status"], "started");
        assert_eq!(event["recovery_continues_motion"], true);
        let longer = update(&mut policy, 0.15, hidden);
        assert!(!longer.forward && longer.strafe == 0);
        let stopped = policy.take_decision().unwrap();
        assert_eq!(stopped["recovery_continues_motion"], false);
        assert_eq!(stopped["aim_point"]["basis"], "last_observed_bearing");
    }

    #[test]
    fn weak_detector_candidate_continues_a_nearby_recent_box_only() {
        let value = json!({
            "explore": false, "seed": 1, "choices": [null,null,null,null,null,null,null],
            "detector_continuation_floor": 0.16
        });
        let config = TacticalConfig::from_json(&value).unwrap();
        assert_eq!(config.json(), value);
        let mut policy = TacticalPolicy::new(config);
        let candidate = |x, score| detection(x, 0.52, 0.04, score);
        let step = |policy: &mut TacticalPolicy, t, x, confidence| {
            policy
                .accept_detector_candidate(
                    t,
                    candidate(x, confidence),
                    0.25,
                    16.0 / 9.0,
                    2.0 / 3.0,
                    true,
                )
                .0
        };
        assert!(!step(&mut policy, 0.00, 0.5, 0.20));
        assert!(!policy.detector_accepted());
        assert!(!step(&mut policy, 0.01, 0.5, 0.30));
        assert!(policy.detector_accepted());
        assert!(step(&mut policy, 0.02, 0.52, 0.20));
        assert!(policy.detector_accepted());
        assert!(!step(&mut policy, 0.03, 0.60, 0.22));
        assert!(!policy.detector_accepted());
        assert!(!step(&mut policy, 0.04, 0.52, 0.22));
        assert!(!policy.detector_accepted());
        assert!(!step(&mut policy, 0.05, 0.5, 0.30));
        assert!(step(&mut policy, 0.10, 0.50, 0.17));
        assert!(!step(&mut policy, 0.12, 0.50, 0.20));
        assert!(!policy.detector_accepted());
        assert_eq!(policy.detector_continuation_frames(), 2);
    }

    #[test]
    fn target_association_compensates_commanded_camera_motion_and_rejects_unexplained_jump() {
        let config = TacticalConfig::from_json(&json!({
            "explore": false, "seed": 1, "choices": [null,null,null,null,null,null,null],
            "target_association": {"maximum_error_deg": 1.0, "weak_confidence": 0.2, "confirmation_frames": 2}
        })).unwrap();
        assert_eq!(
            config.json()["target_association"]["confirmation_frames"],
            2
        );
        let mut policy = TacticalPolicy::new(config);
        let box_at_yaw = |yaw: f32| {
            detection(
                0.5 + yaw.to_radians().tan() * (2.0 / 3.0) / (16.0 / 9.0),
                0.52,
                0.1,
                0.9,
            )
        };
        let sample = |policy: &mut TacticalPolicy, t, bbox| {
            policy.accept_detector_candidate(t, bbox, 0.5, 16.0 / 9.0, 2.0 / 3.0, true)
        };
        sample(&mut policy, 0.0, box_at_yaw(0.0));
        assert!(!policy.detector_accepted());
        policy.last_commanded_yaw = 5.0;
        let linked = sample(&mut policy, 0.02, box_at_yaw(-5.0));
        assert!(
            policy.detector_accepted(),
            "the screen jump is explained by the last camera command"
        );
        assert!(linked.2.is_some());

        let mut jump = TacticalPolicy::new(policy.config.clone());
        sample(&mut jump, 0.0, box_at_yaw(0.0));
        jump.last_commanded_yaw = 5.0;
        let rejected = sample(&mut jump, 0.02, box_at_yaw(3.0));
        assert!(
            !jump.detector_accepted(),
            "unexplained motion must start a new provisional chain"
        );
        assert_eq!(jump.association_streak, 1);
        assert!(rejected.2.unwrap()["residual_deg"].as_f64().unwrap() > 2.9);
    }

    #[test]
    fn target_association_weak_frames_need_a_recent_strong_anchor_and_reset_on_break() {
        let value = json!({
            "explore": false, "seed": 1, "choices": [null,null,null,null,null,null,null],
            "target_association": {"maximum_error_deg": 2.0, "weak_confidence": 0.2, "confirmation_frames": 3}
        });
        let config = TacticalConfig::from_json(&value).unwrap();
        assert_eq!(config.json(), value);
        for invalid in [
            json!({"maximum_error_deg": 2.0, "weak_confidence": 0.2, "confirmation_frames": 3, "extra": true}),
            json!({"maximum_error_deg": 0.0, "weak_confidence": 0.2, "confirmation_frames": 3}),
            json!({"maximum_error_deg": 2.0, "weak_confidence": 0.0, "confirmation_frames": 3}),
            json!({"maximum_error_deg": 2.0, "weak_confidence": 0.2, "confirmation_frames": 1}),
        ] {
            assert!(
                TacticalConfig::from_json(&json!({
                    "explore": false, "seed": 1, "choices": [null,null,null,null,null,null,null],
                    "target_association": invalid
                }))
                .is_err()
            );
        }
        assert!(TacticalConfig::from_json(&json!({
            "explore": false, "seed": 1, "choices": [null,null,null,null,null,null,null],
            "target_association": {"maximum_error_deg": 2.0, "weak_confidence": 0.2, "confirmation_frames": 3},
            "detector_continuation_floor": 0.15
        })).is_err());

        let mut policy = TacticalPolicy::new(config);
        let candidate = |confidence| detection(0.5, 0.52, 0.1, confidence);
        let sample = |policy: &mut TacticalPolicy, t, confidence| {
            policy.accept_detector_candidate(
                t,
                candidate(confidence),
                0.5,
                16.0 / 9.0,
                2.0 / 3.0,
                true,
            )
        };
        sample(&mut policy, 0.00, 0.30);
        assert!(!policy.detector_accepted());
        sample(&mut policy, 0.02, 0.55);
        assert_eq!(policy.association_streak, 2);
        sample(&mut policy, 0.04, 0.30);
        assert!(
            policy.detector_accepted(),
            "a weak frame may complete a chain with a recent strong anchor"
        );

        let mut weak_only = TacticalPolicy::new(policy.config.clone());
        for time in [0.0, 0.02, 0.04, 0.06] {
            sample(&mut weak_only, time, 0.30);
            assert!(
                !weak_only.detector_accepted(),
                "weak-only streak cannot gain authority"
            );
        }
        sample(&mut weak_only, 0.07, 0.05);
        assert_eq!(weak_only.association_streak, 0);
        sample(&mut weak_only, 0.08, 0.55);
        assert_eq!(weak_only.association_streak, 1);
        assert!(!weak_only.detector_accepted());
    }

    #[test]
    fn target_association_is_opt_in_and_still_never_fires() {
        let legacy = TacticalConfig::from_json(&json!({
            "explore": false, "seed": 1, "choices": [null,null,null,null,null,null,null]
        }))
        .unwrap();
        assert!(legacy.target_association.is_none());
        let config = TacticalConfig::from_json(&json!({
            "explore": false, "seed": 1, "choices": [null,null,null,null,null,null,null],
            "target_association": {"maximum_error_deg": 2.0, "weak_confidence": 0.2, "confirmation_frames": 2}
        })).unwrap();
        let mut policy = TacticalPolicy::new(config);
        for time in [0.0, 0.02] {
            let action = policy.update(
                time,
                16.0 / 9.0,
                2.0 / 3.0,
                detection(0.5, 0.52, 0.1, 0.9),
                0.5,
                0.01,
                0.01,
            );
            assert!(!action.attack && !action.fire_request);
            let decision = policy.take_decision().unwrap();
            if time == 0.0 {
                assert_eq!(decision["target_association"]["status"], "provisional");
            } else {
                assert_eq!(decision["target_association"]["status"], "confirmed");
            }
        }
    }
    #[test]
    fn camera_sweep_keeps_the_actual_commanded_yaw_inside_its_sector() {
        let config = TacticalConfig {
            explore: false,
            seed: 1,
            choices: [Some(0); 7],
            aim_mode: None,
            aim_choices: None,
            lateral_first: None,
            aim_response_hz: None,
            cover_confirm_frames: None,
            recent_loss_recovery_ms: None,
            recovery_keep_motion: None,
            detector_continuation_floor: None,
            weak_track: None,
            opening_exit: None,
            tracking_settle_deg: None,
            tracking_handoff: None,
            target_association: None,
            visual_aim_confidence: None,
            visual_aim_continuity: None,
            aim_mouse_timing: None,
            movement_pulse: None,
            wide_search: None,
        };
        let mut policy = TacticalPolicy::new(config);
        let mouse_step = 0.01276;
        let mut yaw = 0.0;
        let mut reached_edge = false;
        let mut reversed = false;
        for frame in 0..900 {
            let action = policy.update(
                frame as f32 / 100.0,
                16.0 / 9.0,
                2.0 / 3.0,
                detection(0.5, 0.5, 0.0, 0.0),
                0.5,
                mouse_step,
                mouse_step,
            );
            yaw += action.x as f32 * mouse_step;
            assert!(yaw.abs() <= MAX_SCAN_BEARING_DEG + mouse_step);
            reached_edge |= yaw > 31.0;
            reversed |= reached_edge && action.x < 0;
            if let Some(decision) = policy.take_decision() {
                assert_eq!(decision["aim_point"]["basis"], "search_sector");
                assert_eq!(decision["mouse_x"], action.x);
            }
        }
        assert!(reached_edge && reversed);
    }

    #[test]
    fn visible_decision_aims_above_box_and_never_fires() {
        let config = TacticalConfig::from_json(&json!({
            "explore": true,
            "seed": 7,
            "choices": [null, 3, null, null, null, null, null]
        }))
        .unwrap();
        let mut policy = TacticalPolicy::new(config);
        let action = policy.update(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.5, 0.5, 0.04, 0.9),
            0.5,
            0.01274,
            0.01274,
        );
        assert!(!action.attack && !action.fire_request);
        assert!(!action.forward && action.strafe == 0);
        let decision = policy.take_decision().unwrap();
        assert_eq!(decision["context"], 1);
        assert_eq!(decision["action"], 3);
        assert!((decision["aim_point"]["y"].as_f64().unwrap() - 0.48).abs() < 1e-5);
        assert!(policy.take_decision().is_none());
    }

    #[test]
    fn learned_fire_gate_requires_fresh_confirmed_nearby_direct_detection() {
        let mut policy = TacticalPolicy::new(
            TacticalConfig::from_json(&json!({
                "explore": false, "seed": 7,
                "choices": [null, null, null, null, null, null, null],
                "recent_loss_recovery_ms": 350
            }))
            .unwrap(),
        );
        let plausible = detection(0.54, 0.52, 0.12, 0.95);
        for time in [0.0, 0.03, 0.06] {
            let action = policy.update(
                time,
                16.0 / 9.0,
                2.0 / 3.0,
                plausible,
                0.5,
                0.01274,
                0.01274,
            );
            assert!(!action.attack && !action.fire_request);
        }
        assert!(policy.learned_fire_eligible(plausible));
        assert!(
            !policy.learned_fire_eligible(detection(0.72, 0.52, 0.12, 0.95)),
            "direct detections far from the crosshair must not authorize a tap"
        );

        let hidden = detection(0.0, 0.0, 0.0, 0.0);
        let grace = policy.update(0.09, 16.0 / 9.0, 2.0 / 3.0, hidden, 0.5, 0.01274, 0.01274);
        assert!(!grace.attack && !grace.fire_request);
        assert!(
            !policy.learned_fire_eligible(hidden),
            "grace must not authorize a tap"
        );

        let mut provisional = TacticalPolicy::new(
            TacticalConfig::from_json(&json!({
                "explore": false, "seed": 7,
                "choices": [null, null, null, null, null, null, null],
                "target_association": {
                    "maximum_error_deg": 5.0,
                    "weak_confidence": 0.3,
                    "confirmation_frames": 2
                }
            }))
            .unwrap(),
        );
        let tentative =
            provisional.update(0.0, 16.0 / 9.0, 2.0 / 3.0, plausible, 0.5, 0.01274, 0.01274);
        assert!(!tentative.attack && !tentative.fire_request);
        assert!(!provisional.learned_fire_eligible(plausible));
        let confirmed = provisional.update(
            0.03,
            16.0 / 9.0,
            2.0 / 3.0,
            plausible,
            0.5,
            0.01274,
            0.01274,
        );
        assert!(!confirmed.attack && !confirmed.fire_request);
        assert!(provisional.learned_fire_eligible(plausible));
    }

    fn weak_track_config(extra: Option<Value>) -> TacticalConfig {
        let mut config_json = json!({
            "explore": false, "seed": 1, "choices": [2,2,2,2,2,2,2],
            "aim_mode": "direct",
            "weak_track": {"floor": 0.19, "window_ms": 65, "maximum_error_deg": 6.0}
        });
        if let Some(extra) = extra {
            for (key, item) in extra.as_object().unwrap() {
                config_json[key] = item.clone();
            }
        }
        TacticalConfig::from_json(&config_json).unwrap()
    }

    #[test]
    fn weak_track_config_is_strict_and_roundtrips() {
        let value = json!({
            "explore": false, "seed": 1, "choices": [2,2,2,2,2,2,2],
            "weak_track": {"floor": 0.19, "window_ms": 65, "maximum_error_deg": 6.0}
        });
        let config = TacticalConfig::from_json(&value).unwrap();
        assert_eq!(config.json(), value);
        for invalid in [
            json!({"floor": 0.19, "window_ms": 65}),
            json!({"floor": 0.19, "window_ms": 65, "maximum_error_deg": 6.0, "extra": true}),
            json!({"floor": 0.0, "window_ms": 65, "maximum_error_deg": 6.0}),
            json!({"floor": 0.19, "window_ms": 0, "maximum_error_deg": 6.0}),
            json!({"floor": 0.19, "window_ms": 65, "maximum_error_deg": 16.0}),
        ] {
            let mut bad = value.clone();
            bad["weak_track"] = invalid;
            assert!(TacticalConfig::from_json(&bad).is_err());
        }
        for conflict in [
            json!({"target_association": {"maximum_error_deg": 2.0, "weak_confidence": 0.2, "confirmation_frames": 2}}),
            json!({"detector_continuation_floor": 0.16}),
        ] {
            let mut bad = value.clone();
            for (key, item) in conflict.as_object().unwrap() {
                bad[key] = item.clone();
            }
            assert!(TacticalConfig::from_json(&bad).is_err());
        }
    }

    #[test]
    fn weak_track_requires_two_close_strong_frames_and_does_not_renew_anchor() {
        let config = weak_track_config(None);
        let mut policy = TacticalPolicy::new(config);
        let step = |policy: &mut TacticalPolicy, t, bbox| {
            policy.update(t, 16.0 / 9.0, 2.0 / 3.0, bbox, 0.25, 0.01276, 0.01276)
        };
        let strong = detection(0.50, 0.52, 0.10, 0.9);
        let weak = detection(0.53, 0.52, 0.10, 0.20);
        let first = step(&mut policy, 0.00, strong);
        assert!(!first.attack && !first.fire_request);
        policy.take_decision();
        step(&mut policy, 0.03, strong);
        policy.take_decision();
        assert!(policy.weak_track_armed);
        let anchored_at = policy.last_seen_at;

        let applied = step(&mut policy, 0.05, weak);
        assert!(!policy.detector_accepted());
        assert_eq!(policy.last_seen_at, anchored_at);
        assert!(!applied.attack && !applied.fire_request);
        let decision = policy.take_decision().unwrap();
        assert!((decision["weak_track"]["confidence"].as_f64().unwrap() - 0.20).abs() < 1e-5);
        assert!((decision["weak_track"]["strong_age_s"].as_f64().unwrap() - 0.02).abs() < 1e-5);
        assert!(decision["weak_track"]["residual_deg"].as_f64().unwrap() < 6.0);
        assert_eq!(decision["aim_point"]["basis"], "screen_normalized");
        assert_eq!(decision["aim_point"]["source"], "weak_track");
        assert_eq!(decision["forward"], applied.forward);
        assert_eq!(decision["strafe"], applied.strafe);
        assert!(!applied.forward);
        assert_eq!(applied.strafe, 1);

        step(&mut policy, 0.06, weak);
        let repeated = policy.take_decision().unwrap();
        assert!((repeated["weak_track"]["strong_age_s"].as_f64().unwrap() - 0.03).abs() < 1e-5);
        assert_eq!(policy.last_seen_at, anchored_at);
        let expired = step(&mut policy, 0.096, weak);
        assert!(!policy.detector_accepted());
        assert_eq!(expired.attack, false);
        assert!(policy.take_decision().is_none());
    }

    #[test]
    fn weak_track_rejects_unarmed_and_geometrically_unrelated_candidates() {
        let mut unarmed = TacticalPolicy::new(weak_track_config(None));
        let weak = detection(0.50, 0.52, 0.10, 0.20);
        let update = |policy: &mut TacticalPolicy, t, bbox| {
            policy.update(t, 16.0 / 9.0, 2.0 / 3.0, bbox, 0.25, 0.01276, 0.01276)
        };
        update(&mut unarmed, 0.00, weak);
        assert!(unarmed.take_decision().is_some());
        update(&mut unarmed, 0.01, weak);
        assert!(unarmed.take_decision().is_none());
        assert!(!unarmed.detector_accepted());

        let mut unrelated = TacticalPolicy::new(weak_track_config(None));
        update(&mut unrelated, 0.00, detection(0.50, 0.52, 0.10, 0.9));
        unrelated.take_decision();
        update(&mut unrelated, 0.02, detection(0.80, 0.52, 0.10, 0.9));
        unrelated.take_decision();
        assert!(!unrelated.weak_track_armed);
        update(&mut unrelated, 0.03, weak);
        assert!(unrelated.take_decision().is_none());
    }

    #[test]
    fn weak_track_does_not_reset_or_unpause_wide_search() {
        let config = weak_track_config(Some(json!({
            "wide_search": {"delay_s": 0.0, "speed_deg_s": 100.0, "sweep_deg": 280.0}
        })));
        let mut policy = TacticalPolicy::new(config);
        let update = |policy: &mut TacticalPolicy, t, bbox| {
            policy.update(t, 16.0 / 9.0, 2.0 / 3.0, bbox, 0.25, 0.01276, 0.01276)
        };
        update(&mut policy, 0.00, detection(0.5, 0.5, 0.0, 0.0));
        policy.take_decision();
        update(&mut policy, 0.01, detection(0.50, 0.52, 0.10, 0.9));
        policy.take_decision();
        update(&mut policy, 0.02, detection(0.50, 0.52, 0.10, 0.9));
        policy.take_decision();
        assert!(
            policy
                .wide_search
                .as_ref()
                .is_some_and(|state| state.paused)
        );
        let swept_before = policy.wide_search.as_ref().unwrap().swept_deg;
        let weak = update(&mut policy, 0.03, detection(0.51, 0.52, 0.10, 0.20));
        assert!(!weak.attack && !weak.fire_request);
        assert!(
            policy
                .wide_search
                .as_ref()
                .is_some_and(|state| state.paused)
        );
        assert_eq!(policy.wide_search.as_ref().unwrap().swept_deg, swept_before);
        let event = policy.take_decision().unwrap();
        assert!((event["weak_track"]["confidence"].as_f64().unwrap() - 0.20).abs() < 1e-5);
        assert_eq!(event["aim_point"]["source"], "weak_track");
    }

    #[test]
    fn transition_uses_recent_observation_then_reports_unseen() {
        let config = TacticalConfig::from_json(&json!({
            "explore": false,
            "seed": 1,
            "choices": [1, 0, 2, 3, 1, 2, 3]
        }))
        .unwrap();
        let mut policy = TacticalPolicy::new(config);
        let first = policy.update(
            1.0,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.2, 0.5, 0.06, 0.9),
            0.5,
            0.01274,
            0.01274,
        );
        assert_eq!(first.strafe, -1);
        assert!(!first.attack && !first.fire_request);
        assert_eq!(
            policy.take_decision().unwrap()["context_name"],
            "visible_left"
        );

        let missing = detection(0.5, 0.5, 0.0, 0.0);
        let grace = policy.update(1.05, 16.0 / 9.0, 2.0 / 3.0, missing, 0.5, 0.01274, 0.01274);
        assert!(!grace.attack && !grace.fire_request);
        assert!(policy.take_decision().is_none());

        let lost = policy.update(1.20, 16.0 / 9.0, 2.0 / 3.0, missing, 0.5, 0.01274, 0.01274);
        assert!(!lost.attack && !lost.fire_request);
        assert_eq!(lost.strafe, -1);
        let decision = policy.take_decision().unwrap();
        assert_eq!(decision["context_name"], "last_seen_left");
        assert!(
            decision["reason"]
                .as_str()
                .unwrap()
                .contains("сейчас не обнаружен")
        );
    }

    #[test]
    fn non_exploring_null_rows_use_baseline_and_do_not_log_unselected_contexts() {
        let config = TacticalConfig::from_json(&json!({
            "explore": false,
            "seed": 1,
            "choices": [null, null, null, null, null, null, null]
        }))
        .unwrap();
        let mut policy = TacticalPolicy::new(config);
        let far = policy.update(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.5, 0.5, 0.02, 0.9),
            0.5,
            0.01274,
            0.01274,
        );
        assert_eq!(policy.take_decision().unwrap()["action"], 0);
        assert!(far.forward);

        // A same-family context shift keeps the current action and trace.
        policy.update(
            0.1,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.2, 0.5, 0.04, 0.9),
            0.5,
            0.01274,
            0.01274,
        );
        assert!(policy.take_decision().is_none());
    }

    #[test]
    fn optional_aim_config_preserves_legacy_json_and_decouples_aim_from_movement() {
        let legacy = json!({"explore": false, "seed": 3, "choices": [0, 0, 0, 0, 0, 0, 0]});
        let config = TacticalConfig::from_json(&legacy).unwrap();
        assert_eq!(config.json(), legacy);

        let configured = json!({
            "explore": false,
            "seed": 3,
            "choices": [0, 0, 0, 0, 0, 0, 0],
            "aim_mode": "lead",
            "aim_choices": [null, 1, 0, null, null, null, null]
        });
        let config = TacticalConfig::from_json(&configured).unwrap();
        assert_eq!(config.json(), configured);
        let mut policy = TacticalPolicy::new(config);
        let action = policy.update(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.5, 0.5, 0.04, 0.9),
            0.5,
            0.01274,
            0.01274,
        );
        assert!(action.forward);
        let decision = policy.take_decision().unwrap();
        assert_eq!(decision["action"], 0);
        assert_eq!(decision["aim_method"], "lead");
        assert!(!action.attack && !action.fire_request);
        let reason = decision["reason"].as_str().unwrap();
        assert!(reason.contains("приблизиться"));
        assert!(reason.contains("упреждением"));

        assert!(
            TacticalConfig::from_json(&json!({
                "explore": false, "seed": 3, "choices": [0, 0, 0, 0, 0, 0, 0], "aim_mode": "bad"
            }))
            .is_err()
        );
        assert!(TacticalConfig::from_json(&json!({
            "explore": false, "seed": 3, "choices": [0, 0, 0, 0, 0, 0, 0], "aim_choices": [null, null, null, null, 2, null, null]
        })).is_err());
    }

    #[test]
    fn visual_aim_point_is_opt_in_confidence_gated_and_only_applies_to_direct_visible_aim() {
        let base = json!({
            "explore": false, "seed": 13, "choices": [0,0,0,0,0,0,0],
            "aim_mode": "direct", "visual_aim_confidence": 0.7
        });
        let config = TacticalConfig::from_json(&base).unwrap();
        assert_eq!(config.json(), base);
        for bad in [json!(-0.01), json!(1.01), json!("0.7"), json!(null)] {
            assert!(
                TacticalConfig::from_json(&json!({
                    "explore": false, "seed": 13, "choices": [0,0,0,0,0,0,0],
                    "visual_aim_confidence": bad
                }))
                .is_err()
            );
        }

        let mut policy = TacticalPolicy::new(config);
        policy.update_with_visual_aim(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.5, 0.55, 0.20, 0.9),
            0.5,
            0.01274,
            0.01274,
            None,
            Some([0.72, 0.40, 0.8]),
        );
        let decision = policy.take_decision().unwrap();
        assert_eq!(decision["aim_point"]["basis"], "screen_normalized");
        assert_eq!(decision["aim_point"]["source"], "visual_torso");
        assert!((decision["aim_point"]["x"].as_f64().unwrap() - 0.72).abs() < 1e-6);
        assert!((decision["aim_point"]["y"].as_f64().unwrap() - 0.40).abs() < 1e-6);
        assert!((decision["aim_point"]["confidence"].as_f64().unwrap() - 0.8).abs() < 1e-6);
        assert!(
            decision["reason"]
                .as_str()
                .unwrap()
                .contains("верхней части туловища")
        );

        let mut below_threshold = TacticalPolicy::new(policy.config.clone());
        below_threshold.update_with_visual_aim(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.5, 0.55, 0.20, 0.9),
            0.5,
            0.01274,
            0.01274,
            None,
            Some([0.72, 0.40, 0.69]),
        );
        let fallback = below_threshold.take_decision().unwrap();
        assert!(fallback["aim_point"]["source"].is_null());
        assert_eq!(fallback["aim_point"]["x"], 0.5);
        assert!((fallback["aim_point"]["y"].as_f64().unwrap() - 0.53).abs() < 1e-5);

        let mut tentative = TacticalPolicy::new(
            TacticalConfig::from_json(&json!({
                "explore": false, "seed": 13, "choices": [0,0,0,0,0,0,0],
                "aim_mode": "direct", "visual_aim_confidence": 0.7,
                "target_association": {
                    "maximum_error_deg": 2.0,
                    "weak_confidence": 0.2,
                    "confirmation_frames": 2
                }
            }))
            .unwrap(),
        );
        tentative.update_with_visual_aim(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.5, 0.55, 0.20, 0.9),
            0.5,
            0.01274,
            0.01274,
            None,
            Some([0.72, 0.40, 0.9]),
        );
        let provisional = tentative.take_decision().unwrap();
        assert!(provisional["aim_point"]["source"].is_null());
    }

    #[test]
    fn torso_transport_is_logged_and_does_not_aim_on_a_detector_miss() {
        let value = json!({
            "explore": false, "seed": 13, "choices": [0,0,0,0,0,0,0],
            "aim_mode": "direct", "visual_aim_confidence": 0.7, "visual_aim_continuity": true
        });
        let config = TacticalConfig::from_json(&value).unwrap();
        assert_eq!(config.json(), value);
        let mut policy = TacticalPolicy::new(config);
        let update = |policy: &mut TacticalPolicy, at, confidence, aim_y| {
            policy.update_with_visual_aim(
                at,
                16.0 / 9.0,
                2.0 / 3.0,
                detection(0.5, 0.55, 0.04, confidence),
                0.5,
                0.01274,
                0.01274,
                None,
                Some([0.5, aim_y, 0.8]),
            )
        };
        update(&mut policy, 0.0, 0.9, 0.5);
        policy.take_decision().unwrap();
        update(&mut policy, 0.01, 0.9, 0.5);
        let carried = update(&mut policy, 0.02, 0.9, 0.58);
        let decision = policy.take_decision().unwrap();
        assert_eq!(decision["aim_point"]["source"], "transported_torso");
        assert!(
            decision["torso_continuity"]["anchor_age_s"]
                .as_f64()
                .unwrap()
                < 0.02
        );
        assert!(carried.y.abs() < 100);

        let lost = update(&mut policy, 0.03, 0.1, 0.58);
        assert_eq!((lost.x, lost.y), (0, 0));
        assert!(!lost.attack && !lost.fire_request);
    }

    #[test]
    fn stationary_target_velocity_compensates_all_camera_yaw_since_last_detection() {
        let config = TacticalConfig {
            explore: false,
            seed: 5,
            choices: [Some(3); 7],
            aim_mode: Some("direct".to_owned()),
            aim_choices: None,
            lateral_first: None,
            aim_response_hz: None,
            cover_confirm_frames: None,
            recent_loss_recovery_ms: None,
            recovery_keep_motion: None,
            detector_continuation_floor: None,
            weak_track: None,
            opening_exit: None,
            tracking_settle_deg: None,
            tracking_handoff: None,
            target_association: None,
            visual_aim_confidence: None,
            visual_aim_continuity: None,
            aim_mouse_timing: None,
            movement_pulse: None,
            wide_search: None,
        };
        let mut policy = TacticalPolicy::new(config);
        let step = 0.01274;
        policy.update(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(0.5, 0.5, 0.05, 0.9),
            0.5,
            step,
            step,
        );
        policy.take_decision();

        let missing = detection(0.5, 0.5, 0.0, 0.0);
        let mut camera_yaw = 0.0;
        for frame in 1..=12 {
            let action = policy.update(
                frame as f32 * 0.05,
                16.0 / 9.0,
                2.0 / 3.0,
                missing,
                0.5,
                step,
                step,
            );
            camera_yaw += action.x as f32 * step;
            policy.take_decision();
        }
        assert!(
            camera_yaw.abs() > 0.05,
            "test must include known camera turns"
        );
        let bearing = -camera_yaw;
        let x = 0.5 + bearing.to_radians().tan() * (2.0 / 3.0) / (16.0 / 9.0);
        policy.update(
            0.65,
            16.0 / 9.0,
            2.0 / 3.0,
            detection(x, 0.5, 0.05, 0.9),
            0.5,
            step,
            step,
        );
        let decision = policy.take_decision().unwrap();
        assert!(
            (decision["observation"]["bearing_velocity_deg_s"]
                .as_f64()
                .unwrap())
            .abs()
                < 3.0
        );
        assert!(
            (decision["observation"]["camera_yaw_since_last_detection_deg"]
                .as_f64()
                .unwrap()
                - camera_yaw as f64)
                .abs()
                < 0.02
        );
    }

    #[test]
    fn wide_search_config_is_strict_and_roundtrips() {
        let mut value = json!({
            "explore": false,
            "seed": 1,
            "choices": [2,2,2,2,2,2,2],
            "wide_search": {"delay_s": 0.8, "speed_deg_s": 100.0, "sweep_deg": 280.0}
        });
        let config = TacticalConfig::from_json(&value).unwrap();
        assert_eq!(config.json()["wide_search"], value["wide_search"]);
        for invalid in [
            json!({"delay_s": 0.8, "speed_deg_s": 100.0}),
            json!({"delay_s": 0.8, "speed_deg_s": 100.0, "sweep_deg": 280.0, "extra": 1}),
            json!({"delay_s": -0.1, "speed_deg_s": 100.0, "sweep_deg": 280.0}),
            json!({"delay_s": 0.8, "speed_deg_s": 0.0, "sweep_deg": 280.0}),
            json!({"delay_s": 0.8, "speed_deg_s": 100.0, "sweep_deg": 721.0}),
            json!("enabled"),
        ] {
            value["wide_search"] = invalid;
            assert!(TacticalConfig::from_json(&value).is_err());
        }
    }

    #[test]
    fn wide_search_waits_for_delay_and_uses_clearance_for_direction() {
        let config = TacticalConfig::from_json(&json!({
            "explore": false,
            "seed": 1,
            "choices": [2,2,2,2,2,2,2],
            "wide_search": {"delay_s": 0.8, "speed_deg_s": 100.0, "sweep_deg": 280.0}
        }))
        .unwrap();
        let mut policy = TacticalPolicy::new(config);
        let missing = detection(0.5, 0.5, 0.0, 0.0);
        policy.update_with_cover(
            0.0,
            16.0 / 9.0,
            2.0 / 3.0,
            missing,
            0.5,
            0.01,
            0.01,
            Some([0.9, 0.2]),
        );
        assert!(policy.take_decision().unwrap().get("wide_search").is_none());
        policy.update_with_cover(
            0.79,
            16.0 / 9.0,
            2.0 / 3.0,
            missing,
            0.5,
            0.01,
            0.01,
            Some([0.9, 0.2]),
        );
        if let Some(decision) = policy.take_decision() {
            assert!(decision.get("wide_search").is_none());
        }
        let action = policy.update_with_cover(
            0.80,
            16.0 / 9.0,
            2.0 / 3.0,
            missing,
            0.5,
            0.01,
            0.01,
            Some([0.9, 0.2]),
        );
        let decision = policy.take_decision().unwrap();
        assert_eq!(decision["wide_search"]["status"], "started");
        assert_eq!(decision["wide_search"]["direction"], "left");
        assert_eq!(
            decision["wide_search"]["direction_cue"],
            "cover_left_clearance"
        );
        assert!(action.x < 0);
        assert_eq!(decision["aim_point"]["basis"], "search_sector");
        assert_eq!(decision["aim_point"]["method"], "wide_sweep");
        assert!(!action.attack && !action.fire_request);
    }

    #[test]
    fn wide_search_pauses_on_contact_resets_only_after_stable_contact_and_never_overshoots() {
        let config = TacticalConfig::from_json(&json!({
            "explore": false,
            "seed": 1,
            "choices": [2,2,2,2,2,2,2],
            "wide_search": {"delay_s": 0.0, "speed_deg_s": 100.0, "sweep_deg": 2.0}
        }))
        .unwrap();
        let mut policy = TacticalPolicy::new(config);
        let missing = detection(0.5, 0.5, 0.0, 0.0);
        let visible = detection(0.62, 0.5, 0.08, 0.9);
        let step = 0.25;
        let first = policy.update(0.0, 16.0 / 9.0, 2.0 / 3.0, missing, 0.5, step, step);
        assert_eq!(first.x, 0);
        assert_eq!(
            policy.take_decision().unwrap()["wide_search"]["status"],
            "started"
        );

        let mut swept = 0.0_f32;
        for frame in 1..=3 {
            let time = frame as f32 * 0.01;
            let action = policy.update(time, 16.0 / 9.0, 2.0 / 3.0, missing, 0.5, step, step);
            swept += (action.x as f32 * step).abs();
            let duplicate = policy.update(time, 16.0 / 9.0, 2.0 / 3.0, missing, 0.5, step, step);
            assert_eq!(duplicate.x, 0, "duplicate timestamps cannot add yaw");
            assert_eq!(
                duplicate.strafe, 1,
                "wide search preserves selected movement"
            );
            assert!(!duplicate.attack && !duplicate.fire_request);
            policy.take_decision();
        }
        assert!(swept <= 2.0 + 1e-6);

        let contact = policy.update(0.04, 16.0 / 9.0, 2.0 / 3.0, visible, 0.5, step, step);
        let contact_decision = policy.take_decision().unwrap();
        assert_eq!(contact_decision["aim_point"]["basis"], "screen_normalized");
        assert_eq!(contact_decision["wide_search"]["status"], "paused");
        assert_eq!(contact.strafe, 1);
        assert!(!contact.attack && !contact.fire_request);

        let missed = policy.update(0.05, 16.0 / 9.0, 2.0 / 3.0, missing, 0.5, step, step);
        assert_eq!(missed.x, 0, "brief grace frame pauses the sweep");
        policy.take_decision();
        let resumed = policy.update(0.17, 16.0 / 9.0, 2.0 / 3.0, missing, 0.5, step, step);
        let resumed_decision = policy.take_decision().unwrap();
        assert_eq!(resumed_decision["wide_search"]["status"], "resumed");
        assert!(
            resumed_decision["wide_search"]["swept_deg"]
                .as_f64()
                .unwrap()
                >= f64::from(swept)
        );
        assert!(!resumed.attack && !resumed.fire_request);

        policy.update(0.18, 16.0 / 9.0, 2.0 / 3.0, visible, 0.5, step, step);
        policy.take_decision();
        policy.update(0.19, 16.0 / 9.0, 2.0 / 3.0, missing, 0.5, step, step);
        policy.take_decision();
        for frame in 0..=13 {
            let time = 0.20 + frame as f32 * 0.01;
            policy.update(time, 16.0 / 9.0, 2.0 / 3.0, visible, 0.5, step, step);
            if let Some(decision) = policy.take_decision() {
                if decision.get("wide_search").is_some() {
                    assert_eq!(decision["wide_search"]["status"], "reset");
                    break;
                }
            }
        }
        assert!(
            policy.wide_search.is_none(),
            "stable direct visibility rearms one new sweep"
        );

        let mut completed = TacticalPolicy::new(
            TacticalConfig::from_json(&json!({
                "explore": false, "seed": 1, "choices": [2,2,2,2,2,2,2],
                "wide_search": {"delay_s": 0.0, "speed_deg_s": 100.0, "sweep_deg": 1.0}
            }))
            .unwrap(),
        );
        completed.update(0.0, 16.0 / 9.0, 2.0 / 3.0, missing, 0.5, step, step);
        completed.take_decision();
        let final_step = completed.update(0.01, 16.0 / 9.0, 2.0 / 3.0, missing, 0.5, step, step);
        let final_decision = completed.take_decision().unwrap();
        let actual = (final_step.x as f32 * step).abs();
        assert!(actual <= 1.0 + 1e-6);
        assert_eq!(final_decision["wide_search"]["status"], "completed");
        assert!(
            (final_decision["wide_search"]["swept_deg"].as_f64().unwrap() - f64::from(actual))
                .abs()
                < 1e-6
        );
        assert!(
            (final_decision["aim_point"]["turn_deg"].as_f64().unwrap()
                - f64::from(final_step.x as f32 * step))
            .abs()
                < 1e-6
        );
        assert_eq!(final_decision["aim_point"]["method"], "wide_sweep_complete");
    }
}
