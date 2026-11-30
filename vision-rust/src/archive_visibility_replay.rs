//! Read-only replay of recorded tactical observations through two policies.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

use crate::tactical::{TacticalConfig, TacticalPolicy};

const ASPECT: f32 = 16.0 / 9.0;
const FOCAL: f32 = 2.0 / 3.0;
const CONFIDENCE_GATE: f32 = 0.25;
const MOUSE_YAW: f32 = 0.012768;
const MOUSE_PITCH: f32 = 0.01274;

#[derive(Deserialize)]
struct ReplayInput {
    policies: PolicyInput,
    clips: Vec<Clip>,
}

#[derive(Deserialize)]
struct PolicyInput {
    clearance: Value,
    visibility: Value,
}

#[derive(Deserialize)]
struct Clip {
    id: String,
    scenario: String,
    frames: Vec<Frame>,
}

#[derive(Deserialize)]
struct Frame {
    index: u64,
    time_s: f64,
    detection: [f32; 6],
    cover: [f32; 2],
    visibility: [f32; 2],
}

/// Replay a frozen observation sequence without capture, input, or networking.
pub fn run(args: impl Iterator<Item = String>) -> Result<()> {
    let paths = args.collect::<Vec<_>>();
    ensure!(
        paths.len() == 2,
        "usage: duel-vision replay-visibility INPUT.json OUTPUT.json"
    );
    let input_path = PathBuf::from(&paths[0]);
    let output_path = PathBuf::from(&paths[1]);
    let input: ReplayInput = serde_json::from_slice(
        &fs::read(&input_path).with_context(|| format!("reading {}", input_path.display()))?,
    )
    .with_context(|| format!("parsing {}", input_path.display()))?;

    let clearance = TacticalConfig::from_json(&input.policies.clearance)
        .context("parsing clearance tactical policy")?;
    let visibility = TacticalConfig::from_json(&input.policies.visibility)
        .context("parsing visibility tactical policy")?;
    validate_policy_pair(&clearance.json(), &visibility.json())?;
    ensure!(
        !input.clips.is_empty(),
        "replay must contain at least one clip"
    );

    let mut ids = HashSet::new();
    let mut clips = Vec::with_capacity(input.clips.len());
    let mut totals = Totals::default();
    for clip in &input.clips {
        ensure!(!clip.id.trim().is_empty(), "clip id cannot be empty");
        ensure!(
            ids.insert(clip.id.as_str()),
            "duplicate clip id: {}",
            clip.id
        );
        let result = replay_clip(clip, &clearance, &visibility)?;
        totals.add(&result);
        clips.push(result.json);
    }

    let output = json!({
        "kind": "frozen_recorded_observation_replay",
        "gameplay_result": false,
        "input": input_path,
        "settings": {
            "aspect": ASPECT,
            "focal": FOCAL,
            "confidence_gate": CONFIDENCE_GATE,
            "mouse_yaw": MOUSE_YAW,
            "mouse_pitch": MOUSE_PITCH,
            "fire_enabled": false,
            "state_reset": "new policies per clip",
        },
        "summary": totals.json(input.clips.len()),
        "clips": clips,
    });
    let bytes = serde_json::to_vec_pretty(&output)?;
    fs::write(&output_path, bytes).with_context(|| format!("writing {}", output_path.display()))?;
    Ok(())
}

struct ClipResult {
    json: Value,
    frames: usize,
    clearance_triggers: u64,
    visibility_triggers: u64,
    clearance_applied: u64,
    visibility_applied: u64,
    movement_differing_frames: u64,
    aim_same_before_first_movement_difference: u64,
}

#[derive(Default)]
struct Totals {
    frames: usize,
    clearance_triggers: u64,
    visibility_triggers: u64,
    clearance_applied: u64,
    visibility_applied: u64,
    movement_differing_frames: u64,
    aim_same_before_first_movement_difference: u64,
}

impl Totals {
    fn add(&mut self, clip: &ClipResult) {
        self.frames += clip.frames;
        self.clearance_triggers += clip.clearance_triggers;
        self.visibility_triggers += clip.visibility_triggers;
        self.clearance_applied += clip.clearance_applied;
        self.visibility_applied += clip.visibility_applied;
        self.movement_differing_frames += clip.movement_differing_frames;
        self.aim_same_before_first_movement_difference +=
            clip.aim_same_before_first_movement_difference;
    }

    fn json(&self, clips: usize) -> Value {
        json!({
            "status": "ok",
            "clips": clips,
            "frames": self.frames,
            "contact_triggers": {
                "clearance": self.clearance_triggers,
                "visibility": self.visibility_triggers,
            },
            "contact_applied": {
                "clearance": self.clearance_applied,
                "visibility": self.visibility_applied,
            },
            "same_frame_movement_choice_differences": self.movement_differing_frames,
            "same_aim_command_frames_before_first_movement_difference":
                self.aim_same_before_first_movement_difference,
        })
    }
}

fn validate_policy_pair(clearance: &Value, visibility: &Value) -> Result<()> {
    let mut clearance_shared = clearance.clone();
    let mut visibility_shared = visibility.clone();
    let clearance_choice = clearance_shared
        .get_mut("movement_pulse")
        .and_then(Value::as_object_mut)
        .and_then(|pulse| pulse.remove("choice"));
    let visibility_choice = visibility_shared
        .get_mut("movement_pulse")
        .and_then(Value::as_object_mut)
        .and_then(|pulse| pulse.remove("choice"));
    ensure!(
        clearance_choice.is_some() && visibility_choice.is_some(),
        "both policies must define movement_pulse.choice"
    );
    ensure!(
        clearance_choice != visibility_choice,
        "movement_pulse.choice must differ between policies"
    );
    ensure!(
        clearance_shared == visibility_shared,
        "policies may differ only at movement_pulse.choice"
    );
    Ok(())
}

fn replay_clip(
    clip: &Clip,
    clearance_config: &TacticalConfig,
    visibility_config: &TacticalConfig,
) -> Result<ClipResult> {
    ensure!(!clip.frames.is_empty(), "clip {} has no frames", clip.id);
    ensure!(
        !clip.scenario.trim().is_empty(),
        "clip {} scenario cannot be empty",
        clip.id
    );
    let mut clearance_policy = TacticalPolicy::new(clearance_config.clone());
    let mut visibility_policy = TacticalPolicy::new(visibility_config.clone());
    let base_time = clip.frames[0].time_s;
    ensure!(
        base_time.is_finite(),
        "clip {} has a non-finite first timestamp",
        clip.id
    );
    let mut previous_index: Option<u64> = None;
    let mut previous_time = None;
    let mut rows = Vec::with_capacity(clip.frames.len());
    let mut clearance_triggers = 0;
    let mut visibility_triggers = 0;
    let mut clearance_applied = 0;
    let mut visibility_applied = 0;
    let mut movement_differing_frames = 0;
    let mut aim_same_before_first_movement_difference = 0;
    let mut movement_difference_seen = false;

    for frame in &clip.frames {
        ensure!(
            frame.time_s.is_finite(),
            "clip {} frame {} has a non-finite timestamp",
            clip.id,
            frame.index
        );
        if let Some(index) = previous_index {
            ensure!(
                index.checked_add(1) == Some(frame.index),
                "clip {} frame indices must be contiguous",
                clip.id
            );
        }
        if let Some(time) = previous_time {
            ensure!(
                frame.time_s > time,
                "clip {} timestamps must be strictly increasing",
                clip.id
            );
        }
        previous_index = Some(frame.index);
        previous_time = Some(frame.time_s);
        ensure!(
            frame.detection.into_iter().all(f32::is_finite),
            "clip {} frame {} detection values must be finite",
            clip.id,
            frame.index
        );
        ensure!(
            frame
                .cover
                .into_iter()
                .chain(frame.visibility)
                .all(f32::is_finite),
            "clip {} frame {} cover and visibility values must be finite",
            clip.id,
            frame.index
        );

        let relative_time = (frame.time_s - base_time) as f32;
        ensure!(
            relative_time.is_finite(),
            "clip {} relative timestamp is outside supported range",
            clip.id
        );
        let detection = crate::gpu_inference::decode_compact_detection(frame.detection, 2560, 1440)
            .with_context(|| format!("decoding clip {} frame {}", clip.id, frame.index))?;
        clearance_policy.set_visibility_scores(Some(frame.visibility));
        visibility_policy.set_visibility_scores(Some(frame.visibility));
        let clearance_action = clearance_policy.update_with_cover(
            relative_time,
            ASPECT,
            FOCAL,
            detection,
            CONFIDENCE_GATE,
            MOUSE_YAW,
            MOUSE_PITCH,
            Some(frame.cover),
        );
        let clearance_decision = clearance_policy.take_decision();
        let visibility_action = visibility_policy.update_with_cover(
            relative_time,
            ASPECT,
            FOCAL,
            detection,
            CONFIDENCE_GATE,
            MOUSE_YAW,
            MOUSE_PITCH,
            Some(frame.cover),
        );
        let visibility_decision = visibility_policy.take_decision();
        let clearance_pulse = clearance_decision
            .as_ref()
            .and_then(|row| row.get("movement_pulse"));
        let visibility_pulse = visibility_decision
            .as_ref()
            .and_then(|row| row.get("movement_pulse"));
        if clearance_pulse
            .is_some_and(|pulse| pulse["mode"] == "contact" && pulse["status"] == "started")
        {
            clearance_triggers += 1;
            clearance_applied +=
                u64::from(clearance_pulse.unwrap()["applied"].as_bool() == Some(true));
        }
        if visibility_pulse
            .is_some_and(|pulse| pulse["mode"] == "contact" && pulse["status"] == "started")
        {
            visibility_triggers += 1;
            visibility_applied +=
                u64::from(visibility_pulse.unwrap()["applied"].as_bool() == Some(true));
        }

        let movement_differs = clearance_action.forward != visibility_action.forward
            || clearance_action.strafe != visibility_action.strafe;
        let aim_same =
            clearance_action.x == visibility_action.x && clearance_action.y == visibility_action.y;
        if movement_differs {
            movement_difference_seen = true;
            movement_differing_frames += 1;
        }
        if !movement_difference_seen && aim_same {
            aim_same_before_first_movement_difference += 1;
        }
        ensure!(
            !clearance_action.attack
                && !clearance_action.fire_request
                && !visibility_action.attack
                && !visibility_action.fire_request,
            "clip {} frame {} unexpectedly requested fire",
            clip.id,
            frame.index
        );
        rows.push(json!({
            "index": frame.index,
            "time_s": frame.time_s,
            "relative_time_s": relative_time,
            "clearance": action_json(clearance_action, clearance_decision),
            "visibility": action_json(visibility_action, visibility_decision),
            "movement_choice_differs": movement_differs,
            "aim_command_same": aim_same,
        }));
    }

    let frames = clip.frames.len();
    Ok(ClipResult {
        json: json!({
            "id": clip.id,
            "scenario": clip.scenario,
            "frames": frames,
            "summary": {
                "contact_triggers": {"clearance": clearance_triggers, "visibility": visibility_triggers},
                "contact_applied": {"clearance": clearance_applied, "visibility": visibility_applied},
                "same_frame_movement_choice_differences": movement_differing_frames,
                "same_aim_command_frames_before_first_movement_difference": aim_same_before_first_movement_difference,
            },
            "frame_actions": rows,
        }),
        frames,
        clearance_triggers,
        visibility_triggers,
        clearance_applied,
        visibility_applied,
        movement_differing_frames,
        aim_same_before_first_movement_difference,
    })
}

fn action_json(action: crate::controller::Action, decision: Option<Value>) -> Value {
    json!({
        "aim": {"x": action.x, "y": action.y},
        "movement": {"forward": action.forward, "strafe": action.strafe},
        "fire": action.attack || action.fire_request,
        "decision": decision,
    })
}
