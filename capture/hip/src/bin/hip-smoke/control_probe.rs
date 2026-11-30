//! Camera-only input comparison using the existing STEP and FRAME contract.

use super::{TimingProbe, read_telemetry_luma};
use anyhow::{Context, Result};
use serde_json::json;
use std::time::{Duration, Instant};

pub(super) fn run(probe: &mut TimingProbe<'_>, repeats: usize, images: &mut Vec<u8>) -> Result<()> {
    let mut bgra = vec![0; probe.bytes];
    probe.trace.phase = "control";
    for (trial, action) in (1..=4).cycle().take(4 * repeats).enumerate() {
        probe.reset()?;
        let reset = probe.trace.rows.last_mut().context("missing control reset trace")?;
        reset["control_trial"] = json!(trial);
        let opposite = if action % 2 == 0 { action - 1 } else { action + 1 };
        let schedule = [
            ("settle", 0, 180),
            ("hold", action, 180),
            ("neutral", 0, 160),
            ("windup", opposite, 150),
            ("reverse", action, 180),
            ("alternate", opposite, 120),
            ("alternate", action, 120),
            ("alternate", opposite, 120),
            ("alternate", action, 120),
            ("end", 0, 40),
        ];
        for (segment, (kind, action, target_ms)) in schedule.into_iter().enumerate() {
            let command = format!("STEP {action}");
            let deadline = Instant::now() + Duration::from_millis(target_ms);
            let mut index = 0;
            loop {
                probe.frame(&command)?;
                let row = probe.trace.rows.last_mut().context("missing control frame trace")?;
                row["control_trial"] = json!(trial);
                row["control_segment"] = json!(segment);
                row["control_kind"] = json!(kind);
                row["control_index"] = json!(index);
                row["control_target_ms"] = json!(target_ms);
                read_telemetry_luma(probe.destination.0, &mut bgra, probe.width, images)?;
                index += 1;
                if Instant::now() >= deadline {
                    break;
                }
            }
        }
    }
    Ok(())
}
