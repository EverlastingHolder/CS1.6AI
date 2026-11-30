//! Camera-only input comparison using the existing STEP and FRAME contract.

use super::{TimingProbe, read_telemetry_luma};
use anyhow::{Context, Result};
use serde_json::json;
use std::time::{Duration, Instant};

pub(super) fn run(probe: &mut TimingProbe<'_>, repeats: usize, images: &mut Vec<u8>) -> Result<()> {
    let shared = std::env::var_os("CS16_CAPTURE_SHM_SESSION").is_some();
    let direct = shared || std::env::var_os("CS16_CAPTURE_DIRECT_INBOX").is_some();
    if std::env::var_os("CS16_CAPTURE_DIRECT_MOVEMENT").is_some() {
        return movement(probe, shared);
    }
    let mut bgra = vec![0; probe.bytes];
    probe.trace.phase = "control";
    for (trial, action) in (1..=4).cycle().take(4 * repeats).enumerate() {
        probe.reset()?;
        let reset = probe.trace.rows.last_mut().context("missing control reset trace")?;
        reset["control_trial"] = json!(trial);
        if direct { probe.trace.request(probe.reader, "STATE STEP 0")?; }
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

fn movement(probe: &mut TimingProbe<'_>, shared: bool) -> Result<()> {
    probe.trace.phase = "movement";
    let mut schedule = vec![
        ("reset", "STATE HEADRESET 1", 0),
        ("start", "STATE STEP 0", 0),
        ("settle", "INPUT 0", 200),
        ("forward", "INPUT 16", 300),
        ("chord", "INPUT 145", 300), // left turn + forward + right strafe
        ("stop", "INPUT 0", 650),
    ];
    if shared {
        schedule.extend([
            ("before_held_reconnect", "INPUT 17", 240),
            ("held_reconnect", "INPUT_RECONNECT", 0),
            ("after_held_reconnect", "FRAME", 220),
        ]);
    }
    schedule.extend([
        ("back", "INPUT 32", 240),
        ("reset_while_held", "STATE HEADRESET 1", 0),
        ("start_after_reset", "STATE STEP 0", 0),
        ("after_reset", "FRAME", 250),
        ("before_writer_stall", "INPUT 17", 260),
        ("failed_stop_publish", "INPUT_FAULT", 0),
        ("writer_stall", "FRAME", 850),
    ]);
    if shared {
        schedule.push(("reconnect", "INPUT_RECONNECT", 0));
    }
    schedule.extend([("resumed", "INPUT 144", 260), ("final_stop", "INPUT 0", 650)]);
    if shared {
        schedule.extend([
            ("jump_and_duck", "INPUT 768", 250),
            ("release_jump_and_duck", "INPUT 0", 200),
            ("burst", "INPUT_BURST", 0),
            ("after_burst", "FRAME", 250),
        ]);
    }
    for (label, command, ms) in schedule {
        let deadline = Instant::now() + Duration::from_millis(ms);
        loop {
            let mut fault_evidence = None;
            if command == "INPUT_FAULT" {
                let response = probe.trace.request(probe.reader, command)?;
                let fault = if shared { "writer_process_terminated" } else { "mailbox_temp_exists" };
                anyhow::ensure!(response["ok"] == true && response["error"] == fault,
                    "input fault was not reproduced");
                if shared {
                    fault_evidence = Some(response);
                }
            } else if command == "INPUT_RECONNECT" || command == "INPUT_BURST" {
                let response = probe.trace.request(probe.reader, command)?;
                anyhow::ensure!(response["ok"] == true, "shared input probe failed");
            } else if command.starts_with("STATE ") {
                probe.trace.request(probe.reader, command)?;
            } else {
                probe.frame(command)?;
            }
            let row = probe.trace.rows.last_mut().context("missing movement probe row")?;
            row["movement_phase"] = json!(label);
            if let Some(fault) = fault_evidence {
                row["writer_fault"] = fault;
            }
            if Instant::now() >= deadline {
                break;
            }
        }
    }
    Ok(())
}
