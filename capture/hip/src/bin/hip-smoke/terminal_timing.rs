//! Opt-in v2 terminal boundary timing probes using the existing receiver commands.

use super::TimingProbe;
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::time::{Duration, Instant};

const MAX_FRAMES: usize = 600;
const TERMINAL_MS: i64 = 3_200;
const HELD_START_MS: i64 = 3_000;

fn snapshot(reply: &Value) -> Result<&Value> {
    let value = reply.get("snapshot").context("missing v2 SNAP metadata")?;
    ensure!(value.is_object(), "expected a v2 snapshot: {reply}");
    Ok(value)
}

fn episode(reply: &Value, phase: &str, expected: Option<&Value>) -> Result<Value> {
    let snap = snapshot(reply)?;
    ensure!(snap["phase"] == phase, "expected {phase} snapshot: {reply}");
    let id = snap["episode_id"].as_i64().context("missing v2 episode id")?;
    ensure!(id > 0, "invalid v2 episode id: {reply}");
    if let Some(expected) = expected {
        ensure!(snap["episode_id"] == *expected, "episode changed during timing phase: {reply}");
    }
    Ok(snap["episode_id"].clone())
}

fn start(probe: &mut TimingProbe<'_>) -> Result<Value> {
    let reset = probe.trace.request(probe.reader, "STATE HEADRESET 1")?;
    ensure!(snapshot(&reset)?["phase"] == "READY" && reset["state"]["ms"] == 0,
        "E4 reset failed: {reset}");
    let started = probe.trace.request(probe.reader, "STATE START")?;
    let id = episode(&started, "RUNNING", None)?;
    ensure!(started["state"]["ms"] == 0, "E4 START was not at zero elapsed: {started}");
    Ok(id)
}

fn elapsed(reply: &Value) -> Result<i64> {
    reply["state"]["ms"].as_i64().context("missing server elapsed time")
}

fn terminal(reply: &Value, expected: &Value) -> Result<()> {
    episode(reply, "TERMINAL", Some(expected))?;
    ensure!(elapsed(reply)? >= TERMINAL_MS, "terminal snapshot is before boundary: {reply}");
    Ok(())
}

fn cadence(probe: &mut TimingProbe<'_>, phase: &'static str, cadence: usize, held: bool) -> Result<()> {
    probe.trace.phase = phase;
    let id = start(probe)?;
    if held {
        // Advance neutrally close to the boundary, sampling only server elapsed.
        probe.trace.phase = "e4-held-neutral-approach";
        let mut reached = false;
        for _ in 0..MAX_FRAMES {
            probe.frame("FRAME")?;
            let sample = probe.trace.request(probe.reader, "STATE SAMPLE")?;
            episode(&sample, "RUNNING", Some(&id))?;
            if elapsed(&sample)? >= HELD_START_MS {
                reached = true;
                break;
            }
        }
        ensure!(reached, "neutral approach did not reach {HELD_START_MS} ms within frame limit");
        probe.trace.phase = phase;
        let held_reply = probe.frame("STEP 1")?;
        episode(&held_reply, "RUNNING", Some(&id))?;
        ensure!(elapsed(&held_reply)? < TERMINAL_MS, "held STEP began after Terminal: {held_reply}");
    } else if phase == "e4-frame-sample-cadence-1" || phase == "e4-frame-sample-cadence-8" {
        // This cadence starts neutrally, so also make SHM neutral explicit.
        let neutral = probe.frame("STEP 0")?;
        episode(&neutral, "RUNNING", Some(&id))?;
    }

    let mut reached_terminal = false;
    for index in 0..MAX_FRAMES {
        // FRAME does not renew the single held SHM publication.
        probe.frame("FRAME")?;
        if (index + 1) % cadence == 0 {
            let sample = probe.trace.request(probe.reader, "STATE SAMPLE")?;
            let snap = snapshot(&sample)?;
            ensure!(snap["episode_id"] == id, "sample changed E4 episode: {sample}");
            match snap["phase"].as_str() {
                Some("RUNNING") => ensure!(elapsed(&sample)? < TERMINAL_MS,
                    "RUNNING sample reached terminal threshold: {sample}"),
                Some("TERMINAL") => {
                    terminal(&sample, &id)?;
                    reached_terminal = true;
                    break;
                }
                _ => anyhow::bail!("unexpected v2 phase during E4 cadence: {sample}"),
            }
        }
    }
    ensure!(reached_terminal, "{phase} did not observe Terminal within {MAX_FRAMES} frames");
    Ok(())
}

fn step_cadence(probe: &mut TimingProbe<'_>) -> Result<()> {
    probe.trace.phase = "e4-step-cadence";
    let id = start(probe)?;
    let mut reached_terminal = false;
    for _ in 0..MAX_FRAMES {
        let reply = probe.trace.request(probe.reader, "STEP 0")?;
        let snap = snapshot(&reply)?;
        ensure!(snap["episode_id"] == id, "STEP changed E4 episode: {reply}");
        match snap["phase"].as_str() {
            Some("RUNNING") => ensure!(elapsed(&reply)? < TERMINAL_MS,
                "RUNNING STEP reached terminal threshold: {reply}"),
            Some("TERMINAL") => {
                terminal(&reply, &id)?;
                reached_terminal = true;
                break;
            }
            _ => anyhow::bail!("unexpected v2 phase during E4 STEP cadence: {reply}"),
        }
        let sequence = super::number(&reply, "hip_sequence")?;
        ensure!(sequence > *probe.last_sequence && reply["frame_bytes"] == 0,
            "invalid STEP frame in E4 cadence: {reply}");
        unsafe { probe.trace.copy(probe.imported, probe.destination.0, probe.bytes)?; }
        *probe.last_sequence = sequence;
    }
    ensure!(reached_terminal, "STEP cadence did not observe Terminal within {MAX_FRAMES} frames");
    Ok(())
}

fn frame_only_terminal(probe: &mut TimingProbe<'_>) -> Result<()> {
    probe.trace.phase = "e4-frame-only-neutral";
    let id = start(probe)?;
    let neutral = probe.frame("STEP 0")?;
    episode(&neutral, "RUNNING", Some(&id))?;
    let started = Instant::now();
    let deadline = Instant::now() + Duration::from_millis(4_100);
    for _ in 0..MAX_FRAMES {
        probe.frame("FRAME")?;
        if Instant::now() >= deadline { break; }
    }
    ensure!(started.elapsed() >= Duration::from_secs(4),
        "FRAME-only block reached its frame cap before the 4 s idle guard");
    // Exactly one post-block SAMPLE: it must reveal the terminal state reached by FRAMEs.
    probe.trace.phase = "e4-frame-only-terminal-sample";
    let sample = probe.trace.request(probe.reader, "STATE SAMPLE")?;
    terminal(&sample, &id)
}

pub(super) fn run(probe: &mut TimingProbe<'_>) -> Result<()> {
    step_cadence(probe)?;
    cadence(probe, "e4-frame-sample-cadence-1", 1, false)?;
    cadence(probe, "e4-frame-sample-cadence-8", 8, false)?;
    frame_only_terminal(probe)?;
    cadence(probe, "e4-held-frame-sample-cadence-1", 1, true)?;
    cadence(probe, "e4-held-frame-sample-cadence-8", 8, true)?;

    probe.trace.phase = "e4-terminal-blocked";
    let blocked = probe.trace.request(probe.reader, "STEP 1")?;
    ensure!(snapshot(&blocked)?["phase"] == "TERMINAL" && blocked.get("hip_sequence").is_none(),
        "STEP after Terminal was not blocked: {blocked}");
    let terminal_episode = snapshot(&blocked)?["episode_id"].clone();
    probe.trace.phase = "e4-terminal-frame-control";
    probe.frame("FRAME")?;
    probe.trace.phase = "e4-reset-recovery";
    let reset = probe.trace.request(probe.reader, "STATE HEADRESET 1")?;
    ensure!(snapshot(&reset)?["phase"] == "READY" && reset["state"]["ms"] == 0,
        "RESET did not recover from Terminal: {reset}");
    ensure!(snapshot(&reset)?["episode_id"].as_i64() > terminal_episode.as_i64(),
        "RESET did not create a fresh episode after Terminal: {reset}");
    let resumed = probe.frame("STEP 1")?;
    episode(&resumed, "RUNNING", None)?;
    ensure!(resumed.get("hip_sequence").is_some(), "STEP after RESET did not produce a frame: {resumed}");
    Ok(())
}
