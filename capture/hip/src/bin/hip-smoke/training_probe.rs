//! Game-side contract assertions. This is a diagnostic consumer, never a policy.
use super::Trace;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{io::BufReader, net::TcpStream, time::{Duration, Instant}};

fn snapshot(reply: &Value) -> Result<&Value> {
    let value = reply.get("snapshot").context("missing SNAP metadata")?;
    ensure!(value.is_object(), "expected a v2 snapshot: {reply}");
    Ok(value)
}

pub(super) fn run(trace: &mut Trace, reader: &mut BufReader<TcpStream>) -> Result<()> {
    if std::env::var("CS16_TRAINING_PROTOCOL").ok().as_deref() != Some("2") {
        return legacy_modes(trace, reader);
    }
    trace.phase = "training-contract";
    let mut previous_episode = 0;
    let mut session = Value::Null;
    let mut assertions = 0;
    for mode in ["RESET", "HEADRESET", "HEADRESETX"] {
        for scenario in 0..=12 {
            let reply = trace.request(reader, &format!("STATE {mode} {scenario}"))?;
            let snap = snapshot(&reply)?;
            ensure!(snap["phase"] == "READY" && reply["state"]["ms"] == 0, "reset barrier failed: {reply}");
            let episode = snap["episode_id"].as_i64().context("missing episode id")?;
            ensure!(episode > previous_episode, "episode key reused");
            if session.is_null() { session = snap["session_id"].clone(); }
            ensure!(session == snap["session_id"], "session changed inside connection");
            for name in ["legs_ms", "body_ms", "head_ms", "miss_ms", "head_streak_ms", "longest_head_ms"] {
                ensure!(reply["state"][name] == 0, "nonzero reset counter {name}");
            }
            previous_episode = episode;
            assertions += 1;
        }
    }
    for command in ["STATE HEADRESET 1 -10 5", "STATE HEADRESETX 1 10 -5"] {
        let reply = trace.request(reader, command)?;
        ensure!(snapshot(&reply)?["phase"] == "READY", "custom angle reset failed");
        assertions += 1;
    }
    let reset = trace.request(reader, "STATE HEADRESET 1")?;
    let start = trace.request(reader, "STATE START")?;
    ensure!(snapshot(&start)?["phase"] == "RUNNING" && start["state"]["ms"] == 0, "explicit START failed");
    let stop = trace.request(reader, "STATE STOP")?;
    ensure!(snapshot(&stop)?["phase"] == "RUNNING", "STOP changed episode lifecycle");
    let during = trace.request(reader, "STATE HEADRESETX 2")?;
    ensure!(snapshot(&during)?["phase"] == "READY" && snapshot(&during)?["episode_id"] != snapshot(&reset)?["episode_id"], "reset during running failed");
    trace.request(reader, "STATE START")?;
    let shared_input = std::env::var_os("CS16_CAPTURE_SHM_SESSION").is_some();
    let deadline = Instant::now() + Duration::from_secs(8);
    let mut previous: Option<Value> = None;
    let terminal = loop {
        // Renew held SHM input until the server publishes Terminal. The
        // receiver must publish neutral when it receives that final version.
        let reply = trace.request(reader, if shared_input { "STEP 1" } else { "STATE SAMPLE" })?;
        let snap = snapshot(&reply)?;
        if let Some(old) = &previous {
            if snapshot(old)?["snapshot_id"] == snap["snapshot_id"] {
                ensure!(old == &reply, "same snapshot key changed payload");
            }
        }
        if snap["phase"] == "TERMINAL" {
            ensure!(reply["state"]["ms"].as_i64().is_some_and(|v| v >= 3200), "early terminal");
            break reply;
        }
        ensure!(Instant::now() < deadline, "server failed to terminate episode");
        previous = Some(reply);
    };
    for _ in 0..8 {
        ensure!(trace.request(reader, "STATE SAMPLE")? == terminal, "terminal payload changed");
    }
    // A known Terminal must remain usable without briefly reactivating input.
    // The SHM verifier inspects publications through the successful RESET reply.
    trace.phase = "training-terminal-blocked";
    let mut blocked_commands = vec!["STEP 2", "STEP 3", "STATE STEP 0", "STATE CONTROL 1", "STATE START"];
    if std::env::var_os("CS16_CAPTURE_DIRECT_MOVEMENT").is_some() {
        blocked_commands.push("INPUT 32");
    }
    for command in blocked_commands {
        let reply = trace.request(reader, command)?;
        ensure!(reply["snapshot"] == terminal["snapshot"] && reply["state"] == terminal["state"]
            && reply["frame_bytes"] == 0 && reply.get("hip_sequence").is_none(),
            "command after Terminal did not preserve the final result: {command}: {reply}");
        assertions += 1;
    }
    trace.phase = "training-reset-recovery";
    let after = trace.request(reader, "STATE HEADRESET 0")?;
    ensure!(snapshot(&after)?["phase"] == "READY", "reset after terminal failed");
    let resumed = trace.request(reader, "STEP 1")?;
    ensure!(snapshot(&resumed)?["phase"] == "RUNNING" && resumed["hip_sequence"].is_u64(),
        "successful reset did not restore STEP: {resumed}");
    trace.request(reader, "STATE STOP")?;
    assertions += 1;

    // Let the server finish while Rust still caches Running. The next CONTROL
    // is rejected normally by the server; the bridge must fetch the final SNAP.
    trace.phase = "training-control-terminal-race";
    trace.request(reader, "STATE HEADRESETX 2")?;
    let started = trace.request(reader, "STATE START")?;
    ensure!(snapshot(&started)?["phase"] == "RUNNING", "race fixture did not start");
    std::thread::sleep(Duration::from_millis(3650));
    let raced = trace.request(reader, "STATE CONTROL 1")?;
    ensure!(snapshot(&raced)?["phase"] == "TERMINAL"
        && snapshot(&raced)?["episode_id"] == snapshot(&started)?["episode_id"],
        "CONTROL/Terminal race did not return this episode's final snapshot: {raced}");
    ensure!(trace.request(reader, "STATE STEP 0")? == raced, "race recovery did not keep receiver usable");
    ensure!(trace.request(reader, "STATE SAMPLE")? == raced, "race recovery changed final payload");
    let reset_after_race = trace.request(reader, "STATE HEADRESET 0")?;
    ensure!(snapshot(&reset_after_race)?["phase"] == "READY", "reset after race failed");
    assertions += 4;
    assertions += 13;
    trace.rows.push(json!({"phase":"training-contract-result","passed":true,"assertions":assertions,
        "terminal": terminal, "terminal_held_shm": shared_input, "scenarios_per_mode":13,"modes":3}));
    Ok(())
}

fn legacy_modes(trace: &mut Trace, reader: &mut BufReader<TcpStream>) -> Result<()> {
    trace.phase = "legacy-contract";
    let mut assertions = 0;
    for mode in ["RESET", "HEADRESET", "HEADRESETX"] {
        for scenario in 0..=12 {
            let reply = trace.request(reader, &format!("STATE {mode} {scenario}"))?;
            ensure!(reply["state"]["ms"] == 0, "legacy reset failed: {reply}");
            for name in ["legs_ms", "body_ms", "head_ms", "head_streak_ms", "longest_head_ms"] {
                ensure!(reply["state"][name] == 0, "legacy nonzero reset counter {name}");
            }
            if mode == "HEADRESETX" { ensure!(reply["state"]["miss_ms"] == 0, "legacy miss reset"); }
            ensure!(reply["snapshot"].is_null(), "legacy path unexpectedly returned v2 metadata");
            assertions += 1;
        }
    }
    trace.request(reader, "STATE HEADRESETX 2")?;
    trace.request(reader, "STATE STEP 0")?;
    let deadline = Instant::now() + Duration::from_secs(8);
    let threshold = loop {
        let reply = trace.request(reader, "STATE SAMPLE")?;
        if reply["state"]["ms"].as_i64().is_some_and(|ms| ms >= 3200) { break reply; }
        ensure!(Instant::now() < deadline, "legacy attempt did not reach threshold");
    };
    let mut later = threshold.clone();
    for _ in 0..8 { later = trace.request(reader, "STATE SAMPLE")?; }
    ensure!(later["state"]["ms"].as_i64() > threshold["state"]["ms"].as_i64(), "legacy control no longer advances after threshold");
    trace.rows.push(json!({"phase":"legacy-contract-result","passed":true,"assertions":assertions+1,
        "scenarios_per_mode":13,"modes":3,"at_threshold":threshold,"after_threshold":later}));
    Ok(())
}
