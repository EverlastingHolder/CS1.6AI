//! Контракт локального упражнения aim_hall. Никаких моделей и наград.
use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::thread;
use std::time::{Duration, Instant};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};

pub const BRIDGE_ADDRESS: &str = "127.0.0.1:27034";
pub const ATTEMPT_MS: i32 = 3200;
const MAX_LINE_BYTES: usize = 512;
const MAX_ID: u32 = i32::MAX as u32;

pub struct AimBridge {
    stream: TcpStream,
    reader: BufReader<TcpStream>,
    connection_closed: bool,
    stop_sent: bool,
    v2: bool,
    handshake_complete: bool,
    token: Option<String>,
    last_snapshot: Option<Snapshot>,
    last_received_line: Option<String>,
    terminal_latched: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct AimState {
    pub ms: i32,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub hitgroup: i32,
    pub legs_ms: i32,
    pub body_ms: i32,
    pub head_ms: i32,
    pub head_streak_ms: i32,
    pub longest_head_ms: i32,
    pub miss_ms: Option<i32>,
}

#[derive(Clone, Debug)]
struct Snapshot {
    episode: u32,
    snapshot: u32,
    frame: u32,
    phase: String,
    state: AimState,
    raw: String,
    json: Value,
}

impl Snapshot {
    fn terminal(&self) -> bool { self.phase == "TERMINAL" }
}

impl AimBridge {
    pub fn accept(listener: &TcpListener) -> Result<Self> {
        println!("Waiting for CS aim-hall bridge on {BRIDGE_ADDRESS}");
        let stream = accept_with_timeout(listener, Duration::from_secs(120), "CS bridge connection")?;
        let protocol = std::env::var("CS16_TRAINING_PROTOCOL").unwrap_or_else(|_| "legacy".to_owned());
        ensure!(protocol == "legacy" || protocol == "2", "CS16_TRAINING_PROTOCOL must be unset or 2");
        Self::from_connected_stream(stream, protocol == "2")
    }

    fn from_connected_stream(stream: TcpStream, v2: bool) -> Result<Self> {
        stream.set_read_timeout(Some(Duration::from_secs(6)))?;
        stream.set_write_timeout(Some(Duration::from_secs(6)))?;
        stream.set_nodelay(true)?;
        let reader_stream = stream.try_clone()?;
        let mut bridge = Self {
            stream,
            reader: BufReader::new(reader_stream),
            connection_closed: true,
            stop_sent: false,
            v2,
            handshake_complete: false,
            token: None,
            last_snapshot: None,
            last_received_line: None,
            terminal_latched: false,
        };
        let greeting = if v2 { vec!["READY".to_owned(), "2".to_owned()] } else { vec!["READY".to_owned()] };
        ensure!(bridge.receive()? == greeting, "unexpected CS bridge greeting");
        if v2 {
            let token = generate_token()?;
            let reply = bridge.request_unchecked(&format!("HELLO {token}"))?;
            ensure!(reply == ["HELLO_OK", token.as_str()], "CS bridge HELLO token mismatch: {reply:?}");
            bridge.token = Some(token);
        }
        bridge.handshake_complete = true;
        bridge.connection_closed = false;
        Ok(bridge)
    }

    pub fn is_v2(&self) -> bool { self.v2 }

    pub fn receive(&mut self) -> Result<Vec<String>> {
        let fields = self.receive_raw()?;
        ensure!(!is_server_error(&fields), "CS bridge error: {fields:?}");
        Ok(fields)
    }

    fn receive_raw(&mut self) -> Result<Vec<String>> {
        let result = if self.v2 {
            read_bounded_line(&mut self.reader).map_err(anyhow::Error::from)
        } else {
            let mut line = String::new();
            self.reader.read_line(&mut line).map(|n| {
                if n == 0 || !line.ends_with('\n') { return Err(std::io::Error::new(ErrorKind::UnexpectedEof, "incomplete CS bridge reply")); }
                if !line.is_ascii() { return Err(std::io::Error::new(ErrorKind::InvalidData, "non-ASCII CS bridge reply")); }
                Ok(line.trim_end_matches('\n').to_owned())
            }).and_then(|r| r).map_err(anyhow::Error::from)
        };
        let line = match result {
            Ok(line) => line,
            Err(error) => { self.close_after_protocol_error(); return Err(error).context("reading CS bridge reply"); }
        };
        let fields = line.split_ascii_whitespace().map(str::to_owned).collect::<Vec<_>>();
        self.last_received_line = Some(line);
        ensure!(!fields.is_empty(), "CS bridge returned an empty reply");
        Ok(fields)
    }

    fn request_unchecked(&mut self, command: &str) -> Result<Vec<String>> {
        ensure!(command.is_ascii() && !command.contains(['\n', '\r']), "invalid CS bridge command");
        if let Err(error) = writeln!(self.stream, "{command}") {
            self.close_after_protocol_error();
            return Err(error).context("sending CS bridge command");
        }
        if let Err(error) = self.stream.flush() {
            self.close_after_protocol_error();
            return Err(error).context("flushing CS bridge command");
        }
        self.receive()
    }

    fn request_raw(&mut self, command: &str) -> Result<Vec<String>> {
        ensure!(!self.connection_closed, "CS bridge session is closed");
        ensure!(command.is_ascii() && !command.contains(['\n', '\r']), "invalid CS bridge command");
        if let Err(error) = writeln!(self.stream, "{command}") {
            self.close_after_protocol_error();
            return Err(error).context("sending CS bridge command");
        }
        if let Err(error) = self.stream.flush() {
            self.close_after_protocol_error();
            return Err(error).context("flushing CS bridge command");
        }
        self.receive_raw()
    }

    fn request(&mut self, command: &str) -> Result<Vec<String>> {
        ensure!(!self.connection_closed, "CS bridge session is closed");
        self.request_unchecked(command)
    }

    fn close_after_protocol_error(&mut self) {
        let _ = self.stream.shutdown(Shutdown::Both);
        self.connection_closed = true;
        self.handshake_complete = false;
    }

    pub fn state(&mut self, command: &str) -> Result<AimState> {
        if !self.v2 { return self.legacy_state(command); }
        let command = command.strip_prefix("STATE ").unwrap_or(command).trim();
        match command {
            "SAMPLE" => self.sample(),
            "START" => { self.start_if_ready()?; self.cached_state() },
            "TIMINGDUMP" => { self.diagnostic_dump()?; self.cached_state() },
            "STOP" => {
                let response = self.request("STOP")?;
                ensure!(response == ["OK", "STOP"], "unexpected STOP reply: {response:?}");
                let state = self.sample()?;
                self.stop_sent = true;
                Ok(state)
            }
            _ if command.starts_with("STEP ") => {
                let action = command.strip_prefix("STEP ").unwrap();
                validate_control_action(action)?;
                if self.terminal_latched || self.last_snapshot.as_ref().is_some_and(Snapshot::terminal) {
                    return self.cached_state();
                }
                self.control(&format!("CONTROL {action}"))?;
                self.stop_sent = false;
                self.cached_state()
            }
            _ if command.starts_with("CONTROL ") => {
                validate_control_action(command.strip_prefix("CONTROL ").unwrap())?;
                if self.terminal_latched || self.last_snapshot.as_ref().is_some_and(Snapshot::terminal) {
                    return self.cached_state();
                }
                self.control(command)?;
                self.stop_sent = false;
                self.cached_state()
            }
            _ => self.reset_state(command),
        }
    }

    fn legacy_state(&mut self, command: &str) -> Result<AimState> {
        self.stop_sent = false;
        let fields = self.request(command)?;
        ensure!(matches!(fields.len(), 8 | 10 | 11) && fields[0] == "STATE", "unexpected reply to {command}: {fields:?}");
        let elapsed = fields[1].parse::<i32>()?;
        let yaw = fields[2].parse::<f32>()?;
        let pitch = fields[3].parse::<f32>()?;
        ensure!(yaw.is_finite() && pitch.is_finite(), "invalid aim angles: {fields:?}");
        let values = fields[4..].iter().map(|value| value.parse::<i32>()).collect::<std::result::Result<Vec<_>, _>>()?;
        let state = AimState { ms: elapsed, yaw_deg: yaw, pitch_deg: pitch, hitgroup: values[0], legs_ms: values[1], body_ms: values[2], head_ms: values[3], head_streak_ms: values.get(4).copied().unwrap_or(0), longest_head_ms: values.get(5).copied().unwrap_or(0), miss_ms: values.get(6).copied() };
        validate_aim_state(&state)?;
        Ok(state)
    }

    fn reset_state(&mut self, input: &str) -> Result<AimState> {
        let mut words = input.split_ascii_whitespace();
        let first = words.next().context("empty v2 state command")?;
        let (mode, scenario, extras) = match first {
            "RESET" => {
                let mut args = words.collect::<Vec<_>>();
                ensure!(!args.is_empty(), "RESET requires scenario");
                let mode = if matches!(args[0], "NORMAL" | "HEAD" | "HEADX") { args.remove(0) } else { "NORMAL" };
                ensure!(!args.is_empty(), "RESET mode requires scenario");
                (mode, args.remove(0), args)
            }
            "HEADRESET" => ("HEAD", words.next().context("HEADRESET requires scenario")?, words.collect::<Vec<_>>()),
            "HEADRESETX" => ("HEADX", words.next().context("HEADRESETX requires scenario")?, words.collect::<Vec<_>>()),
            _ => bail!("unsupported v2 state command: {input}"),
        };
        let scenario = scenario.parse::<u32>().context("invalid reset scenario")?;
        ensure!(scenario <= 12, "reset scenario out of range");
        ensure!(extras.len() == 0 || extras.len() == 2, "reset accepts either zero or two view angles");
        for extra in &extras { let angle = extra.parse::<f32>()?; ensure!(angle.is_finite() && (-30.0..=30.0).contains(&angle), "reset angle out of range"); }
        let command = if extras.is_empty() { format!("RESET {mode} {scenario}") } else { format!("RESET {mode} {scenario} {} {}", extras[0], extras[1]) };
        let reply = self.request(&command)?;
        if reply.first().is_some_and(|field| field == "SNAP") { self.cache_snapshot(&reply)?; }
        else {
            ensure!(reply.first().is_some_and(|x| x == "OK" || x == "STATUS"), "unexpected RESET reply: {reply:?}");
            self.read_sample()?;
        }
        ensure!(self.last_snapshot.as_ref().is_some_and(|snapshot| snapshot.phase == "READY"), "RESET did not enter READY");
        self.terminal_latched = false;
        self.stop_sent = false;
        self.cached_state()
    }

    fn control(&mut self, command: &str) -> Result<()> {
        let episode = self.last_snapshot.as_ref().filter(|snapshot| snapshot.phase == "RUNNING").map(|snapshot| snapshot.episode);
        let response = self.request_raw(command)?;
        if is_terminal_control_rejection(&response, episode) {
            self.terminal_latched = true;
            let expected_episode = episode.context("CONTROL terminal rejection without a cached RUNNING episode")?;
            let state = self.sample()?;
            let snapshot = self.last_snapshot.as_ref().context("CONTROL terminal rejection without a confirmed snapshot")?;
            ensure!(snapshot.episode == expected_episode && snapshot.phase == "TERMINAL",
                "CONTROL terminal rejection was not confirmed by a same-episode TERMINAL SNAP");
            ensure!(state.ms >= ATTEMPT_MS, "confirmed TERMINAL SNAP is before terminal threshold");
            return Ok(());
        }
        ensure!(!is_server_error(&response), "CS bridge error: {response:?}");
        if response.first().is_some_and(|field| field == "SNAP") {
            self.cache_snapshot(&response)?;
        } else {
            ensure!(response == ["OK", "CONTROL"], "unexpected CONTROL reply: {response:?}");
            self.sample()?;
        }
        Ok(())
    }

    fn sample(&mut self) -> Result<AimState> {
        self.read_sample()?;
        self.cached_state()
    }

    fn read_sample(&mut self) -> Result<()> {
        let fields = self.request("SAMPLE")?;
        ensure!(fields.first().is_some_and(|field| field == "SNAP"), "unexpected SAMPLE reply: {fields:?}");
        self.cache_snapshot(&fields)
    }

    fn cache_snapshot(&mut self, fields: &[String]) -> Result<()> {
        ensure!(fields.first().is_some_and(|field| field == "SNAP"), "expected SNAP payload: {fields:?}");
        let token = self.token.as_deref().context("v2 bridge has no handshake token")?;
        let raw = self.last_received_line.as_deref().context("missing SNAP wire payload")?;
        let parsed = match parse_snapshot(raw, token, self.last_snapshot.as_ref()) {
            Ok(snapshot) => snapshot,
            Err(error) => { self.close_after_protocol_error(); return Err(error); }
        };
        if parsed.terminal() { self.terminal_latched = true; }
        self.last_snapshot = Some(parsed);
        Ok(())
    }

    pub fn snapshot_json(&self) -> Option<Value> {
        if !self.v2 { return None; }
        self.cached_state().ok()?;
        self.last_snapshot.as_ref().map(|snapshot| snapshot.json.clone())
    }

    fn cached_state(&self) -> Result<AimState> {
        let snapshot = self.last_snapshot.as_ref().context("no v2 snapshot is available yet")?;
        ensure!(!self.terminal_latched || snapshot.terminal(), "known Terminal has no confirmed final snapshot");
        Ok(snapshot.state)
    }

    pub fn is_terminal(&self, state: &AimState) -> bool {
        if !self.v2 { return state.ms >= ATTEMPT_MS; }
        self.last_snapshot.as_ref().is_some_and(Snapshot::terminal)
    }

    pub fn wait_for_player(&mut self) -> Result<()> {
        let deadline = Instant::now() + Duration::from_secs(120);
        while Instant::now() < deadline {
            if self.v2 {
                let (phase, ready) = self.status()?;
                if ready { return Ok(()); }
                if matches!(phase.as_str(), "UNAVAILABLE" | "ABORTED" | "READY" | "TERMINAL") {
                    let response = self.request("PREPARE")?;
                    parse_status(&response)?;
                }
            } else {
                match self.request("STATUS")?.as_slice() {
                    [status, live] if status == "STATUS" && live == "1" => return Ok(()),
                    [status, live] if status == "STATUS" && live == "0" => (),
                    fields => bail!("unexpected server status: {fields:?}"),
                }
            }
            thread::sleep(Duration::from_millis(350));
        }
        bail!("no ready player joined the aim-hall server")
    }

    fn status(&mut self) -> Result<(String, bool)> {
        let response = self.request("STATUS")?;
        let (phase, ready, _) = parse_status(&response)?;
        Ok((phase, ready))
    }

    pub fn start_if_ready(&mut self) -> Result<bool> {
        if !self.v2 { return Ok(true); }
        self.stop_sent = false;
        if self.terminal_latched || self.last_snapshot.as_ref().is_some_and(Snapshot::terminal) {
            self.terminal_latched = true;
            return Ok(false);
        }
        let phase = if let Some(snapshot) = self.last_snapshot.as_ref() { snapshot.phase.clone() } else { self.status()?.0 };
        match phase.as_str() {
            "RUNNING" => return Ok(true),
            "TERMINAL" => { self.terminal_latched = true; return Ok(false); }
            "READY" => (),
            other => bail!("cannot START v2 episode in phase {other}"),
        }
        let response = self.request("START")?;
        ensure!(response.first().is_some_and(|field| field == "SNAP" || field == "OK"), "unexpected START reply: {response:?}");
        if response.first().is_some_and(|field| field == "SNAP") { self.cache_snapshot(&response)?; }
        else { self.sample()?; }
        ensure!(self.last_snapshot.as_ref().is_some_and(|snapshot| snapshot.phase == "RUNNING"), "START did not enter RUNNING");
        Ok(true)
    }

    pub fn diagnostic_dump(&mut self) -> Result<()> {
        ensure!(self.v2, "TIMINGDUMP is available only in v2");
        ensure!(self.request("TIMINGDUMP")? == ["DIAG", "DUMPED"], "unexpected TIMINGDUMP reply");
        Ok(())
    }

    pub fn stop(&mut self) {
        if !self.connection_closed && !self.stop_sent {
            if self.v2 { let _ = self.request("STOP"); } else { let _ = self.request("STEP 0"); }
            self.stop_sent = true;
        }
    }
}

impl Drop for AimBridge {
    fn drop(&mut self) {
        self.stop();
        if self.v2 && self.handshake_complete {
            let _ = self.request_unchecked("QUIT");
        }
    }
}

pub fn state_json(state: AimState) -> Value {
    json!({ "ms": state.ms, "yaw": state.yaw_deg, "pitch": state.pitch_deg,
        "hitgroup": state.hitgroup, "legs_ms": state.legs_ms, "body_ms": state.body_ms,
        "head_ms": state.head_ms, "head_streak_ms": state.head_streak_ms,
        "longest_head_ms": state.longest_head_ms, "miss_ms": state.miss_ms })
}

fn parse_status(fields: &[String]) -> Result<(String, bool, u32)> {
    ensure!(fields.len() == 5 && fields[0] == "STATUS", "invalid v2 STATUS reply: {fields:?}");
    let phase = fields[1].as_str();
    ensure!(matches!(phase, "UNAVAILABLE" | "RESETTING" | "READY" | "RUNNING" | "TERMINAL" | "ABORTED"), "unknown v2 status phase: {phase}");
    ensure!(matches!(fields[2].as_str(), "0" | "1"), "invalid STATUS entities_ready: {fields:?}");
    let episode = fields[3].parse::<u32>()?;
    ensure!(episode <= MAX_ID && !fields[4].is_empty(), "invalid STATUS episode/reason: {fields:?}");
    Ok((phase.to_owned(), fields[2] == "1", episode))
}

fn is_server_error(fields: &[String]) -> bool {
    fields.first().is_some_and(|field| matches!(field.as_str(), "ERR" | "ERROR"))
}

fn validate_control_action(text: &str) -> Result<()> {
    ensure!(!text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit()), "invalid CONTROL action");
    ensure!(text.parse::<u32>()? <= 8, "CONTROL action out of range");
    Ok(())
}

fn is_terminal_control_rejection(fields: &[String], running_episode: Option<u32>) -> bool {
    let Some(episode) = running_episode else { return false; };
    fields.len() == 4 && fields[0] == "ERR" && fields[1] == "CONTROL"
        && fields[2] == "TERMINAL" && fields[3] == episode.to_string()
}

fn parse_snapshot(line: &str, token: &str, previous: Option<&Snapshot>) -> Result<Snapshot> {
    ensure!(line.is_ascii() && !line.contains(['\n', '\r']), "SNAP is not one ASCII line");
    let fields = line.split_ascii_whitespace().collect::<Vec<_>>();
    ensure!(fields.len() == 20 && fields[0] == "SNAP", "SNAP must contain exactly 20 fields: {line}");
    ensure!(fields[1].len() == 32 && fields[1].bytes().all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()), "invalid SNAP session token");
    let session = fields[1].to_owned();
    ensure!(session == token, "SNAP session does not match HELLO token");
    let episode = positive_id(fields[2], "episode")?;
    let snapshot_id = positive_id(fields[3], "snapshot")?;
    let frame = positive_id(fields[4], "frame")?;
    let game_time_s = fields[5].parse::<f64>()?;
    ensure!(game_time_s.is_finite() && game_time_s >= 0.0, "invalid SNAP game_time_s");
    let phase = fields[6];
    ensure!(matches!(phase, "READY" | "RUNNING" | "TERMINAL"), "invalid SNAP phase: {phase}");
    let mode = fields[7];
    ensure!(matches!(mode, "NORMAL" | "HEAD" | "HEADX"), "invalid SNAP mode: {mode}");
    let scenario = fields[8].parse::<u32>()?;
    let duration_limit_ms = fields[9].parse::<u32>()?;
    let elapsed = fields[10].parse::<i32>()?;
    let yaw = fields[11].parse::<f32>()?;
    let pitch = fields[12].parse::<f32>()?;
    let hitgroup = fields[13].parse::<i32>()?;
    let legs = fields[14].parse::<i32>()?;
    let body = fields[15].parse::<i32>()?;
    let head = fields[16].parse::<i32>()?;
    let miss = fields[17].parse::<i32>()?;
    let streak = fields[18].parse::<i32>()?;
    let longest = fields[19].parse::<i32>()?;
    ensure!(scenario <= 12 && duration_limit_ms == ATTEMPT_MS as u32 && elapsed >= 0, "invalid SNAP counters or duration");
    ensure!(yaw.is_finite() && pitch.is_finite() && yaw.abs() <= 100_000.0 && pitch.abs() <= 100_000.0 && (0..=10).contains(&hitgroup), "invalid SNAP angle/hitgroup");
    ensure!([legs, body, head, miss, streak, longest].iter().all(|n| *n >= 0), "negative SNAP counter");
    ensure!(streak <= longest && longest <= head, "invalid SNAP head streak invariant");
    ensure!(i64::from(legs) + i64::from(body) + i64::from(head) + i64::from(miss) <= i64::from(elapsed), "SNAP score exceeds elapsed time");
    ensure!(phase != "READY" || (elapsed == 0 && legs == 0 && body == 0 && head == 0 && miss == 0 && streak == 0 && longest == 0), "READY SNAP must have zero elapsed and counters");
    ensure!(phase != "RUNNING" || elapsed < duration_limit_ms as i32, "RUNNING SNAP is at or beyond terminal threshold");
    ensure!(phase != "TERMINAL" || elapsed >= duration_limit_ms as i32, "TERMINAL SNAP is before terminal threshold");
    let state = AimState { ms: elapsed, yaw_deg: yaw, pitch_deg: pitch, hitgroup, legs_ms: legs, body_ms: body, head_ms: head, head_streak_ms: streak, longest_head_ms: longest, miss_ms: Some(miss) };
    let raw = line.to_owned();
    if let Some(old) = previous {
        ensure!(episode >= old.episode && snapshot_id >= old.snapshot && frame >= old.frame, "SNAP identifiers regressed");
            if episode > old.episode {
                ensure!(old.episode < MAX_ID && episode == old.episode + 1, "SNAP episode id skipped or rolled over");
            }
        ensure!(game_time_s >= parse_snapshot_game_time(&old.raw)?, "SNAP game time regressed");
        if episode == old.episode {
            ensure!(fields[7] == old.json["mode"] && scenario == old.json["scenario"] && duration_limit_ms == old.json["duration_limit_ms"], "SNAP episode configuration changed");
            let legal_phase = match old.phase.as_str() {
                "READY" => matches!(phase, "READY" | "RUNNING"),
                "RUNNING" => matches!(phase, "RUNNING" | "TERMINAL"),
                "TERMINAL" => phase == "TERMINAL",
                _ => false,
            };
            ensure!(legal_phase, "illegal SNAP phase transition {} -> {phase}", old.phase);
            ensure!(elapsed >= old.state.ms, "SNAP elapsed regressed within episode");
            ensure!(legs >= old.state.legs_ms && body >= old.state.body_ms && head >= old.state.head_ms
                && miss >= old.state.miss_ms.unwrap_or_default() && longest >= old.state.longest_head_ms,
                "SNAP cumulative counter regressed within episode");
        } else {
            ensure!(phase == "READY" && elapsed == 0, "new episode must begin with a zeroed READY snapshot");
        }
        if snapshot_id == old.snapshot { ensure!(raw == old.raw, "repeated SNAP version changed payload"); }
        else {
            ensure!(snapshot_id > old.snapshot, "SNAP version did not advance");
            ensure!(!(old.terminal() && episode == old.episode), "terminal SNAP changed before reset");
        }
    }
    let json = json!({
        "session_id": session, "episode_id": episode, "snapshot_id": snapshot_id, "frame_id": frame,
        "game_time_s": game_time_s, "phase": phase, "mode": mode, "scenario": scenario,
        "duration_limit_ms": duration_limit_ms, "elapsed_ms": elapsed, "yaw": yaw, "pitch": pitch,
        "hitgroup": hitgroup, "legs_ms": legs, "body_ms": body, "head_ms": head,
        "miss_ms": miss, "head_streak_ms": streak, "longest_head_ms": longest,
    });
    Ok(Snapshot { episode, snapshot: snapshot_id, frame, phase: phase.to_owned(), state, raw, json })
}

fn parse_snapshot_game_time(raw: &str) -> Result<f64> {
    raw.split_ascii_whitespace().nth(5).context("prior SNAP has no game time")?.parse::<f64>().context("prior SNAP has invalid game time")
}

fn positive_id(text: &str, name: &str) -> Result<u32> {
    let id = text.parse::<u32>().with_context(|| format!("invalid SNAP {name} id"))?;
    ensure!(id > 0 && id <= MAX_ID, "SNAP {name} id out of range");
    Ok(id)
}

fn validate_aim_state(state: &AimState) -> Result<()> {
    ensure!(state.ms >= 0 && (0..=10).contains(&state.hitgroup), "invalid aim telemetry");
    ensure!(state.yaw_deg.is_finite() && state.pitch_deg.is_finite(), "invalid aim angles");
    ensure!(state.legs_ms >= 0 && state.body_ms >= 0 && state.head_ms >= 0, "negative hit-group score");
    ensure!(state.miss_ms.is_none_or(|value| value >= 0), "negative miss duration");
    ensure!(state.head_streak_ms >= 0 && state.head_streak_ms <= state.longest_head_ms && state.longest_head_ms <= state.head_ms, "invalid head streak telemetry");
    Ok(())
}

fn read_bounded_line<R: BufRead>(reader: &mut R) -> std::io::Result<String> {
    let mut bytes = Vec::with_capacity(MAX_LINE_BYTES);
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() { return Err(std::io::Error::new(ErrorKind::UnexpectedEof, "EOF before LF")); }
        let take = available.iter().position(|byte| *byte == b'\n').map_or(available.len(), |index| index + 1);
        if bytes.len() + take > MAX_LINE_BYTES { return Err(std::io::Error::new(ErrorKind::InvalidData, "line exceeds 512-byte limit")); }
        let has_lf = available.get(take - 1) == Some(&b'\n');
        bytes.extend_from_slice(&available[..take]);
        reader.consume(take);
        if has_lf { break; }
    }
    ensure_io_ascii(&bytes)?;
    if bytes.len() < 2 || bytes.last() != Some(&b'\n') { return Err(std::io::Error::new(ErrorKind::InvalidData, "empty or incomplete line")); }
    if bytes[..bytes.len() - 1].iter().any(|byte| *byte < 0x20 || *byte > 0x7e) { return Err(std::io::Error::new(ErrorKind::InvalidData, "invalid ASCII control byte")); }
    bytes.pop();
    Ok(String::from_utf8(bytes).expect("ASCII checked"))
}

fn ensure_io_ascii(bytes: &[u8]) -> std::io::Result<()> {
    if bytes.iter().any(|byte| *byte > 0x7f) { Err(std::io::Error::new(ErrorKind::InvalidData, "non-ASCII line")) } else { Ok(()) }
}

fn generate_token() -> Result<String> {
    let mut bytes = [0u8; 16];
    fill_system_random(&mut bytes)?;
    Ok(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

#[cfg(windows)]
fn fill_system_random(bytes: &mut [u8]) -> Result<()> {
    #[link(name = "bcrypt")]
    unsafe extern "system" { fn BCryptGenRandom(algorithm: *mut core::ffi::c_void, buffer: *mut u8, length: u32, flags: u32) -> i32; }
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x00000002;
    let status = unsafe { BCryptGenRandom(std::ptr::null_mut(), bytes.as_mut_ptr(), bytes.len() as u32, BCRYPT_USE_SYSTEM_PREFERRED_RNG) };
    ensure!(status >= 0, "BCryptGenRandom failed with NTSTATUS {status:#x}");
    Ok(())
}

#[cfg(not(windows))]
fn fill_system_random(bytes: &mut [u8]) -> Result<()> {
    use std::io::Read;
    std::fs::File::open("/dev/urandom")?.read_exact(bytes)?;
    Ok(())
}

fn accept_with_timeout(listener: &TcpListener, timeout: Duration, description: &str) -> Result<TcpStream> {
    listener.set_nonblocking(true)?;
    let deadline = Instant::now() + timeout;
    loop {
        match listener.accept() {
            Ok((stream, _)) => { stream.set_nonblocking(false)?; listener.set_nonblocking(false)?; return Ok(stream); }
            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                ensure!(Instant::now() < deadline, "timed out waiting for {description}");
                thread::sleep(Duration::from_millis(100));
            }
            Err(error) => return Err(error).with_context(|| format!("accepting {description}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wait_for_player_prepares_entities_after_terminal_invalidation() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream.write_all(b"READY 2\n").unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut hello = String::new();
            reader.read_line(&mut hello).unwrap();
            let token = hello.trim().strip_prefix("HELLO ").unwrap();
            writeln!(stream, "HELLO_OK {token}").unwrap();
            for (expected, response) in [
                ("STATUS", "STATUS TERMINAL 0 1 ENTITIES"),
                ("PREPARE", "STATUS TERMINAL 1 1 NONE"),
                ("STATUS", "STATUS TERMINAL 1 1 NONE"),
                ("STOP", "OK STOP"),
                ("QUIT", "OK QUIT"),
            ] {
                let mut command = String::new();
                reader.read_line(&mut command).unwrap();
                assert_eq!(command.trim_end(), expected);
                writeln!(stream, "{response}").unwrap();
            }
        });
        let mut bridge = AimBridge::from_connected_stream(TcpStream::connect(addr).unwrap(), true).unwrap();
        bridge.wait_for_player().unwrap();
        drop(bridge);
        server.join().unwrap();
    }

    #[test]
    fn rejected_v2_greeting_drops_without_sending_control_before_hello() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            stream.write_all(b"READY 1\n").unwrap();
            let mut reader = BufReader::new(stream);
            let mut command = String::new();
            assert_eq!(reader.read_line(&mut command).unwrap(), 0, "unexpected pre-handshake command: {command}");
        });
        assert!(AimBridge::from_connected_stream(TcpStream::connect(addr).unwrap(), true).is_err());
        server.join().unwrap();
    }
    use std::io::{BufReader, Cursor};

    const TOKEN: &str = "0123456789abcdef0123456789abcdef";
    const SNAP: &str = "SNAP 0123456789abcdef0123456789abcdef 2 11 19 123.5 RUNNING HEAD 3 3200 1600 -10.25 2.5 1 200 300 500 0 25 40";

    #[test]
    fn strict_v2_snapshot_has_exactly_twenty_fields_and_full_json() {
        let parsed = parse_snapshot(SNAP, TOKEN, None).unwrap();
        assert_eq!(parsed.state.ms, 1600);
        assert_eq!(parsed.state.miss_ms, Some(0));
        assert_eq!(parsed.json["session_id"], TOKEN);
        assert_eq!(parsed.json["snapshot_id"], 11);
        assert_eq!(parsed.json["game_time_s"], 123.5);
        assert_eq!(parsed.json["phase"], "RUNNING");
        assert_eq!(parsed.json["scenario"], 3);
    }

    #[test]
    fn parser_rejects_trailing_bad_values_and_snapshot_invariant_violations() {
        assert!(parse_snapshot(&format!("{SNAP} trailing"), TOKEN, None).is_err());
        assert!(parse_snapshot(&SNAP.replace("123.5", "NaN"), TOKEN, None).is_err());
        assert!(parse_snapshot(&SNAP.replace("0123456789abcdef0123456789abcdef", "fedcba9876543210fedcba9876543210"), TOKEN, None).is_err());
        assert!(parse_snapshot(&SNAP.replace("200 300 500", "900 900 900"), TOKEN, None).is_err());
    }

    #[test]
    fn parser_enforces_phase_duration_mode_and_cumulative_counter_invariants() {
        let ready = format!("SNAP {TOKEN} 1 1 1 10 READY NORMAL 0 3200 0 0 0 0 0 0 0 0 0 0");
        let previous = parse_snapshot(&ready, TOKEN, None).unwrap();
        let running = format!("SNAP {TOKEN} 1 2 2 11 RUNNING NORMAL 0 3200 100 0 0 0 20 30 40 10 0 0");
        let running_parsed = parse_snapshot(&running, TOKEN, Some(&previous)).unwrap();
        assert!(parse_snapshot(&running.replace("100 0 0", "3200 0 0"), TOKEN, Some(&previous)).is_err());
        assert!(parse_snapshot(&running.replace("20 30 40", "10 30 40"), TOKEN, Some(&running_parsed)).is_err());
        assert!(parse_snapshot(&running.replace("NORMAL", "HEAD"), TOKEN, Some(&running_parsed)).is_err());
        let terminal_too_early = format!("SNAP {TOKEN} 1 3 3 12 TERMINAL NORMAL 0 3200 3199 0 0 0 20 30 40 10 0 0");
        assert!(parse_snapshot(&terminal_too_early, TOKEN, Some(&running_parsed)).is_err());
        assert!(parse_snapshot(&ready.replace("3200 0 0 0 0 0 0 0 0 0", "3199 0 0 0 0 0 0 0 0 0"), TOKEN, None).is_err());
        let miss_exceeds_elapsed = format!("SNAP {TOKEN} 1 1 1 10 READY NORMAL 0 3200 0 0 0 0 0 0 0 1 0 0");
        assert!(parse_snapshot(&miss_exceeds_elapsed, TOKEN, None).is_err());
    }

    #[test]
    fn repeated_snapshot_requires_same_raw_payload_and_sequences_are_monotonic() {
        let first = parse_snapshot(SNAP, TOKEN, None).unwrap();
        assert!(parse_snapshot(SNAP, TOKEN, Some(&first)).is_ok());
        assert!(parse_snapshot(&SNAP.replace("-10.25", "-10.250"), TOKEN, Some(&first)).is_err());
        let regressed = SNAP.replace("2 11 19", "2 10 19");
        assert!(parse_snapshot(&regressed, TOKEN, Some(&first)).is_err());
    }

    #[test]
    fn bounded_reader_accepts_maximum_line_and_rejects_oversize_or_non_ascii() {
        let max = format!("{}\n", "a".repeat(MAX_LINE_BYTES - 1));
        let mut reader = BufReader::new(Cursor::new(max.into_bytes()));
        assert_eq!(read_bounded_line(&mut reader).unwrap().len(), MAX_LINE_BYTES - 1);
        let too_long = format!("{}\n", "a".repeat(MAX_LINE_BYTES));
        let mut reader = BufReader::new(Cursor::new(too_long.into_bytes()));
        assert!(read_bounded_line(&mut reader).is_err());
        let mut reader = BufReader::new(Cursor::new(vec![0xff, b'\n']));
        assert!(read_bounded_line(&mut reader).is_err());
        let mut reader = BufReader::new(Cursor::new(b"unterminated"));
        assert!(read_bounded_line(&mut reader).is_err());
    }

    #[test]
    fn v2_handshake_and_status_are_token_bound_on_loopback() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream.write_all(b"READY 2\n").unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut hello = String::new();
            reader.read_line(&mut hello).unwrap();
            let token = hello.trim().strip_prefix("HELLO ").unwrap();
            assert_eq!(token.len(), 32);
            assert!(token.bytes().all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()));
            writeln!(stream, "HELLO_OK {token}").unwrap();
            let mut status = String::new();
            reader.read_line(&mut status).unwrap();
            assert_eq!(status, "STATUS\n");
            writeln!(stream, "STATUS READY 1 0 NONE").unwrap();
        });
        let stream = TcpStream::connect(addr).unwrap();
        let mut bridge = AimBridge::from_connected_stream(stream, true).unwrap();
        assert!(bridge.is_v2());
        assert_eq!(bridge.status().unwrap(), ("READY".to_owned(), true));
        server.join().unwrap();
    }

    #[test]
    fn loopback_start_control_sample_and_stop_preserve_terminal_payload() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream.write_all(b"READY 2\n").unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut hello = String::new();
            reader.read_line(&mut hello).unwrap();
            let token = hello.trim().strip_prefix("HELLO ").unwrap();
            writeln!(stream, "HELLO_OK {token}").unwrap();
            let ready = format!("SNAP {token} 1 1 1 1.0 READY HEAD 0 3200 0 0 0 0 0 0 0 0 0 0");
            let running = format!("SNAP {token} 1 2 2 1.1 RUNNING HEAD 0 3200 0 0 0 0 0 0 0 0 0 0");
            let terminal = format!("SNAP {token} 1 3 3 1.2 TERMINAL HEAD 0 3200 3300 0 0 0 0 0 0 0 0 0");
            for (expected, response) in [
                ("RESET HEAD 0", "OK RESET".to_owned()),
                ("SAMPLE", ready),
                ("START", running.clone()),
                ("CONTROL 4", "OK CONTROL".to_owned()),
                ("SAMPLE", terminal.clone()),
                ("STOP", "OK STOP".to_owned()),
                ("SAMPLE", terminal),
                ("SAMPLE", format!("SNAP {token} 1 3 3 1.2 TERMINAL HEAD 0 3200 3300 0 0 0 0 0 0 0 0 0")),
                ("RESET NORMAL 0", "OK RESET".to_owned()),
                ("SAMPLE", format!("SNAP {token} 2 4 4 1.3 READY NORMAL 0 3200 0 0 0 0 0 0 0 0 0 0")),
                ("CONTROL 2", "OK CONTROL".to_owned()),
                ("SAMPLE", format!("SNAP {token} 2 5 5 1.4 RUNNING NORMAL 0 3200 10 0 0 0 10 0 0 0 0 0")),
                ("STOP", "OK STOP".to_owned()),
                ("QUIT", "OK QUIT".to_owned()),
            ] {
                let mut command = String::new();
                reader.read_line(&mut command).unwrap();
                assert_eq!(command.trim_end(), expected);
                writeln!(stream, "{response}").unwrap();
            }
        });
        let mut bridge = AimBridge::from_connected_stream(TcpStream::connect(addr).unwrap(), true).unwrap();
        bridge.state("RESET HEAD 0").unwrap();
        bridge.start_if_ready().unwrap();
        let state = bridge.state("STEP 4").unwrap();
        assert_eq!(state.ms, 3300);
        assert!(bridge.is_terminal(&state));
        let cached = bridge.snapshot_json().unwrap();
        assert_eq!(cached["phase"], "TERMINAL");
        assert_eq!(bridge.state("STOP").unwrap().ms, state.ms);
        assert_eq!(bridge.snapshot_json().unwrap(), cached);
        assert_eq!(bridge.state("SAMPLE").unwrap().ms, state.ms);
        assert_eq!(bridge.state("RESET 0").unwrap().ms, 0);
        assert_eq!(bridge.snapshot_json().unwrap()["episode_id"], 2);
        assert_eq!(bridge.state("CONTROL 2").unwrap().ms, 10);
        drop(bridge);
        server.join().unwrap();
    }

    #[test]
    fn terminal_gates_start_step_and_control_until_a_successful_reset() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream.write_all(b"READY 2\n").unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut hello = String::new();
            reader.read_line(&mut hello).unwrap();
            let token = hello.trim().strip_prefix("HELLO ").unwrap();
            writeln!(stream, "HELLO_OK {token}").unwrap();
            let ready = format!("SNAP {token} 1 1 1 1.0 READY HEAD 0 3200 0 0 0 0 0 0 0 0 0 0");
            let running = format!("SNAP {token} 1 2 2 1.1 RUNNING HEAD 0 3200 0 0 0 0 0 0 0 0 0 0");
            let terminal = format!("SNAP {token} 1 3 3 1.2 TERMINAL HEAD 0 3200 3200 0 0 0 0 0 0 0 0 0");
            for (expected, response) in [
                ("RESET HEAD 0", "OK RESET".to_owned()),
                ("SAMPLE", ready),
                ("START", running),
                ("CONTROL 0", "OK CONTROL".to_owned()),
                ("SAMPLE", terminal),
                ("RESET NORMAL 1", "ERR SCENARIO READY 1".to_owned()),
                ("RESET NORMAL 0", "OK RESET".to_owned()),
                ("SAMPLE", format!("SNAP {token} 2 4 4 1.3 READY NORMAL 0 3200 0 0 0 0 0 0 0 0 0 0")),
                ("STOP", "OK STOP".to_owned()),
                ("QUIT", "OK QUIT".to_owned()),
            ] {
                let mut command = String::new();
                reader.read_line(&mut command).unwrap();
                assert_eq!(command.trim_end(), expected);
                writeln!(stream, "{response}").unwrap();
            }
        });
        let mut bridge = AimBridge::from_connected_stream(TcpStream::connect(addr).unwrap(), true).unwrap();
        bridge.state("RESET HEAD 0").unwrap();
        let running = bridge.state("START").unwrap();
        assert!(!bridge.is_terminal(&running));
        let terminal = bridge.state("CONTROL 0").unwrap();
        assert!(bridge.is_terminal(&terminal));
        assert_eq!(bridge.state("STEP 0").unwrap().ms, terminal.ms);
        assert_eq!(bridge.state("CONTROL 1").unwrap().ms, terminal.ms);
        assert!(bridge.state("STEP abc").is_err());
        for command in ["CONTROL abc", "CONTROL 1 extra", "CONTROL 999", "CONTROL +1", "STEP 999"] {
            assert!(bridge.state(command).is_err(), "invalid control after Terminal succeeded: {command}");
        }
        assert!(!bridge.start_if_ready().unwrap());
        assert_eq!(bridge.state("START").unwrap().ms, terminal.ms);
        assert!(bridge.state("RESET 1").is_err());
        assert_eq!(bridge.state("CONTROL 0").unwrap().ms, terminal.ms);
        assert_eq!(bridge.state("RESET 0").unwrap().ms, 0);
        drop(bridge);
        server.join().unwrap();
    }

    fn exercise_control_terminal_race(alias: &str, rejection: &str, sample: Option<&str>, recover: bool) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let rejection = rejection.to_owned();
        let sample = sample.map(str::to_owned);
        let terminal_rejection_with_sample = rejection == "ERR CONTROL TERMINAL 1" && sample.is_some();
        let invalid_snapshot_closes = sample.as_deref().is_some_and(|line| {
            line == "MALFORMED" || line.contains(&format!("SNAP {TOKEN} 2 "))
        });
        let alias = alias.to_owned();
        let expected_alias = if alias.starts_with("STEP ") {
            alias.replacen("STEP ", "CONTROL ", 1)
        } else { alias.clone() };
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream.write_all(b"READY 2\n").unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut hello = String::new();
            reader.read_line(&mut hello).unwrap();
            let token = hello.trim().strip_prefix("HELLO ").unwrap();
            writeln!(stream, "HELLO_OK {token}").unwrap();
            let ready = format!("SNAP {token} 1 1 1 1.0 READY HEAD 0 3200 0 0 0 0 0 0 0 0 0 0");
            let running = format!("SNAP {token} 1 2 2 1.1 RUNNING HEAD 0 3200 0 0 0 0 0 0 0 0 0 0");
            for (expected, response) in [
                ("RESET HEAD 0", "OK RESET".to_owned()),
                ("SAMPLE", ready),
                ("START", running),
            ] {
                let mut command = String::new();
                reader.read_line(&mut command).unwrap();
                assert_eq!(command.trim_end(), expected);
                writeln!(stream, "{response}").unwrap();
            }
            let mut command = String::new();
            reader.read_line(&mut command).unwrap();
            assert_eq!(command.trim_end(), expected_alias);
            writeln!(stream, "{rejection}").unwrap();
            if let Some(ref sample) = sample {
                let mut command = String::new();
                reader.read_line(&mut command).unwrap();
                assert_eq!(command, "SAMPLE\n");
                writeln!(stream, "{}", sample.replace(TOKEN, token)).unwrap();
            }
            if recover {
                let mut command = String::new();
                reader.read_line(&mut command).unwrap();
                assert_eq!(command, "RESET NORMAL 0\n");
                writeln!(stream, "OK RESET").unwrap();
                let mut command = String::new();
                reader.read_line(&mut command).unwrap();
                assert_eq!(command, "SAMPLE\n");
                writeln!(stream, "SNAP {token} 2 4 4 1.3 READY NORMAL 0 3200 0 0 0 0 0 0 0 0 0 0").unwrap();
            }
            if !invalid_snapshot_closes {
                let mut command = String::new();
                reader.read_line(&mut command).unwrap();
                assert_eq!(command, "STOP\n", "rejection={rejection:?} sample={sample:?}");
                writeln!(stream, "OK STOP").unwrap();
                let mut command = String::new();
                reader.read_line(&mut command).unwrap();
                assert_eq!(command, "QUIT\n");
                writeln!(stream, "OK QUIT").unwrap();
            }
        });
        let mut bridge = AimBridge::from_connected_stream(TcpStream::connect(addr).unwrap(), true).unwrap();
        bridge.state("RESET HEAD 0").unwrap();
        bridge.state("START").unwrap();
        let result = bridge.state(&alias);
        if recover {
            assert!(result.is_ok(), "valid terminal race should return its final snapshot: {result:?}");
            assert!(bridge.is_terminal(&result.unwrap()));
            assert_eq!(bridge.state("CONTROL 3").unwrap().ms, 3200);
            assert!(!bridge.start_if_ready().unwrap());
            assert_eq!(bridge.state("RESET 0").unwrap().ms, 0);
        } else {
            assert!(result.is_err(), "non-terminal rejection/sample must remain an error");
            if terminal_rejection_with_sample {
                assert!(!bridge.start_if_ready().unwrap(), "known terminal rejection must stay latched after an unconfirmed SAMPLE");
                for command in ["STEP 0", "CONTROL 0", "START"] {
                    assert!(bridge.state(command).is_err(), "unconfirmed Terminal exposed stale success: {command}");
                }
                assert!(bridge.snapshot_json().is_none(), "unconfirmed Terminal exposed stale snapshot metadata");
            }
        }
        drop(bridge);
        server.join().unwrap();
    }

    #[test]
    fn exact_terminal_control_race_recovers_for_step_and_control_aliases() {
        let token = TOKEN;
        let terminal = format!("SNAP {token} 1 3 3 1.2 TERMINAL HEAD 0 3200 3200 0 0 0 0 0 0 0 0 0");
        exercise_control_terminal_race("STEP 0", "ERR CONTROL TERMINAL 1", Some(&terminal), true);
        exercise_control_terminal_race("CONTROL 0", "ERR CONTROL TERMINAL 1", Some(&terminal), true);
    }

    #[test]
    fn control_race_does_not_mask_other_errors_or_unconfirmed_terminal_samples() {
        let running = format!("SNAP {TOKEN} 1 3 3 1.2 RUNNING HEAD 0 3200 20 0 0 0 0 0 0 0 0 0");
        let other_episode = format!("SNAP {TOKEN} 2 3 3 1.2 TERMINAL HEAD 0 3200 3200 0 0 0 0 0 0 0 0 0");
        for error in [
            "ERR ACTION TERMINAL 1",
            "ERR CONTROL READY 1",
            "ERR CONTROL TERMINAL 2",
            "ERR CONTROL TERMINAL 1 extra",
            "ERR CONTROL TERMINAL 01",
        ] {
            exercise_control_terminal_race("CONTROL 0", error, None, false);
        }
        for sample in [&running, &other_episode, "MALFORMED"] {
            exercise_control_terminal_race("STEP 0", "ERR CONTROL TERMINAL 1", Some(sample), false);
        }
    }

    #[test]
    fn terminal_status_without_cached_snapshot_stays_latched_until_reset_recovers() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream.write_all(b"READY 2\n").unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut hello = String::new();
            reader.read_line(&mut hello).unwrap();
            let token = hello.trim().strip_prefix("HELLO ").unwrap();
            writeln!(stream, "HELLO_OK {token}").unwrap();
            for (expected, response) in [
                ("STATUS", "STATUS TERMINAL 0 1 END".to_owned()),
                ("RESET NORMAL 1", "ERR SCENARIO TERMINAL 1".to_owned()),
                ("RESET NORMAL 0", "OK RESET".to_owned()),
                ("SAMPLE", format!("SNAP {token} 2 2 2 1.1 READY NORMAL 0 3200 0 0 0 0 0 0 0 0 0 0")),
                ("START", format!("SNAP {token} 2 3 3 1.2 RUNNING NORMAL 0 3200 1 0 0 0 0 0 0 0 0 0")),
                ("STOP", "OK STOP".to_owned()),
                ("QUIT", "OK QUIT".to_owned()),
            ] {
                let mut command = String::new();
                reader.read_line(&mut command).unwrap();
                assert_eq!(command.trim_end(), expected);
                writeln!(stream, "{response}").unwrap();
            }
        });
        let mut bridge = AimBridge::from_connected_stream(TcpStream::connect(addr).unwrap(), true).unwrap();
        assert!(!bridge.start_if_ready().unwrap());
        assert!(bridge.state("CONTROL 1").is_err());
        assert!(bridge.state("RESET 1").is_err());
        assert!(!bridge.start_if_ready().unwrap());
        assert_eq!(bridge.state("RESET 0").unwrap().ms, 0);
        assert!(bridge.start_if_ready().unwrap());
        drop(bridge);
        server.join().unwrap();
    }

    #[test]
    fn wait_for_player_does_not_prepare_an_available_unavailable_phase() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream.write_all(b"READY 2\n").unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut hello = String::new();
            reader.read_line(&mut hello).unwrap();
            let token = hello.trim().strip_prefix("HELLO ").unwrap();
            writeln!(stream, "HELLO_OK {token}").unwrap();
            let mut command = String::new();
            reader.read_line(&mut command).unwrap();
            assert_eq!(command, "STATUS\n");
            stream.write_all(b"STATUS UNAVAILABLE 1 0 NONE\n").unwrap();
        });
        let mut bridge = AimBridge::from_connected_stream(TcpStream::connect(addr).unwrap(), true).unwrap();
        bridge.wait_for_player().unwrap();
        bridge.stop_sent = true;
        server.join().unwrap();
    }

    #[test]
    fn legacy_normal_eight_field_state_remains_compatible() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream.write_all(b"READY\n").unwrap();
            let mut command = String::new();
            BufReader::new(stream.try_clone().unwrap()).read_line(&mut command).unwrap();
            assert_eq!(command, "STATE RESET 0\n");
            stream.write_all(b"STATE 0 0 0 0 0 0 0\n").unwrap();
        });
        let mut bridge = AimBridge::from_connected_stream(TcpStream::connect(addr).unwrap(), false).unwrap();
        let state = bridge.state("STATE RESET 0").unwrap();
        assert_eq!(state.head_streak_ms, 0);
        assert_eq!(state.longest_head_ms, 0);
        assert_eq!(state.miss_ms, None);
        server.join().unwrap();
    }

    #[test]
    fn legacy_state_accessor_stays_the_existing_json_shape() {
        let state = AimState { ms: 0, yaw_deg: 0.0, pitch_deg: 0.0, hitgroup: 0,
            legs_ms: 0, body_ms: 0, head_ms: 0, head_streak_ms: 0,
            longest_head_ms: 0, miss_ms: None };
        assert!(state_json(state).get("ms").is_some());
    }
}

