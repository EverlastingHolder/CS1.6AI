//! Контракт локального упражнения aim_hall. Никаких моделей и наград.
use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::{Duration, Instant};
use anyhow::{Context, Result, bail, ensure};
use serde_json::json;
pub const BRIDGE_ADDRESS: &str = "127.0.0.1:27034";
pub const ATTEMPT_MS: i32 = 3200;

pub struct AimBridge {
    stream: TcpStream,
    reader: BufReader<TcpStream>,
    stopped: bool,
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

impl AimBridge {
    pub fn accept(listener: &TcpListener) -> Result<Self> {
        println!("Waiting for CS aim-hall bridge on {BRIDGE_ADDRESS}");
        let stream = accept_with_timeout(listener, Duration::from_secs(120), "CS bridge connection")?;
        stream.set_read_timeout(Some(Duration::from_secs(6)))?;
        stream.set_write_timeout(Some(Duration::from_secs(6)))?;
        stream.set_nodelay(true)?;
        let reader_stream = stream.try_clone()?;
        let mut bridge = Self {
            stream,
            reader: BufReader::new(reader_stream),
            stopped: false,
        };
        ensure!(
            bridge.receive()? == ["READY"],
            "unexpected CS bridge greeting"
        );
        Ok(bridge)
    }

    pub fn receive(&mut self) -> Result<Vec<String>> {
        let mut line = String::new();
        let bytes = self
            .reader
            .read_line(&mut line)
            .context("reading CS bridge reply")?;
        ensure!(
            bytes > 0 && line.ends_with('\n'),
            "CS bridge closed or sent an incomplete reply"
        );
        let fields = line
            .split_whitespace()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        ensure!(!fields.is_empty(), "CS bridge returned an empty reply");
        if fields[0] == "ERROR" {
            bail!("CS bridge error: {fields:?}");
        }
        Ok(fields)
    }

    fn request(&mut self, command: &str) -> Result<Vec<String>> {
        writeln!(self.stream, "{command}").context("sending CS bridge command")?;
        self.stream.flush().context("flushing CS bridge command")?;
        self.receive()
    }

    pub fn state(&mut self, command: &str) -> Result<AimState> {
        let fields = self.request(command)?;
        ensure!(
            matches!(fields.len(), 10 | 11) && fields[0] == "STATE",
            "unexpected reply to {command}: {fields:?}"
        );
        let elapsed = fields[1].parse::<i32>()?;
        let yaw = fields[2].parse::<f32>()?;
        let pitch = fields[3].parse::<f32>()?;
        ensure!(
            yaw.is_finite() && pitch.is_finite(),
            "invalid aim angles: {fields:?}"
        );
        let values = fields[4..]
            .iter()
            .map(|value| value.parse::<i32>())
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let state = AimState {
            ms: elapsed,
            yaw_deg: yaw,
            pitch_deg: pitch,
            hitgroup: values[0],
            legs_ms: values[1],
            body_ms: values[2],
            head_ms: values[3],
            head_streak_ms: values[4],
            longest_head_ms: values[5],
            miss_ms: values.get(6).copied(),
        };
        ensure!(
            state.ms >= 0 && (0..=10).contains(&state.hitgroup),
            "invalid aim telemetry: {fields:?}"
        );
        ensure!(
            state.legs_ms >= 0 && state.body_ms >= 0 && state.head_ms >= 0,
            "negative hit-group score: {fields:?}"
        );
        ensure!(
            state.miss_ms.is_none_or(|miss_ms| miss_ms >= 0),
            "negative miss duration: {fields:?}"
        );
        ensure!(
            state.head_streak_ms >= 0
                && state.head_streak_ms <= state.longest_head_ms
                && state.longest_head_ms <= state.head_ms,
            "invalid head streak telemetry: {fields:?}"
        );
        Ok(state)
    }

    pub fn wait_for_player(&mut self) -> Result<()> {
        let deadline = Instant::now() + Duration::from_secs(120);
        while Instant::now() < deadline {
            match self.request("STATUS")?.as_slice() {
                [status, live] if status == "STATUS" && live == "1" => return Ok(()),
                [status, live] if status == "STATUS" && live == "0" => {
                    thread::sleep(Duration::from_millis(350))
                }
                fields => bail!("unexpected server status: {fields:?}"),
            }
        }
        bail!("no live player joined the aim-hall server")
    }

    pub fn stop(&mut self) {
        if !self.stopped {
            let _ = self.request("STEP 0");
            self.stopped = true;
        }
    }
}

impl Drop for AimBridge {
    fn drop(&mut self) {
        self.stop();
    }
}

pub fn state_json(state: AimState) -> serde_json::Value {
    json!({
        "ms": state.ms,
        "yaw": state.yaw_deg,
        "pitch": state.pitch_deg,
        "hitgroup": state.hitgroup,
        "legs_ms": state.legs_ms,
        "body_ms": state.body_ms,
        "head_ms": state.head_ms,
        "head_streak_ms": state.head_streak_ms,
        "longest_head_ms": state.longest_head_ms,
        "miss_ms": state.miss_ms,
    })
}

fn accept_with_timeout(
    listener: &TcpListener,
    timeout: Duration,
    description: &str,
) -> Result<TcpStream> {
    listener.set_nonblocking(true)?;
    let deadline = Instant::now() + timeout;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false)?;
                listener.set_nonblocking(false)?;
                return Ok(stream);
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                ensure!(
                    Instant::now() < deadline,
                    "timed out waiting for {description}"
                );
                thread::sleep(Duration::from_millis(100));
            }
            Err(error) => return Err(error).with_context(|| format!("accepting {description}")),
        }
    }
}

