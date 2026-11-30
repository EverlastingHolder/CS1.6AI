//! Small line-oriented endpoint for reading fresh native game frames.

use std::io::{self, BufRead, Write};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use serde_json::json;

use crate::capture::FrameCapture;
use crate::window::WindowTarget;

const CAPTURE_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Copy)]
struct Options {
    target: WindowTarget,
}

impl Options {
    fn parse(arguments: impl Iterator<Item = String>) -> Result<Option<Self>> {
        let mut hwnd = None;
        let mut pid = None;
        let mut arguments = arguments;

        while let Some(option) = arguments.next() {
            match option.as_str() {
                "--help" => {
                    println!("duel-vision record --window HWND --pid PID");
                    return Ok(None);
                }
                "--window" => {
                    ensure!(hwnd.is_none(), "Duplicate option --window");
                    hwnd = Some(
                        arguments
                            .next()
                            .context("Missing value for --window")?
                            .parse::<isize>()
                            .context("Invalid window handle")?,
                    );
                }
                "--pid" => {
                    ensure!(pid.is_none(), "Duplicate option --pid");
                    pid = Some(
                        arguments
                            .next()
                            .context("Missing value for --pid")?
                            .parse::<u32>()
                            .context("Invalid process ID")?,
                    );
                }
                _ => bail!("Unknown record option {option}"),
            }
        }

        let hwnd = hwnd.context("Missing option --window")?;
        let pid = pid.context("Missing option --pid")?;
        let target = WindowTarget::from_hwnd(hwnd)?;
        ensure!(
            target.pid == pid,
            "Window does not belong to the selected process"
        );
        Ok(Some(Self { target }))
    }
}

/// Runs a fresh-frame endpoint. Each `frame` command writes one JSON header line
/// followed by exactly `width * height * 3` tightly packed RGB bytes.
pub fn run(arguments: impl Iterator<Item = String>) -> Result<()> {
    let Some(options) = Options::parse(arguments)? else {
        return Ok(());
    };

    let mut capture = FrameCapture::new(options.target)?;
    write_json_line(
        &mut io::stdout().lock(),
        &json!({
            "event": "ready",
            "backend": "DXGI Desktop Duplication",
            "pixel_format": "RGB8",
            "timestamp": "DXGI LastPresentTime QPC ticks",
        }),
    )?;

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut output = stdout.lock();
    for line in stdin.lock().lines() {
        match line?.trim() {
            "frame" => {
                let frame = capture.capture_fresh(CAPTURE_TIMEOUT)?;
                let rgb = bgra_to_rgb(&frame.bgra)?;
                let byte_count = rgb.len();
                write_json_line(
                    &mut output,
                    &json!({
                        "event": "frame",
                        "width": frame.width,
                        "height": frame.height,
                        "present_time": frame.last_present_time,
                        "accumulated_frames": frame.accumulated_frames,
                        "bytes": byte_count,
                    }),
                )?;
                output.write_all(&rgb).context("writing RGB frame bytes")?;
                output.flush().context("flushing RGB frame bytes")?;
            }
            "quit" => return Ok(()),
            command => bail!("Expected frame or quit, got {command}"),
        }
    }
    Ok(())
}

fn write_json_line(output: &mut impl Write, value: &serde_json::Value) -> Result<()> {
    serde_json::to_writer(&mut *output, value).context("writing record protocol JSON")?;
    output
        .write_all(b"\n")
        .context("writing record protocol newline")?;
    output.flush().context("flushing record protocol JSON")?;
    Ok(())
}

fn bgra_to_rgb(bgra: &[u8]) -> Result<Vec<u8>> {
    ensure!(bgra.len() % 4 == 0, "BGRA frame has an incomplete pixel");
    let capacity = bgra
        .len()
        .checked_div(4)
        .and_then(|pixels| pixels.checked_mul(3))
        .context("RGB frame size overflow")?;
    let mut rgb = Vec::with_capacity(capacity);
    for pixel in bgra.chunks_exact(4) {
        rgb.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
    }
    Ok(rgb)
}

#[cfg(test)]
mod tests {
    use super::bgra_to_rgb;

    #[test]
    fn converts_bgra_pixels_to_tightly_packed_rgb() {
        assert_eq!(
            bgra_to_rgb(&[3, 2, 1, 255, 30, 20, 10, 0]).unwrap(),
            [1, 2, 3, 10, 20, 30]
        );
    }

    #[test]
    fn rejects_partial_bgra_pixels() {
        assert!(bgra_to_rgb(&[1, 2, 3]).is_err());
    }
}
