use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use dxgi_capture_rs::{CaptureError, DXGIManager};

use crate::window::{ClientRect, WindowTarget};

/// One newly presented frame, cropped to the selected window's client area.
/// Pixels are packed BGRA8, row-major, with no row padding.
#[derive(Clone, Debug)]
pub struct CapturedFrame {
    pub width: u32,
    pub height: u32,
    pub bgra: Vec<u8>,
    /// Number of desktop presents accumulated by DXGI before this newest frame.
    pub accumulated_frames: u32,
    /// QPC timestamp from DXGI metadata; useful for logs and uniqueness checks.
    pub last_present_time: i64,
}

pub struct FrameCapture {
    target: WindowTarget,
    manager: DXGIManager,
    display_width: usize,
    display_height: usize,
    last_present_time: Option<i64>,
}

impl FrameCapture {
    /// Opens DXGI Desktop Duplication for the primary display and validates the
    /// target's current client rectangle against that display.
    pub fn new(target: WindowTarget) -> Result<Self> {
        target.ensure_focused()?;
        let rect = target.client_rect_on_primary()?;
        let mut manager = DXGIManager::new(1000).context("initializing DXGI duplication")?;
        manager.set_capture_source_index(0);
        let (display_width, display_height) = manager.geometry();
        ensure!(
            display_width > 0 && display_height > 0,
            "DXGI returned an empty primary display"
        );
        validate_crop(rect, display_width, display_height)?;
        Ok(Self {
            target,
            manager,
            display_width,
            display_height,
            last_present_time: None,
        })
    }

    /// Waits at most `timeout` for a DXGI present with a new QPC timestamp.
    /// If DXGI reports accumulated frames, returns just the newest actual desktop
    /// image and carries the count in `CapturedFrame::accumulated_frames`.
    pub fn capture_fresh(&mut self, timeout: Duration) -> Result<CapturedFrame> {
        ensure!(!timeout.is_zero(), "capture timeout must be nonzero");
        let deadline = Instant::now() + timeout;
        loop {
            self.target.ensure_focused()?;
            let rect = self.target.client_rect_on_primary()?;
            validate_crop(rect, self.display_width, self.display_height)?;
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                bail!("timed out waiting for a fresh desktop frame");
            }
            let wait_ms = remaining.as_millis().clamp(1, 1000) as u32;
            self.manager.set_timeout_ms(wait_ms);
            let (bgra, (width, height), metadata) = match self
                .manager
                .capture_frame_components_with_metadata()
            {
                Ok(frame) => frame,
                Err(CaptureError::Timeout) if Instant::now() < deadline => continue,
                Err(CaptureError::Timeout) => bail!("timed out waiting for a fresh desktop frame"),
                Err(error) => return Err(error).context("capturing DXGI desktop frame"),
            };
            ensure!(
                (width, height) == (self.display_width, self.display_height),
                "primary display geometry changed during capture"
            );
            ensure!(
                bgra.len() == width * height * 4,
                "DXGI returned malformed BGRA buffer"
            );
            if metadata.last_present_time <= 0
                || self
                    .last_present_time
                    .is_some_and(|last| metadata.last_present_time <= last)
            {
                if Instant::now() >= deadline {
                    bail!("timed out waiting for a distinct DXGI present");
                }
                continue;
            }
            let cropped_bgra = crop_bgra(bgra, width, height, rect)?;
            self.target.ensure_focused()?;
            let current_rect = self.target.client_rect_on_primary()?;
            ensure!(
                current_rect == rect,
                "game client moved during frame capture"
            );
            self.last_present_time = Some(metadata.last_present_time);
            return Ok(CapturedFrame {
                width: rect.width,
                height: rect.height,
                bgra: cropped_bgra,
                accumulated_frames: metadata.accumulated_frames,
                last_present_time: metadata.last_present_time,
            });
        }
    }
}

fn validate_crop(rect: ClientRect, display_width: usize, display_height: usize) -> Result<()> {
    ensure!(
        rect.width > 0 && rect.height > 0,
        "game client area is empty"
    );
    let right = (rect.left as usize)
        .checked_add(rect.width as usize)
        .context("client crop coordinate overflow")?;
    let bottom = (rect.top as usize)
        .checked_add(rect.height as usize)
        .context("client crop coordinate overflow")?;
    ensure!(
        right <= display_width && bottom <= display_height,
        "game client area is outside the captured primary display"
    );
    Ok(())
}

fn crop_bgra(
    bytes: Vec<u8>,
    source_width: usize,
    source_height: usize,
    rect: ClientRect,
) -> Result<Vec<u8>> {
    let width = rect.width as usize;
    let height = rect.height as usize;
    let crop_bytes = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(4))
        .context("BGRA crop size overflow")?;
    if rect.left == 0 && rect.top == 0 && width == source_width && height == source_height {
        ensure!(
            bytes.len() == crop_bytes,
            "full-screen BGRA buffer has an unexpected size"
        );
        // Move the owned DXGI buffer directly: full-screen clients need no copy.
        return Ok(bytes);
    }

    let row_bytes = width * 4;
    let mut cropped = vec![0; crop_bytes];
    for y in rect.top as usize..rect.top as usize + height {
        let start = (y * source_width + rect.left as usize) * 4;
        let output_start = (y - rect.top as usize) * row_bytes;
        cropped[output_start..output_start + row_bytes]
            .copy_from_slice(&bytes[start..start + row_bytes]);
    }
    ensure!(
        cropped.len() == crop_bytes,
        "cropped BGRA buffer has an unexpected size"
    );
    Ok(cropped)
}
