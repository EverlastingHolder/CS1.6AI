use std::ffi::c_void;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use windows::Win32::Foundation::{HWND, RECT};
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BitBlt, CreateCompatibleDC, CreateDIBSection,
    DIB_RGB_COLORS, DeleteDC, DeleteObject, GetDC, ReleaseDC, SRCCOPY, SelectObject,
};
use windows::Win32::UI::WindowsAndMessaging::GetClientRect;

use crate::capture::CapturedFrame;
use crate::window::WindowTarget;

const POLL_INTERVAL: Duration = Duration::from_millis(40);

/// GDI client-area capture for systems where desktop duplication does not
/// produce presents reliably. A top-down BGRA DIB is reused between polls.
pub struct GdiCapture {
    target: WindowTarget,
    memory_dc: windows::Win32::Graphics::Gdi::HDC,
    bitmap: windows::Win32::Graphics::Gdi::HBITMAP,
    old_bitmap: windows::Win32::Graphics::Gdi::HGDIOBJ,
    bits: *mut c_void,
    dimensions: (u32, u32),
    last_rgb: Vec<u8>,
    started: Instant,
}

impl GdiCapture {
    pub fn new(target: WindowTarget) -> Result<Self> {
        target.ensure_focused()?;
        let rect = client_size(target)?;
        let window_dc = unsafe { GetDC(Some(hwnd(target))) };
        ensure!(!window_dc.is_invalid(), "GetDC failed for game window");
        let memory_dc = unsafe { CreateCompatibleDC(Some(window_dc)) };
        let _ = unsafe { ReleaseDC(Some(hwnd(target)), window_dc) };
        ensure!(!memory_dc.is_invalid(), "CreateCompatibleDC failed");
        let (bitmap, bits) = create_dib(memory_dc, rect.0, rect.1)?;
        let old_bitmap = unsafe { SelectObject(memory_dc, bitmap.into()) };
        ensure!(
            !old_bitmap.is_invalid(),
            "SelectObject failed for capture DIB"
        );
        Ok(Self {
            target,
            memory_dc,
            bitmap,
            old_bitmap,
            bits,
            dimensions: rect,
            last_rgb: Vec::new(),
            started: Instant::now(),
        })
    }

    /// Wait up to `timeout` for client RGB pixels to change. DIB alpha is
    /// undefined and intentionally excluded from distinct-frame comparison.
    pub fn capture_fresh(&mut self, timeout: Duration) -> Result<CapturedFrame> {
        ensure!(!timeout.is_zero(), "capture timeout must be nonzero");
        let deadline = Instant::now() + timeout;
        loop {
            self.target.ensure_focused()?;
            let dimensions = client_size(self.target)?;
            if dimensions != self.dimensions {
                self.recreate_dib(dimensions)?;
            }
            let source = unsafe { GetDC(Some(hwnd(self.target))) };
            ensure!(!source.is_invalid(), "GetDC failed for game client");
            let copied = unsafe {
                BitBlt(
                    self.memory_dc,
                    0,
                    0,
                    dimensions.0 as i32,
                    dimensions.1 as i32,
                    Some(source),
                    0,
                    0,
                    SRCCOPY,
                )
            };
            let _ = unsafe { ReleaseDC(Some(hwnd(self.target)), source) };
            copied.context("BitBlt failed capturing game client")?;
            self.target.ensure_focused()?;
            ensure!(
                client_size(self.target)? == dimensions,
                "game client resized during capture"
            );

            let bgra_len = dimensions.0 as usize * dimensions.1 as usize * 4;
            let bgra = unsafe { std::slice::from_raw_parts(self.bits.cast::<u8>(), bgra_len) };
            let mut rgb = Vec::with_capacity(dimensions.0 as usize * dimensions.1 as usize * 3);
            for pixel in bgra.chunks_exact(4) {
                rgb.extend_from_slice(&pixel[..3]);
            }
            if !self.last_rgb.is_empty() && rgb != self.last_rgb {
                self.last_rgb = rgb;
                return Ok(CapturedFrame {
                    width: dimensions.0,
                    height: dimensions.1,
                    bgra: bgra.to_vec(),
                    accumulated_frames: 1,
                    last_present_time: self.started.elapsed().as_nanos().min(i64::MAX as u128)
                        as i64,
                });
            }
            self.last_rgb = rgb;
            if Instant::now() >= deadline {
                bail!("timed out waiting for distinct GDI client pixels");
            }
            std::thread::sleep(
                POLL_INTERVAL.min(deadline.saturating_duration_since(Instant::now())),
            );
        }
    }

    fn recreate_dib(&mut self, dimensions: (u32, u32)) -> Result<()> {
        unsafe {
            SelectObject(self.memory_dc, self.old_bitmap);
            let _ = DeleteObject(self.bitmap.into());
        }
        let (bitmap, bits) = create_dib(self.memory_dc, dimensions.0, dimensions.1)?;
        let old_bitmap = unsafe { SelectObject(self.memory_dc, bitmap.into()) };
        ensure!(
            !old_bitmap.is_invalid(),
            "SelectObject failed for resized capture DIB"
        );
        self.bitmap = bitmap;
        self.old_bitmap = old_bitmap;
        self.bits = bits;
        self.dimensions = dimensions;
        self.last_rgb.clear();
        Ok(())
    }
}

impl Drop for GdiCapture {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.memory_dc, self.old_bitmap);
            let _ = DeleteObject(self.bitmap.into());
            let _ = DeleteDC(self.memory_dc);
        }
    }
}

fn client_size(target: WindowTarget) -> Result<(u32, u32)> {
    let mut rect = RECT::default();
    unsafe { GetClientRect(hwnd(target), &mut rect) }?;
    ensure!(
        rect.right > rect.left && rect.bottom > rect.top,
        "game client area is empty"
    );
    Ok((
        (rect.right - rect.left) as u32,
        (rect.bottom - rect.top) as u32,
    ))
}

fn create_dib(
    dc: windows::Win32::Graphics::Gdi::HDC,
    width: u32,
    height: u32,
) -> Result<(windows::Win32::Graphics::Gdi::HBITMAP, *mut c_void)> {
    let mut info = BITMAPINFO::default();
    info.bmiHeader = BITMAPINFOHEADER {
        biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
        biWidth: width as i32,
        biHeight: -(height as i32),
        biPlanes: 1,
        biBitCount: 32,
        biCompression: BI_RGB.0,
        ..Default::default()
    };
    let mut bits = std::ptr::null_mut();
    let bitmap = unsafe { CreateDIBSection(Some(dc), &info, DIB_RGB_COLORS, &mut bits, None, 0) }
        .context("CreateDIBSection failed")?;
    ensure!(
        !bits.is_null(),
        "CreateDIBSection returned a null pixel buffer"
    );
    Ok((bitmap, bits))
}

fn hwnd(target: WindowTarget) -> HWND {
    HWND(target.hwnd as *mut c_void)
}
