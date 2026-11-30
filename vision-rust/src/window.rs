use std::collections::HashSet;
use std::ffi::c_void;

use anyhow::{Result, ensure};
use windows::Win32::Foundation::{HWND, LPARAM, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::ClientToScreen;
use windows::Win32::System::Performance::QueryPerformanceCounter;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE,
    MAPVK_VK_TO_VSC, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MOVE,
    MOUSEEVENTF_MOVE_NOCOALESCE, MOUSEINPUT, MapVirtualKeyW, SendInput, VIRTUAL_KEY,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetClientRect, GetForegroundWindow, GetSystemMetrics, GetWindowThreadProcessId, IsWindow,
    PostMessageW, SM_CXSCREEN, SM_CYSCREEN, WM_KEYUP, WM_LBUTTONUP,
};

/// A locally selected game window. PID is captured once and rechecked before I/O.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WindowTarget {
    pub hwnd: isize,
    pub pid: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ClientRect {
    pub left: u32,
    pub top: u32,
    pub width: u32,
    pub height: u32,
}

impl WindowTarget {
    /// Validates a caller-selected HWND and records its owning process.
    pub fn from_hwnd(hwnd: isize) -> Result<Self> {
        ensure!(hwnd != 0, "window handle is null");
        let native = hwnd_from_raw(hwnd);
        // SAFETY: `native` is an HWND supplied by the caller; IsWindow accepts any HWND.
        ensure!(
            unsafe { IsWindow(Some(native)).as_bool() },
            "window handle is not valid"
        );
        let mut pid = 0;
        // SAFETY: the HWND has just been checked and `pid` is a valid output pointer.
        unsafe { GetWindowThreadProcessId(native, Some(&mut pid)) };
        ensure!(pid != 0, "could not determine window process");
        Ok(Self { hwnd, pid })
    }

    pub fn ensure_focused(&self) -> Result<()> {
        self.ensure_same_window()?;
        // SAFETY: GetForegroundWindow has no preconditions.
        let foreground = unsafe { GetForegroundWindow() };
        ensure!(
            foreground == hwnd_from_raw(self.hwnd),
            "game window lost focus"
        );
        Ok(())
    }

    /// Returns the client crop in primary-display coordinates, rejecting windows that
    /// are partially outside that output or whose owning process has changed.
    pub fn client_rect_on_primary(&self) -> Result<ClientRect> {
        self.ensure_same_window()?;
        let hwnd = hwnd_from_raw(self.hwnd);
        let mut rect = RECT::default();
        // SAFETY: HWND was verified by ensure_same_window; rect is writable.
        unsafe { GetClientRect(hwnd, &mut rect) }?;
        ensure!(
            rect.right > rect.left && rect.bottom > rect.top,
            "game client area is empty"
        );
        let mut top_left = POINT {
            x: rect.left,
            y: rect.top,
        };
        let mut bottom_right = POINT {
            x: rect.right,
            y: rect.bottom,
        };
        // SAFETY: points are valid and hwnd is a verified window.
        ensure!(
            unsafe { ClientToScreen(hwnd, &mut top_left) }.as_bool(),
            "ClientToScreen failed"
        );
        // SAFETY: points are valid and hwnd is a verified window.
        ensure!(
            unsafe { ClientToScreen(hwnd, &mut bottom_right) }.as_bool(),
            "ClientToScreen failed"
        );
        // DXGI source 0 is primary; Win32 defines its origin as (0, 0).
        let primary_width = unsafe { GetSystemMetrics(SM_CXSCREEN) };
        let primary_height = unsafe { GetSystemMetrics(SM_CYSCREEN) };
        ensure!(
            top_left.x >= 0
                && top_left.y >= 0
                && bottom_right.x <= primary_width
                && bottom_right.y <= primary_height,
            "game client must fit entirely on the primary display"
        );
        Ok(ClientRect {
            left: top_left.x as u32,
            top: top_left.y as u32,
            width: (bottom_right.x - top_left.x) as u32,
            height: (bottom_right.y - top_left.y) as u32,
        })
    }

    fn ensure_same_window(&self) -> Result<()> {
        let hwnd = hwnd_from_raw(self.hwnd);
        // SAFETY: IsWindow accepts any HWND.
        ensure!(
            unsafe { IsWindow(Some(hwnd)).as_bool() },
            "game window was closed"
        );
        let mut current_pid = 0;
        // SAFETY: hwnd is a live window and current_pid is writable.
        unsafe { GetWindowThreadProcessId(hwnd, Some(&mut current_pid)) };
        ensure!(
            current_pid == self.pid && current_pid != 0,
            "window PID changed"
        );
        Ok(())
    }
}

/// Non-blocking SendInput wrapper. Each call injects an event and returns immediately.
pub struct InputController {
    target: WindowTarget,
    held_keys: HashSet<u16>,
    attack_held: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct MouseButtonEdge {
    pub pressed: bool,
    pub before_qpc: i64,
    pub after_qpc: i64,
    pub inserted: u32,
}

impl InputController {
    pub fn new(target: WindowTarget) -> Self {
        Self {
            target,
            held_keys: HashSet::new(),
            attack_held: false,
        }
    }

    pub fn key_down(&mut self, virtual_key: u16) -> Result<()> {
        self.focused_or_release()?;
        if self.held_keys.insert(virtual_key) {
            self.send_key(virtual_key, false)?;
        }
        Ok(())
    }

    pub fn key_up(&mut self, virtual_key: u16) -> Result<()> {
        self.focused_or_release()?;
        if self.held_keys.remove(&virtual_key) {
            self.send_key(virtual_key, true)?;
        }
        Ok(())
    }

    /// Holds/releases primary mouse button without sleeping, so attack can span frames.
    pub fn attack(&mut self, pressed: bool) -> Result<()> {
        self.focused_or_release()?;
        if self.attack_held != pressed {
            self.send_mouse_button(pressed)?;
            self.attack_held = pressed;
        }
        Ok(())
    }

    /// Sends a mouse-button edge and returns the QPC bracket around SendInput.
    /// `inserted` is exposed so tracing can distinguish an attempted tap from an
    /// edge Windows actually accepted.
    pub fn attack_timed(&mut self, pressed: bool) -> Result<Option<MouseButtonEdge>> {
        self.focused_or_release()?;
        if self.attack_held == pressed {
            return Ok(None);
        }
        let before_qpc = qpc_now()?;
        // SAFETY: one initialized INPUT is provided for the duration of the call.
        let inserted = unsafe {
            SendInput(
                &[mouse_button_input(pressed)],
                std::mem::size_of::<INPUT>() as i32,
            )
        };
        let after_qpc = qpc_now()?;
        if inserted == 1 {
            self.attack_held = pressed;
        }
        Ok(Some(MouseButtonEdge {
            pressed,
            before_qpc,
            after_qpc,
            inserted,
        }))
    }

    /// Releases inputs while exposing a sent attack-up edge for round tracing.
    pub fn release_all_timed(&mut self) -> Result<Option<MouseButtonEdge>> {
        if self.target.ensure_focused().is_err() {
            if self.target.ensure_same_window().is_ok() {
                let hwnd = hwnd_from_raw(self.target.hwnd);
                for key in &self.held_keys {
                    let _ = unsafe {
                        PostMessageW(
                            Some(hwnd),
                            WM_KEYUP,
                            WPARAM(usize::from(*key)),
                            LPARAM((0xC0000001_u32 | (u32::from(scan_code(*key)) << 16)) as isize),
                        )
                    };
                }
                if self.attack_held {
                    let _ = unsafe { PostMessageW(Some(hwnd), WM_LBUTTONUP, WPARAM(0), LPARAM(0)) };
                }
            }
            self.held_keys.clear();
            self.attack_held = false;
            return Ok(None);
        }
        let keys: Vec<_> = self
            .held_keys
            .drain()
            .map(|key| key_input(key, true))
            .collect();
        if !keys.is_empty() {
            send_inputs(&keys)?;
        }
        if self.attack_held {
            self.attack_timed(false)
        } else {
            Ok(None)
        }
    }

    /// Applies relative mouse movement in Windows mouse units.
    pub fn relative_mouse(&mut self, dx: i32, dy: i32) -> Result<()> {
        self.focused_or_release()?;
        if dx == 0 && dy == 0 {
            return Ok(());
        }
        let input = INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dx,
                    dy,
                    mouseData: 0,
                    dwFlags: MOUSEEVENTF_MOVE | MOUSEEVENTF_MOVE_NOCOALESCE,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        };
        send_inputs(&[input])
    }

    /// Releases only our inputs. After a focus change, notify the original window.
    pub fn release_all(&mut self) -> Result<()> {
        if self.target.ensure_focused().is_err() {
            if self.target.ensure_same_window().is_ok() {
                let hwnd = hwnd_from_raw(self.target.hwnd);
                for key in &self.held_keys {
                    let _ = unsafe {
                        PostMessageW(
                            Some(hwnd),
                            WM_KEYUP,
                            WPARAM(usize::from(*key)),
                            LPARAM((0xC0000001_u32 | (u32::from(scan_code(*key)) << 16)) as isize),
                        )
                    };
                }
                if self.attack_held {
                    let _ = unsafe { PostMessageW(Some(hwnd), WM_LBUTTONUP, WPARAM(0), LPARAM(0)) };
                }
            }
            self.held_keys.clear();
            self.attack_held = false;
            return Ok(());
        }
        let mut inputs = Vec::with_capacity(self.held_keys.len() + usize::from(self.attack_held));
        for key in self.held_keys.drain() {
            inputs.push(key_input(key, true));
        }
        if self.attack_held {
            inputs.push(mouse_button_input(false));
            self.attack_held = false;
        }
        if inputs.is_empty() {
            Ok(())
        } else {
            send_inputs(&inputs)
        }
    }

    fn focused_or_release(&mut self) -> Result<()> {
        if let Err(error) = self.target.ensure_focused() {
            let _ = self.release_all();
            return Err(error);
        }
        Ok(())
    }

    fn send_key(&self, key: u16, release: bool) -> Result<()> {
        send_inputs(&[key_input(key, release)])
    }

    fn send_mouse_button(&self, pressed: bool) -> Result<()> {
        send_inputs(&[mouse_button_input(pressed)])
    }
}

fn qpc_now() -> Result<i64> {
    let mut value = 0i64;
    // SAFETY: QPC writes one i64 to the valid output pointer.
    unsafe { QueryPerformanceCounter(&mut value) }?;
    Ok(value)
}

fn scan_code(key: u16) -> u16 {
    // GoldSrc binds movement to physical key positions.
    unsafe { MapVirtualKeyW(u32::from(key), MAPVK_VK_TO_VSC) as u16 }
}

fn key_input(key: u16, release: bool) -> INPUT {
    let scan = scan_code(key);
    let mut flags = if scan != 0 {
        KEYEVENTF_SCANCODE
    } else {
        Default::default()
    };
    if release {
        flags |= KEYEVENTF_KEYUP;
    }
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: VIRTUAL_KEY(if scan != 0 { 0 } else { key }),
                wScan: scan,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    }
}

fn mouse_button_input(pressed: bool) -> INPUT {
    INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dx: 0,
                dy: 0,
                mouseData: 0,
                dwFlags: if pressed {
                    MOUSEEVENTF_LEFTDOWN
                } else {
                    MOUSEEVENTF_LEFTUP
                },
                time: 0,
                dwExtraInfo: 0,
            },
        },
    }
}

fn send_inputs(inputs: &[INPUT]) -> Result<()> {
    // SAFETY: inputs points to `len` initialized INPUT structures for this call.
    let sent = unsafe { SendInput(inputs, std::mem::size_of::<INPUT>() as i32) };
    ensure!(
        sent == inputs.len() as u32,
        "SendInput inserted {sent}/{} events",
        inputs.len()
    );
    Ok(())
}

fn hwnd_from_raw(hwnd: isize) -> HWND {
    HWND(hwnd as *mut c_void)
}
