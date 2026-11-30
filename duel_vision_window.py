"""Capture a specific local game window and send ordinary Windows input."""

from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as wt
import time

import numpy as np
from PIL import Image


ULONG_PTR = ct.c_size_t


class MouseInput(ct.Structure):
    _fields_ = [
        ("dx", wt.LONG), ("dy", wt.LONG), ("data", wt.DWORD), ("flags", wt.DWORD),
        ("time", wt.DWORD), ("extra", ULONG_PTR),
    ]


class KeyInput(ct.Structure):
    _fields_ = [
        ("vk", wt.WORD), ("scan", wt.WORD), ("flags", wt.DWORD),
        ("time", wt.DWORD), ("extra", ULONG_PTR),
    ]


class InputData(ct.Union):
    _fields_ = [("mouse", MouseInput), ("key", KeyInput)]


class Input(ct.Structure):
    _fields_ = [("type", wt.DWORD), ("data", InputData)]


class GameWindow:
    def __init__(self, hwnd: int, pid: int, backend: str = "mss"):
        self.hwnd = hwnd
        self.pid = pid
        self.user = ct.WinDLL("user32", use_last_error=True)
        self.kernel = ct.WinDLL("kernel32", use_last_error=True)
        prototypes = {
            "GetForegroundWindow": ([], wt.HWND),
            "GetWindowThreadProcessId": ([wt.HWND, ct.POINTER(wt.DWORD)], wt.DWORD),
            "GetClientRect": ([wt.HWND, ct.POINTER(wt.RECT)], wt.BOOL),
            "ClientToScreen": ([wt.HWND, ct.POINTER(wt.POINT)], wt.BOOL),
            "SendInput": ([wt.UINT, ct.POINTER(Input), ct.c_int], wt.UINT),
            "IsIconic": ([wt.HWND], wt.BOOL),
            "ShowWindow": ([wt.HWND, ct.c_int], wt.BOOL),
            "SetForegroundWindow": ([wt.HWND], wt.BOOL),
            "AttachThreadInput": ([wt.DWORD, wt.DWORD, wt.BOOL], wt.BOOL),
            "PostMessageW": ([wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM], wt.BOOL),
            "MapVirtualKeyW": ([wt.UINT, wt.UINT], wt.UINT),
        }
        for name, (args, result) in prototypes.items():
            function = getattr(self.user, name)
            function.argtypes = args
            function.restype = result
        self.capture_source = None
        if backend == "mss":
            import mss

            self.capture_source = mss.MSS()
        self.dx_camera = None
        if backend == "dxgi":
            import dxcam

            self.dx_camera = dxcam.create(output_color="RGB", processor_backend="numpy")
        self.keys: set[int] = set()
        self.mouse_down = False

    def owns_window(self) -> bool:
        pid = wt.DWORD()
        self.user.GetWindowThreadProcessId(self.hwnd, ct.byref(pid))
        return pid.value == self.pid

    def require_focus(self) -> None:
        if not self.owns_window() or self.user.GetForegroundWindow() != self.hwnd:
            raise RuntimeError("The selected CS window lost focus.")

    def activate(self) -> None:
        if not self.owns_window():
            raise RuntimeError("The window no longer belongs to the selected process.")
        if self.user.IsIconic(self.hwnd):
            self.user.ShowWindow(self.hwnd, 9)
        foreground = self.user.GetForegroundWindow()
        if foreground == self.hwnd:
            return
        front_thread = self.user.GetWindowThreadProcessId(foreground, None)
        own_thread = self.kernel.GetCurrentThreadId()
        attached = bool(front_thread and self.user.AttachThreadInput(own_thread, front_thread, True))
        try:
            self.user.SetForegroundWindow(self.hwnd)
        finally:
            if attached:
                self.user.AttachThreadInput(own_thread, front_thread, False)
        time.sleep(0.10)
        self.require_focus()

    def frame(self) -> np.ndarray:
        self.require_focus()
        rect, top_left = wt.RECT(), wt.POINT()
        if not (self.user.GetClientRect(self.hwnd, ct.byref(rect))
                and self.user.ClientToScreen(self.hwnd, ct.byref(top_left))):
            raise ct.WinError(ct.get_last_error())
        if min(rect.right, rect.bottom) < 120:
            raise RuntimeError("The CS window is too small for capture.")
        if self.dx_camera is not None:
            bounds = (top_left.x, top_left.y, top_left.x + rect.right, top_left.y + rect.bottom)
            deadline = time.perf_counter() + 1.0
            while True:
                self.require_focus()
                pixels = self.dx_camera.grab(region=bounds)
                if pixels is not None or time.perf_counter() >= deadline:
                    break
                time.sleep(0.008)
            if pixels is None:
                raise RuntimeError("DXGI did not capture a frame.")
        elif self.capture_source is not None:
            region = {
                "left": top_left.x, "top": top_left.y, "width": rect.right, "height": rect.bottom,
            }
            shot = self.capture_source.grab(region)
            pixels = np.asarray(Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX"))
        else:
            raise RuntimeError("This game window is open for input only.")
        self.require_focus()
        return pixels

    def close(self) -> None:
        if self.dx_camera is not None:
            self.dx_camera.release()
        if self.capture_source is not None:
            self.capture_source.close()

    def _send(self, *events: Input) -> None:
        self.require_focus()
        if events:
            buffer = (Input * len(events))(*events)
            if self.user.SendInput(len(events), buffer, ct.sizeof(Input)) != len(events):
                raise RuntimeError("Windows did not accept the CS input.")

    def key(self, scan: int, pressed: bool) -> None:
        if (scan in self.keys) == pressed:
            return
        flags = (8 if pressed else 10) | int(scan >> 8 == 0xE0)
        self._send(Input(1, InputData(key=KeyInput(0, scan & 0xFF, flags, 0, 0))))
        if pressed:
            self.keys.add(scan)
        else:
            self.keys.discard(scan)

    def tap(self, scan: int, duration: float = 0.045) -> None:
        self.key(scan, True)
        try:
            time.sleep(duration)
        finally:
            self.key(scan, False)

    def turn(self, x: int, y: int) -> None:
        if x or y:
            self._send(Input(0, InputData(mouse=MouseInput(x, y, 0, 0x2001, 0, 0))))

    def attack(self, pressed: bool) -> None:
        if pressed != self.mouse_down:
            self._send(Input(0, InputData(mouse=MouseInput(0, 0, 0, 2 if pressed else 4, 0, 0))))
            self.mouse_down = pressed

    def shot(self, duration: float = 0.023) -> None:
        self.attack(True)
        try:
            time.sleep(duration)
        finally:
            self.attack(False)

    def console(self, command: str, *, already_open: bool = False) -> None:
        # GoldSrc uses the physical position of the console and movement keys.
        rows = ("1234567890", "qwertyuiop", "asdfghjkl", "zxcvbnm")
        scan_codes = {
            char: start + i for row, start in zip(rows, (2, 16, 30, 44))
            for i, char in enumerate(row)
        }
        scan_codes.update({" ": 0x39, ".": 0x34, ";": 0x27, ":": 0x27,
                           "-": 0x0C, "_": 0x0C, "+": 0x0D})
        if not command or not all(char in scan_codes for char in command):
            raise ValueError("Unsupported key in console command.")
        if not already_open:
            self.tap(0x29)
            time.sleep(0.14)
        self.key(0x1D, True)
        self.tap(0x1E)
        self.key(0x1D, False)
        self.tap(0x0E)
        for char in command:
            if char in ":_+":
                self.key(0x2A, True)
            self.tap(scan_codes[char], 0.015)
            if char in ":_+":
                self.key(0x2A, False)
        self.tap(0x1C)
        time.sleep(0.12)
        self.tap(0x29)

    def release(self) -> None:
        for scan in tuple(self.keys):
            self.key(scan, False)
        self.attack(False)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if self.user.GetForegroundWindow() == self.hwnd:
                self.release()
            elif self.owns_window():
                # Reset only the selected game's input when the user switches apps.
                # Do not send foreground input events to the newly focused window.
                for scan in self.keys:
                    vk = self.user.MapVirtualKeyW(scan, 3)
                    key_bits = 0xC0000001 | ((scan & 0xFF) << 16) | (int(scan >> 8 == 0xE0) << 24)
                    self.user.PostMessageW(self.hwnd, 0x0101, vk, key_bits)
                if self.mouse_down:
                    self.user.PostMessageW(self.hwnd, 0x0202, 0, 0)
        finally:
            self.close()
