//! GPU-only window capture through Windows Graphics Capture and D3D11On12.
//!
//! WGC supplies a GPU-backed D3D11 surface for the selected HWND.  That surface
//! is copied by D3D11On12 into a D3D12 resource created on the caller's device
//! and queue.  Pixel data is never mapped or copied through CPU memory.

use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use windows::Foundation::TypedEventHandler;
use windows::Graphics::Capture::{
    Direct3D11CaptureFrame, Direct3D11CaptureFramePool, GraphicsCaptureItem,
};
use windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
use windows::Graphics::DirectX::DirectXPixelFormat;
use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_CREATE_DEVICE_BGRA_SUPPORT, ID3D11Device, ID3D11DeviceContext, ID3D11Resource,
    ID3D11Texture2D,
};
use windows::Win32::Graphics::Direct3D11on12::{
    D3D11_RESOURCE_FLAGS, D3D11On12CreateDevice, ID3D11On12Device,
};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_UNKNOWN, ID3D12CommandQueue, ID3D12Device,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::IDXGIDevice;
use windows::Win32::System::WinRT::Direct3D11::{
    CreateDirect3D11DeviceFromDXGIDevice, IDirect3DDxgiInterfaceAccess,
};
use windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;
use windows::Win32::System::WinRT::{
    RO_INIT_MULTITHREADED, RoGetActivationFactory, RoInitialize, RoUninitialize,
};
use windows::core::{HSTRING, IInspectable, IUnknown, Interface};

use crate::window::WindowTarget;

pub const CAPTURE_API: &str = "Windows Graphics Capture";

const CAPTURE_BUFFERS: i32 = 3;

/// The captured GPU image, in D3D12 COMMON state, ready for the next GPU pass.
pub struct GpuCapturedFrame {
    pub texture: ID3D12Resource,
    pub width: u32,
    pub height: u32,
    /// Present timestamp in the capture backend's units.
    pub last_present_time: i64,
    /// Number of frames observed since the previously returned one.
    pub accumulated_frames: u32,
    // Hold the WGC frame alive through the synchronous inference that consumes
    // `texture`; otherwise WGC may recycle its source surface before the GPU copy.
    source_frame: Option<Direct3D11CaptureFrame>,
}

impl GpuCapturedFrame {
    pub fn from_dxgi(
        texture: ID3D12Resource,
        width: u32,
        height: u32,
        last_present_time: i64,
        accumulated_frames: u32,
    ) -> Self {
        Self {
            texture,
            width,
            height,
            last_present_time,
            accumulated_frames,
            source_frame: None,
        }
    }
}

#[derive(Default)]
struct ArrivalState {
    generation: u64,
}

pub struct GpuCapture {
    target: WindowTarget,
    _item: GraphicsCaptureItem,
    pool: Direct3D11CaptureFramePool,
    session: windows::Graphics::Capture::GraphicsCaptureSession,
    _arrival_handler: i64,
    arrivals: Arc<(Mutex<ArrivalState>, Condvar)>,
    last_arrival_generation: u64,
    d3d11_context: ID3D11DeviceContext,
    d3d11on12: ID3D11On12Device,
    wrapped_texture: ID3D11Texture2D,
    pub_texture: ID3D12Resource,
    width: u32,
    height: u32,
    last_present_time: i64,
    // Keep last so all WinRT objects are released before RoUninitialize.
    _ro_apartment: RoApartmentGuard,
}

impl GpuCapture {
    pub fn new(
        target: WindowTarget,
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
    ) -> Result<Self> {
        let ro_apartment = RoApartmentGuard::initialize()?;
        validate_target(target)?;
        ensure!(
            unsafe { queue.GetDesc() }.Type == D3D12_COMMAND_LIST_TYPE_DIRECT,
            "WGC interop requires a D3D12 direct command queue"
        );

        let (d3d11_device, d3d11_context, d3d11on12) = create_d3d11on12(device, queue)?;
        let dxgi_device: IDXGIDevice = d3d11_device
            .cast()
            .context("querying the D3D11On12 DXGI device")?;
        let winrt_device: IDirect3DDevice =
            unsafe { CreateDirect3D11DeviceFromDXGIDevice(&dxgi_device) }
                .context("creating the WinRT D3D11 device wrapper")?
                .cast()
                .context("casting the WinRT device wrapper to IDirect3DDevice")?;

        let class = HSTRING::from("Windows.Graphics.Capture.GraphicsCaptureItem");
        let interop: IGraphicsCaptureItemInterop = unsafe { RoGetActivationFactory(&class) }
            .context("getting the WGC capture item factory")?;
        let item: GraphicsCaptureItem =
            unsafe { interop.CreateForWindow(HWND(target.hwnd as *mut c_void)) }
                .context("creating a WGC item for the game window")?;
        let initial_size = item.Size().context("reading WGC window dimensions")?;
        ensure!(
            initial_size.Width > 0 && initial_size.Height > 0,
            "WGC returned an empty game window"
        );
        let width = initial_size.Width as u32;
        let height = initial_size.Height as u32;

        let pool = Direct3D11CaptureFramePool::CreateFreeThreaded(
            &winrt_device,
            DirectXPixelFormat::B8G8R8A8UIntNormalized,
            CAPTURE_BUFFERS,
            initial_size,
        )
        .context("creating the WGC frame pool")?;
        let arrivals = Arc::new((Mutex::new(ArrivalState::default()), Condvar::new()));
        let callback_arrivals = Arc::clone(&arrivals);
        let handler =
            TypedEventHandler::<Direct3D11CaptureFramePool, IInspectable>::new(move |_, _| {
                let (lock, wake) = &*callback_arrivals;
                if let Ok(mut state) = lock.lock() {
                    state.generation = state.generation.wrapping_add(1);
                    wake.notify_one();
                }
                Ok(())
            });
        let arrival_handler = pool
            .FrameArrived(&handler)
            .context("subscribing to WGC frame arrivals")?;
        let session = pool
            .CreateCaptureSession(&item)
            .context("creating the WGC capture session")?;
        session
            .SetIsCursorCaptureEnabled(false)
            .context("disabling cursor capture")?;
        session.StartCapture().context("starting WGC capture")?;

        let texture = create_output_texture(device, width, height)?;
        let flags = D3D11_RESOURCE_FLAGS::default();
        let mut wrapped_texture: Option<ID3D11Texture2D> = None;
        unsafe {
            d3d11on12.CreateWrappedResource(
                &texture,
                &flags,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COMMON,
                &mut wrapped_texture,
            )
        }
        .context("wrapping the output texture for D3D11On12")?;
        let wrapped_texture = wrapped_texture.context("D3D11On12 returned no wrapped texture")?;

        Ok(Self {
            target,
            _item: item,
            pool,
            session,
            _arrival_handler: arrival_handler,
            arrivals,
            last_arrival_generation: 0,
            d3d11_context,
            d3d11on12,
            wrapped_texture,
            pub_texture: texture,
            width,
            height,
            last_present_time: 0,
            _ro_apartment: ro_apartment,
        })
    }

    pub fn capture_fresh(&mut self, timeout: Duration) -> Result<GpuCapturedFrame> {
        validate_target(self.target)?;
        let deadline = Instant::now() + timeout;
        let (lock, wake) = &*self.arrivals;
        let mut accumulated_frames = 0u32;

        loop {
            let generation = {
                let mut state = lock
                    .lock()
                    .map_err(|_| anyhow::anyhow!("WGC arrival lock poisoned"))?;
                while state.generation <= self.last_arrival_generation {
                    let now = Instant::now();
                    if now >= deadline {
                        bail!("timed out waiting for a fresh WGC frame");
                    }
                    let (next, timed) = wake
                        .wait_timeout(state, deadline.saturating_duration_since(now))
                        .map_err(|_| anyhow::anyhow!("WGC arrival lock poisoned"))?;
                    state = next;
                    if timed.timed_out() && state.generation <= self.last_arrival_generation {
                        bail!("timed out waiting for a fresh WGC frame");
                    }
                }
                state.generation
            };
            self.last_arrival_generation = generation;

            let mut latest: Option<(ID3D11Texture2D, i64, Direct3D11CaptureFrame)> = None;
            loop {
                let frame = match self.pool.TryGetNextFrame() {
                    Ok(frame) => frame,
                    Err(_) => break,
                };
                accumulated_frames = accumulated_frames.saturating_add(1);
                if let Some(candidate) = self.frame_texture(frame)? {
                    if latest
                        .as_ref()
                        .is_none_or(|(_, time, _)| candidate.1 > *time)
                    {
                        if let Some((_, _, previous)) = latest.replace(candidate) {
                            let _ = previous.Close();
                        }
                    } else {
                        let _ = candidate.2.Close();
                    }
                }
            }

            let Some((source, timestamp, source_frame)) = latest else {
                if Instant::now() >= deadline {
                    bail!("timed out waiting for a usable WGC frame");
                }
                continue;
            };
            if timestamp <= self.last_present_time {
                if Instant::now() >= deadline {
                    bail!("WGC returned only stale or repeated frames");
                }
                continue;
            }

            let wrapped: ID3D11Resource = self.wrapped_texture.cast()?;
            let wrapped_resources = [Some(wrapped)];
            unsafe {
                self.d3d11on12.AcquireWrappedResources(&wrapped_resources);
                self.d3d11_context
                    .CopyResource(&self.wrapped_texture, &source);
                self.d3d11on12.ReleaseWrappedResources(&wrapped_resources);
                self.d3d11_context.Flush();
            }
            self.last_present_time = timestamp;
            return Ok(GpuCapturedFrame {
                texture: self.pub_texture.clone(),
                width: self.width,
                height: self.height,
                last_present_time: timestamp,
                accumulated_frames: accumulated_frames.max(1),
                source_frame: Some(source_frame),
            });
        }
    }

    fn frame_texture(
        &self,
        frame: Direct3D11CaptureFrame,
    ) -> Result<Option<(ID3D11Texture2D, i64, Direct3D11CaptureFrame)>> {
        let result = (|| {
            let size = frame
                .ContentSize()
                .context("reading WGC frame dimensions")?;
            ensure!(
                size.Width == self.width as i32 && size.Height == self.height as i32,
                "game window resized during capture; recreate GpuCapture"
            );
            let timestamp = frame
                .SystemRelativeTime()
                .context("reading WGC frame timestamp")?
                .Duration;
            if timestamp <= self.last_present_time {
                return Ok(None);
            }
            let surface = frame.Surface().context("getting the WGC GPU surface")?;
            let access: IDirect3DDxgiInterfaceAccess = surface
                .cast()
                .context("querying the WGC DXGI surface access interface")?;
            let texture: ID3D11Texture2D =
                unsafe { access.GetInterface() }.context("getting the WGC ID3D11Texture2D")?;
            let mut desc = windows::Win32::Graphics::Direct3D11::D3D11_TEXTURE2D_DESC::default();
            unsafe { texture.GetDesc(&mut desc) };
            ensure!(
                desc.Width == self.width
                    && desc.Height == self.height
                    && desc.Format == DXGI_FORMAT_B8G8R8A8_UNORM
                    && desc.SampleDesc.Count == 1,
                "WGC surface format or dimensions do not match the D3D12 output texture"
            );
            Ok(Some((texture, timestamp, frame.clone())))
        })();
        match result {
            Ok(Some((texture, timestamp, retained_frame))) => {
                Ok(Some((texture, timestamp, retained_frame)))
            }
            Ok(None) => {
                let _ = frame.Close();
                Ok(None)
            }
            Err(error) => {
                let _ = frame.Close();
                Err(error)
            }
        }
    }
}

impl Drop for GpuCapture {
    fn drop(&mut self) {
        let _ = self.pool.RemoveFrameArrived(self._arrival_handler);
        let _ = self.session.Close();
        let _ = self.pool.Close();
    }
}

impl Drop for GpuCapturedFrame {
    fn drop(&mut self) {
        if let Some(frame) = &self.source_frame {
            let _ = frame.Close();
        }
    }
}

fn validate_target(target: WindowTarget) -> Result<()> {
    let current = WindowTarget::from_hwnd(target.hwnd)?;
    ensure!(
        current.pid == target.pid,
        "window PID changed after capture target selection"
    );
    Ok(())
}

struct RoApartmentGuard;

impl RoApartmentGuard {
    fn initialize() -> Result<Self> {
        unsafe { RoInitialize(RO_INIT_MULTITHREADED) }
            .context("initializing the Windows Runtime apartment for WGC")?;
        Ok(Self)
    }
}

impl Drop for RoApartmentGuard {
    fn drop(&mut self) {
        unsafe { RoUninitialize() };
    }
}

fn create_d3d11on12(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
) -> Result<(ID3D11Device, ID3D11DeviceContext, ID3D11On12Device)> {
    let device_unknown: IUnknown = device.cast()?;
    let queue_unknown: IUnknown = queue.cast()?;
    let queues = [Some(queue_unknown)];
    let mut d3d11_device = None;
    let mut context = None;
    let mut level = D3D_FEATURE_LEVEL_11_0;
    unsafe {
        D3D11On12CreateDevice(
            &device_unknown,
            D3D11_CREATE_DEVICE_BGRA_SUPPORT.0,
            Some(&[D3D_FEATURE_LEVEL_11_0]),
            Some(&queues),
            0,
            Some(&mut d3d11_device),
            Some(&mut context),
            Some(&mut level),
        )
    }
    .context("creating the D3D11On12 device on the selected D3D12 queue")?;
    let d3d11_device = d3d11_device.context("D3D11On12 returned no D3D11 device")?;
    let context = context.context("D3D11On12 returned no immediate context")?;
    let d3d11on12 = d3d11_device
        .cast::<ID3D11On12Device>()
        .context("querying ID3D11On12Device")?;
    Ok((d3d11_device, context, d3d11on12))
}

fn create_output_texture(device: &ID3D12Device, width: u32, height: u32) -> Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        ..Default::default()
    };
    let mut texture = None;
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut texture,
        )
    }
    .context("allocating the D3D12 capture texture")?;
    texture.context("D3D12 returned no capture texture")
}
