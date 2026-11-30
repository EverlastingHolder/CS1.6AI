//! GPU-only fallback capture through DXGI Desktop Duplication.
//!
//! Desktop Duplication returns an `ID3D11Texture2D` from a native D3D11 device
//! on the selected D3D12 adapter. It copies into a shared D3D12 texture, then
//! signals a shared fence so the DirectML queue waits for the GPU copy.

use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL, RECT};
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL_11_0};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BOX, D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAP_READ,
    D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING, D3D11CreateDevice, ID3D11Device,
    ID3D11Device5, ID3D11DeviceContext, ID3D11DeviceContext4, ID3D11Fence, ID3D11Resource,
    ID3D11Texture2D,
};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_FENCE_FLAG_SHARED, D3D12_HEAP_FLAG_SHARED,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS, D3D12_RESOURCE_STATE_COMMON,
    D3D12_TEXTURE_LAYOUT_UNKNOWN, ID3D12CommandQueue, ID3D12Device, ID3D12Fence, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_MODE_ROTATION_IDENTITY, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO, IDXGIAdapter,
    IDXGIFactory4, IDXGIOutput1, IDXGIOutputDuplication,
};
use windows::core::{Interface, PCWSTR};

use crate::gpu_capture::GpuCapturedFrame;
use crate::window::WindowTarget;

pub const CAPTURE_API: &str = "DXGI Desktop Duplication";

pub struct DxgiGpuCapture {
    target: WindowTarget,
    duplication: IDXGIOutputDuplication,
    output_bounds: RECT,
    crop: D3D11_BOX,
    d3d11_context: ID3D11DeviceContext4,
    d3d11_fence: ID3D11Fence,
    d3d12_fence: ID3D12Fence,
    shared_texture: ID3D11Texture2D,
    readback_texture: Option<ID3D11Texture2D>,
    queue: ID3D12CommandQueue,
    output_texture: ID3D12Resource,
    width: u32,
    height: u32,
    last_present_time: i64,
    frame_acquired: bool,
    fence_value: u64,
}

impl Drop for DxgiGpuCapture {
    fn drop(&mut self) {
        if self.frame_acquired {
            let _ = unsafe { self.duplication.ReleaseFrame() };
            self.frame_acquired = false;
        }
    }
}

impl DxgiGpuCapture {
    pub fn new(
        target: WindowTarget,
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
    ) -> Result<Self> {
        validate_target(target)?;
        ensure!(
            unsafe { queue.GetDesc() }.Type == D3D12_COMMAND_LIST_TYPE_DIRECT,
            "Desktop Duplication interop requires a D3D12 direct command queue"
        );
        let client = target.client_rect_on_primary()?;
        let width = client.width;
        let height = client.height;
        ensure!(width > 0 && height > 0, "game client area is empty");

        let (adapter, d3d11_device, d3d11_context, d3d11_fence, d3d12_fence) =
            create_native_d3d11(device)?;

        let (duplication, output_bounds, crop, rotation) = find_output_duplication(
            &adapter,
            &d3d11_device,
            client.left,
            client.top,
            width,
            height,
        )?;
        ensure!(
            rotation == DXGI_MODE_ROTATION_IDENTITY,
            "Desktop Duplication currently requires an unrotated display"
        );

        let duplication_desc = unsafe { duplication.GetDesc() };
        ensure!(
            duplication_desc.ModeDesc.Format == DXGI_FORMAT_B8G8R8A8_UNORM,
            "Desktop Duplication returned an unexpected pixel format"
        );
        let output_width = duplication_desc.ModeDesc.Width;
        let output_height = duplication_desc.ModeDesc.Height;
        ensure!(
            output_width == (output_bounds.right - output_bounds.left) as u32
                && output_height == (output_bounds.bottom - output_bounds.top) as u32,
            "DXGI output bounds do not match the duplicated surface"
        );

        let (output_texture, shared_texture) =
            create_shared_output_texture(device, &d3d11_device, width, height)?;

        Ok(Self {
            target,
            duplication,
            output_bounds,
            crop,
            d3d11_context,
            d3d11_fence,
            d3d12_fence,
            shared_texture,
            readback_texture: None,
            queue: queue.clone(),
            output_texture,
            width,
            height,
            last_present_time: 0,
            frame_acquired: false,
            fence_value: 0,
        })
    }

    pub fn capture_fresh(&mut self, timeout: Duration) -> Result<GpuCapturedFrame> {
        validate_target(self.target)?;
        self.target.ensure_focused()?;
        // The preceding frame remains acquired until this call, which runs only
        // after synchronous inference has consumed its output texture.
        if self.frame_acquired {
            unsafe { self.duplication.ReleaseFrame() }
                .context("releasing the previous Desktop Duplication frame")?;
            self.frame_acquired = false;
        }
        let client = self.target.client_rect_on_primary()?;
        ensure!(
            client.width == self.width
                && client.height == self.height
                && contains(
                    self.output_bounds,
                    client.left,
                    client.top,
                    client.width,
                    client.height
                ),
            "game window moved or resized; recreate DXGI capture"
        );

        let deadline = Instant::now() + timeout;
        loop {
            let now = Instant::now();
            if now >= deadline {
                bail!("timed out waiting for a new Desktop Duplication frame");
            }
            let remaining_ms = deadline
                .saturating_duration_since(now)
                .as_millis()
                .clamp(1, u32::MAX as u128) as u32;
            let mut info = DXGI_OUTDUPL_FRAME_INFO::default();
            let mut desktop_resource = None;
            match unsafe {
                self.duplication
                    .AcquireNextFrame(remaining_ms, &mut info, &mut desktop_resource)
            } {
                Ok(()) => {}
                Err(error) if error.code() == DXGI_ERROR_WAIT_TIMEOUT => {
                    bail!("timed out waiting for a new Desktop Duplication frame");
                }
                Err(error) => return Err(error).context("acquiring a Desktop Duplication frame"),
            }
            self.frame_acquired = true;
            if info.LastPresentTime <= self.last_present_time {
                unsafe { self.duplication.ReleaseFrame() }
                    .context("releasing pointer-only or repeated desktop frame")?;
                self.frame_acquired = false;
                continue;
            }

            // Desktop Duplication captures the output, so prevent capturing a
            // different foreground window if focus changed during acquisition.
            self.target.ensure_focused()?;

            let desktop_resource = desktop_resource.context("DXGI returned no desktop resource")?;
            let source: ID3D11Texture2D = desktop_resource
                .cast()
                .context("querying the duplicated ID3D11Texture2D")?;
            let mut source_desc = D3D11_TEXTURE2D_DESC::default();
            unsafe { source.GetDesc(&mut source_desc) };
            ensure!(
                source_desc.Width == (self.output_bounds.right - self.output_bounds.left) as u32
                    && source_desc.Height
                        == (self.output_bounds.bottom - self.output_bounds.top) as u32
                    && source_desc.Format == DXGI_FORMAT_B8G8R8A8_UNORM
                    && source_desc.SampleDesc.Count == 1,
                "duplicated texture format or dimensions are unsupported"
            );

            let sources: ID3D11Resource = source.cast()?;
            unsafe {
                self.d3d11_context.CopySubresourceRegion(
                    &self.shared_texture,
                    0,
                    0,
                    0,
                    0,
                    &sources,
                    0,
                    Some(&self.crop),
                );
                self.fence_value = self.fence_value.wrapping_add(1).max(1);
                self.d3d11_context
                    .Signal(&self.d3d11_fence, self.fence_value)
                    .context("signaling shared fence after D3D11 copy")?;
                self.d3d11_context.Flush();
            }
            unsafe { self.queue.Wait(&self.d3d12_fence, self.fence_value) }
                .context("ordering D3D12 work after the D3D11 copy")?;
            self.target.ensure_focused()?;
            drop(sources);
            drop(source);
            drop(desktop_resource);

            self.last_present_time = info.LastPresentTime;
            return Ok(GpuCapturedFrame::from_dxgi(
                self.output_texture.clone(),
                self.width,
                self.height,
                info.LastPresentTime,
                info.AccumulatedFrames.max(1),
            ));
        }
    }

    /// Reads the exact client crop most recently copied into the shared output
    /// texture. The staging texture is created only when a caller requests CPU
    /// pixels; ordinary GPU inference therefore keeps the zero-readback path.
    pub fn last_frame_bgra(&mut self) -> Result<Vec<u8>> {
        ensure!(
            self.frame_acquired,
            "no Desktop Duplication frame is acquired"
        );
        validate_target(self.target)?;
        self.target.ensure_focused()?;

        if self.readback_texture.is_none() {
            let mut desc = D3D11_TEXTURE2D_DESC::default();
            unsafe { self.shared_texture.GetDesc(&mut desc) };
            desc.Usage = D3D11_USAGE_STAGING;
            desc.BindFlags = 0;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
            desc.MiscFlags = 0;
            let mut staging = None;
            unsafe {
                self.d3d11_context
                    .GetDevice()?
                    .CreateTexture2D(&desc, None, Some(&mut staging))
            }
            .context("creating lazy D3D11 staging texture for frame readback")?;
            self.readback_texture = Some(staging.context("D3D11 returned no staging texture")?);
        }

        let staging = self
            .readback_texture
            .as_ref()
            .context("D3D11 staging texture was not initialized")?;
        unsafe {
            self.d3d11_context
                .CopyResource(staging, &self.shared_texture)
        };

        let resource: ID3D11Resource = staging
            .cast()
            .context("querying staging texture as D3D11 resource")?;
        let mut mapped = Default::default();
        unsafe {
            self.d3d11_context
                .Map(&resource, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
        }
        .context("mapping the last captured frame for CPU readback")?;

        let copy_result = (|| -> Result<Vec<u8>> {
            let row_bytes = usize::try_from(self.width)
                .context("frame width does not fit in memory address space")?
                .checked_mul(4)
                .context("BGRA row size overflow")?;
            ensure!(
                mapped.RowPitch as usize >= row_bytes,
                "D3D11 staging row pitch is smaller than the BGRA row"
            );
            ensure!(!mapped.pData.is_null(), "D3D11 mapped frame has no data");
            let output_len = row_bytes
                .checked_mul(self.height as usize)
                .context("BGRA frame size overflow")?;
            let mut bgra = vec![0; output_len];
            for y in 0..self.height as usize {
                let source = unsafe {
                    std::slice::from_raw_parts(
                        (mapped.pData as *const u8).add(y * mapped.RowPitch as usize),
                        row_bytes,
                    )
                };
                let output_start = y * row_bytes;
                bgra[output_start..output_start + row_bytes].copy_from_slice(source);
            }
            Ok(bgra)
        })();
        unsafe { self.d3d11_context.Unmap(&resource, 0) };
        let bgra = copy_result?;
        self.target.ensure_focused()?;
        Ok(bgra)
    }
}

fn find_output_duplication(
    adapter: &windows::Win32::Graphics::Dxgi::IDXGIAdapter,
    device: &ID3D11Device,
    left: u32,
    top: u32,
    width: u32,
    height: u32,
) -> Result<(
    IDXGIOutputDuplication,
    RECT,
    D3D11_BOX,
    windows::Win32::Graphics::Dxgi::Common::DXGI_MODE_ROTATION,
)> {
    for index in 0..32 {
        let output = match unsafe { adapter.EnumOutputs(index) } {
            Ok(output) => output,
            Err(_) => break,
        };
        let desc = unsafe { output.GetDesc() }.context("reading DXGI output bounds")?;
        if !desc.AttachedToDesktop.as_bool()
            || !contains(desc.DesktopCoordinates, left, top, width, height)
        {
            continue;
        }
        let output1: IDXGIOutput1 = output.cast().context("querying IDXGIOutput1")?;
        let duplication = unsafe { output1.DuplicateOutput(device) }
            .context("creating Desktop Duplication for the selected native D3D11 adapter")?;
        let crop_left = local_coordinate(left, desc.DesktopCoordinates.left)?;
        let crop_top = local_coordinate(top, desc.DesktopCoordinates.top)?;
        let crop = D3D11_BOX {
            left: crop_left,
            top: crop_top,
            front: 0,
            right: crop_left + width,
            bottom: crop_top + height,
            back: 1,
        };
        return Ok((duplication, desc.DesktopCoordinates, crop, desc.Rotation));
    }
    bail!("could not find an attached DXGI output containing the game window")
}

fn local_coordinate(value: u32, origin: i32) -> Result<u32> {
    u32::try_from(i64::from(value) - i64::from(origin))
        .context("client crop starts before the duplicated output")
}

fn contains(bounds: RECT, left: u32, top: u32, width: u32, height: u32) -> bool {
    let left = i64::from(left);
    let top = i64::from(top);
    let right = left + i64::from(width);
    let bottom = top + i64::from(height);
    left >= i64::from(bounds.left)
        && top >= i64::from(bounds.top)
        && right <= i64::from(bounds.right)
        && bottom <= i64::from(bounds.bottom)
}

fn validate_target(target: WindowTarget) -> Result<()> {
    let current = WindowTarget::from_hwnd(target.hwnd)?;
    ensure!(
        current.pid == target.pid,
        "window PID changed after selection"
    );
    Ok(())
}

fn create_native_d3d11(
    device: &ID3D12Device,
) -> Result<(
    IDXGIAdapter,
    ID3D11Device,
    ID3D11DeviceContext4,
    ID3D11Fence,
    ID3D12Fence,
)> {
    let factory: IDXGIFactory4 =
        unsafe { CreateDXGIFactory1() }.context("creating DXGI factory for the D3D12 adapter")?;
    let adapter: IDXGIAdapter = unsafe { factory.EnumAdapterByLuid(device.GetAdapterLuid()) }
        .context("finding the exact D3D12 adapter by LUID")?;
    let mut d3d11_device = None;
    let mut context = None;
    let mut level = D3D_FEATURE_LEVEL_11_0;
    unsafe {
        D3D11CreateDevice(
            &adapter,
            D3D_DRIVER_TYPE_UNKNOWN,
            windows::Win32::Foundation::HMODULE::default(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            Some(&[D3D_FEATURE_LEVEL_11_0]),
            D3D11_SDK_VERSION,
            Some(&mut d3d11_device),
            Some(&mut level),
            Some(&mut context),
        )
    }
    .context("creating a native D3D11 device on the selected adapter")?;
    let d3d11_device = d3d11_device.context("D3D11 returned no device")?;
    let context: ID3D11DeviceContext = context.context("D3D11 returned no context")?;
    let context4: ID3D11DeviceContext4 = context
        .cast()
        .context("querying ID3D11DeviceContext4 for shared-fence signaling")?;
    let device5: ID3D11Device5 = d3d11_device
        .cast()
        .context("querying ID3D11Device5 for shared-fence opening")?;

    let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_SHARED) }
        .context("creating shared D3D12 fence")?;
    let fence_handle =
        unsafe { device.CreateSharedHandle(&fence, None, GENERIC_ALL.0, PCWSTR::null()) }
            .context("creating a shared handle for the D3D12 fence")?;
    let mut shared_fence = None;
    let open_result = unsafe { device5.OpenSharedFence(fence_handle, &mut shared_fence) }
        .context("opening the D3D12 fence in the native D3D11 device");
    let _ = unsafe { CloseHandle(fence_handle) };
    open_result?;
    let shared_fence = shared_fence.context("D3D11 returned no shared fence")?;
    Ok((adapter, d3d11_device, context4, shared_fence, fence))
}

pub(crate) fn create_shared_output_texture(
    device: &ID3D12Device,
    d3d11_device: &ID3D11Device,
    width: u32,
    height: u32,
) -> Result<(ID3D12Resource, ID3D11Texture2D)> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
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
        Flags: D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS
            | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let mut texture = None;
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_SHARED,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut texture,
        )
    }
    .context("allocating a shared D3D12 Desktop Duplication output texture")?;
    let texture = texture.context("D3D12 returned no output texture")?;
    let texture_handle =
        unsafe { device.CreateSharedHandle(&texture, None, GENERIC_ALL.0, PCWSTR::null()) }
            .context("creating a shared handle for the output texture")?;
    let device1 = d3d11_device
        .cast::<ID3D11Device5>()
        .context("querying ID3D11Device5 for opening the shared texture")?;
    let shared_texture = unsafe { device1.OpenSharedResource1::<ID3D11Texture2D>(texture_handle) }
        .context("opening the D3D12 output texture in the native D3D11 device");
    let _ = unsafe { CloseHandle(texture_handle) };
    Ok((texture, shared_texture?))
}
