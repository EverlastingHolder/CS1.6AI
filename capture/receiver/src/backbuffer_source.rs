//! GPU-only receiver for the x86 CS 1.6 backbuffer hook.
//!
//! The hook publishes a shared D3D11 texture through a per-process mapping.
//! This receiver duplicates the producer's NT handle, copies its keyed texture
//! into the shared D3D12 output texture, and orders inference after that copy
//! with a shared fence. No frame pixels cross the CPU.

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicI32, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use windows::Win32::Foundation::{
    CloseHandle, DUPLICATE_SAME_ACCESS, DuplicateHandle, GENERIC_ALL, HANDLE, HMODULE,
    WAIT_ABANDONED, WAIT_OBJECT_0,
};
use windows::Win32::Graphics::Direct3D::{
    D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL_10_0, D3D_FEATURE_LEVEL_10_1,
    D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1,
};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11CreateDevice,
    ID3D11Device, ID3D11Device1, ID3D11Device5, ID3D11DeviceContext, ID3D11DeviceContext4,
    ID3D11Fence, ID3D11Resource, ID3D11Texture2D,
};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FENCE_FLAG_SHARED, D3D12_HEAP_FLAG_SHARED, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
    D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_UNKNOWN, ID3D12CommandQueue, ID3D12Device,
    ID3D12Fence, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::IDXGIDevice;
use windows::Win32::System::Memory::{
    FILE_MAP_READ, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, OpenFileMappingW,
    UnmapViewOfFile,
};
use windows::Win32::System::Threading::{
    GetCurrentProcess, MUTEX_MODIFY_STATE, OpenMutexW, OpenProcess, PROCESS_DUP_HANDLE,
    ReleaseMutex, SYNCHRONIZATION_SYNCHRONIZE, WaitForSingleObject,
};
use windows::core::{Interface, PCWSTR};

const MAX_SOURCE_WIDTH: u32 = 2560;
const MAX_SOURCE_HEIGHT: u32 = 1440;
const MODE_GPU_CROP_RESIZE: i32 = 4;
const GPU_STAGE_READY: i32 = 1;
const GPU_STAGE_SIZE_CHANGED: i32 = 13;
const MAPPING_HEADER_BYTES: usize = 56;
const PRODUCER_READY_TIMEOUT: Duration = Duration::from_secs(30);
const MUTEX_TIMEOUT: Duration = Duration::from_secs(2);
use crate::profile::{NativeProfile, stamp};

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BackbufferHeader {
    enabled: i32,
    swaps: i32,
    published: i32,
    width: i32,
    height: i32,
    reserved: i32,
    ready_qpc: i64,
    gpu_handle: u64,
    gpu_adapter_low: u32,
    gpu_adapter_high: i32,
    gpu_stage: i32,
    gpu_error: i32,
}

#[derive(Clone)]
pub(crate) struct BackbufferFrame {
    pub(crate) texture: ID3D12Resource,
    pub(crate) sequence: u32,
    pub(crate) swap_count: u32,
    pub(crate) ready_qpc: i64,
    pub(crate) source_width: u32,
    pub(crate) source_height: u32,
    pub(crate) native_profile: Option<NativeProfile>,
    pub(crate) copy_qpc: [i64; 6],
    pub(crate) copy_retries: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct BackbufferStats {
    pub(crate) sequence: u32,
    pub(crate) swap_count: u32,
    pub(crate) ready_qpc: i64,
    pub(crate) source_width: u32,
    pub(crate) source_height: u32,
    pub(crate) gpu_stage: i32,
    pub(crate) gpu_error: i32,
    pub(crate) gpu_handle_present: bool,
    native_profile: Option<NativeProfile>,
}

struct KernelHandle(HANDLE);

fn create_shared_output_texture(
    device: &ID3D12Device,
    d3d11_device: &ID3D11Device1,
    width: u32,
    height: u32,
) -> Result<(ID3D12Resource, ID3D11Texture2D)> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
        ..Default::default()
    };
    let description = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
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
            &description,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut texture,
        )
    }
    .context("allocating the shared D3D12 output texture")?;
    let texture: ID3D12Resource = texture.context("D3D12 returned no output texture")?;
    let handle = KernelHandle(
        unsafe { device.CreateSharedHandle(&texture, None, GENERIC_ALL.0, PCWSTR::null()) }
            .context("creating a shared handle for the output texture")?,
    );
    let d3d11_texture = unsafe { d3d11_device.OpenSharedResource1(handle.0) }
        .context("opening the D3D12 output texture in D3D11")?;
    Ok((texture, d3d11_texture))
}

impl Drop for KernelHandle {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            let _ = unsafe { CloseHandle(self.0) };
        }
    }
}

struct MappingView(MEMORY_MAPPED_VIEW_ADDRESS);

impl Drop for MappingView {
    fn drop(&mut self) {
        let _ = unsafe { UnmapViewOfFile(self.0) };
    }
}

pub(crate) struct BackbufferSource {
    pid: u32,
    mapping_handle: KernelHandle,
    mutex: KernelHandle,
    process: KernelHandle,
    mapping: MappingView,
    profile_mapping: Option<MappingView>,
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    d3d11_device: Option<ID3D11Device>,
    d3d11_context: Option<ID3D11DeviceContext4>,
    d3d11_fence: Option<ID3D11Fence>,
    d3d12_fence: Option<ID3D12Fence>,
    source_texture: Option<ID3D11Texture2D>,
    keyed_mutex: Option<IDXGIKeyedMutex>,
    output_texture: Option<ID3D12Resource>,
    output_shared_texture: Option<ID3D11Texture2D>,
    last_sequence: u32,
    fence_value: u64,
    resources_ready: bool,
    started: bool,
}

use windows::Win32::Graphics::Dxgi::IDXGIKeyedMutex;

impl BackbufferSource {
    pub(crate) fn open(
        pid: u32,
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        profile: bool,
    ) -> Result<Self> {
        ensure!(pid != 0, "backbuffer producer PID must be nonzero");
        ensure!(
            size_of::<BackbufferHeader>() == MAPPING_HEADER_BYTES,
            "backbuffer protocol header layout mismatch"
        );

        let mapping_name = wide(&format!("Local\\CS16AI.Backbuffer.{pid}"));
        let mutex_name = wide(&format!("Local\\CS16AI.Backbuffer.Lock.{pid}"));
        let mapping_handle = unsafe {
            OpenFileMappingW(
                (FILE_MAP_READ | FILE_MAP_WRITE).0,
                false,
                PCWSTR(mapping_name.as_ptr()),
            )
        }
        .context("opening the backbuffer shared mapping")?;
        let mapping_handle = KernelHandle(mapping_handle);
        let view = unsafe {
            MapViewOfFile(
                mapping_handle.0,
                FILE_MAP_READ | FILE_MAP_WRITE,
                0,
                0,
                MAPPING_HEADER_BYTES,
            )
        };
        ensure!(
            !view.Value.is_null(),
            "mapping the backbuffer protocol header failed"
        );
        let mapping = MappingView(view);
        let profile_mapping = if profile {
            let name = wide(&format!("Local\\CS16AI.Backbuffer.Profile.{pid}"));
            let handle = KernelHandle(unsafe { OpenFileMappingW(FILE_MAP_READ.0, false, PCWSTR(name.as_ptr())) }
                .context("opening the backbuffer profile mapping")?);
            let view = unsafe { MapViewOfFile(handle.0, FILE_MAP_READ, 0, 0, 8 + size_of::<NativeProfile>()) };
            ensure!(!view.Value.is_null(), "mapping the backbuffer profile failed");
            Some(MappingView(view))
        } else { None };
        let mutex = unsafe {
            OpenMutexW(
                SYNCHRONIZATION_SYNCHRONIZE | MUTEX_MODIFY_STATE,
                false,
                PCWSTR(mutex_name.as_ptr()),
            )
        }
        .context("opening the backbuffer publication mutex")?;
        let mutex = KernelHandle(mutex);
        let process = unsafe { OpenProcess(PROCESS_DUP_HANDLE, false, pid) }
            .context("opening the producer process for shared-handle duplication")?;
        let process = KernelHandle(process);

        Ok(Self {
            pid,
            mapping_handle,
            mutex,
            process,
            mapping,
            profile_mapping,
            device: device.clone(),
            queue: queue.clone(),
            d3d11_device: None,
            d3d11_context: None,
            d3d11_fence: None,
            d3d12_fence: None,
            source_texture: None,
            keyed_mutex: None,
            output_texture: None,
            output_shared_texture: None,
            last_sequence: 0,
            fence_value: 0,
            resources_ready: false,
            started: false,
        })
    }

    /// Enable the producer's GPU crop-and-resize mode after model initialization.
    pub(crate) fn start(&mut self, mode: i32) -> Result<()> {
        ensure!(
            mode == MODE_GPU_CROP_RESIZE,
            "backbuffer mode {mode} is unsupported (expected GPU crop/resize mode {MODE_GPU_CROP_RESIZE})"
        );
        let initial = self.with_header(|header| {
            self.set_enabled(mode);
            header.published as u32
        })?;
        self.last_sequence = initial;
        self.started = true;

        let deadline = Instant::now() + PRODUCER_READY_TIMEOUT;
        loop {
            let stats = self.snapshot()?;
            if stats.gpu_error != 0 {
                bail!(
                    "backbuffer producer failed at GPU stage {} with error 0x{:08x}",
                    stats.gpu_stage,
                    stats.gpu_error as u32
                );
            }
            if stats.gpu_stage == GPU_STAGE_READY && stats.gpu_handle_present {
                self.open_gpu_resources(stats)?;
                return Ok(());
            }
            if stats.gpu_stage == GPU_STAGE_SIZE_CHANGED {
                bail!("backbuffer producer rejected the native source dimensions");
            }
            ensure!(
                Instant::now() < deadline,
                "timed out waiting for backbuffer GPU producer readiness (stage {})",
                stats.gpu_stage
            );
            thread::sleep(Duration::from_millis(5));
        }
    }

    /// Return the next published frame, or `None` when the deadline expires.
    /// Call only after the preceding inference has finished reading `texture`;
    /// the runtime does synchronous inference before requesting another frame.
    pub(crate) fn next(&mut self, timeout: Duration) -> Result<Option<BackbufferFrame>> {
        ensure!(self.started, "backbuffer source has not been started");
        ensure!(
            self.resources_ready,
            "backbuffer GPU resources are not initialized"
        );
        let deadline = Instant::now() + timeout;
        let mut copy_qpc = [0; 6];
        let mut copy_retries = 0;
        loop {
            let stats = self.snapshot()?;
            if stats.gpu_error != 0 {
                bail!(
                    "backbuffer producer failed at GPU stage {} with error 0x{:08x}",
                    stats.gpu_stage,
                    stats.gpu_error as u32
                );
            }
            // There is one consumer. A published frame holds key 1 until this
            // consumer copies it and releases key 0; the producer cannot
            // publish another frame between this snapshot and that copy.
            if stats.sequence != self.last_sequence && self.copy_frame(&mut copy_qpc)? {
                self.last_sequence = stats.sequence;
                return Ok(Some(BackbufferFrame {
                    texture: self
                        .output_texture
                        .as_ref()
                        .context("output texture is unavailable")?
                        .clone(),
                    sequence: stats.sequence,
                    swap_count: stats.swap_count,
                    ready_qpc: stats.ready_qpc,
                    source_width: stats.source_width,
                    source_height: stats.source_height,
                    native_profile: stats.native_profile,
                    copy_qpc,
                    copy_retries,
                }));
            }
            if self.profile_mapping.is_some() && stats.sequence != self.last_sequence {
                copy_retries += 1;
            }
            if Instant::now() >= deadline {
                return Ok(None);
            }
            thread::sleep(
                Duration::from_millis(1).min(deadline.saturating_duration_since(Instant::now())),
            );
        }
    }

    pub(crate) fn snapshot(&self) -> Result<BackbufferStats> {
        self.with_header(|header| BackbufferStats {
            sequence: header.published as u32,
            swap_count: header.swaps as u32,
            ready_qpc: header.ready_qpc,
            source_width: ((header.reserved as u32) >> 16) & 0xffff,
            source_height: (header.reserved as u32) & 0xffff,
            gpu_stage: header.gpu_stage,
            gpu_error: header.gpu_error,
            gpu_handle_present: header.gpu_handle != 0,
            native_profile: self.profile_mapping.as_ref().and_then(|mapping| {
                // Skip the live counters. The remaining fields are published
                // under the same mutex as the frame's metadata.
                let ptr = unsafe { mapping.0.Value.cast::<u8>().add(8).cast::<NativeProfile>() };
                let sample = unsafe { ptr::read_volatile(ptr) };
                (sample.sequence != 0 && sample.sequence == header.published as u32).then_some(sample)
            }),
        })
    }

    fn open_gpu_resources(&mut self, stats: BackbufferStats) -> Result<()> {
        let header = self.with_header(|header| header)?;
        ensure!(
            header.gpu_handle != 0,
            "producer reports ready without a shared texture handle"
        );
        ensure!(
            header.width > 0
                && header.height > 0
                && header.width as u32 == stats.source_width
                && header.height as u32 == stats.source_height,
            "producer texture dimensions {}x{} do not match reserved source dimensions {}x{}",
            header.width,
            header.height,
            stats.source_width,
            stats.source_height
        );
        ensure!(
            stats.source_width > 0
                && stats.source_height > 0
                && stats.source_width <= MAX_SOURCE_WIDTH
                && stats.source_height <= MAX_SOURCE_HEIGHT,
            "producer source dimensions {}x{} are outside the supported 1..={}x1..={} range",
            stats.source_width,
            stats.source_height,
            MAX_SOURCE_WIDTH,
            MAX_SOURCE_HEIGHT
        );

        // Match the verified receiver creation path: default hardware selection
        // first, then explicitly compare its LUID with both producer and D3D12.
        let levels = [
            D3D_FEATURE_LEVEL_11_1,
            D3D_FEATURE_LEVEL_11_0,
            D3D_FEATURE_LEVEL_10_1,
            D3D_FEATURE_LEVEL_10_0,
        ];
        let mut d3d11_device = None;
        let mut context = None;
        let mut level = D3D_FEATURE_LEVEL_11_0;
        let create_result = unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                Some(&levels),
                D3D11_SDK_VERSION,
                Some(&mut d3d11_device),
                Some(&mut level),
                Some(&mut context),
            )
        };
        if let Err(error) = create_result {
            if error.code().0 as u32 == 0x80070057 {
                d3d11_device = None;
                context = None;
                unsafe {
                    D3D11CreateDevice(
                        None,
                        D3D_DRIVER_TYPE_HARDWARE,
                        HMODULE::default(),
                        D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                        Some(&levels[1..]),
                        D3D11_SDK_VERSION,
                        Some(&mut d3d11_device),
                        Some(&mut level),
                        Some(&mut context),
                    )
                }
                .context("creating native D3D11 hardware device")?;
            } else {
                return Err(error).context("creating native D3D11 hardware device");
            }
        }
        let d3d11_device = d3d11_device.context("D3D11 returned no device")?;
        let context: ID3D11DeviceContext = context.context("D3D11 returned no context")?;
        let context4: ID3D11DeviceContext4 = context
            .cast()
            .context("querying ID3D11DeviceContext4 for shared-fence signaling")?;
        let device1: ID3D11Device1 = d3d11_device
            .cast()
            .context("querying ID3D11Device1 for NT shared-handle opening")?;
        let device5: ID3D11Device5 = d3d11_device
            .cast()
            .context("querying ID3D11Device5 for shared-fence opening")?;
        let dxgi_device: IDXGIDevice = d3d11_device
            .cast()
            .context("querying receiver IDXGIDevice")?;
        let adapter =
            unsafe { dxgi_device.GetAdapter() }.context("getting receiver GPU adapter")?;
        let adapter_desc =
            unsafe { adapter.GetDesc() }.context("reading receiver GPU adapter LUID")?;
        let luid = adapter_desc.AdapterLuid;
        ensure!(
            luid.LowPart == header.gpu_adapter_low && luid.HighPart == header.gpu_adapter_high,
            "receiver GPU adapter LUID {:08x}:{:08x} does not match producer {:08x}:{:08x}",
            luid.HighPart as u32,
            luid.LowPart,
            header.gpu_adapter_high as u32,
            header.gpu_adapter_low
        );
        ensure!(
            unsafe { self.device.GetAdapterLuid() }.LowPart == luid.LowPart
                && unsafe { self.device.GetAdapterLuid() }.HighPart == luid.HighPart,
            "native D3D11 adapter does not match the runtime D3D12 device"
        );

        let source_handle = HANDLE(header.gpu_handle as *mut c_void);
        let mut local_handle = HANDLE::default();
        unsafe {
            DuplicateHandle(
                self.process.0,
                source_handle,
                GetCurrentProcess(),
                &mut local_handle,
                0,
                false,
                DUPLICATE_SAME_ACCESS,
            )
        }
        .context("duplicating producer's shared texture handle")?;
        let local_handle = KernelHandle(local_handle);
        let source_texture: ID3D11Texture2D =
            unsafe { device1.OpenSharedResource1(local_handle.0) }
                .context("opening producer's shared D3D11 texture")?;
        drop(local_handle);
        let mut source_desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { source_texture.GetDesc(&mut source_desc) };
        ensure!(
            source_desc.Width == stats.source_width
                && source_desc.Height == stats.source_height
                && source_desc.Format == DXGI_FORMAT_B8G8R8A8_UNORM
                && source_desc.SampleDesc.Count == 1,
            "producer texture format or dimensions are unsupported ({}x{}, format {}, samples {}); expected {}x{}",
            source_desc.Width,
            source_desc.Height,
            source_desc.Format.0,
            source_desc.SampleDesc.Count,
            stats.source_width,
            stats.source_height
        );
        let keyed_mutex: IDXGIKeyedMutex = source_texture
            .cast()
            .context("querying producer texture IDXGIKeyedMutex")?;

        let (output_texture, output_shared_texture) =
            create_shared_output_texture(
                &self.device,
                &device1,
                stats.source_width,
                stats.source_height,
            )?;
        let d3d12_fence = unsafe { self.device.CreateFence(0, D3D12_FENCE_FLAG_SHARED) }
            .context("creating shared D3D11/D3D12 copy fence")?;
        let fence_handle = unsafe {
            self.device
                .CreateSharedHandle(&d3d12_fence, None, GENERIC_ALL.0, PCWSTR::null())
        }
        .context("creating shared copy-fence handle")?;
        let mut shared_fence = None;
        let open_fence = unsafe { device5.OpenSharedFence(fence_handle, &mut shared_fence) }
            .context("opening shared copy fence in native D3D11");
        let _ = unsafe { CloseHandle(fence_handle) };
        open_fence?;
        let d3d11_fence: ID3D11Fence =
            shared_fence.context("D3D11 returned no shared copy fence")?;

        self.d3d11_device = Some(d3d11_device);
        self.d3d11_context = Some(context4);
        self.d3d11_fence = Some(d3d11_fence);
        self.d3d12_fence = Some(d3d12_fence);
        self.source_texture = Some(source_texture);
        self.keyed_mutex = Some(keyed_mutex);
        self.output_texture = Some(output_texture);
        self.output_shared_texture = Some(output_shared_texture);
        self.resources_ready = true;
        Ok(())
    }

    fn copy_frame(&mut self, timings: &mut [i64; 6]) -> Result<bool> {
        let profile = self.profile_mapping.is_some();
        timings[0] = stamp(profile);
        // Protect the single output texture if a future caller submits async
        // inference. Today inference is synchronous; this also provides a safe
        // GPU ordering boundary without a CPU readback or CPU wait.
        let context = self
            .d3d11_context
            .as_ref()
            .context("D3D11 context is unavailable")?;
        let d3d11_fence = self
            .d3d11_fence
            .as_ref()
            .context("D3D11 fence is unavailable")?;
        let d3d12_fence = self
            .d3d12_fence
            .as_ref()
            .context("D3D12 fence is unavailable")?;
        let keyed_mutex = self
            .keyed_mutex
            .as_ref()
            .context("producer keyed mutex is unavailable")?;
        let source_texture = self
            .source_texture
            .as_ref()
            .context("producer texture is unavailable")?;
        let output_shared_texture = self
            .output_shared_texture
            .as_ref()
            .context("output shared texture is unavailable")?;
        let source_resource: ID3D11Resource = source_texture.cast()?;
        let output_resource: ID3D11Resource = output_shared_texture.cast()?;
        // The Win32 projection treats positive HRESULTs as success, whereas
        // AcquireSync returns a positive WAIT_TIMEOUT when it owns no lock.
        let acquired = unsafe { (keyed_mutex.vtable().AcquireSync)(keyed_mutex.as_raw(), 1, 0) };
        if matches!(acquired.0 as u32, 0x102 | 0x887a0027) {
            return Ok(false);
        }
        ensure!(
            acquired.0 == 0,
            "could not acquire producer texture: {acquired:?}"
        );
        timings[1] = stamp(profile);
        self.fence_value = self.fence_value.wrapping_add(1).max(1);
        let copy = (|| -> Result<()> {
            unsafe { self.queue.Signal(d3d12_fence, self.fence_value) }
                .context("signaling D3D12 queue before reusing capture output")?;
            unsafe { context.Wait(d3d11_fence, self.fence_value) }
                .context("waiting for prior D3D12 use before overwriting capture output")?;
            timings[2] = stamp(profile);
            unsafe { context.CopyResource(&output_resource, &source_resource) };
            Ok(())
        })();
        timings[3] = stamp(profile);
        let release =
            unsafe { keyed_mutex.ReleaseSync(0) }.context("releasing producer's keyed texture");
        copy?;
        release?;
        timings[4] = stamp(profile);
        self.fence_value = self.fence_value.wrapping_add(1).max(1);
        unsafe { context.Signal(d3d11_fence, self.fence_value) }
            .context("signaling shared fence after backbuffer copy")?;
        unsafe { context.Flush() };
        unsafe { self.queue.Wait(d3d12_fence, self.fence_value) }
            .context("ordering D3D12 inference after backbuffer copy")?;
        timings[5] = stamp(profile);
        Ok(true)
    }

    fn with_header<T>(&self, read_or_write: impl FnOnce(BackbufferHeader) -> T) -> Result<T> {
        wait_mutex(self.mutex.0, MUTEX_TIMEOUT).context("locking backbuffer protocol metadata")?;
        let header = unsafe { ptr::read_volatile(self.header_ptr()) };
        let result = read_or_write(header);
        let release_result = unsafe { ReleaseMutex(self.mutex.0) };
        release_result.context("unlocking backbuffer protocol metadata")?;
        Ok(result)
    }

    fn header_ptr(&self) -> *mut BackbufferHeader {
        self.mapping.0.Value.cast()
    }

    fn set_enabled(&self, mode: i32) {
        let enabled = unsafe { ptr::addr_of_mut!((*self.header_ptr()).enabled) };
        unsafe { AtomicI32::from_ptr(enabled).store(mode, Ordering::SeqCst) };
    }
}

impl Drop for BackbufferSource {
    fn drop(&mut self) {
        if self.started {
            let _ = self.with_header(|_| self.set_enabled(1));
            self.started = false;
        }
        // Keep fields explicitly read: their Drop implementations release the
        // mapping, process, mutex, and mapping handles in the required order.
        let _ = (&self.pid, &self.mapping_handle);
    }
}

fn wait_mutex(mutex: HANDLE, timeout: Duration) -> Result<()> {
    let millis = timeout.as_millis().min(u32::MAX as u128) as u32;
    let status = unsafe { WaitForSingleObject(mutex, millis) };
    ensure!(
        status == WAIT_OBJECT_0 || status == WAIT_ABANDONED,
        "timed out waiting for backbuffer mutex"
    );
    Ok(())
}

fn wide(value: &str) -> Vec<u16> {
    value.encode_utf16().chain(Some(0)).collect()
}
