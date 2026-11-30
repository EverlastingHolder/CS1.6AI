//! Bounded Direct3D 11 compute load for capture performance comparisons.
//! Usage: gpu-capture-load.exe [seconds] [duty-percent]

use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{io::Write, mem::size_of, thread, time::{Duration, Instant}};
use windows::{core::{Interface, PCSTR}, Win32::{
    Foundation::{CloseHandle, HANDLE, HMODULE, WAIT_OBJECT_0},
    Graphics::{Direct3D::{D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL_11_0, Fxc::D3DCompile, ID3DBlob},
        Direct3D11::*, Dxgi::{CreateDXGIFactory1, Common::{DXGI_FORMAT_UNKNOWN}, IDXGIFactory1}},
    System::{Performance::{QueryPerformanceCounter, QueryPerformanceFrequency}, Threading::{CreateEventW, INFINITE, WaitForSingleObject}},
}};

const BLOCKS: u32 = 512;
const THREADS: u32 = 256;
const SHADER: &str = r#"
RWStructuredBuffer<float> output_values : register(u0);
[numthreads(256, 1, 1)]
void main(uint3 thread_id : SV_DispatchThreadID) {
    float value = 0.1f + (float)thread_id.x;
    [loop]
    for (int i = 0; i < 4096; ++i) {
        value = mad(value, 1.000001f, 0.000001f);
    }
    output_values[thread_id.x] = value;
}
"#;

struct EventGuard(HANDLE);

impl Drop for EventGuard {
    fn drop(&mut self) {
        unsafe { let _ = CloseHandle(self.0); }
    }
}

fn compile_shader() -> Result<ID3DBlob> {
    let mut shader: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    unsafe {
        D3DCompile(SHADER.as_ptr().cast(), SHADER.len(), PCSTR(b"capture-load.hlsl\0".as_ptr()), None, None,
            PCSTR(b"main\0".as_ptr()), PCSTR(b"cs_5_0\0".as_ptr()), 0, 0, &mut shader, Some(&mut errors))
            .map_err(|error| {
                let detail = errors.as_ref().map(|blob| {
                    let data = blob.GetBufferPointer().cast::<u8>();
                    let length = blob.GetBufferSize();
                    if data.is_null() || length == 0 { String::new() }
                    else { String::from_utf8_lossy(std::slice::from_raw_parts(data, length)).into_owned() }
                }).unwrap_or_default();
                anyhow::anyhow!("D3DCompile failed: {error}; {detail}")
            })?;
    }
    shader.context("D3DCompile returned no shader")
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let seconds: f64 = args.next().unwrap_or_else(|| "30".into()).parse().context("duration must be seconds")?;
    let duty: f64 = args.next().unwrap_or_else(|| "100".into()).parse().context("duty must be percent")?;
    ensure!(args.next().is_none(), "usage: gpu-capture-load.exe [seconds] [duty-percent]");
    ensure!(seconds.is_finite() && (0.1..=3600.0).contains(&seconds), "duration must be from 0.1 to 3600 seconds");
    ensure!(duty.is_finite() && (1.0..=100.0).contains(&duty), "duty must be from 1 to 100 percent");

    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.context("creating DXGI factory")?;
    let adapter = unsafe { factory.EnumAdapters1(0) }.context("selecting capture adapter 0")?;
    let description = unsafe { adapter.GetDesc1() }.context("reading capture adapter")?;
    let base_adapter: windows::Win32::Graphics::Dxgi::IDXGIAdapter = adapter.cast().context("converting DXGI adapter")?;
    let shader_blob = compile_shader()?;
    let bytecode = unsafe { std::slice::from_raw_parts(shader_blob.GetBufferPointer().cast::<u8>(), shader_blob.GetBufferSize()) };

    let mut device = None;
    let mut level = D3D_FEATURE_LEVEL_11_0;
    let mut context = None;
    unsafe {
        D3D11CreateDevice(Some(&base_adapter), D3D_DRIVER_TYPE_UNKNOWN, HMODULE::default(), D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            Some(&[D3D_FEATURE_LEVEL_11_0]), D3D11_SDK_VERSION, Some(&mut device), Some(&mut level), Some(&mut context))
            .context("creating D3D11 compute device on capture adapter")?;
    }
    let device = device.context("D3D11 returned no device")?;
    let context: ID3D11DeviceContext = context.context("D3D11 returned no immediate context")?;
    let mut compute_shader = None;
    unsafe { device.CreateComputeShader(bytecode, None::<&ID3D11ClassLinkage>, Some(&mut compute_shader)) }
        .context("creating compute shader")?;
    let compute_shader = compute_shader.context("D3D11 returned no compute shader")?;

    let element_count = BLOCKS * THREADS;
    let buffer_desc = D3D11_BUFFER_DESC {
        ByteWidth: element_count * size_of::<f32>() as u32,
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: D3D11_BIND_UNORDERED_ACCESS.0 as u32,
        MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
        StructureByteStride: size_of::<f32>() as u32,
        ..Default::default()
    };
    let mut buffer = None;
    unsafe { device.CreateBuffer(&buffer_desc, None, Some(&mut buffer)) }.context("creating compute output buffer")?;
    let buffer = buffer.context("D3D11 returned no output buffer")?;
    let view_desc = D3D11_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D11_UAV_DIMENSION_BUFFER,
        Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D11_BUFFER_UAV { FirstElement: 0, NumElements: element_count, Flags: 0 } },
    };
    let mut uav = None;
    unsafe { device.CreateUnorderedAccessView(&buffer, Some(&view_desc), Some(&mut uav)) }.context("creating output UAV")?;
    let uav = uav.context("D3D11 returned no output UAV")?;
    let context4: ID3D11DeviceContext4 = context.cast().context("querying D3D11 context fence support")?;
    let device5: ID3D11Device5 = device.cast().context("querying D3D11 device fence support")?;
    let mut fence: Option<ID3D11Fence> = None;
    unsafe { device5.CreateFence(0, D3D11_FENCE_FLAG_NONE, &mut fence) }.context("creating compute completion fence")?;
    let fence = fence.context("D3D11 returned no completion fence")?;
    let event = unsafe { CreateEventW(None, false, false, None) }.context("creating fence event")?;
    ensure!(!event.is_invalid(), "CreateEventW returned an invalid handle");
    let _event_guard = EventGuard(event);
    let mut fence_value = 0u64;

    unsafe {
        context.CSSetShader(&compute_shader, None);
        context.CSSetUnorderedAccessViews(0, 1, Some(&Some(uav.clone())), None);
        context.Dispatch(BLOCKS, 1, 1);
        fence_value += 1;
        context4.Signal(&fence, fence_value).context("signaling warm-up fence")?;
        context.Flush();
        fence.SetEventOnCompletion(fence_value, event).context("registering warm-up fence event")?;
        let status = WaitForSingleObject(event, INFINITE);
        ensure!(status == WAIT_OBJECT_0, "waiting for warm-up fence failed: {status:?}");
    }

    let desc_end = description.Description.iter().position(|&c| c == 0).unwrap_or(description.Description.len());
    let adapter_name = String::from_utf16_lossy(&description.Description[..desc_end]);
    let luid = description.AdapterLuid;
    let mut qpc_frequency = 0i64;
    unsafe { QueryPerformanceFrequency(&mut qpc_frequency) }.context("reading QPC frequency")?;
    ensure!(qpc_frequency > 0, "invalid QPC frequency");
    println!("{}", json!({"ready":true,"duration_seconds":seconds,"duty_percent":duty,"adapter":adapter_name,
        "adapter_luid_low":luid.LowPart,"adapter_luid_high":luid.HighPart,"qpc_frequency":qpc_frequency,
        "kernel":"fma_4096","blocks":BLOCKS,"threads_per_block":THREADS}));
    std::io::stdout().flush()?;

    let duration = Duration::from_secs_f64(seconds);
    let period = Duration::from_millis(10);
    let active_target = period.mul_f64(duty / 100.0);
    let mut start_qpc = 0i64;
    unsafe { QueryPerformanceCounter(&mut start_qpc) }.context("marking workload start")?;
    let start = Instant::now();
    let mut dispatches = 0u64;
    let mut active = Duration::ZERO;
    while start.elapsed() < duration {
        let cycle_start = Instant::now();
        unsafe {
            let submission_deadline = cycle_start + active_target;
            while Instant::now() < submission_deadline {
                context.Dispatch(BLOCKS, 1, 1);
                fence_value = fence_value.checked_add(1).context("compute fence value overflow")?;
                context4.Signal(&fence, fence_value).context("signaling compute fence")?;
                context.Flush();
                fence.SetEventOnCompletion(fence_value, event).context("registering compute fence event")?;
                let status = WaitForSingleObject(event, INFINITE);
                ensure!(status == WAIT_OBJECT_0, "waiting for compute fence failed: {status:?}");
                dispatches += 1;
            }
        }
        active += Instant::now().saturating_duration_since(cycle_start);
        let cycle_end = cycle_start + period;
        if Instant::now() < cycle_end { thread::sleep(cycle_end.saturating_duration_since(Instant::now())); }
    }
    let wall = start.elapsed();
    let mut end_qpc = 0i64;
    unsafe { QueryPerformanceCounter(&mut end_qpc) }.context("marking workload end")?;
    println!("{}", json!({"ready":false,"dispatch_count":dispatches,"wall_seconds":wall.as_secs_f64(),
        "active_seconds":active.as_secs_f64(),"active_fraction":active.as_secs_f64()/wall.as_secs_f64(),"duty_percent":duty,
        "start_qpc":start_qpc,"end_qpc":end_qpc,"qpc_frequency":qpc_frequency}));
    Ok(())
}
