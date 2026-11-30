use anyhow::{Context, Result, ensure};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12CreateDevice,
    ID3D12CommandQueue, ID3D12Device,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1,
};

/// The capture, preprocessing shader and DirectML use one physical adapter and queue.
pub struct GraphicsDevice {
    pub device: ID3D12Device,
    pub queue: ID3D12CommandQueue,
    pub name: String,
}

impl GraphicsDevice {
    pub fn open(adapter_index: i32) -> Result<Self> {
        let adapter_index = u32::try_from(adapter_index).context("invalid GPU adapter index")?;
        // SAFETY: Only a valid DXGI adapter and initialized descriptors are passed to Direct3D.
        unsafe {
            let factory: IDXGIFactory1 = CreateDXGIFactory1().context("creating DXGI factory")?;
            let adapter = factory
                .EnumAdapters1(adapter_index)
                .context("selecting DXGI adapter")?;
            let description = adapter.GetDesc1().context("reading graphics adapter")?;
            ensure!(
                description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0,
                "GPU frames require a hardware graphics adapter"
            );
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device)
                .context("creating the D3D12 device")?;
            let device = device.context("D3D12 returned no device")?;
            let queue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .context("creating the shared GPU command queue")?;
            let end = description
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(description.Description.len());
            let name = String::from_utf16_lossy(&description.Description[..end]);
            Ok(Self {
                device,
                queue,
                name,
            })
        }
    }
}
