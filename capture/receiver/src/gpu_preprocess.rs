//! GPU preprocessing for a captured BGRA game frame.
//!
//! The inference path keeps pixels in D3D12 default-heap resources. `prepare`
//! submits to the Direct queue shared with ONNX Runtime and returns its output in
//! COMMON state for DirectML. Frame-based training can instead read packed BGRA8
//! pixels after the preprocessing fence completes.

use anyhow::{Context, Result, ensure};
use std::mem::ManuallyDrop;
use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_B8G8R8A8_TYPELESS, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_UNKNOWN,
    DXGI_SAMPLE_DESC,
};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::{Interface, PCSTR};

const THREADS_X: u32 = 16;
const THREADS_Y: u32 = 16;
const DESCRIPTOR_COUNT: u32 = 2;

const PREPROCESS_SHADER: &str = r#"
Texture2D<float4> source_frame : register(t0);
RWStructuredBuffer<uint> output_values : register(u0);

cbuffer Dimensions : register(b0) {
    uint source_width;
    uint source_height;
    uint output_width;
    uint output_height;
    uint crop_left;
    uint crop_top;
    uint flip_y;
    uint pack_bgra8;
};

[numthreads(16, 16, 1)]
void main(uint3 thread_id : SV_DispatchThreadID) {
    if (thread_id.x >= output_width || thread_id.y >= output_height) {
        return;
    }

    uint output_y = flip_y != 0 ? output_height - 1 - thread_id.y : thread_id.y;
    uint crop_width = source_width - 2 * crop_left;
    uint crop_height = source_height - 2 * crop_top;
    float3 rgb;
    if (crop_left == 0 && crop_top == 0 && flip_y == 0
        && source_width == output_width && source_height == output_height) {
        // DXGI_FORMAT_B8G8R8A8_UNORM presents logical RGBA to the shader.
        rgb = source_frame.Load(int3(thread_id.xy, 0)).rgb;
    } else {
        float2 scale = float2(crop_width, crop_height) / float2(output_width, output_height);
        float2 sample_position = (float2(thread_id.x, output_y) + 0.5) * scale - 0.5
                               + float2(crop_left, crop_top);
        float2 low_position = floor(sample_position);
        float2 fraction = sample_position - low_position;
        int2 low = int2(low_position);
        int2 high = low + 1;
        int2 first = int2(crop_left, crop_top);
        int2 last = int2(source_width - crop_left - 1, source_height - crop_top - 1);
        int2 p00 = clamp(low, first, last);
        int2 p10 = clamp(int2(high.x, low.y), first, last);
        int2 p01 = clamp(int2(low.x, high.y), first, last);
        int2 p11 = clamp(high, first, last);
        float3 top = lerp(source_frame.Load(int3(p00, 0)).rgb,
                          source_frame.Load(int3(p10, 0)).rgb,
                          fraction.x);
        float3 bottom = lerp(source_frame.Load(int3(p01, 0)).rgb,
                             source_frame.Load(int3(p11, 0)).rgb,
                             fraction.x);
        rgb = lerp(top, bottom, fraction.y);
    }

    uint pixel = thread_id.y * output_width + thread_id.x;
    uint plane = output_width * output_height;
    if (pack_bgra8 != 0) {
        uint3 color = (uint3)round(saturate(rgb) * 255.0);
        output_values[pixel] = (255u << 24) | (color.r << 16) | (color.g << 8) | color.b;
    } else {
        output_values[pixel] = asuint(rgb.r);
        output_values[plane + pixel] = asuint(rgb.g);
        output_values[2 * plane + pixel] = asuint(rgb.b);
    }
}
"#;

/// Converts captured BGRA textures to normalized NCHW float RGB on the GPU.
///
/// All D3D12 objects must use the same device and direct queue as ONNX Runtime's
/// DirectML execution provider. `prepare` returns a device-local buffer in COMMON
/// state. Callers can wrap it with DirectML's `CreateGPUAllocationFromD3DResource`
/// and an ORT tensor. The shared queue orders the preprocessing dispatch before
/// ORT's inference without a CPU wait.
enum FrameOutput {
    PlanarRgb,
    PackedReadback,
    PackedShared,
}

struct GpuTimestamps {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
    frequency: u64,
}

impl GpuTimestamps {
    fn elapsed_ms(&self) -> Result<f64> {
        let mut mapped = std::ptr::null_mut();
        unsafe {
            self.readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 16 }), Some(&mut mapped))?;
        }
        ensure!(!mapped.is_null(), "D3D12 timestamp mapping was null");
        let [start, end] = unsafe { mapped.cast::<[u64; 2]>().read() };
        unsafe { self.readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
        ensure!(end >= start, "non-monotonic GPU timestamps");
        Ok((end - start) as f64 * 1000.0 / self.frequency as f64)
    }
}

pub struct GpuPreprocessor {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    command_list: ID3D12GraphicsCommandList,
    descriptor_heap: ID3D12DescriptorHeap,
    pipeline: ID3D12PipelineState,
    root_signature: ID3D12RootSignature,
    output: ID3D12Resource,
    output_width: u32,
    output_height: u32,
    fence: ID3D12Fence,
    fence_event: HANDLE,
    next_fence_value: u64,
    pending_fence_value: u64,
    frame_readback: Option<ID3D12Resource>,
    frame_readback_bytes: usize,
    frame_pixels: Vec<u8>,
    hip_shared_handle: Option<HANDLE>,
    // Keep the source texture alive until the GPU has finished reading it.
    pending_source: Option<ID3D12Resource>,
    timestamps: Option<GpuTimestamps>,
}

impl GpuPreprocessor {
    pub fn new(
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        width: usize,
        height: usize,
    ) -> Result<Self> {
        Self::new_with_frame_readback(device, queue, width, height, false)
    }

    pub fn new_with_frame_readback(
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        width: usize,
        height: usize,
        enable_frame_readback: bool,
    ) -> Result<Self> {
        Self::new_with_frame_interop(device, queue, width, height, enable_frame_readback, false)
    }

    pub fn new_with_frame_interop(
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        width: usize,
        height: usize,
        enable_frame_readback: bool,
        enable_hip_export: bool,
    ) -> Result<Self> {
        ensure!(
            width >= 1 && height >= 1,
            "output dimensions must be non-zero"
        );
        ensure!(
            width % 4 == 0 && height % 4 == 0,
            "output dimensions must be divisible by four"
        );
        let output_width = u32::try_from(width).context("output width exceeds D3D12 limits")?;
        let output_height = u32::try_from(height).context("output height exceeds D3D12 limits")?;
        let output_elements = width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(3))
            .and_then(|elements| u32::try_from(elements).ok())
            .context("output buffer exceeds D3D12 structured-buffer limits")?;

        // Verify that compute dispatches can execute on the caller's shared queue.
        let queue_desc = unsafe { queue.GetDesc() };
        ensure!(
            queue_desc.Type == D3D12_COMMAND_LIST_TYPE_DIRECT,
            "GPU preprocessing requires the shared Direct command queue"
        );

        let root_signature = create_root_signature(device)?;
        let shader = compile_preprocess_shader()?;
        let shader_bytecode = D3D12_SHADER_BYTECODE {
            pShaderBytecode: unsafe { shader.GetBufferPointer() },
            BytecodeLength: unsafe { shader.GetBufferSize() },
        };
        let pipeline_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root_signature.clone())),
            CS: shader_bytecode,
            NodeMask: 0,
            CachedPSO: D3D12_CACHED_PIPELINE_STATE::default(),
            Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
        };
        let pipeline: ID3D12PipelineState = unsafe {
            device
                .CreateComputePipelineState(&pipeline_desc)
                .context("creating D3D12 preprocessing pipeline")?
        };

        let allocator: ID3D12CommandAllocator = unsafe {
            device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .context("creating preprocessing command allocator")?
        };
        let command_list: ID3D12GraphicsCommandList = unsafe {
            device
                .CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &allocator,
                    None::<&ID3D12PipelineState>,
                )
                .context("creating preprocessing command list")?
        };
        unsafe {
            command_list
                .Close()
                .context("closing initial command list")?
        };

        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: DESCRIPTOR_COUNT,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        let descriptor_heap: ID3D12DescriptorHeap = unsafe {
            device
                .CreateDescriptorHeap(&heap_desc)
                .context("creating preprocessing descriptor heap")?
        };
        let descriptor_increment = unsafe {
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        };

        let buffer_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: u64::from(output_elements) * u64::from(std::mem::size_of::<f32>() as u32),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        let heap_properties = default_heap_properties();
        let mut output = None;
        unsafe {
            device
                .CreateCommittedResource(
                    &heap_properties,
                    if enable_hip_export {
                        D3D12_HEAP_FLAG_SHARED
                    } else {
                        D3D12_HEAP_FLAG_NONE
                    },
                    &buffer_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut output,
                )
                .context("allocating device-local NCHW output buffer")?;
        }
        let output = output.context("D3D12 returned no output buffer")?;
        let hip_shared_handle = if enable_hip_export {
            Some(unsafe {
                device
                    .CreateSharedHandle(&output, None, GENERIC_ALL.0, None)
                    .context("exporting packed BGRA output to HIP")?
            })
        } else {
            None
        };

        let frame_readback_bytes = width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(4))
            .context("packed frame size overflow")?;
        let frame_readback = if enable_frame_readback {
            let readback_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Alignment: 0,
                Width: frame_readback_bytes as u64,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_UNKNOWN,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_NONE,
            };
            let readback_heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
                MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
                CreationNodeMask: 1,
                VisibleNodeMask: 1,
            };
            let mut resource = None;
            unsafe {
                device
                    .CreateCommittedResource(
                        &readback_heap,
                        D3D12_HEAP_FLAG_NONE,
                        &readback_desc,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut resource,
                    )
                    .context("allocating packed frame readback buffer")?;
            }
            Some(resource.context("D3D12 returned no frame readback buffer")?)
        } else {
            None
        };

        let output_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: output_elements,
                    StructureByteStride: std::mem::size_of::<f32>() as u32,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_NONE,
                },
            },
        };
        let cpu_start = unsafe { descriptor_heap.GetCPUDescriptorHandleForHeapStart() };
        let mut uav_handle = cpu_start;
        uav_handle.ptr +=
            usize::try_from(descriptor_increment).context("invalid descriptor increment")?;
        unsafe {
            device.CreateUnorderedAccessView(Some(&output), None, Some(&output_uav), uav_handle);
        }

        let fence: ID3D12Fence = unsafe {
            device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .context("creating preprocessing fence")?
        };
        let fence_event = unsafe {
            CreateEventW(None, false, false, None).context("creating preprocessing fence event")?
        };
        ensure!(
            !fence_event.0.is_null(),
            "CreateEventW returned an invalid handle"
        );

        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            allocator,
            command_list,
            descriptor_heap,
            pipeline,
            root_signature,
            output,
            output_width,
            output_height,
            fence,
            fence_event,
            next_fence_value: 1,
            pending_fence_value: 0,
            pending_source: None,
            frame_readback,
            frame_readback_bytes,
            frame_pixels: vec![
                0;
                if enable_frame_readback {
                    frame_readback_bytes
                } else {
                    0
                }
            ],
            hip_shared_handle,
            timestamps: None,
        })
    }

    pub(crate) fn enable_profiling(&mut self) -> Result<()> {
        let mut heap = None;
        let mut readback = None;
        let frequency = unsafe { self.queue.GetTimestampFrequency() }?;
        ensure!(frequency > 0, "D3D12 timestamp frequency is zero");
        unsafe {
            self.device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC {
                Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0,
            }, &mut heap)?;
            self.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..default_heap_properties() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 16, Height: 1,
                    DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST, None, &mut readback,
            )?;
        }
        self.timestamps = Some(GpuTimestamps {
            heap: heap.context("no timestamp heap")?,
            readback: readback.context("no timestamp readback")?,
            frequency,
        });
        Ok(())
    }

    /// Resize and convert a BGRA8 texture entirely on the GPU.
    ///
    /// The source must be a single-sample 2D texture in COMMON state, owned by
    /// this preprocessor's D3D12 device. The returned buffer has NCHW float RGB
    /// values normalized to [0, 1] and remains in COMMON state for DirectML.
    pub fn prepare(
        &mut self,
        texture: &ID3D12Resource,
        width: u32,
        height: u32,
    ) -> Result<&ID3D12Resource> {
        self.prepare_with_crop(texture, width, height, 0, 0, false)
    }

    /// Center-crop one fifth from each side, resize, and vertically flip a
    /// BGRA8 texture on the GPU before converting it to NCHW float RGB.
    pub fn prepare_center_crop_flipped(
        &mut self,
        texture: &ID3D12Resource,
        width: u32,
        height: u32,
    ) -> Result<&ID3D12Resource> {
        ensure!(
            width >= 5 && height >= 5,
            "source texture is too small to crop"
        );
        self.prepare_with_crop(texture, width, height, width / 5, height / 5, true)
    }

    /// Crop, resize, flip, and pack the image as BGRA8, then read it to CPU memory.
    pub fn prepare_center_crop_bgra8(
        &mut self,
        texture: &ID3D12Resource,
        width: u32,
        height: u32,
    ) -> Result<&[u8]> {
        ensure!(
            width >= 5 && height >= 5,
            "source texture is too small to crop"
        );
        ensure!(
            self.frame_readback.is_some(),
            "packed frame readback was not enabled"
        );
        self.prepare_with_crop_format(
            texture,
            width,
            height,
            width / 5,
            height / 5,
            true,
            FrameOutput::PackedReadback,
        )?;
        self.read_packed_frame()
    }

    /// Produce BGRA8 on the shared D3D12 buffer and wait until it is ready for HIP.
    pub fn prepare_center_crop_bgra8_for_hip(
        &mut self,
        texture: &ID3D12Resource,
        width: u32,
        height: u32,
        cpu_qpc: &mut [i64; 3],
        gpu_ms: &mut Option<f64>,
    ) -> Result<(u64, usize, usize)> {
        ensure!(
            self.hip_shared_handle.is_some(),
            "HIP shared D3D12 resource was not enabled"
        );
        ensure!(
            width >= 5 && height >= 5,
            "source texture is too small to crop"
        );
        let profiling = self.timestamps.is_some();
        cpu_qpc[0] = crate::profile::stamp(profiling);
        self.prepare_with_crop_format(
            texture,
            width,
            height,
            width / 5,
            height / 5,
            true,
            FrameOutput::PackedShared,
        )?;
        cpu_qpc[1] = crate::profile::stamp(profiling);
        self.wait_previous_if_needed()?;
        cpu_qpc[2] = crate::profile::stamp(profiling);
        if let Some(timestamps) = &self.timestamps {
            *gpu_ms = Some(timestamps.elapsed_ms()?);
        }
        self.hip_shared_buffer_info()
    }

    /// Return the import metadata for the packed output buffer.
    pub fn hip_shared_buffer_info(&self) -> Result<(u64, usize, usize)> {
        let handle = self
            .hip_shared_handle
            .context("HIP handle is unavailable")?;
        let resource_desc = unsafe { self.output.GetDesc() };
        let allocation = unsafe { self.device.GetResourceAllocationInfo(0, &[resource_desc]) };
        Ok((
            handle.0 as usize as u64,
            usize::try_from(allocation.SizeInBytes)
                .context("D3D12 allocation size exceeds usize")?,
            self.frame_readback_bytes,
        ))
    }

    /// Read the already packed frame without running the preprocessing shader again.
    pub fn read_current_packed_frame(&mut self) -> Result<&[u8]> {
        self.wait_previous_if_needed()?;
        ensure!(
            self.frame_readback.is_some(),
            "packed frame readback was not enabled"
        );
        let readback = self
            .frame_readback
            .as_ref()
            .context("frame readback buffer is unavailable")?;
        unsafe {
            self.allocator
                .Reset()
                .context("resetting packed frame readback allocator")?;
            self.command_list
                .Reset(&self.allocator, None)
                .context("resetting packed frame readback command list")?;
            self.command_list.ResourceBarrier(&[transition_barrier(
                &self.output,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            self.command_list.CopyBufferRegion(
                readback,
                0,
                &self.output,
                0,
                self.frame_readback_bytes as u64,
            );
            self.command_list.ResourceBarrier(&[transition_barrier(
                &self.output,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
            self.command_list
                .Close()
                .context("closing packed frame readback command list")?;
            let command_list: ID3D12CommandList = self.command_list.cast()?;
            let fence_value = self.next_fence_value;
            self.next_fence_value = fence_value
                .checked_add(1)
                .context("preprocessing fence value overflow")?;
            self.pending_fence_value = fence_value;
            self.queue.ExecuteCommandLists(&[Some(command_list)]);
            self.queue
                .Signal(&self.fence, fence_value)
                .context("signaling packed frame readback fence")?;
        }
        self.read_packed_frame()
    }

    fn prepare_with_crop(
        &mut self,
        texture: &ID3D12Resource,
        width: u32,
        height: u32,
        crop_left: u32,
        crop_top: u32,
        flip_y: bool,
    ) -> Result<&ID3D12Resource> {
        self.prepare_with_crop_format(
            texture,
            width,
            height,
            crop_left,
            crop_top,
            flip_y,
            FrameOutput::PlanarRgb,
        )
    }

    fn prepare_with_crop_format(
        &mut self,
        texture: &ID3D12Resource,
        width: u32,
        height: u32,
        crop_left: u32,
        crop_top: u32,
        flip_y: bool,
        output: FrameOutput,
    ) -> Result<&ID3D12Resource> {
        let pack_bgra8 = !matches!(output, FrameOutput::PlanarRgb);
        let readback_now = matches!(output, FrameOutput::PackedReadback);
        ensure!(
            width > 0 && height > 0,
            "source texture dimensions must be non-zero"
        );
        self.wait_previous_if_needed()?;

        let source_desc = unsafe { texture.GetDesc() };
        ensure!(
            source_desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            "captured frame must be a 2D texture"
        );
        ensure!(
            source_desc.Width == u64::from(width) && source_desc.Height == height,
            "source texture size does not match the supplied dimensions"
        );
        ensure!(
            source_desc.SampleDesc.Count == 1,
            "multisampled capture textures are unsupported"
        );
        ensure!(
            source_desc.Format == DXGI_FORMAT_B8G8R8A8_UNORM
                || source_desc.Format == DXGI_FORMAT_B8G8R8A8_TYPELESS,
            "captured texture must use BGRA8 UNORM, got {:?}",
            source_desc.Format
        );

        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        let cpu_start = unsafe { self.descriptor_heap.GetCPUDescriptorHandleForHeapStart() };
        unsafe {
            self.device
                .CreateShaderResourceView(Some(texture), Some(&srv_desc), cpu_start);
        }

        let timestamps = self.timestamps.as_ref().filter(|_| matches!(output, FrameOutput::PackedShared));
        unsafe {
            self.allocator
                .Reset()
                .context("resetting preprocessing command allocator")?;
            self.command_list
                .Reset(&self.allocator, Some(&self.pipeline))
                .context("resetting preprocessing command list")?;
            if let Some(t) = timestamps {
                self.command_list.EndQuery(&t.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            }
            self.command_list.ResourceBarrier(&[
                transition_barrier(
                    texture,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ),
                transition_barrier(
                    &self.output,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
            ]);
            self.command_list
                .SetDescriptorHeaps(&[Some(self.descriptor_heap.clone())]);
            self.command_list
                .SetComputeRootSignature(&self.root_signature);
            self.command_list.SetPipelineState(&self.pipeline);
            self.command_list.SetComputeRootDescriptorTable(
                0,
                self.descriptor_heap.GetGPUDescriptorHandleForHeapStart(),
            );
            let dimensions = [
                width,
                height,
                self.output_width,
                self.output_height,
                crop_left,
                crop_top,
                u32::from(flip_y),
                u32::from(pack_bgra8),
            ];
            self.command_list.SetComputeRoot32BitConstants(
                1,
                dimensions.len() as u32,
                dimensions.as_ptr().cast(),
                0,
            );
            self.command_list.Dispatch(
                self.output_width.div_ceil(THREADS_X),
                self.output_height.div_ceil(THREADS_Y),
                1,
            );
            self.command_list.ResourceBarrier(&[
                transition_barrier(
                    texture,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
                transition_barrier(
                    &self.output,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    if readback_now {
                        D3D12_RESOURCE_STATE_COPY_SOURCE
                    } else {
                        D3D12_RESOURCE_STATE_COMMON
                    },
                ),
            ]);
            if readback_now {
                let readback = self
                    .frame_readback
                    .as_ref()
                    .context("frame readback buffer is unavailable")?;
                self.command_list.CopyBufferRegion(
                    readback,
                    0,
                    &self.output,
                    0,
                    self.frame_readback_bytes as u64,
                );
                self.command_list.ResourceBarrier(&[transition_barrier(
                    &self.output,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                )]);
            }
            if let Some(t) = timestamps {
                self.command_list.EndQuery(&t.heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                self.command_list.ResolveQueryData(&t.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &t.readback, 0);
            }
            self.command_list
                .Close()
                .context("closing preprocessing command list")?;
            let command_list: ID3D12CommandList = self.command_list.cast()?;
            let fence_value = self.next_fence_value;
            let next_fence_value = fence_value
                .checked_add(1)
                .context("preprocessing fence value overflow")?;
            // Keep the source alive before submitting work, even if enqueueing
            // the fence signal reports a device error after ExecuteCommandLists.
            self.pending_source = Some(texture.clone());
            self.pending_fence_value = fence_value;
            self.next_fence_value = next_fence_value;
            self.queue.ExecuteCommandLists(&[Some(command_list)]);
            self.queue
                .Signal(&self.fence, self.pending_fence_value)
                .context("signaling preprocessing fence")?;
        }

        Ok(&self.output)
    }

    fn read_packed_frame(&mut self) -> Result<&[u8]> {
        self.wait_previous_if_needed()?;
        let readback = self
            .frame_readback
            .as_ref()
            .context("frame readback buffer is unavailable")?;
        let range = D3D12_RANGE {
            Begin: 0,
            End: self.frame_readback_bytes,
        };
        let mut mapped = std::ptr::null_mut();
        unsafe {
            readback
                .Map(0, Some(&range), Some(&mut mapped))
                .context("mapping packed frame readback buffer")?;
        }
        ensure!(
            !mapped.is_null(),
            "D3D12 returned a null mapped frame buffer"
        );
        unsafe {
            std::ptr::copy_nonoverlapping(
                mapped.cast::<u8>(),
                self.frame_pixels.as_mut_ptr(),
                self.frame_pixels.len(),
            );
            readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        }
        Ok(&self.frame_pixels)
    }

    fn wait_previous_if_needed(&mut self) -> Result<()> {
        if self.pending_fence_value == 0 {
            return Ok(());
        }
        let completed = unsafe { self.fence.GetCompletedValue() };
        if completed < self.pending_fence_value {
            unsafe {
                self.fence
                    .SetEventOnCompletion(self.pending_fence_value, self.fence_event)
                    .context("setting preprocessing fence event")?;
                let status = WaitForSingleObject(self.fence_event, INFINITE);
                ensure!(
                    status == WAIT_OBJECT_0,
                    "waiting for preprocessing fence failed: {status:?}"
                );
            }
        }
        self.pending_source = None;
        self.pending_fence_value = 0;
        Ok(())
    }
}

impl Drop for GpuPreprocessor {
    fn drop(&mut self) {
        let _ = self.wait_previous_if_needed();
        if let Some(handle) = self.hip_shared_handle.take() {
            unsafe {
                let _ = CloseHandle(handle);
            }
        }
        unsafe {
            let _ = CloseHandle(self.fence_event);
        }
    }
}

fn create_root_signature(device: &ID3D12Device) -> Result<ID3D12RootSignature> {
    let ranges = [
        D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 0,
        },
        D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 1,
        },
    ];
    let parameters = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: ranges.len() as u32,
                    pDescriptorRanges: ranges.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 8,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: parameters.len() as u32,
        pParameters: parameters.as_ptr(),
        NumStaticSamplers: 0,
        pStaticSamplers: std::ptr::null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    let mut blob: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    unsafe {
        D3D12SerializeRootSignature(
            &desc,
            D3D_ROOT_SIGNATURE_VERSION_1,
            &mut blob,
            Some(&mut errors),
        )
        .map_err(|error| {
            anyhow::anyhow!(
                "serializing preprocessing root signature: {}",
                blob_error(&errors).unwrap_or_else(|| error.to_string())
            )
        })?;
    }
    let blob = blob.context("D3D12 returned no serialized root signature")?;
    let bytes = unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    };
    unsafe {
        device
            .CreateRootSignature(0, bytes)
            .context("creating preprocessing root signature")
    }
}

fn compile_preprocess_shader() -> Result<ID3DBlob> {
    let source_name = b"vision-gpu-preprocess.hlsl\0";
    let entry_point = b"main\0";
    let target = b"cs_5_0\0";
    let mut shader: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    unsafe {
        D3DCompile(
            PREPROCESS_SHADER.as_ptr().cast(),
            PREPROCESS_SHADER.len(),
            PCSTR(source_name.as_ptr()),
            None,
            None,
            PCSTR(entry_point.as_ptr()),
            PCSTR(target.as_ptr()),
            0,
            0,
            &mut shader,
            Some(&mut errors),
        )
        .map_err(|error| {
            anyhow::anyhow!(
                "compiling preprocessing shader: {}",
                blob_error(&errors).unwrap_or_else(|| error.to_string())
            )
        })?;
    }
    shader.context("D3DCompile returned no shader")
}

fn blob_error(blob: &Option<ID3DBlob>) -> Option<String> {
    let blob = blob.as_ref()?;
    let pointer = unsafe { blob.GetBufferPointer() }.cast::<u8>();
    let length = unsafe { blob.GetBufferSize() };
    if pointer.is_null() || length == 0 {
        return None;
    }
    let message = unsafe { std::slice::from_raw_parts(pointer, length) };
    Some(
        String::from_utf8_lossy(message)
            .trim_end_matches('\0')
            .to_owned(),
    )
}

fn default_heap_properties() -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
    }
}

fn transition_barrier(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: ManuallyDrop::new(Some(resource.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}
