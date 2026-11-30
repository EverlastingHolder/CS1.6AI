//! Import a D3D12 allocation exported by the capture process and copy it to
//! a Burn-owned ROCm byte tensor without reading pixels through host memory.

use std::{
    ffi::c_void,
    mem::zeroed,
    ptr::{null, null_mut},
};

use anyhow::{Context, Result, bail, ensure};
use burn::{
    backend::Rocm,
    tensor::{DType, Device, Int, Tensor, TensorCreationOptions},
};
use cubecl::hip::compute::HipServer;
use cubecl_hip_sys::{
    hipDestroyExternalMemory, hipDeviceSynchronize, hipExternalMemory_t,
    hipExternalMemoryBufferDesc, hipExternalMemoryGetMappedBuffer, hipExternalMemoryHandleDesc,
    hipExternalMemoryHandleDesc_st__bindgen_ty_1,
    hipExternalMemoryHandleDesc_st__bindgen_ty_1__bindgen_ty_1, hipExternalMemoryHandleType,
    hipExternalMemoryHandleType_enum_hipExternalMemoryHandleTypeD3D12Heap,
    hipExternalMemoryHandleType_enum_hipExternalMemoryHandleTypeD3D12Resource,
    hipImportExternalMemory, hipMemcpy, hipMemcpyKind_hipMemcpyDeviceToDevice,
};

use crate::frame_ppo_model::GpuFrame;

const PROCESS_DUP_HANDLE: u32 = 0x0040;
const DUPLICATE_SAME_ACCESS: u32 = 0x0002;

type WinHandle = *mut c_void;
type WinBool = i32;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn OpenProcess(desired_access: u32, inherit_handle: WinBool, process_id: u32) -> WinHandle;
    fn GetCurrentProcess() -> WinHandle;
    fn DuplicateHandle(
        source_process: WinHandle,
        source_handle: WinHandle,
        target_process: WinHandle,
        target_handle: *mut WinHandle,
        desired_access: u32,
        inherit_handle: WinBool,
        options: u32,
    ) -> WinBool;
    fn CloseHandle(handle: WinHandle) -> WinBool;
}

/// An imported D3D12 resource mapped in HIP. Its lifetime must not exceed the
/// producer resource, and the producer queue must finish writing before reads.
pub struct ImportedFrame {
    external_memory: hipExternalMemory_t,
    mapped_pointer: *mut c_void,
    allocation_bytes: u64,
    handle_type: hipExternalMemoryHandleType,
}

impl ImportedFrame {
    /// Duplicate an NT handle from the producer process and import its D3D12
    /// resource into HIP. Type 5 is a committed resource. Type 4 is a shared
    /// heap whose mapped buffer must start at offset zero.
    pub fn import(
        producer_pid: u32,
        handle: usize,
        external_bytes: u64,
        handle_type: u32,
        _device: &Device,
    ) -> Result<Self> {
        ensure!(producer_pid != 0, "D3D12 producer PID must be nonzero");
        ensure!(handle != 0, "D3D12 shared handle must be nonzero");
        ensure!(external_bytes > 0, "D3D12 allocation size must be nonzero");
        ensure!(
            handle_type
                == hipExternalMemoryHandleType_enum_hipExternalMemoryHandleTypeD3D12Resource
                || handle_type
                    == hipExternalMemoryHandleType_enum_hipExternalMemoryHandleTypeD3D12Heap,
            "HIP D3D12 import expects handle type 5 (resource) or 4 (heap), got {handle_type}"
        );

        let duplicated = duplicate_handle(producer_pid, handle)?;
        let handle_union = hipExternalMemoryHandleDesc_st__bindgen_ty_1 {
            win32: hipExternalMemoryHandleDesc_st__bindgen_ty_1__bindgen_ty_1 {
                handle: duplicated,
                name: null(),
            },
        };
        // HIP requires the dedicated flag for a committed D3D12 resource.
        let mut descriptor: hipExternalMemoryHandleDesc = unsafe { zeroed() };
        descriptor.type_ = handle_type;
        descriptor.handle = handle_union;
        descriptor.size = external_bytes;
        if handle_type == hipExternalMemoryHandleType_enum_hipExternalMemoryHandleTypeD3D12Resource
        {
            descriptor.flags = 1; // hipExternalMemoryDedicated
        }

        let mut external_memory: hipExternalMemory_t = null_mut();
        // HIP documents the NT handle as borrowed by the descriptor. Close
        // our DuplicateHandle copy once import has returned.
        let import_status = unsafe { hipImportExternalMemory(&mut external_memory, &descriptor) };
        unsafe { CloseHandle(duplicated) };
        ensure!(
            import_status == 0,
            "hipImportExternalMemory failed with HIP status {import_status} for D3D12 handle type {handle_type}"
        );

        let buffer = hipExternalMemoryBufferDesc {
            offset: 0,
            size: external_bytes,
            flags: 0,
            reserved: [0; 16],
        };
        let mut mapped_pointer = null_mut();
        let map_status = unsafe {
            hipExternalMemoryGetMappedBuffer(&mut mapped_pointer, external_memory, &buffer)
        };
        if map_status != 0 {
            unsafe { hipDestroyExternalMemory(external_memory) };
            bail!(
                "hipExternalMemoryGetMappedBuffer failed with HIP status {map_status} for D3D12 handle type {handle_type}"
            );
        }
        ensure!(
            !mapped_pointer.is_null(),
            "HIP returned a null D3D12 mapping"
        );

        Ok(Self {
            external_memory,
            mapped_pointer,
            allocation_bytes: external_bytes,
            handle_type,
        })
    }

    /// Copy packed bytes from the imported D3D12 allocation into a Burn-owned
    /// ROCm U8 tensor using a device-to-device HIP copy.
    pub fn copy_to_gpu(&self, frame_bytes: usize, device: &Device) -> Result<GpuFrame> {
        ensure!(
            self.handle_type
                == hipExternalMemoryHandleType_enum_hipExternalMemoryHandleTypeD3D12Resource,
            "D3D12 heap imports require a producer-specific resource offset"
        );
        ensure!(
            frame_bytes > 0 && frame_bytes as u64 <= self.allocation_bytes,
            "frame size {frame_bytes} exceeds imported D3D12 allocation size {}",
            self.allocation_bytes
        );
        ensure!(
            !self.mapped_pointer.is_null(),
            "imported D3D12 mapping is null"
        );

        let frame = Tensor::<1, Int>::empty(
            [frame_bytes],
            TensorCreationOptions::new(device.clone()).with_dtype(DType::U8),
        );
        ensure!(
            frame.dtype() == DType::U8,
            "Burn destination tensor did not retain U8 dtype"
        );
        let primitive = frame
            .clone()
            .try_into_primitive::<Rocm>()
            .map_err(|error| {
                anyhow::anyhow!("extracting the Burn-owned HIP allocation: {error:?}")
            })?;
        #[cfg(feature = "fusion")]
        let primitive = primitive
            .client
            .clone()
            .resolve_tensor_int::<burn_cubecl::CubeBackend>(primitive);
        let target = primitive
            .client
            .get_resource::<HipServer>(primitive.handle.clone())
            .context("resolving the Burn-owned HIP allocation")?;
        let target_pointer = target.resource().ptr;
        ensure!(
            !target_pointer.is_null(),
            "Burn returned a null destination HIP pointer"
        );

        // SAFETY: both pointers name allocations on the same HIP device.
        // The Burn resource guard retains the destination page for the copy,
        // and ImportedFrame retains the mapped D3D12 allocation.
        let status = unsafe {
            hipMemcpy(
                target_pointer,
                self.mapped_pointer,
                frame_bytes,
                hipMemcpyKind_hipMemcpyDeviceToDevice,
            )
        };
        ensure!(
            status == 0,
            "HIP device-to-device copy failed with HIP status {status}"
        );
        // Burn may enqueue subsequent tensor work on its own stream. Fence
        // HIP's default stream here so the copied bytes are ready before the
        // caller can submit a Burn operation that consumes this tensor.
        let sync_status = unsafe { hipDeviceSynchronize() };
        ensure!(
            sync_status == 0,
            "HIP device synchronization after D2D copy failed with HIP status {sync_status}"
        );
        Ok(frame)
    }
}

impl Drop for ImportedFrame {
    fn drop(&mut self) {
        if !self.external_memory.is_null() {
            // HIP owns the mapping through the imported external-memory object.
            unsafe { hipDestroyExternalMemory(self.external_memory) };
        }
    }
}

fn duplicate_handle(producer_pid: u32, handle: usize) -> Result<WinHandle> {
    // SAFETY: these are standard kernel32 process and handle APIs. The foreign
    // handle is only dereferenced by DuplicateHandle in its owning process.
    unsafe {
        let source_process = OpenProcess(PROCESS_DUP_HANDLE, 0, producer_pid);
        if source_process.is_null() {
            bail!(
                "OpenProcess(PROCESS_DUP_HANDLE) failed for D3D12 producer PID {producer_pid}: {}",
                std::io::Error::last_os_error()
            );
        }
        let mut duplicated = null_mut();
        let succeeded = DuplicateHandle(
            source_process,
            handle as WinHandle,
            GetCurrentProcess(),
            &mut duplicated,
            0,
            0,
            DUPLICATE_SAME_ACCESS,
        );
        let close_status = CloseHandle(source_process);
        ensure!(
            succeeded != 0,
            "DuplicateHandle failed for D3D12 producer PID {producer_pid}: {}",
            std::io::Error::last_os_error()
        );
        ensure!(
            close_status != 0,
            "CloseHandle failed for D3D12 producer PID {producer_pid}"
        );
        ensure!(
            !duplicated.is_null(),
            "DuplicateHandle returned a null handle"
        );
        Ok(duplicated)
    }
}
