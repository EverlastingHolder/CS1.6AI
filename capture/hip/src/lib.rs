//! Import a D3D12 allocation into HIP without a machine-learning backend.

use std::{
    ffi::c_void,
    mem::zeroed,
    ptr::{null, null_mut},
};

use anyhow::{Result, bail, ensure};
use cubecl_hip_sys::{
    hipDestroyExternalMemory, hipDeviceSynchronize, hipExternalMemory_t,
    hipExternalMemoryBufferDesc, hipExternalMemoryGetMappedBuffer, hipExternalMemoryHandleDesc,
    hipExternalMemoryHandleDesc_st__bindgen_ty_1,
    hipExternalMemoryHandleDesc_st__bindgen_ty_1__bindgen_ty_1, hipExternalMemoryHandleType,
    hipExternalMemoryHandleType_enum_hipExternalMemoryHandleTypeD3D12Heap,
    hipExternalMemoryHandleType_enum_hipExternalMemoryHandleTypeD3D12Resource,
    hipFree, hipImportExternalMemory, hipMemcpy, hipMemcpyKind_hipMemcpyDeviceToDevice,
};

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
        if mapped_pointer.is_null() {
            unsafe { hipDestroyExternalMemory(external_memory) };
            bail!("HIP returned a null D3D12 mapping");
        }

        Ok(Self {
            external_memory,
            mapped_pointer,
            allocation_bytes: external_bytes,
            handle_type,
        })
    }

    /// Copy from a ready committed D3D12 resource to a caller-owned HIP allocation.
    /// # Safety
    /// The caller must guarantee a valid destination of at least frame_bytes,
    /// the same HIP device, producer lifetime and that no new frame can overwrite
    /// the source until this synchronous copy finishes.
    pub unsafe fn copy_to(&self, destination: *mut c_void, frame_bytes: usize) -> Result<()> {
        unsafe { self.copy_to_with_markers(destination, frame_bytes, || {}) }
    }

    /// Copy using the same operations as `copy_to`, calling the marker before
    /// the copy, between copy and device sync, and after device sync.
    /// # Safety
    /// The caller must meet the requirements of `copy_to`.
    pub unsafe fn copy_to_with_markers(
        &self, destination: *mut c_void, frame_bytes: usize, mut mark: impl FnMut(),
    ) -> Result<()> {
        ensure!(self.handle_type == hipExternalMemoryHandleType_enum_hipExternalMemoryHandleTypeD3D12Resource,
            "only committed D3D12 resources are supported for copying");
        ensure!(!destination.is_null() && frame_bytes > 0 && frame_bytes as u64 <= self.allocation_bytes,
            "invalid destination or frame size");
        mark();
        let status = unsafe { hipMemcpy(destination, self.mapped_pointer, frame_bytes, hipMemcpyKind_hipMemcpyDeviceToDevice) };
        mark();
        ensure!(status == 0, "HIP D2D copy failed: {status}");
        let status = unsafe { hipDeviceSynchronize() };
        mark();
        ensure!(status == 0, "HIP synchronization failed: {status}");
        Ok(())
    }

    /// Release the mapped buffer and its imported resource, reporting HIP errors.
    pub fn close(mut self) -> Result<()> {
        self.release()
    }

    fn release(&mut self) -> Result<()> {
        // Destroying the external object alone leaves the buffer mapped on Windows.
        if !self.mapped_pointer.is_null() {
            let status = unsafe { hipFree(self.mapped_pointer) };
            ensure!(status == 0, "HIP mapped buffer release failed: {status}");
            self.mapped_pointer = null_mut();
        }
        if !self.external_memory.is_null() {
            let status = unsafe { hipDestroyExternalMemory(self.external_memory) };
            ensure!(status == 0, "HIP external memory destruction failed: {status}");
            self.external_memory = null_mut();
        }
        Ok(())
    }
}

impl Drop for ImportedFrame {
    fn drop(&mut self) {
        let _ = self.release();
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
