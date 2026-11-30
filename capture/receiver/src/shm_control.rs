//! Writer side of the opt-in local shared-memory control experiment.
//!
//! This module deliberately does not touch the capture/GPU transport. The client
//! owns the same named mutex when it reads or applies a command.

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;
use std::fs;
use std::mem::{offset_of, size_of};
use std::path::Path;
use std::ptr::{self, NonNull};
use std::thread;
use std::time::{Duration, Instant};

const MAGIC: u32 = 0x314D4853;
const ABI: u32 = 1;
const ACK_CAPACITY: usize = 2048;
const HEADER_BYTES: usize = 96;
const ACK_BYTES: usize = 48;
const MAPPING_BYTES: usize = HEADER_BYTES + ACK_CAPACITY * ACK_BYTES;
const MAX_COMMAND_MASK: u16 = 0x03ff;
const SAME_MASK_THROTTLE: Duration = Duration::from_millis(30);
const LOCK_TIMEOUT_MS: u32 = 100;
const WAIT_OBJECT_0: u32 = 0;
const WAIT_ABANDONED: u32 = 0x80;
const WAIT_TIMEOUT: u32 = 0x102;
const ERROR_ALREADY_EXISTS: u32 = 183;
const PAGE_READWRITE: u32 = 0x04;
const FILE_MAP_ALL_ACCESS: u32 = 0x000f001f;

#[repr(C, align(8))]
struct SharedHeader {
    magic: u32,
    abi: u32,
    bytes: u32,
    client_pid: u32,
    session: u64,
    generation: u64,
    seq: u64,
    publish_qpc: i64,
    mask: u32,
    enabled: u32,
    ack_written: u64,
    polls: u64,
    timeouts: u64,
    skipped: u64,
    applied_mask: u32,
    status: u32,
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Default)]
struct AckRecord {
    seq: u64,
    generation: u64,
    publish_qpc: i64,
    read_qpc: i64,
    apply_qpc: i64,
    mask: u32,
    flags: u32,
}

const _: () = assert!(size_of::<SharedHeader>() == HEADER_BYTES);
const _: () = assert!(offset_of!(SharedHeader, ack_written) == 56);
const _: () = assert!(size_of::<AckRecord>() == ACK_BYTES);
const _: () = assert!(offset_of!(AckRecord, apply_qpc) == 32);

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateMutexW(attributes: *const c_void, initial_owner: i32, name: *const u16) -> isize;
    fn OpenMutexW(access: u32, inherit: i32, name: *const u16) -> isize;
    fn CreateFileMappingW(
        file: isize,
        attributes: *const c_void,
        protect: u32,
        maximum_size_high: u32,
        maximum_size_low: u32,
        name: *const u16,
    ) -> isize;
    fn OpenFileMappingW(access: u32, inherit: i32, name: *const u16) -> isize;
    fn MapViewOfFile(mapping: isize, access: u32, offset_high: u32, offset_low: u32, bytes: usize) -> *mut c_void;
    fn UnmapViewOfFile(address: *const c_void) -> i32;
    fn CloseHandle(handle: isize) -> i32;
    fn WaitForSingleObject(handle: isize, milliseconds: u32) -> u32;
    fn ReleaseMutex(handle: isize) -> i32;
    fn GetLastError() -> u32;
    fn QueryPerformanceCounter(counter: *mut i64) -> i32;
}

struct WinHandle(isize);

impl Drop for WinHandle {
    fn drop(&mut self) {
        if self.0 != 0 {
            unsafe { CloseHandle(self.0) };
        }
    }
}

struct MutexGuard(isize);

impl Drop for MutexGuard {
    fn drop(&mut self) {
        unsafe { ReleaseMutex(self.0) };
    }
}

pub struct ShmControl {
    _mapping: WinHandle,
    mutex: WinHandle,
    view: NonNull<u8>,
    session: u64,
    client_pid: u32,
    generation: u64,
    next_seq: u64,
    ack_cursor: u64,
    lost_acks: u64,
    last_mask: Option<u16>,
    last_publish: Option<Instant>,
    commands: Vec<Value>,
    acks: Vec<Value>,
}

// The view is process-local memory guarded for every cross-process access by the
// named mutex. Calls are made from the receiver's single control thread.
unsafe impl Send for ShmControl {}

impl ShmControl {
    pub fn open(session: &str, pid: u32) -> Result<Self> {
        ensure!(cfg!(windows), "shared-memory input is Windows-only");
        ensure!(pid != 0, "client PID must be nonzero");
        let session = parse_session(session)?;
        let session_text = format!("{session:016x}");
        let mapping_name = wide(&format!("Local\\CS16AI.Input.{session_text}"));
        let mutex_name = wide(&format!("Local\\CS16AI.Input.Lock.{session_text}"));

        let mutex_raw = unsafe { CreateMutexW(ptr::null(), 0, mutex_name.as_ptr()) };
        ensure!(mutex_raw != 0, "CreateMutexW failed: {}", unsafe { GetLastError() });
        let mutex = WinHandle(mutex_raw);
        ensure!(unsafe { GetLastError() } != ERROR_ALREADY_EXISTS, "shared-memory session mutex already exists");

        let mapping_raw = unsafe {
            CreateFileMappingW(-1, ptr::null(), PAGE_READWRITE, 0, MAPPING_BYTES as u32, mapping_name.as_ptr())
        };
        ensure!(mapping_raw != 0, "CreateFileMappingW failed: {}", unsafe { GetLastError() });
        let mapping = WinHandle(mapping_raw);
        ensure!(unsafe { GetLastError() } != ERROR_ALREADY_EXISTS, "shared-memory session mapping already exists");

        let address = unsafe { MapViewOfFile(mapping.0, FILE_MAP_ALL_ACCESS, 0, 0, MAPPING_BYTES) };
        let view = NonNull::new(address.cast::<u8>()).context("MapViewOfFile failed")?;
        let mut owner = Self {
            _mapping: mapping, mutex, view, session, generation: 1, next_seq: 0,
            client_pid: pid, ack_cursor: 0, lost_acks: 0, last_mask: None, last_publish: None,
            commands: Vec::new(), acks: Vec::new(),
        };
        {
            let _guard = owner.lock()?;
            let header = owner.header_mut();
            // A newly-created page mapping is zero-filled. Refuse any unexpected
            // contents rather than adopting a foreign or stale ABI instance.
            ensure!(header.magic == 0 && header.abi == 0, "new mapping was not zero initialized");
            header.magic = MAGIC;
            header.abi = ABI;
            header.bytes = MAPPING_BYTES as u32;
            header.client_pid = pid;
            header.session = session;
            header.generation = 1;
            header.seq = 0;
            header.status = 0;
        }
        Ok(owner)
    }

    /// Attach to the parent's live mapping for the isolated crash probe. Unlike
    /// `open`, this never creates, clears, or reinitializes shared state.
    pub fn attach_for_probe(session: &str, pid: u32) -> Result<Self> {
        ensure!(cfg!(windows), "shared-memory input is Windows-only");
        let session = parse_session(session)?;
        let session_text = format!("{session:016x}");
        let mapping_name = wide(&format!("Local\\CS16AI.Input.{session_text}"));
        let mutex_name = wide(&format!("Local\\CS16AI.Input.Lock.{session_text}"));
        let mutex_raw = unsafe { OpenMutexW(0x0010_0001, 0, mutex_name.as_ptr()) };
        ensure!(mutex_raw != 0, "OpenMutexW failed: {}", unsafe { GetLastError() });
        let mutex = WinHandle(mutex_raw);
        let mapping_raw = unsafe { OpenFileMappingW(FILE_MAP_ALL_ACCESS, 0, mapping_name.as_ptr()) };
        ensure!(mapping_raw != 0, "OpenFileMappingW failed: {}", unsafe { GetLastError() });
        let mapping = WinHandle(mapping_raw);
        let address = unsafe { MapViewOfFile(mapping.0, FILE_MAP_ALL_ACCESS, 0, 0, MAPPING_BYTES) };
        let view = NonNull::new(address.cast::<u8>()).context("MapViewOfFile failed")?;
        let mut attached = Self {
            _mapping: mapping, mutex, view, session, client_pid: pid, generation: 0, next_seq: 0,
            ack_cursor: 0, lost_acks: 0, last_mask: None, last_publish: None,
            commands: Vec::new(), acks: Vec::new(),
        };
        {
            let _guard = attached.lock()?;
            attached.validate_header()?;
            let (generation, seq, ack_written, status) = {
                let h = attached.header();
                (h.generation, h.seq, h.ack_written, h.status)
            };
            ensure!(status == 1, "shared-memory client is not ready");
            attached.generation = generation;
            attached.next_seq = seq;
            attached.ack_cursor = ack_written;
        }
        Ok(attached)
    }

    pub fn wait_ready(&self, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        loop {
            {
                let _guard = self.lock()?;
                self.validate_header()?;
                match self.header().status {
                    0 => {}
                    1 => return Ok(()),
                    status => bail!("shared-memory input failed before ready (status {status})"),
                }
            }
            ensure!(Instant::now() < deadline, "timed out waiting for shared-memory client readiness");
            thread::sleep(Duration::from_millis(5));
        }
    }

    pub fn publish(&mut self, bits: u16) -> Result<bool> {
        validate_mask(bits)?;
        if self.last_mask == Some(bits)
            && self.last_publish.is_some_and(|t| t.elapsed() < SAME_MASK_THROTTLE)
        {
            return Ok(false);
        }
        self.publish_now(bits)?;
        Ok(true)
    }

    /// Force a fresh state and return its exact correlation keys.
    pub fn publish_now(&mut self, bits: u16) -> Result<(u64, u64, i64)> {
        validate_mask(bits)?;
        let _guard = self.lock()?;
        self.validate_header()?;
        ensure!(self.header().status == 1, "shared-memory client is not ready");
        self.next_seq = next_sequence(self.next_seq)?;
        let qpc = qpc_now()?;
        let generation = self.generation;
        let seq = self.next_seq;
        {
            let h = self.header_mut();
            h.generation = generation;
            h.seq = seq;
            h.publish_qpc = qpc;
            h.mask = u32::from(bits);
            h.enabled = 1;
        }
        drop(_guard);
        self.commands.push(json!({ "generation": generation, "seq": seq, "mask": bits, "publish_qpc": qpc }));
        self.last_mask = Some(bits);
        self.last_publish = Some(Instant::now());
        Ok((generation, seq, qpc))
    }

    /// Request neutral, respecting the heartbeat limit when already neutral.
    /// The client watchdog also releases held
    /// keys after its documented 180 ms without a new publication.
    pub fn stop(&mut self) -> Result<bool> {
        self.publish(0)
    }

    /// Probe-only burst: three monotonic publications in one mutex hold. Since
    /// the protocol is latest-state, the client may observe only the last one;
    /// resulting skipped versions are reported by the client header.
    pub fn burst_for_probe(&mut self, masks: [u16; 3]) -> Result<()> {
        for mask in masks { validate_mask(mask)?; }
        let _guard = self.lock()?;
        self.validate_header()?;
        ensure!(self.header().status == 1, "shared-memory client is not ready");
        for bits in masks {
            self.next_seq = next_sequence(self.next_seq)?;
            let qpc = qpc_now()?;
            let generation = self.generation;
            let seq = self.next_seq;
            {
                let header = self.header_mut();
                header.generation = generation;
                header.seq = seq;
                header.publish_qpc = qpc;
                header.mask = u32::from(bits);
                header.enabled = 1;
            }
            self.commands.push(json!({
                "generation": generation, "seq": seq,
                "mask": bits, "publish_qpc": qpc,
            }));
        }
        self.last_mask = masks.last().copied();
        self.last_publish = Some(Instant::now());
        Ok(())
    }

    pub fn collect(&mut self) -> Result<()> {
        let records = {
            let _guard = self.lock()?;
            self.validate_header()?;
            let header = self.header();
            let written = header.ack_written;
            if written.saturating_sub(self.ack_cursor) > ACK_CAPACITY as u64 {
                self.lost_acks += written - self.ack_cursor - ACK_CAPACITY as u64;
                self.ack_cursor = written - ACK_CAPACITY as u64;
            }
            let mut result = Vec::new();
            while self.ack_cursor < written {
                let index = (self.ack_cursor as usize) % ACK_CAPACITY;
                let record = unsafe { ptr::read_volatile(self.ack_ptr(index)) };
                self.ack_cursor += 1;
                if record.seq != 0 {
                    result.push(record);
                } else {
                    self.lost_acks += 1;
                }
            }
            result
        };
        self.acks.extend(records.into_iter().map(|ack| json!({
            "seq": ack.seq, "generation": ack.generation,
            "publish_qpc": ack.publish_qpc, "read_qpc": ack.read_qpc,
            "apply_qpc": ack.apply_qpc, "mask": ack.mask, "flags": ack.flags,
        })));
        Ok(())
    }

    /// Wait for the exact command's application ACK. A read ACK without a
    /// nonzero apply timestamp does not satisfy this probe.
    pub fn wait_applied_ack(&self, generation: u64, seq: u64, timeout: Duration) -> Result<Value> {
        let deadline = Instant::now() + timeout;
        loop {
            {
                let _guard = self.lock()?;
                self.validate_header()?;
                let written = self.header().ack_written;
                let first = first_retained_ack(written);
                for cursor in first..written {
                    let record = unsafe { ptr::read_volatile(self.ack_ptr(cursor as usize % ACK_CAPACITY)) };
                    if record.generation == generation && record.seq == seq && record.flags & 1 != 0 && record.apply_qpc > 0 {
                        return Ok(json!({
                            "seq": record.seq, "generation": record.generation,
                            "publish_qpc": record.publish_qpc, "read_qpc": record.read_qpc,
                            "apply_qpc": record.apply_qpc, "mask": record.mask, "flags": record.flags,
                        }));
                    }
                }
            }
            ensure!(Instant::now() < deadline, "timed out waiting for exact apply ACK (generation={generation}, seq={seq})");
            thread::sleep(Duration::from_millis(2));
        }
    }

    /// Reconcile the parent writer after the probe child exits. The supplied
    /// line is checked against the mapped publication before its trace is adopted.
    pub fn adopt_for_probe(&mut self, generation: u64, seq: u64, mask: u16, publish_qpc: i64) -> Result<()> {
        validate_mask(mask)?;
        let _guard = self.lock()?;
        self.validate_header()?;
        let h = self.header();
        ensure!(h.generation == generation && h.seq == seq, "probe publication was superseded before adoption");
        ensure!(h.mask == u32::from(mask) && h.publish_qpc == publish_qpc, "probe publication does not match mapped state");
        ensure!(generation >= self.generation && seq > self.next_seq, "probe generation/sequence is not monotonic");
        self.generation = generation;
        self.next_seq = seq;
        self.commands.push(json!({
            "generation": generation, "seq": seq, "mask": mask, "publish_qpc": publish_qpc,
        }));
        self.last_mask = Some(mask);
        self.last_publish = Some(Instant::now());
        Ok(())
    }

    pub fn save(&mut self, path: &Path) -> Result<()> {
        self.collect()?;
        let snapshot = {
            let _guard = self.lock()?;
            self.validate_header()?;
            let h = self.header();
            json!({
                "abi": ABI, "session": format!("{:016x}", self.session),
                "commands": &self.commands, "acks": &self.acks,
                "polls": h.polls, "timeouts": h.timeouts, "skipped": h.skipped,
                "applied_mask": h.applied_mask, "status": h.status,
                "lost_acks": self.lost_acks,
            })
        };
        fs::write(path, serde_json::to_vec_pretty(&snapshot)?)
            .with_context(|| format!("writing shared-memory trace {}", path.display()))?;
        Ok(())
    }

    pub fn reconnect(&mut self) -> Result<(u64, u64, i64)> {
        let _guard = self.lock()?;
        self.validate_header()?;
        self.generation = next_generation(self.generation)?;
        self.next_seq = next_sequence(self.next_seq)?;
        let qpc = qpc_now()?;
        let generation = self.generation;
        let seq = self.next_seq;
        {
            let h = self.header_mut();
            h.generation = generation;
            h.seq = seq;
            h.publish_qpc = qpc;
            h.mask = 0;
            h.enabled = 1;
        }
        self.commands.push(json!({
            "generation": generation, "seq": seq,
            "mask": 0, "publish_qpc": qpc,
        }));
        self.last_mask = Some(0);
        self.last_publish = Some(Instant::now());
        Ok((generation, seq, qpc))
    }

    fn lock(&self) -> Result<MutexGuard> {
        match unsafe { WaitForSingleObject(self.mutex.0, LOCK_TIMEOUT_MS) } {
            WAIT_OBJECT_0 => Ok(MutexGuard(self.mutex.0)),
            WAIT_ABANDONED => {
                // Windows grants ownership on WAIT_ABANDONED. Poison a matching
                // session before releasing it so the client also goes neutral.
                if self.validate_header().is_ok() {
                    unsafe { ptr::addr_of_mut!((*self.view.as_ptr().cast::<SharedHeader>()).status).write_volatile(2) };
                }
                unsafe { ReleaseMutex(self.mutex.0) };
                bail!("shared-memory mutex was abandoned; refusing possibly inconsistent state")
            }
            WAIT_TIMEOUT => bail!("timed out acquiring shared-memory mutex within {LOCK_TIMEOUT_MS} ms"),
            code => bail!("WaitForSingleObject failed with {code:#x}"),
        }
    }

    fn header(&self) -> &SharedHeader {
        unsafe { &*self.view.as_ptr().cast::<SharedHeader>() }
    }

    fn header_mut(&mut self) -> &mut SharedHeader {
        unsafe { &mut *self.view.as_ptr().cast::<SharedHeader>() }
    }

    fn ack_ptr(&self, index: usize) -> *const AckRecord {
        unsafe { self.view.as_ptr().add(HEADER_BYTES + index * ACK_BYTES).cast() }
    }

    fn validate_header(&self) -> Result<()> {
        let h = self.header();
        ensure!(h.magic == MAGIC, "shared-memory magic mismatch");
        ensure!(h.abi == ABI, "shared-memory ABI mismatch: {}", h.abi);
        ensure!(h.bytes as usize == MAPPING_BYTES, "shared-memory size mismatch: {}", h.bytes);
        ensure!(h.session == self.session, "shared-memory session mismatch");
        ensure!(h.client_pid == self.client_pid, "shared-memory client PID mismatch");
        Ok(())
    }
}

impl Drop for ShmControl {
    fn drop(&mut self) {
        unsafe { UnmapViewOfFile(self.view.as_ptr().cast()) };
    }
}

fn parse_session(value: &str) -> Result<u64> {
    ensure!(value.len() == 16 && value.bytes().all(|b| b.is_ascii_hexdigit()), "session must be 16 hexadecimal digits");
    ensure!(value.bytes().all(|b| !b.is_ascii_uppercase()), "session must use lowercase hexadecimal");
    let id = u64::from_str_radix(value, 16).context("invalid session id")?;
    ensure!(id != 0, "session must be nonzero");
    Ok(id)
}

fn validate_mask(bits: u16) -> Result<()> {
    ensure!(bits & !MAX_COMMAND_MASK == 0, "command mask contains unsupported bits: {bits:#06x}");
    Ok(())
}

fn next_sequence(current: u64) -> Result<u64> {
    current.checked_add(1).context("command sequence overflow")
}

fn next_generation(current: u64) -> Result<u64> {
    current.checked_add(1).context("writer generation overflow")
}

fn first_retained_ack(written: u64) -> u64 {
    written.saturating_sub(ACK_CAPACITY as u64)
}

fn wide(value: &str) -> Vec<u16> {
    value.encode_utf16().chain(std::iter::once(0)).collect()
}

fn qpc_now() -> Result<i64> {
    let mut value = 0;
    ensure!(unsafe { QueryPerformanceCounter(&mut value) } != 0 && value > 0, "QueryPerformanceCounter failed");
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_sizes_and_layout_are_fixed() {
        assert_eq!(size_of::<SharedHeader>(), 96);
        assert_eq!(size_of::<AckRecord>(), 48);
        assert_eq!(MAPPING_BYTES, 98_400);
    }

    #[test]
    fn session_is_exact_lowercase_hex() {
        assert_eq!(parse_session("0123456789abcdef").unwrap(), 0x0123456789abcdef);
        assert!(parse_session("0123456789ABCDEf").is_err());
        assert!(parse_session("123").is_err());
    }

    #[test]
    fn command_mask_is_ten_bits() {
        assert_eq!(MAX_COMMAND_MASK, 0x03ff);
        assert!(validate_mask(0x03ff).is_ok());
        assert!(validate_mask(0x0400).is_err());
    }

    #[test]
    fn sequences_and_generations_advance_and_reject_overflow() {
        assert_eq!(next_sequence(0).unwrap(), 1);
        assert_eq!(next_sequence(41).unwrap(), 42);
        assert!(next_sequence(u64::MAX).is_err());
        assert_eq!(next_generation(1).unwrap(), 2);
        assert!(next_generation(u64::MAX).is_err());
    }

    #[test]
    fn named_mapping_enforces_session_and_pid() {
        let pid = std::process::id();
        let first = format!("{:016x}", qpc_now().unwrap());
        let second = format!("{:016x}", qpc_now().unwrap() | (1i64 << 62));
        let owner = ShmControl::open(&first, pid).unwrap();
        let other = ShmControl::open(&second, pid).unwrap();
        assert!(ShmControl::open(&first, pid).is_err());
        assert!(ShmControl::attach_for_probe(&first, pid + 1).is_err());
        assert_ne!(owner.session, other.session);
        assert_eq!(owner.header().client_pid, pid);
        assert_eq!(other.header().seq, 0);
    }

    #[test]
    fn abandoned_mutex_poisons_its_session() {
        let pid = std::process::id();
        let session = format!("{:016x}", qpc_now().unwrap() | (1i64 << 61));
        let owner = ShmControl::open(&session, pid).unwrap();
        let mutex = owner.mutex.0;
        thread::spawn(move || {
            assert_eq!(unsafe { WaitForSingleObject(mutex, 1000) }, WAIT_OBJECT_0);
            // Exit holding the mutex to exercise Windows ownership transfer.
        }).join().unwrap();
        assert!(owner.lock().is_err());
        let _guard = owner.lock().unwrap();
        assert_eq!(owner.header().status, 2);
    }

    #[test]
    fn ack_ring_retains_only_its_bounded_window() {
        assert_eq!(first_retained_ack(7), 0);
        assert_eq!(first_retained_ack(ACK_CAPACITY as u64), 0);
        assert_eq!(first_retained_ack(ACK_CAPACITY as u64 + 3), 3);
    }
}
