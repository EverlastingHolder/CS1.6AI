use anyhow::Result;
use serde_json::Value;
use std::io::{BufWriter, Write};
use std::path::Path;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct NativeProfile {
    pub sequence: u32,
    pub swap: u32,
    pub metadata_busy: u32,
    pub texture_busy: u32,
    pub qpc: [i64; 7],
}

const _: () = assert!(size_of::<NativeProfile>() == 72);

pub(crate) fn stamp(enabled: bool) -> i64 {
    if enabled { super::qpc_now().expect("Windows QPC unavailable") } else { 0 }
}

pub(crate) fn save(path: &Path, rows: &[Value]) -> Result<()> {
    let mut file = BufWriter::new(std::fs::File::create(path)?);
    for row in rows {
        serde_json::to_writer(&mut file, row)?;
        file.write_all(b"\n")?;
    }
    file.flush()?;
    Ok(())
}
