//! Single-file checkpoint for the Burn policy and its resumable PPO optimizer.
//!
//! The versioned envelope keeps run counters beside two Burnpack records. The
//! module record preserves Burn parameter IDs, so the Adam record reconnects
//! its moments to the same parameters after a process restart.

use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, ensure};
use burn::{
    module::{Module, list_param_ids},
    optim::{AdamConfig, ModuleOptimizer},
    store::ModuleRecord,
    tensor::{Bytes, Device},
};
use serde::{Deserialize, Serialize};

use crate::frame_ppo_model::Policy;

const MAGIC: &[u8; 8] = b"CS1BPK01";
const VERSION: u32 = 1;
const FIXED_HEADER_BYTES: usize = 8 + 4 + 4 + 8 + 8 + 8;
const MAX_METADATA_BYTES: usize = 1024 * 1024;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Metadata {
    format_version: u32,
    update: u64,
    adam_steps: u64,
    episodes_seen: u64,
    seed: u64,
}

/// Complete Burn PPO state for continuing training without Python.
pub struct TrainingState {
    pub policy: Policy,
    pub optimizer: ModuleOptimizer,
    pub update: u64,
    pub adam_steps: u64,
    pub episodes_seen: u64,
    pub seed: u64,
}

impl TrainingState {
    /// Load a native checkpoint or a legacy JSON weight export.
    ///
    /// A file with the native extension always follows the strict native parser.
    /// Corrupt native data is never treated as a legacy checkpoint with fresh Adam.
    pub fn load(path: &Path, device: &Device, initial_seed: u64) -> Result<Self> {
        if path
            .extension()
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|extension| extension.eq_ignore_ascii_case("bpk"))
        {
            return Self::load_native(path, device);
        }

        let (policy, update) = Policy::load(path, device)
            .map_err(|error| anyhow::anyhow!("loading legacy Burn weight export: {error}"))?;
        Ok(Self {
            policy,
            optimizer: AdamConfig::new().init(),
            update,
            adam_steps: 0,
            episodes_seen: 0,
            seed: initial_seed,
        })
    }

    /// Save the policy and optimizer as one versioned checkpoint without overwriting a file.
    pub fn save(&self, path: &Path) -> Result<()> {
        ensure!(
            path.extension()
                .and_then(std::ffi::OsStr::to_str)
                .is_some_and(|extension| extension.eq_ignore_ascii_case("bpk")),
            "native training checkpoints must use the .bpk extension"
        );
        ensure!(
            !path.exists(),
            "refusing to overwrite checkpoint {}",
            path.display()
        );

        let metadata = serde_json::to_vec(&Metadata {
            format_version: VERSION,
            update: self.update,
            adam_steps: self.adam_steps,
            episodes_seen: self.episodes_seen,
            seed: self.seed,
        })?;
        ensure!(
            metadata.len() <= MAX_METADATA_BYTES,
            "checkpoint metadata is too large"
        );

        let module_record = self.policy.clone().into_record();
        let module_bytes = module_record
            .into_bytes()
            .context("encoding Burn policy record")?;
        let optimizer_bytes = self
            .optimizer
            .into_bytes()
            .context("encoding Burn Adam record")?;
        let module_bytes = module_bytes.to_vec();
        let optimizer_bytes = optimizer_bytes.to_vec();
        let parameter_count = list_param_ids(&self.policy).len();
        ensure!(
            self.optimizer.to_record().len() == 2 * parameter_count,
            "Adam state does not contain both moments for every policy parameter"
        );

        let module_len = u64::try_from(module_bytes.len()).context("policy record is too large")?;
        let optimizer_len =
            u64::try_from(optimizer_bytes.len()).context("Adam record is too large")?;
        let metadata_len = u32::try_from(metadata.len()).context("metadata is too large")?;
        let checksum = checksum(&[&metadata, &module_bytes, &optimizer_bytes]);

        let mut bytes = Vec::with_capacity(
            FIXED_HEADER_BYTES + metadata.len() + module_bytes.len() + optimizer_bytes.len(),
        );
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&VERSION.to_le_bytes());
        bytes.extend_from_slice(&metadata_len.to_le_bytes());
        bytes.extend_from_slice(&module_len.to_le_bytes());
        bytes.extend_from_slice(&optimizer_len.to_le_bytes());
        bytes.extend_from_slice(&checksum.to_le_bytes());
        bytes.extend_from_slice(&metadata);
        bytes.extend_from_slice(&module_bytes);
        bytes.extend_from_slice(&optimizer_bytes);

        write_new_atomic(path, &bytes)
    }

    fn load_native(path: &Path, device: &Device) -> Result<Self> {
        let mut file = fs::File::open(path)
            .with_context(|| format!("opening native checkpoint {}", path.display()))?;
        let file_len = file.metadata()?.len();
        ensure!(
            file_len >= FIXED_HEADER_BYTES as u64,
            "native checkpoint header is truncated"
        );
        let mut fixed_header = [0; FIXED_HEADER_BYTES];
        file.read_exact(&mut fixed_header)?;
        ensure!(
            &fixed_header[..8] == MAGIC,
            "invalid native checkpoint magic"
        );
        let version = u32::from_le_bytes(fixed_header[8..12].try_into().unwrap());
        ensure!(
            version == VERSION,
            "unsupported native checkpoint version {version}"
        );
        let metadata_len = u32::from_le_bytes(fixed_header[12..16].try_into().unwrap()) as usize;
        let module_len = u64::from_le_bytes(fixed_header[16..24].try_into().unwrap());
        let optimizer_len = u64::from_le_bytes(fixed_header[24..32].try_into().unwrap());
        let expected_checksum = u64::from_le_bytes(fixed_header[32..40].try_into().unwrap());
        ensure!(
            metadata_len <= MAX_METADATA_BYTES,
            "native checkpoint metadata is too large"
        );

        let payload_len = (metadata_len as u64)
            .checked_add(module_len)
            .and_then(|length| length.checked_add(optimizer_len))
            .context("native checkpoint payload length overflows")?;
        ensure!(
            payload_len == file_len - FIXED_HEADER_BYTES as u64,
            "native checkpoint payload length is invalid"
        );
        let module_len =
            usize::try_from(module_len).context("policy record does not fit in memory")?;
        let optimizer_len =
            usize::try_from(optimizer_len).context("Adam record does not fit in memory")?;
        let mut metadata_bytes = vec![0; metadata_len];
        let mut module_bytes = vec![0; module_len];
        let mut optimizer_bytes = vec![0; optimizer_len];
        file.read_exact(&mut metadata_bytes)?;
        file.read_exact(&mut module_bytes)?;
        file.read_exact(&mut optimizer_bytes)?;
        ensure!(
            checksum(&[&metadata_bytes, &module_bytes, &optimizer_bytes]) == expected_checksum,
            "native checkpoint checksum does not match"
        );
        let metadata: Metadata = serde_json::from_slice(&metadata_bytes)
            .context("decoding native checkpoint metadata")?;
        ensure!(
            metadata.format_version == VERSION,
            "metadata and checkpoint versions differ"
        );

        let module_record = ModuleRecord::from_bytes(Bytes::from_bytes_vec(module_bytes))
            .context("decoding Burn policy record")?;
        ensure!(
            module_record.len() > 0,
            "native checkpoint has no policy tensors"
        );
        let policy = Policy::new(device)
            .try_load_record(module_record)
            .context("restoring Burn policy and parameter IDs")?;

        let optimizer = AdamConfig::new()
            .init()
            .from_bytes(Bytes::from_bytes_vec(optimizer_bytes))
            .context("restoring Burn Adam state")?;
        ensure!(
            optimizer.to_record().len() == 2 * list_param_ids(&policy).len(),
            "native checkpoint does not contain both Adam moments for every policy parameter"
        );

        Ok(Self {
            policy,
            optimizer,
            update: metadata.update,
            adam_steps: metadata.adam_steps,
            episodes_seen: metadata.episodes_seen,
            seed: metadata.seed,
        })
    }
}

fn checksum(parts: &[&[u8]]) -> u64 {
    let mut value = 0xcbf2_9ce4_8422_2325_u64;
    for byte in parts.iter().flat_map(|part| part.iter().copied()) {
        value ^= u64::from(byte);
        value = value.wrapping_mul(0x0000_0100_0000_01b3);
    }
    value
}

fn write_new_atomic(path: &Path, contents: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let file_name = path
        .file_name()
        .context("checkpoint path must include a file name")?;
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock is before Unix epoch")?
        .as_nanos();
    let temporary = sibling_temp_path(parent, file_name, nonce);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .with_context(|| format!("creating temporary checkpoint {}", temporary.display()))?;

    let result = (|| -> Result<()> {
        file.write_all(contents)?;
        file.sync_all()?;
        drop(file);

        // A same-directory hard link atomically claims a new destination and
        // fails if it already exists, preserving the no-overwrite guarantee.
        fs::hard_link(&temporary, path)
            .with_context(|| format!("installing checkpoint {}", path.display()))?;
        fs::remove_file(&temporary)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

fn sibling_temp_path(parent: &Path, file_name: &std::ffi::OsStr, nonce: u128) -> PathBuf {
    let mut temporary_name = file_name.to_os_string();
    temporary_name.push(format!(".{}.{}.tmp", std::process::id(), nonce));
    parent.join(temporary_name)
}
