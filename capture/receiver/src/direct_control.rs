use anyhow::{bail, Context, Result};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const VALID_MASK: u16 = (1 << 10) - 1;
const REFRESH_INTERVAL: Duration = Duration::from_millis(30);

/// Publishes fixed button-state commands through a GoldSrc config mailbox.
///
/// The game-side aliases are responsible for generation gating and button
/// edge semantics. This type only emits the fixed `dN` / `uN` alias calls.
pub struct DirectControl {
    inbox: PathBuf,
    prefix: String,
    next_lane: Lane,
    last_bits: Option<u16>,
    last_publish: Option<Instant>,
}

#[derive(Clone, Copy)]
enum Lane {
    A,
    B,
}

impl Lane {
    fn toggle(&mut self) {
        *self = match self {
            Self::A => Self::B,
            Self::B => Self::A,
        };
    }

    fn alias(self) -> char {
        match self {
            Self::A => 'a',
            Self::B => 'b',
        }
    }
}

impl DirectControl {
    pub fn open(inbox: &Path) -> Result<Self> {
        let file_name = inbox
            .file_name()
            .and_then(|name| name.to_str())
            .context("direct-control inbox must have a UTF-8 file name")?;
        let prefix = file_name
            .strip_suffix("_in.cfg")
            .context("direct-control inbox must end in _in.cfg")?;
        if !(4..=10).contains(&prefix.len())
            || !prefix.bytes().all(|byte| byte.is_ascii_alphanumeric())
        {
            bail!("direct-control prefix must be 4-10 ASCII letters or digits");
        }
        let metadata = fs::metadata(inbox)
            .with_context(|| format!("open direct-control inbox {}", inbox.display()))?;
        if !metadata.is_file() {
            bail!("direct-control inbox must be a regular file");
        }

        Ok(Self {
            inbox: inbox.to_path_buf(),
            prefix: prefix.to_owned(),
            next_lane: Lane::A,
            last_bits: None,
            last_publish: None,
        })
    }

    /// Atomically replaces the mailbox with the requested ten-button state.
    /// Returns `false` when an unchanged state is still within the refresh
    /// interval and no mailbox update was needed.
    pub fn publish(&mut self, bits: u16) -> Result<bool> {
        if bits & !VALID_MASK != 0 {
            bail!("direct-control mask contains unsupported button bits");
        }

        let now = Instant::now();
        let unchanged = self.last_bits == Some(bits);
        let fresh = self
            .last_publish
            .is_some_and(|published| now.duration_since(published) < REFRESH_INTERVAL);
        if unchanged && fresh {
            return Ok(false);
        }

        let content = self.render(bits);
        let temporary = self.inbox.with_file_name(format!("{}_new.cfg", self.prefix));
        let mut owned_temp = OwnedTemp::create(&temporary)?;
        let file = owned_temp
            .file
            .as_mut()
            .context("direct-control temp file unexpectedly closed")?;
        file
            .write_all(content.as_bytes())
            .with_context(|| format!("write direct-control mailbox {}", temporary.display()))?;
        file
            .sync_all()
            .with_context(|| format!("flush direct-control mailbox {}", temporary.display()))?;
        drop(owned_temp.file.take());

        fs::rename(&temporary, &self.inbox).with_context(|| {
            format!(
                "atomically replace direct-control inbox {}",
                self.inbox.display()
            )
        })?;
        owned_temp.disarm();
        self.next_lane.toggle();
        self.last_bits = Some(bits);
        self.last_publish = Some(Instant::now());
        Ok(true)
    }

    /// Requests a neutral state through the same mailbox mechanism.
    pub fn stop(&mut self) -> Result<bool> {
        self.publish(0)
    }

    /// Exercise a real publish error while the client keeps executing the
    /// previous file. This is called only by the movement diagnostic.
    pub fn probe_blocked_stop(&mut self) -> Result<()> {
        let bits = self.last_bits.context("no previously published input")?;
        anyhow::ensure!(bits != 0, "movement must be held before probing a blocked stop");
        let path = self.inbox.with_file_name(format!("{}_new.cfg", self.prefix));
        let _collision = OwnedTemp::create(&path)?;
        let error = match self.stop() {
            Ok(_) => bail!("exclusive temp creation did not fail"),
            Err(error) => error,
        };
        anyhow::ensure!(
            error.downcast_ref::<std::io::Error>().is_some_and(|e| e.kind() == std::io::ErrorKind::AlreadyExists),
            "unexpected mailbox failure: {error:#}"
        );
        Ok(())
    }

    fn render(&self, bits: u16) -> String {
        let mut content = format!("alias {}w \"", self.prefix);
        for button in 0..10 {
            if button != 0 {
                content.push(';');
            }
            let state = if bits & (1 << button) != 0 { 'd' } else { 'u' };
            content.push_str(&format!("{}{state}{button}", self.prefix));
        }
        content.push_str("\"\n");
        content.push_str(&format!("{}{}\n", self.prefix, self.next_lane.alias()));
        content
    }
}

struct OwnedTemp {
    path: PathBuf,
    file: Option<std::fs::File>,
    armed: bool,
}

impl OwnedTemp {
    fn create(path: &Path) -> Result<Self> {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .with_context(|| format!("create direct-control temp {}", path.display()))?;
        Ok(Self {
            path: path.to_path_buf(),
            file: Some(file),
            armed: true,
        })
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for OwnedTemp {
    fn drop(&mut self) {
        if self.armed {
            drop(self.file.take());
            let _ = fs::remove_file(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DirectControl;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::current_dir()
                .unwrap()
                .join(format!("capture-direct-control-{}-{id}", std::process::id()));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn inbox(&self, name: &str) -> PathBuf {
            self.0.join(format!("{name}_in.cfg"))
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn rejects_invalid_mask_and_missing_or_malformed_inbox() {
        let dir = TestDir::new();
        let missing = dir.inbox("valid1");
        assert!(DirectControl::open(&missing).is_err());

        let malformed = dir.0.join("bad-name_in.cfg");
        fs::write(&malformed, "// bootstrap\n").unwrap();
        assert!(DirectControl::open(&malformed).is_err());

        let inbox = dir.inbox("valid1");
        fs::write(&inbox, "// bootstrap\n").unwrap();
        let mut control = DirectControl::open(&inbox).unwrap();
        assert!(control.publish(1 << 10).is_err());
        assert_eq!(fs::read_to_string(&inbox).unwrap(), "// bootstrap\n");
    }

    #[test]
    fn publishes_atomically_alternating_lanes_and_skips_unchanged_state() {
        let dir = TestDir::new();
        let inbox = dir.inbox("test1");
        fs::write(&inbox, "// bootstrap\n").unwrap();
        let mut control = DirectControl::open(&inbox).unwrap();

        assert!(control.publish((1 << 0) | (1 << 8)).unwrap());
        let first = fs::read_to_string(&inbox).unwrap();
        assert!(first.starts_with("alias test1w \"test1d0;test1u1;"));
        assert!(first.ends_with("\ntest1a\n"));
        assert!(!first.contains('\r'));
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);

        assert!(!control.publish((1 << 0) | (1 << 8)).unwrap());
        assert_eq!(fs::read_to_string(&inbox).unwrap(), first);

        assert!(control.publish((1 << 1) | (1 << 9)).unwrap());
        let second = fs::read_to_string(&inbox).unwrap();
        assert!(second.ends_with("\ntest1b\n"));
        assert!(second.starts_with("alias test1w \"test1u0;test1d1;"));
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);
    }

    #[test]
    fn stop_publishes_neutral_state() {
        let dir = TestDir::new();
        let inbox = dir.inbox("stop1");
        fs::write(&inbox, "// bootstrap\n").unwrap();
        let mut control = DirectControl::open(&inbox).unwrap();
        control.publish(1 << 4).unwrap();
        assert!(control.stop().unwrap());
        assert!(fs::read_to_string(&inbox)
            .unwrap()
            .starts_with("alias stop1w \"stop1u0;stop1u1;stop1u2;stop1u3;stop1u4;"));
    }

    #[test]
    fn failed_publish_preserves_mailbox_and_does_not_remove_unowned_temp() {
        let dir = TestDir::new();
        let inbox = dir.inbox("error1");
        fs::write(&inbox, "// bootstrap\n").unwrap();
        let temporary = dir.0.join("error1_new.cfg");
        fs::write(&temporary, "owned by another writer\n").unwrap();
        let mut control = DirectControl::open(&inbox).unwrap();

        assert!(control.publish(1 << 4).is_err());
        assert_eq!(fs::read_to_string(&inbox).unwrap(), "// bootstrap\n");
        assert_eq!(
            fs::read_to_string(&temporary).unwrap(),
            "owned by another writer\n"
        );
    }

    #[test]
    fn rename_failure_cleans_up_only_the_owned_temp_file() {
        let dir = TestDir::new();
        let inbox = dir.inbox("drop1");
        fs::write(&inbox, "// bootstrap\n").unwrap();
        let temporary = dir.0.join("drop1_new.cfg");
        let mut control = DirectControl::open(&inbox).unwrap();

        fs::remove_file(&inbox).unwrap();
        fs::create_dir(&inbox).unwrap();
        assert!(control.publish(1 << 4).is_err());
        assert!(inbox.is_dir());
        assert!(!temporary.exists());
    }
}
