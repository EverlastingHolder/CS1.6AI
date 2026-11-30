use crate::capture::{CapturedFrame, FrameCapture};
use crate::gdi_capture::GdiCapture;
use crate::window::WindowTarget;
use anyhow::{Result, bail};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

const CAPTURE_TIMEOUT: Duration = Duration::from_millis(250);
const GDI_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Default)]
struct Mailbox {
    active: bool,
    shutdown: bool,
    generation: u64,
    latest: Option<CapturedFrame>,
    error: Option<String>,
}

type Queue = Arc<(Mutex<Mailbox>, Condvar)>;

/// DXGI owns a thread so acquisition and readback overlap model inference.
/// Keep only the newest frame to avoid adding delay when computation falls behind.
pub struct FramePipeline {
    queue: Queue,
    worker: Option<JoinHandle<()>>,
    gdi: bool,
}

impl FramePipeline {
    pub fn new(target: WindowTarget, gdi: bool) -> Self {
        let queue = Arc::new((Mutex::new(Mailbox::default()), Condvar::new()));
        let worker_queue = Arc::clone(&queue);
        let worker = thread::spawn(move || capture_loop(target, gdi, worker_queue));
        Self {
            queue,
            worker: Some(worker),
            gdi,
        }
    }

    pub fn backend(&self) -> &'static str {
        if self.gdi {
            "GDI BitBlt"
        } else {
            "DXGI desktop duplication"
        }
    }

    pub fn start(&self) {
        let (mailbox, changed) = &*self.queue;
        let mut state = mailbox.lock().expect("capture mailbox poisoned");
        state.generation += 1;
        state.latest = None;
        state.active = true;
        changed.notify_one();
    }

    pub fn stop(&self) {
        let (mailbox, changed) = &*self.queue;
        let mut state = mailbox.lock().expect("capture mailbox poisoned");
        state.active = false;
        state.latest = None;
        changed.notify_all();
    }

    pub fn next_frame(&self) -> Result<CapturedFrame> {
        let (mailbox, changed) = &*self.queue;
        let state = mailbox.lock().expect("capture mailbox poisoned");
        let (mut state, _) = changed
            .wait_timeout_while(state, Duration::from_secs(2), |state| {
                state.active && state.latest.is_none() && state.error.is_none()
            })
            .expect("capture mailbox poisoned");
        if let Some(message) = &state.error {
            bail!("{message}");
        }
        match state.latest.take() {
            Some(frame) => Ok(frame),
            None => bail!("no new DXGI frame in the capture mailbox"),
        }
    }
}

impl Drop for FramePipeline {
    fn drop(&mut self) {
        let (mailbox, changed) = &*self.queue;
        {
            let mut state = mailbox.lock().expect("capture mailbox poisoned");
            state.shutdown = true;
            changed.notify_all();
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn capture_loop(target: WindowTarget, gdi: bool, queue: Queue) {
    let (mailbox, changed) = &*queue;
    let mut camera = match if gdi {
        GdiCapture::new(target).map(CaptureSource::Gdi)
    } else {
        FrameCapture::new(target).map(CaptureSource::Dxgi)
    } {
        Ok(camera) => camera,
        Err(error) => {
            mailbox.lock().expect("capture mailbox poisoned").error = Some(format!("{error:#}"));
            changed.notify_all();
            return;
        }
    };
    let mut captured_generation = None;
    loop {
        let state = mailbox.lock().expect("capture mailbox poisoned");
        let state = changed
            .wait_while(state, |state| !state.active && !state.shutdown)
            .expect("capture mailbox poisoned");
        if state.shutdown {
            break;
        }
        let generation = state.generation;
        drop(state);

        let result = camera.capture_fresh(if gdi { GDI_TIMEOUT } else { CAPTURE_TIMEOUT });
        let mut state = mailbox.lock().expect("capture mailbox poisoned");
        if !state.active || state.generation != generation {
            continue;
        }
        match result {
            Ok(mut frame) => {
                if captured_generation != Some(generation) {
                    // The first DXGI frame can include presents from between rounds.
                    frame.accumulated_frames = 1;
                    captured_generation = Some(generation);
                }
                if let Some(previous) = state.latest.take() {
                    frame.accumulated_frames = frame
                        .accumulated_frames
                        .saturating_add(previous.accumulated_frames);
                }
                state.latest = Some(frame);
                changed.notify_all();
            }
            Err(error) => {
                state.error = Some(format!("{error:#}"));
                changed.notify_all();
                break;
            }
        }
    }
}

enum CaptureSource {
    Dxgi(FrameCapture),
    Gdi(GdiCapture),
}

impl CaptureSource {
    fn capture_fresh(&mut self, timeout: Duration) -> Result<CapturedFrame> {
        match self {
            Self::Dxgi(capture) => capture.capture_fresh(timeout),
            Self::Gdi(capture) => capture.capture_fresh(timeout),
        }
    }
}
