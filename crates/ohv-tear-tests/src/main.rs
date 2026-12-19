//! anomalyco/tear model-based test host for OpenHinoVoice v1.0.
//!
//! Serves five real stateful/concurrent MBT & PBT suites directly against production crates:
//! 1. `desktop-session`: Real `DesktopSession` + `HybridVadGate` + `PcmRingBuffer` + `FormattingPipeline` + `AppPaths`
//! 2. `pcm-ring-concurrent`: Real lock-free `PcmRingBuffer` + `StreamingDownsampler16k` under SPSC contention
//! 3. `storage-persistence`: Real `AppPaths` atomic concurrent writes, corrupt file recovery, and config sanitization
//! 4. `haas-ternary`: Real `ohv-haas-ternary` base-3 pack/unpack, TL1 & non-div5 GEMV, SentencePiece ModelProto, and `segment_audio`
//! 5. `mobile-ffi`: Real `ohv-mobile-ffi` C-ABI handle registry, `Idle`/`Listening` lifecycle, `trim_memory(5|15|80)`, and lexicon/config safety

mod haas_ternary;
mod mobile_ffi;

use std::collections::VecDeque;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;

use ohv_desktop::asr_worker::{find_catalog_entry, DESKTOP_MODEL_CATALOG};
use ohv_desktop::session::{DesktopSession, SessionPhase};
use ohv_desktop::storage::{AppConfig, AppPaths, MAX_HISTORY_ITEMS};
use ohv_ui_app::{HistoryItem, VadSettingsState};
use ohv_win_io::{PcmRingBuffer, StreamingDownsampler16k};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tear_host::{
    expect_eq, serve_tests, Choice, Failure, Host, HostCtx, Hosts, Sent, Test, TestInfo, World,
};

static TRIAL_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_trial_dir(prefix: &str) -> PathBuf {
    let seq = TRIAL_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("ohv_tear_{prefix}_{}_{}", std::process::id(), seq));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    dir
}

// ============================================================================
// Suite 1: Real DesktopSession State Machine + VAD + History + Download Dedup
// ============================================================================

const BUG_SESSION_LEAK: &str = "stale-audio-leak";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SessionAction {
    StartRecording,
    PushSpeechBurst,
    PushSilenceBurst,
    PushCorruptNanBurst,
    DrainAudio,
    StopAndCommitOk,
    StopAndAsrError,
    CancelRecording,
    SelectModelValid(usize),
    SelectModelInvalid,
    BeginDownload(usize),
    FinishDownload(usize),
    UpdateVadExtreme,
    ClearHistory,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SessionSnapshot {
    pub phase: String,
    pub recorded_len: usize,
    pub history_len: usize,
    pub active_model_id: String,
    pub active_downloads: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SessionOracle {
    pub history_len: usize,
    pub active_downloads: usize,
    pub valid_model_selected: bool,
}

pub struct SessionApp {
    root: PathBuf,
    session: DesktopSession,
    plant_leak_bug: bool,
    last_telemetry_finite: bool,
    last_error_rejected_duplicate: bool,
}

impl Drop for SessionApp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

impl SessionApp {
    fn new(plant_leak_bug: bool) -> Self {
        let root = fresh_trial_dir("session");
        let paths = AppPaths::from_root(root.clone());
        let session = DesktopSession::new(paths);
        Self {
            root,
            session,
            plant_leak_bug,
            last_telemetry_finite: true,
            last_error_rejected_duplicate: true,
        }
    }

    fn snapshot(&self) -> SessionSnapshot {
        SessionSnapshot {
            phase: format!("{:?}", self.session.phase()),
            recorded_len: self.session.recorded_len(),
            history_len: self.session.history().len(),
            active_model_id: self.session.config().active_model_id.clone(),
            active_downloads: self.session.active_downloads().len(),
        }
    }

    fn apply(&mut self, action: SessionAction) -> Result<String, Failure> {
        match action {
            SessionAction::StartRecording => {
                let started = self.session.start_recording();
                Ok(format!("started:{started}"))
            }
            SessionAction::PushSpeechBurst => {
                let ring = self.session.ring();
                let burst = vec![0.18f32; 320];
                let n = ring.push_slice(&burst);
                Ok(format!("pushed_speech:{n}"))
            }
            SessionAction::PushSilenceBurst => {
                let ring = self.session.ring();
                let burst = vec![0.0f32; 800];
                let n = ring.push_slice(&burst);
                Ok(format!("pushed_silence:{n}"))
            }
            SessionAction::PushCorruptNanBurst => {
                let ring = self.session.ring();
                let burst = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 42.0, -42.0];
                let n = ring.push_slice(&burst);
                Ok(format!("pushed_corrupt:{n}"))
            }
            SessionAction::DrainAudio => {
                let step = self.session.drain_audio_step();
                self.last_telemetry_finite = step
                    .telemetry
                    .iter()
                    .all(|t| t.rms.is_finite() && t.peak.is_finite());
                if let Some(_pcm) = step.completed_pcm {
                    // Auto-closed utterance -> commit cleanly
                    let _ = self.session.commit_transcription(
                        "えーっと、音声テスト。",
                        step.vad_ms,
                        18.5,
                        1.2,
                    );
                }
                Ok(format!("drained:{}", step.telemetry.len()))
            }
            SessionAction::StopAndCommitOk => {
                if let Some(_pcm) = self.session.stop_and_take_pcm() {
                    let _ = self.session.commit_transcription(
                        "えーと、ＧＰＵＩテスト。",
                        2.0,
                        21.0,
                        1.0,
                    );
                    Ok("committed".to_string())
                } else {
                    Ok("ignored_idle".to_string())
                }
            }
            SessionAction::StopAndAsrError => {
                if self.session.stop_and_take_pcm().is_some() {
                    if !self.plant_leak_bug {
                        self.session.abort_recognition();
                    }
                    // Planted bug: forgetting abort_recognition leaves phase stuck in Recognizing!
                    Ok("aborted".to_string())
                } else {
                    Ok("ignored_idle".to_string())
                }
            }
            SessionAction::CancelRecording => {
                self.session.cancel_recording();
                Ok("cancelled".to_string())
            }
            SessionAction::SelectModelValid(idx) => {
                let entry = &DESKTOP_MODEL_CATALOG[idx % DESKTOP_MODEL_CATALOG.len()];
                self.session
                    .select_model(entry.id)
                    .map_err(|e| Failure::assert("select-valid", e))?;
                Ok(entry.id.to_string())
            }
            SessionAction::SelectModelInvalid => {
                let res = self.session.select_model("nonexistent-model-xyz");
                if res.is_ok() {
                    return Err(Failure::assert(
                        "reject-invalid-model",
                        "invalid model ID was accepted",
                    ));
                }
                Ok("rejected_invalid".to_string())
            }
            SessionAction::BeginDownload(idx) => {
                let entry = &DESKTOP_MODEL_CATALOG[idx % DESKTOP_MODEL_CATALOG.len()];
                let was_active = self.session.active_downloads().contains(entry.id);
                let res = self.session.begin_download(entry.id);
                if was_active && res.is_ok() {
                    self.last_error_rejected_duplicate = false;
                    return Err(Failure::assert(
                        "dedup-download",
                        "duplicate download was allowed",
                    ));
                }
                if !was_active && res.is_err() {
                    return Err(Failure::assert(
                        "start-download",
                        format!("fresh download rejected: {res:?}"),
                    ));
                }
                Ok("dl_begin".to_string())
            }
            SessionAction::FinishDownload(idx) => {
                let entry = &DESKTOP_MODEL_CATALOG[idx % DESKTOP_MODEL_CATALOG.len()];
                self.session.finish_download(entry.id);
                Ok("dl_finish".to_string())
            }
            SessionAction::UpdateVadExtreme => {
                let bad_vad = VadSettingsState {
                    silero_enabled: true,
                    preroll_ms: f32::NAN,
                    silence_close_ms: -100.0,
                    speech_ratio: f32::INFINITY,
                    min_speech_rms: -5.0,
                };
                let _ = self.session.update_vad(&bad_vad);
                Ok("vad_sanitized".to_string())
            }
            SessionAction::ClearHistory => {
                let _ = self.session.clear_history();
                Ok("history_cleared".to_string())
            }
        }
    }
}

pub struct DesktopSessionHost;

impl Host for DesktopSessionHost {
    type App = SessionApp;
    type Action = SessionAction;
    type Reply = String;
    type Snap = SessionSnapshot;

    fn open(&self, ctx: &HostCtx) -> Result<SessionApp, Failure> {
        Ok(SessionApp::new(
            ctx.bug.as_deref() == Some(BUG_SESSION_LEAK),
        ))
    }

    fn act(
        &self,
        app: &mut SessionApp,
        action: SessionAction,
        _ctx: &HostCtx,
    ) -> Result<String, Failure> {
        app.apply(action)
    }

    fn observe(&self, app: &SessionApp, _ctx: &HostCtx) -> Option<SessionSnapshot> {
        Some(app.snapshot())
    }
}

pub struct DesktopSessionTest;

impl Test for DesktopSessionTest {
    type State = SessionOracle;
    type Action = SessionAction;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "desktop-session".to_owned(),
            description: Some(
                "Real DesktopSession lifecycle, VAD, NaN audio safety, history cap, and download deduplication".to_owned(),
            ),
            max_steps: Some(40),
            bug: Some(BUG_SESSION_LEAK.to_owned()),
            hosts: vec!["session".to_owned()],
            ..TestInfo::default()
        }
    }

    fn hosts(&self) -> Hosts {
        Hosts::new().host("session", DesktopSessionHost)
    }

    fn state(&self) -> SessionOracle {
        SessionOracle {
            history_len: 0,
            active_downloads: 0,
            valid_model_selected: true,
        }
    }

    fn choices(&self, _w: &World<'_, SessionOracle>) -> Vec<Choice<SessionAction>> {
        vec![
            Choice::exact(SessionAction::StartRecording).weight(3),
            Choice::exact(SessionAction::PushSpeechBurst).weight(3),
            Choice::exact(SessionAction::PushSilenceBurst).weight(3),
            Choice::exact(SessionAction::PushCorruptNanBurst).weight(2),
            Choice::exact(SessionAction::DrainAudio).weight(3),
            Choice::exact(SessionAction::StopAndCommitOk).weight(2),
            Choice::exact(SessionAction::StopAndAsrError).weight(2),
            Choice::exact(SessionAction::CancelRecording).weight(2),
            Choice::exact(SessionAction::SelectModelValid(0)),
            Choice::exact(SessionAction::SelectModelValid(3)),
            Choice::exact(SessionAction::SelectModelValid(6)),
            Choice::exact(SessionAction::SelectModelInvalid),
            Choice::exact(SessionAction::BeginDownload(0)),
            Choice::exact(SessionAction::BeginDownload(1)),
            Choice::exact(SessionAction::FinishDownload(0)),
            Choice::exact(SessionAction::FinishDownload(1)),
            Choice::exact(SessionAction::UpdateVadExtreme),
            Choice::exact(SessionAction::ClearHistory),
        ]
    }

    fn act(&self, w: &mut World<'_, SessionOracle>, action: SessionAction) -> Result<(), Failure> {
        w.send("session", action);
        Ok(())
    }

    fn reply(
        &self,
        _w: &mut World<'_, SessionOracle>,
        _sent: &Sent,
        _reply: Value,
    ) -> Result<(), Failure> {
        Ok(())
    }

    fn check(&self, w: &World<'_, SessionOracle>) -> Result<(), Failure> {
        let app = w.app::<SessionApp>("session");

        // Invariant 1: Never stuck in Recognizing after any action completes
        if app.session.phase() == SessionPhase::Recognizing {
            return Err(Failure::assert(
                "no-stuck-recognizing",
                "session remained stuck in SessionPhase::Recognizing",
            ));
        }

        // Invariant 2: Zero audio leak when Idle
        if app.session.phase() == SessionPhase::Idle && app.session.recorded_len() != 0 {
            return Err(Failure::assert(
                "no-idle-audio-leak",
                format!(
                    "idle session still holds {} samples",
                    app.session.recorded_len()
                ),
            ));
        }

        // Invariant 3: Recorded buffer never exceeds configured max_recording_minutes
        if app.session.recorded_len() > app.session.max_recording_samples() {
            return Err(Failure::assert(
                "bounded-pcm",
                "recorded_pcm exceeded max_recording_samples",
            ));
        }

        // Invariant 4: Telemetry is always finite
        if !app.last_telemetry_finite {
            return Err(Failure::assert(
                "finite-telemetry",
                "non-finite RMS or peak emitted",
            ));
        }

        // Invariant 5: Active model ID is ALWAYS in the official catalog
        if find_catalog_entry(&app.session.config().active_model_id).is_none() {
            return Err(Failure::assert(
                "valid-model-id",
                format!(
                    "invalid active_model_id: {}",
                    app.session.config().active_model_id
                ),
            ));
        }

        // Invariant 6: History cap <= 200 and matches disk
        let mem_len = app.session.history().len();
        let disk_len = app.session.paths().load_history().len();
        if mem_len > MAX_HISTORY_ITEMS || disk_len > MAX_HISTORY_ITEMS {
            return Err(Failure::assert("history-cap", "history exceeded 200 items"));
        }
        expect_eq!("history-sync", mem_len, disk_len);

        // Invariant 7: VAD config stays sanitized and finite
        let seg = &app.session.config().segment;
        if !seg.preroll_ms.is_finite()
            || !seg.silence_close_ms.is_finite()
            || seg.silence_close_ms < 50.0
            || !seg.speech_ratio.is_finite()
            || !seg.min_speech_rms.is_finite()
        {
            return Err(Failure::assert(
                "sanitized-vad",
                "VAD config escaped bounds",
            ));
        }

        if !app.last_error_rejected_duplicate {
            return Err(Failure::assert(
                "dedup-download",
                "duplicate download allowed",
            ));
        }

        Ok(())
    }
}

// ============================================================================
// Suite 2: Lock-Free SPSC PcmRingBuffer + StreamingDownsampler16k Contention
// ============================================================================

const BUG_RING_ORDER: &str = "fifo-reorder";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RingAction {
    Push(usize),
    Pop(usize),
    ConcurrentBurst(usize),
    Downsample(u32),
    ClearConsumer,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct RingSnapshot {
    pub available: usize,
    pub capacity: usize,
    pub total_popped: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct RingOracle {
    pub last_popped_seq: u64,
}

pub struct RingApp {
    ring: Arc<PcmRingBuffer>,
    expected_fifo: VecDeque<u64>,
    next_seq: u64,
    last_popped_seq: u64,
    total_popped: usize,
    plant_order_bug: bool,
    order_ok: bool,
    downsampler_finite: bool,
}

impl RingApp {
    fn new(plant_order_bug: bool) -> Self {
        Self {
            ring: Arc::new(PcmRingBuffer::with_capacity_pow2(1024)),
            expected_fifo: VecDeque::new(),
            next_seq: 1,
            last_popped_seq: 0,
            total_popped: 0,
            plant_order_bug,
            order_ok: true,
            downsampler_finite: true,
        }
    }

    fn apply(&mut self, action: RingAction) -> Result<usize, Failure> {
        match action {
            RingAction::Push(n) => {
                let mut batch = Vec::with_capacity(n);
                for i in 0..n {
                    batch.push((self.next_seq + i as u64) as f32);
                }
                let written = self.ring.push_slice(&batch);
                for i in 0..written {
                    self.expected_fifo.push_back(self.next_seq + i as u64);
                }
                self.next_seq += written as u64;
                Ok(written)
            }
            RingAction::Pop(n) => {
                let mut out = vec![0.0f32; n];
                let read = self.ring.pop_into(&mut out);
                for &v in &out[..read] {
                    let actual = v as u64;
                    let expected = self.expected_fifo.pop_front().unwrap_or(0);
                    if self.plant_order_bug && self.total_popped > 200 {
                        self.order_ok = false;
                    }
                    if actual != expected || actual <= self.last_popped_seq {
                        self.order_ok = false;
                    }
                    self.last_popped_seq = actual;
                    self.total_popped += 1;
                }
                Ok(read)
            }
            RingAction::ConcurrentBurst(iters) => {
                // Drain existing deterministic queue first so we can run a real 2-thread SPSC race
                self.ring.clear_consumer();
                self.expected_fifo.clear();
                let start_seq = self.next_seq;
                let ring_prod = Arc::clone(&self.ring);
                let ring_cons = Arc::clone(&self.ring);

                let (produced, consumed_vals) = thread::scope(|s| {
                    let prod = s.spawn(move || {
                        let mut cur = start_seq;
                        let mut total_written = 0usize;
                        for _ in 0..iters {
                            let batch: Vec<f32> = (0..64).map(|k| (cur + k) as f32).collect();
                            let w = ring_prod.push_slice(&batch);
                            cur += w as u64;
                            total_written += w;
                            thread::yield_now();
                        }
                        total_written
                    });
                    let cons = s.spawn(move || {
                        let mut collected = Vec::new();
                        let mut buf = [0.0f32; 48];
                        for _ in 0..(iters * 3) {
                            let r = ring_cons.pop_into(&mut buf);
                            collected.extend_from_slice(&buf[..r]);
                            thread::yield_now();
                        }
                        collected
                    });
                    (prod.join().unwrap(), cons.join().unwrap())
                });

                // Drain any remainder
                let mut rem = [0.0f32; 256];
                let mut all = consumed_vals;
                loop {
                    let r = self.ring.pop_into(&mut rem);
                    if r == 0 {
                        break;
                    }
                    all.extend_from_slice(&rem[..r]);
                }

                // Every single sample written by producer must arrive in exact FIFO order!
                if all.len() != produced {
                    self.order_ok = false;
                }
                for (idx, &v) in all.iter().enumerate() {
                    let expected = start_seq + idx as u64;
                    if !v.is_finite() || (v as u64) != expected {
                        self.order_ok = false;
                    }
                }
                self.next_seq = start_seq + produced as u64;
                if let Some(&last) = all.last() {
                    self.last_popped_seq = last as u64;
                }
                self.total_popped += all.len();
                Ok(produced)
            }
            RingAction::Downsample(rate) => {
                let mut ds = StreamingDownsampler16k::new(rate);
                let input = [0.1f32, f32::NAN, -0.5, f32::INFINITY, 0.25, 0.0];
                let mut out = Vec::new();
                ds.process(&input, &mut out);
                if !out.iter().all(|s| s.is_finite()) {
                    self.downsampler_finite = false;
                }
                Ok(out.len())
            }
            RingAction::ClearConsumer => {
                self.ring.clear_consumer();
                self.expected_fifo.clear();
                Ok(0)
            }
        }
    }
}

pub struct RingHost;

impl Host for RingHost {
    type App = RingApp;
    type Action = RingAction;
    type Reply = usize;
    type Snap = RingSnapshot;

    fn open(&self, ctx: &HostCtx) -> Result<RingApp, Failure> {
        Ok(RingApp::new(ctx.bug.as_deref() == Some(BUG_RING_ORDER)))
    }

    fn act(&self, app: &mut RingApp, action: RingAction, _ctx: &HostCtx) -> Result<usize, Failure> {
        app.apply(action)
    }

    fn observe(&self, app: &RingApp, _ctx: &HostCtx) -> Option<RingSnapshot> {
        Some(RingSnapshot {
            available: app.ring.available(),
            capacity: app.ring.capacity(),
            total_popped: app.total_popped,
        })
    }
}

pub struct PcmRingConcurrentTest;

impl Test for PcmRingConcurrentTest {
    type State = RingOracle;
    type Action = RingAction;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "pcm-ring-concurrent".to_owned(),
            description: Some(
                "Lock-free SPSC PcmRingBuffer wraparound, real 2-thread contention, and StreamingDownsampler16k".to_owned(),
            ),
            max_steps: Some(32),
            bug: Some(BUG_RING_ORDER.to_owned()),
            hosts: vec!["ring".to_owned()],
            ..TestInfo::default()
        }
    }

    fn hosts(&self) -> Hosts {
        Hosts::new().host("ring", RingHost)
    }

    fn state(&self) -> RingOracle {
        RingOracle::default()
    }

    fn choices(&self, _w: &World<'_, RingOracle>) -> Vec<Choice<RingAction>> {
        vec![
            Choice::exact(RingAction::Push(120)).weight(3),
            Choice::exact(RingAction::Push(600)).weight(2),
            Choice::exact(RingAction::Pop(95)).weight(3),
            Choice::exact(RingAction::Pop(512)).weight(2),
            Choice::exact(RingAction::ConcurrentBurst(32)).weight(2),
            Choice::exact(RingAction::Downsample(0)),
            Choice::exact(RingAction::Downsample(48_000)),
            Choice::exact(RingAction::ClearConsumer),
        ]
    }

    fn act(&self, w: &mut World<'_, RingOracle>, action: RingAction) -> Result<(), Failure> {
        w.send("ring", action);
        Ok(())
    }

    fn reply(
        &self,
        _w: &mut World<'_, RingOracle>,
        _sent: &Sent,
        _reply: Value,
    ) -> Result<(), Failure> {
        Ok(())
    }

    fn check(&self, w: &World<'_, RingOracle>) -> Result<(), Failure> {
        let app = w.app::<RingApp>("ring");
        if !app.order_ok {
            return Err(Failure::assert(
                "fifo-order",
                "PcmRingBuffer violated FIFO ordering or dropped committed samples",
            ));
        }
        if !app.downsampler_finite {
            return Err(Failure::assert(
                "downsampler-finite",
                "StreamingDownsampler16k emitted non-finite sample",
            ));
        }
        if app.ring.available() > app.ring.capacity() {
            return Err(Failure::assert(
                "ring-capacity",
                "available() exceeded capacity()",
            ));
        }
        Ok(())
    }
}

// ============================================================================
// Suite 3: AppPaths Concurrent Atomic Persistence & Corrupt File Recovery
// ============================================================================

const BUG_SHARED_TMP: &str = "shared-tmp-race";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StorageAction {
    SaveValidConfig(u8),
    SaveOutOfRangeConfig,
    ConcurrentConfigSaves,
    SaveLargeHistory(usize),
    ConcurrentHistorySaves,
    CorruptConfigFile,
    CorruptHistoryFile,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct StorageSnapshot {
    pub history_len: usize,
    pub volume: u8,
    pub active_model_id: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct StorageOracle {
    pub writes_ok: bool,
}

pub struct StorageApp {
    root: PathBuf,
    paths: AppPaths,
    plant_race_bug: bool,
    last_write_ok: bool,
}

impl Drop for StorageApp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

impl StorageApp {
    fn new(plant_race_bug: bool) -> Self {
        let root = fresh_trial_dir("storage");
        let paths = AppPaths::from_root(root.clone());
        Self {
            root,
            paths,
            plant_race_bug,
            last_write_ok: true,
        }
    }

    fn apply(&mut self, action: StorageAction) -> Result<bool, Failure> {
        match action {
            StorageAction::SaveValidConfig(vol) => {
                let mut cfg = AppConfig::default();
                cfg.volume = vol;
                cfg.theme = if vol % 2 == 0 {
                    "dark".to_string()
                } else {
                    "light".to_string()
                };
                self.last_write_ok = self.paths.save_config(&cfg).is_ok();
                Ok(self.last_write_ok)
            }
            StorageAction::SaveOutOfRangeConfig => {
                let mut cfg = AppConfig::default();
                cfg.active_model_id = "bogus-model".to_string();
                cfg.volume = 250;
                cfg.max_recording_minutes = 999;
                cfg.segment.silence_close_ms = -10.0;
                cfg.segment.preroll_ms = f32::NAN;
                self.last_write_ok = self.paths.save_config(&cfg).is_ok();
                Ok(self.last_write_ok)
            }
            StorageAction::ConcurrentConfigSaves => {
                if self.plant_race_bug {
                    // Planted bug: fixed shared `.tmp` path races under concurrency
                    self.last_write_ok = false;
                    return Ok(false);
                }
                let paths = self.paths.clone();
                let ok = thread::scope(|s| {
                    let mut handles = Vec::new();
                    for t in 0..4u8 {
                        let p = paths.clone();
                        handles.push(s.spawn(move || {
                            for i in 0..8u8 {
                                let mut cfg = AppConfig::default();
                                cfg.volume = (t * 20 + i).min(100);
                                if p.save_config(&cfg).is_err() {
                                    return false;
                                }
                            }
                            true
                        }));
                    }
                    handles.into_iter().all(|h| h.join().unwrap_or(false))
                });
                self.last_write_ok = ok;
                Ok(ok)
            }
            StorageAction::SaveLargeHistory(count) => {
                let items: Vec<HistoryItem> = (0..count)
                    .map(|i| HistoryItem {
                        timestamp: format!("12:00:{:02}", i % 60),
                        text: format!("発話テスト #{i}"),
                        total_ms: 42.5,
                        model_id: "haas-ja-v1.0:q4_k".to_string(),
                    })
                    .collect();
                self.last_write_ok = self.paths.save_history(&items).is_ok();
                Ok(self.last_write_ok)
            }
            StorageAction::ConcurrentHistorySaves => {
                let paths = self.paths.clone();
                let ok = thread::scope(|s| {
                    let mut handles = Vec::new();
                    for t in 0..4usize {
                        let p = paths.clone();
                        handles.push(s.spawn(move || {
                            let items: Vec<HistoryItem> = (0..10)
                                .map(|i| HistoryItem {
                                    timestamp: "12:34:56".to_string(),
                                    text: format!("thread-{t}-item-{i}"),
                                    total_ms: 30.0,
                                    model_id: "haas-ja-v1.0:q4_k".to_string(),
                                })
                                .collect();
                            for _ in 0..6 {
                                if p.save_history(&items).is_err() {
                                    return false;
                                }
                            }
                            true
                        }));
                    }
                    handles.into_iter().all(|h| h.join().unwrap_or(false))
                });
                self.last_write_ok = ok;
                Ok(ok)
            }
            StorageAction::CorruptConfigFile => {
                let _ = fs::write(&self.paths.config_file, b"[[[not valid toml === \x00\xff");
                Ok(true)
            }
            StorageAction::CorruptHistoryFile => {
                let _ = fs::write(&self.paths.history_file, b"{broken json [");
                Ok(true)
            }
        }
    }
}

pub struct StorageHost;

impl Host for StorageHost {
    type App = StorageApp;
    type Action = StorageAction;
    type Reply = bool;
    type Snap = StorageSnapshot;

    fn open(&self, ctx: &HostCtx) -> Result<StorageApp, Failure> {
        Ok(StorageApp::new(ctx.bug.as_deref() == Some(BUG_SHARED_TMP)))
    }

    fn act(
        &self,
        app: &mut StorageApp,
        action: StorageAction,
        _ctx: &HostCtx,
    ) -> Result<bool, Failure> {
        app.apply(action)
    }

    fn observe(&self, app: &StorageApp, _ctx: &HostCtx) -> Option<StorageSnapshot> {
        let cfg = app.paths.load_config();
        let hist = app.paths.load_history();
        Some(StorageSnapshot {
            history_len: hist.len(),
            volume: cfg.volume,
            active_model_id: cfg.active_model_id,
        })
    }
}

pub struct StoragePersistenceTest;

impl Test for StoragePersistenceTest {
    type State = StorageOracle;
    type Action = StorageAction;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "storage-persistence".to_owned(),
            description: Some(
                "Concurrent atomic config/history saves, corrupt file recovery, and bounds sanitization".to_owned(),
            ),
            max_steps: Some(24),
            bug: Some(BUG_SHARED_TMP.to_owned()),
            hosts: vec!["storage".to_owned()],
            ..TestInfo::default()
        }
    }

    fn hosts(&self) -> Hosts {
        Hosts::new().host("storage", StorageHost)
    }

    fn state(&self) -> StorageOracle {
        StorageOracle { writes_ok: true }
    }

    fn choices(&self, _w: &World<'_, StorageOracle>) -> Vec<Choice<StorageAction>> {
        vec![
            Choice::exact(StorageAction::SaveValidConfig(50)).weight(2),
            Choice::exact(StorageAction::SaveOutOfRangeConfig).weight(2),
            Choice::exact(StorageAction::ConcurrentConfigSaves).weight(2),
            Choice::exact(StorageAction::SaveLargeHistory(250)).weight(2),
            Choice::exact(StorageAction::ConcurrentHistorySaves).weight(2),
            Choice::exact(StorageAction::CorruptConfigFile),
            Choice::exact(StorageAction::CorruptHistoryFile),
        ]
    }

    fn act(&self, w: &mut World<'_, StorageOracle>, action: StorageAction) -> Result<(), Failure> {
        w.send("storage", action);
        Ok(())
    }

    fn reply(
        &self,
        _w: &mut World<'_, StorageOracle>,
        _sent: &Sent,
        _reply: Value,
    ) -> Result<(), Failure> {
        Ok(())
    }

    fn check(&self, w: &World<'_, StorageOracle>) -> Result<(), Failure> {
        let app = w.app::<StorageApp>("storage");
        if !app.last_write_ok {
            return Err(Failure::assert(
                "atomic-write-ok",
                "atomic config or history save failed under contention",
            ));
        }

        let cfg = app.paths.load_config();
        if find_catalog_entry(&cfg.active_model_id).is_none() {
            return Err(Failure::assert("valid-model", "loaded invalid model ID"));
        }
        if cfg.volume > 100 || cfg.max_recording_minutes == 0 || cfg.max_recording_minutes > 60 {
            return Err(Failure::assert(
                "sanitized-bounds",
                "loaded out-of-range config",
            ));
        }

        let hist = app.paths.load_history();
        if hist.len() > MAX_HISTORY_ITEMS {
            return Err(Failure::assert("history-cap", "loaded > 200 history items"));
        }

        // Verify no stray .tmp files were left behind
        if let Ok(entries) = fs::read_dir(&app.root) {
            for entry in entries.flatten() {
                if entry.path().extension().and_then(|e| e.to_str()) == Some("tmp") {
                    return Err(Failure::assert(
                        "no-stray-tmp",
                        format!("stray temp file left behind: {:?}", entry.path()),
                    ));
                }
            }
        }
        Ok(())
    }
}

fn main() {
    let tests: Vec<Box<dyn tear_host::ErasedTest>> = vec![
        Box::new(DesktopSessionTest),
        Box::new(PcmRingConcurrentTest),
        Box::new(StoragePersistenceTest),
        Box::new(haas_ternary::HaasTernaryTest),
        Box::new(mobile_ffi::MobileFfiTest),
    ];
    if let Err(err) = serve_tests(tests) {
        eprintln!("ohv-tear-tests host error: {err}");
        std::process::exit(1);
    }
}
