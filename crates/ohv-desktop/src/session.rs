//! Production desktop backend session coordinator for OpenHinoVoice v1.0.
//!
//! Owns the real recording lifecycle, lock-free SPSC PCM ring draining,
//! `HybridVadGate` segmentation, Tier-0 formatting, validated config/history
//! persistence, and duplicate-download protection. Used directly by `main.rs`
//! and verified end-to-end by `anomalyco/tear` model-based tests.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use ohv_format_fast::{
    FastLexicon, FormatProfile, FormattingPipeline, LexiconEntry, Tier0Config,
};
use ohv_speech_ffi::{HybridVadConfig, HybridVadGate, VadEvent};
use ohv_ui_app::{
    DisplaySettingsState, FormatSettingsState, HistoryItem, InputSettingsState, ModelCardState,
    VadSettingsState,
};
use ohv_win_io::PcmRingBuffer;

use crate::asr_worker::find_catalog_entry;
use crate::storage::{
    now_hms, unix_now_secs, AppConfig, AppPaths, ArchiveEntry, DEFAULT_MIC_LABEL,
    MAX_HISTORY_ITEMS,
};

pub const VAD_FRAME_SAMPLES: usize = 160;
pub const DEFAULT_RING_CAPACITY: usize = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionPhase {
    Idle,
    Recording,
    Recognizing,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioTelemetrySample {
    pub rms: f32,
    pub peak: f32,
    pub is_speech: bool,
}

#[derive(Debug, Clone)]
pub struct DrainStepResult {
    pub telemetry: Vec<AudioTelemetrySample>,
    pub completed_pcm: Option<Vec<f32>>,
    pub vad_ms: f32,
}

#[derive(Debug, Clone)]
pub struct CommittedUtterance {
    pub item: HistoryItem,
    pub format_ms: f32,
    pub format_warning: Option<String>,
}

pub fn build_vad_config(vad: &VadSettingsState) -> HybridVadConfig {
    let mut cfg = HybridVadConfig::default();
    cfg.preroll_ms = if vad.preroll_ms.is_finite() {
        vad.preroll_ms.clamp(0.0, 2_000.0) as u32
    } else {
        250
    };
    cfg.silence_close_ms = if vad.silence_close_ms.is_finite() {
        vad.silence_close_ms.clamp(50.0, 15_000.0) as u32
    } else {
        420
    };
    cfg.speech_ratio = if vad.speech_ratio.is_finite() {
        vad.speech_ratio.clamp(1.0, 10.0)
    } else {
        2.2
    };
    cfg.min_speech_rms = if vad.min_speech_rms.is_finite() {
        vad.min_speech_rms.clamp(0.0005, 0.5)
    } else {
        0.008
    };
    cfg
}

pub fn compute_level(frame: &[f32]) -> (f32, f32) {
    if frame.is_empty() {
        return (0.0, 0.0);
    }
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    for &s in frame {
        if !s.is_finite() {
            continue;
        }
        let a = s.abs().min(1.0);
        sum_sq += (a as f64) * (a as f64);
        if a > peak {
            peak = a;
        }
    }
    let rms = (sum_sq / frame.len() as f64).sqrt() as f32;
    (rms, peak)
}

pub struct DesktopSession {
    paths: AppPaths,
    config: AppConfig,
    history: Vec<HistoryItem>,
    phase: SessionPhase,
    ring: Arc<PcmRingBuffer>,
    vad_gate: HybridVadGate,
    formatter: FormattingPipeline,
    recorded_pcm: Vec<f32>,
    frame_buf: [f32; VAD_FRAME_SAMPLES],
    vad_elapsed_ms: f32,
    active_downloads: HashSet<String>,
    download_progress: HashMap<String, u8>,
}

impl DesktopSession {
    pub fn new(paths: AppPaths) -> Self {
        let mut config = paths.load_config();
        config.sanitize();
        let history = paths.load_history();
        let vad_gate = HybridVadGate::new(build_vad_config(&config.vad_state()), None);
        let dict_entries: Vec<LexiconEntry> = paths
            .load_dictionary()
            .into_iter()
            .filter(|e| !e.reading.is_empty() && !e.term.is_empty())
            .map(|e| LexiconEntry {
                reading: e.reading,
                surface: e.term,
            })
            .collect();
        let lexicon = FastLexicon::compile(&dict_entries);
        Self {
            paths,
            config,
            history,
            phase: SessionPhase::Idle,
            ring: Arc::new(PcmRingBuffer::with_capacity_pow2(DEFAULT_RING_CAPACITY)),
            vad_gate,
            formatter: FormattingPipeline::new(lexicon, Tier0Config::default()),
            recorded_pcm: Vec::with_capacity(16_000 * 10),
            frame_buf: [0.0; VAD_FRAME_SAMPLES],
            vad_elapsed_ms: 0.0,
            active_downloads: HashSet::new(),
            download_progress: HashMap::new(),
        }
    }

    pub fn paths(&self) -> &AppPaths {
        &self.paths
    }

    pub fn config(&self) -> &AppConfig {
        &self.config
    }

    pub fn history(&self) -> &[HistoryItem] {
        &self.history
    }

    pub fn phase(&self) -> SessionPhase {
        self.phase
    }

    pub fn ring(&self) -> Arc<PcmRingBuffer> {
        Arc::clone(&self.ring)
    }

    pub fn recorded_len(&self) -> usize {
        self.recorded_pcm.len()
    }

    /// Returns a snapshot of the most recent `max_samples` recorded PCM for live partial ASR.
    pub fn recorded_pcm_snapshot(&self, max_samples: usize) -> Vec<f32> {
        let len = self.recorded_pcm.len();
        let start = len.saturating_sub(max_samples);
        self.recorded_pcm[start..].to_vec()
    }

    /// Appends a timestamped runtime event to `usage.log` when `format.usage_log` is enabled.
    pub fn append_usage_log(&self, event: &str) {
        if !self.config.format.usage_log {
            return;
        }
        if let Some(dir) = self.paths.history_file.parent() {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join("usage.log"))
            {
                let _ = writeln!(f, "[{}] {}", now_hms(), event);
            }
        }
    }

    pub fn vad_elapsed_ms(&self) -> f32 {
        self.vad_elapsed_ms
    }

    pub fn active_downloads(&self) -> &HashSet<String> {
        &self.active_downloads
    }

    pub fn max_recording_samples(&self) -> usize {
        (self.config.max_recording_minutes.clamp(1, 60) as usize) * 60 * 16_000
    }

    /// Transitions `Idle -> Recording`, clearing any stale ring/VAD/PCM state.
    /// Returns `true` if a new recording started, `false` if already busy.
    pub fn start_recording(&mut self) -> bool {
        if self.phase != SessionPhase::Idle {
            return false;
        }
        self.recorded_pcm.clear();
        self.vad_elapsed_ms = 0.0;
        self.vad_gate.reset();
        self.ring.clear_consumer();
        self.phase = SessionPhase::Recording;
        true
    }

    /// Cancels an active recording or recognition and cleanly returns to `Idle`.
    pub fn cancel_recording(&mut self) {
        self.recorded_pcm.clear();
        self.vad_elapsed_ms = 0.0;
        self.vad_gate.reset();
        self.ring.clear_consumer();
        self.phase = SessionPhase::Idle;
    }

    /// Drains queued 16 kHz PCM from the lock-free ring buffer while recording,
    /// enforcing exact partial-read slicing and `max_recording_minutes` cap.
    pub fn drain_audio_step(&mut self) -> DrainStepResult {
        let mut telemetry = Vec::new();
        if self.phase != SessionPhase::Recording {
            return DrainStepResult {
                telemetry,
                completed_pcm: None,
                vad_ms: self.vad_elapsed_ms,
            };
        }

        let max_samples = self.max_recording_samples();
        let mut completed_pcm: Option<Vec<f32>> = None;

        loop {
            let n = self.ring.pop_into(&mut self.frame_buf);
            if n == 0 {
                break;
            }
            let slice = &self.frame_buf[..n];
            let remaining = max_samples.saturating_sub(self.recorded_pcm.len());
            let take = n.min(remaining);
            self.recorded_pcm.extend_from_slice(&slice[..take]);

            let (rms, peak) = compute_level(slice);
            let t_vad = Instant::now();
            let mut is_speech = rms >= self.config.segment.min_speech_rms;

            if let Ok(events) = self.vad_gate.push_frame(slice) {
                self.vad_elapsed_ms = t_vad.elapsed().as_secs_f32() * 1000.0;
                for ev in events {
                    match ev {
                        VadEvent::PreGateOnset | VadEvent::SpeechConfirmed { .. } => {
                            is_speech = true;
                        }
                        VadEvent::PreGateFalseAlarm => {
                            is_speech = false;
                        }
                        VadEvent::UtteranceReady { pcm, .. } => {
                            completed_pcm = Some(pcm);
                        }
                    }
                }
            }

            telemetry.push(AudioTelemetrySample {
                rms,
                peak,
                is_speech,
            });

            if completed_pcm.is_some() {
                self.recorded_pcm.clear();
                self.vad_gate.reset();
                self.ring.clear_consumer();
                self.phase = SessionPhase::Recognizing;
                break;
            }

            if self.recorded_pcm.len() >= max_samples {
                let pcm = std::mem::take(&mut self.recorded_pcm);
                self.vad_gate.reset();
                self.ring.clear_consumer();
                self.phase = SessionPhase::Recognizing;
                completed_pcm = Some(pcm);
                break;
            }
        }

        DrainStepResult {
            telemetry,
            completed_pcm,
            vad_ms: self.vad_elapsed_ms,
        }
    }

    /// Manually stops recording, drains remaining ring samples cleanly (exact `..n`),
    /// and transitions `Recording -> Recognizing`. Returns `None` if not recording.
    pub fn stop_and_take_pcm(&mut self) -> Option<Vec<f32>> {
        if self.phase != SessionPhase::Recording {
            return None;
        }
        let max_samples = self.max_recording_samples();
        loop {
            let n = self.ring.pop_into(&mut self.frame_buf);
            if n == 0 {
                break;
            }
            let remaining = max_samples.saturating_sub(self.recorded_pcm.len());
            if remaining == 0 {
                break;
            }
            let take = n.min(remaining);
            self.recorded_pcm.extend_from_slice(&self.frame_buf[..take]);
        }
        self.ring.clear_consumer();
        self.vad_gate.reset();
        self.phase = SessionPhase::Recognizing;
        Some(std::mem::take(&mut self.recorded_pcm))
    }

    /// Formats a recognized transcript, records it into bounded history (<= 200),
    /// persists `history.json`, and returns to `Idle`.
    pub fn commit_transcription(
        &mut self,
        raw_text: &str,
        vad_ms: f32,
        asr_ms: f32,
        paste_ms: f32,
    ) -> CommittedUtterance {
        let t_fmt = Instant::now();
        let formatted = self.formatter.format(raw_text, FormatProfile::General);
        let tier0_text = if formatted.text.trim().is_empty() {
            raw_text.trim().to_string()
        } else {
            formatted.text
        };
        let ai_outcome = crate::ai_formatter::format_transcript(&self.config.format, &tier0_text);
        let format_ms = t_fmt.elapsed().as_secs_f32() * 1000.0;
        let text = if ai_outcome.text.trim().is_empty() {
            tier0_text
        } else {
            ai_outcome.text
        };

        let safe_vad = if vad_ms.is_finite() {
            vad_ms.max(0.0)
        } else {
            0.0
        };
        let safe_asr = if asr_ms.is_finite() {
            asr_ms.max(0.0)
        } else {
            0.0
        };
        let safe_paste = if paste_ms.is_finite() {
            paste_ms.max(0.0)
        } else {
            0.0
        };
        let total_ms = safe_vad + safe_asr + format_ms + safe_paste;

        let item = HistoryItem {
            timestamp: now_hms(),
            text,
            total_ms,
            model_id: self.config.active_model_id.clone(),
        };
        self.history.insert(0, item.clone());
        if self.history.len() > MAX_HISTORY_ITEMS {
            self.history.truncate(MAX_HISTORY_ITEMS);
        }
        let _ = self.paths.save_history(&self.history);
        let _ = self.paths.append_archive_entry(&ArchiveEntry {
            ts: unix_now_secs(),
            time: item.timestamp.clone(),
            text: item.text.clone(),
            model: item.model_id.clone(),
            app: String::new(),
            title: String::new(),
        });
        if self.config.format.save_history {
            if let Some(dir) = self.paths.history_file.parent() {
                use std::io::Write;
                let entry = serde_json::json!({
                    "timestamp": item.timestamp,
                    "model_id": item.model_id,
                    "provider": self.config.format.provider,
                    "format_model": self.config.format.model,
                    "raw_text": raw_text,
                    "formatted_text": item.text,
                    "asr_ms": safe_asr,
                    "format_ms": format_ms,
                });
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(dir.join("transcripts.jsonl"))
                {
                    let _ = writeln!(f, "{entry}");
                }
            }
        }
        self.append_usage_log(&format!(
            "utterance_committed model={} asr_ms={:.1} format_ms={:.1} chars={}",
            item.model_id,
            safe_asr,
            format_ms,
            item.text.chars().count()
        ));
        self.phase = SessionPhase::Idle;

        CommittedUtterance {
            item,
            format_ms,
            format_warning: ai_outcome.warning,
        }
    }

    /// Cleanly returns to `Idle` when ASR fails so the UI never stays stuck in `Recognizing`.
    pub fn abort_recognition(&mut self) {
        self.recorded_pcm.clear();
        self.vad_gate.reset();
        self.phase = SessionPhase::Idle;
    }

    pub fn select_input_device(&mut self, dev: &str) -> Result<(), String> {
        self.config.microphone = if dev == DEFAULT_MIC_LABEL || dev.is_empty() {
            None
        } else {
            Some(dev.to_string())
        };
        self.paths.save_config(&self.config)
    }

    pub fn select_model(&mut self, model_id: &str) -> Result<String, String> {
        let entry =
            find_catalog_entry(model_id).ok_or_else(|| format!("不明なモデル ID: {model_id}"))?;
        self.config.active_model_id = entry.id.to_string();
        self.paths.save_config(&self.config)?;
        Ok(entry.id.to_string())
    }

    /// Registers an in-flight download for `model_id`, rejecting unknown or duplicate downloads.
    pub fn begin_download(&mut self, model_id: &str) -> Result<(), String> {
        if find_catalog_entry(model_id).is_none() {
            return Err(format!("不明なモデル ID: {model_id}"));
        }
        if !self.active_downloads.insert(model_id.to_string()) {
            return Err(format!("{model_id} はすでにダウンロード中です"));
        }
        self.download_progress.insert(model_id.to_string(), 0);
        Ok(())
    }

    pub fn update_download_progress(&mut self, model_id: &str, pct: u8) {
        if self.active_downloads.contains(model_id) {
            self.download_progress
                .insert(model_id.to_string(), pct.min(100));
        }
    }

    pub fn finish_download(&mut self, model_id: &str) {
        self.active_downloads.remove(model_id);
        self.download_progress.remove(model_id);
    }

    /// Preserves live download progress on scanned model cards so finishing one download
    /// never wipes out another model's progress bar.
    pub fn apply_download_overlay(&self, cards: &mut [ModelCardState]) {
        for card in cards {
            if let Some(&pct) = self.download_progress.get(&card.id) {
                card.downloading_pct = Some(pct);
            }
        }
    }

    pub fn update_vad(&mut self, vad: &VadSettingsState) -> Result<(), String> {
        self.config.apply_vad(vad);
        self.vad_gate = HybridVadGate::new(build_vad_config(&self.config.vad_state()), None);
        self.paths.save_config(&self.config)
    }

    pub fn reset_vad(&mut self) -> Result<(), String> {
        let def = VadSettingsState::default();
        self.update_vad(&def)
    }

    pub fn update_input(&mut self, input: &InputSettingsState) -> Result<(), String> {
        self.config.apply_input(input);
        self.paths.save_config(&self.config)
    }

    pub fn update_display(&mut self, display: &DisplaySettingsState) -> Result<(), String> {
        self.config.apply_display(display);
        self.paths.save_config(&self.config)
    }

    pub fn update_format(&mut self, fmt: &FormatSettingsState) -> Result<(), String> {
        self.config.apply_format(fmt);
        self.paths.save_config(&self.config)
    }

    pub fn clear_history(&mut self) -> Result<(), String> {
        self.history.clear();
        self.paths.save_history(&self.history)
    }
}
