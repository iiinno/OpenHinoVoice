//! Lock-free desktop voice runtime coordinator for OpenHinoVoice v1.0.
//!
//! Coordinates the SPSC `PcmRingBuffer`, `HybridVadGate`, Tier-0 (<1ms)
//! `FormattingPipeline`, `FastInjector`, `ForegroundContextCache`, and
//! `LatencyRingBuffer`, emitting strongly-typed [`AppEvent`] snapshots for
//! the GPUI desktop shell and M3E overlay pill.

use std::collections::VecDeque;
use std::time::Instant;

use ohv_core::{
    AppEvent, FinalTranscript, FormattedResult, LatencyBreakdown, LatencyRingBuffer,
    LatencySummary, NoticeCode, PartialTranscript, RecordingState, Stage, StageTimer, UiCommand,
    DEFAULT_RING_CAPACITY,
};
use ohv_format_fast::{FastLexicon, FormatProfile, FormattingPipeline, Tier0Config};
use ohv_speech_ffi::{HybridVadConfig, HybridVadGate, VadEvent};
use ohv_ui_app::shell::{DesktopAppState, HistoryItem};
use ohv_ui_overlay::pill::OverlayEvent;
use ohv_win_io::{
    ActiveAppContext, AppProfile, FastInjector, ForegroundContextCache, PcmRingBuffer,
};

/// 10ms mono frame at 16 kHz (160 samples).
pub const VAD_FRAME_SAMPLES: usize = 160;
/// Default lock-free ring capacity (~2.0 seconds at 16 kHz, rounded to power-of-two).
pub const DEFAULT_PCM_RING_CAPACITY: usize = 32_768;

/// Completed utterance snapshot returned by [`DesktopRuntime::commit_utterance`].
#[derive(Debug, Clone)]
pub struct UtteranceOutcome {
    pub utterance_id: u64,
    pub formatted_text: String,
    pub breakdown: LatencyBreakdown,
    pub summary: LatencySummary,
}

/// Real-time desktop runtime coordinator owning all non-UI audio, VAD,
/// formatting, injection, foreground context, and latency telemetry primitives.
pub struct DesktopRuntime {
    started_at: Instant,
    state: RecordingState,
    next_utterance_id: u64,
    formatter_enabled: bool,
    live_caption_enabled: bool,
    raw_bypass_requested: bool,
    pcm_ring: PcmRingBuffer,
    vad_gate: HybridVadGate,
    formatter: FormattingPipeline,
    injector: FastInjector,
    context_cache: ForegroundContextCache,
    latency_ring: LatencyRingBuffer,
    frame_scratch: [f32; VAD_FRAME_SAMPLES],
    events: VecDeque<AppEvent>,
}

impl Default for DesktopRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl DesktopRuntime {
    pub fn new() -> Self {
        Self::with_components(
            HybridVadConfig::default(),
            FastLexicon::empty(),
            Tier0Config::default(),
        )
    }

    pub fn with_components(
        vad_config: HybridVadConfig,
        lexicon: FastLexicon,
        tier0: Tier0Config,
    ) -> Self {
        Self {
            started_at: Instant::now(),
            state: RecordingState::Idle,
            next_utterance_id: 1,
            formatter_enabled: true,
            live_caption_enabled: true,
            raw_bypass_requested: false,
            pcm_ring: PcmRingBuffer::with_capacity_pow2(DEFAULT_PCM_RING_CAPACITY),
            vad_gate: HybridVadGate::new(vad_config, None),
            formatter: FormattingPipeline::new(lexicon, tier0),
            injector: FastInjector::default(),
            context_cache: ForegroundContextCache::new(),
            latency_ring: LatencyRingBuffer::new(DEFAULT_RING_CAPACITY),
            frame_scratch: [0.0; VAD_FRAME_SAMPLES],
            events: VecDeque::with_capacity(64),
        }
    }

    pub fn state(&self) -> &RecordingState {
        &self.state
    }

    pub fn pcm_ring(&self) -> &PcmRingBuffer {
        &self.pcm_ring
    }

    pub fn context_cache(&self) -> &ForegroundContextCache {
        &self.context_cache
    }

    pub fn active_context(&self) -> ActiveAppContext {
        self.context_cache.snapshot()
    }

    pub fn latency_summary(&mut self) -> LatencySummary {
        self.latency_ring.summary()
    }

    /// Producer-side non-blocking push into the lock-free SPSC PCM ring buffer.
    pub fn push_audio_samples(&self, samples: &[f32]) -> usize {
        self.pcm_ring.push_slice(samples)
    }

    /// Updates the 0ms foreground-window context cache from OS focus hooks.
    pub fn update_foreground_context(
        &self,
        process_name: impl Into<String>,
        window_title: impl Into<String>,
    ) {
        self.context_cache.update(process_name, window_title);
    }

    /// Handles toggle-and-confirm UI/hotkey commands (strictly no Push-to-Talk).
    pub fn handle_command(&mut self, cmd: UiCommand) {
        match cmd {
            UiCommand::StartRecording => {
                self.raw_bypass_requested = false;
                self.transition_to(RecordingState::Recording);
            }
            UiCommand::StartEditRecording { selection } => {
                self.raw_bypass_requested = false;
                self.transition_to(RecordingState::Editing {
                    selection_preview: selection,
                });
            }
            UiCommand::ConfirmUtterance => match self.state {
                RecordingState::Recording => {
                    self.transition_to(RecordingState::Recognizing {
                        raw_requested: self.raw_bypass_requested,
                    });
                }
                RecordingState::Recognizing { raw_requested: false }
                | RecordingState::Formatting => {
                    self.raw_bypass_requested = true;
                    self.transition_to(RecordingState::Recognizing {
                        raw_requested: true,
                    });
                }
                RecordingState::Editing { .. } => {
                    self.transition_to(RecordingState::EditRecognizing);
                }
                _ => {}
            },
            UiCommand::CancelSession => {
                self.raw_bypass_requested = false;
                self.transition_to(RecordingState::Idle);
            }
            UiCommand::RequestRawBypass => {
                self.raw_bypass_requested = true;
            }
            UiCommand::SetLiveCaptionEnabled(enabled) => {
                self.live_caption_enabled = enabled;
            }
            UiCommand::SetFormatterEnabled(enabled) => {
                self.formatter_enabled = enabled;
            }
            UiCommand::ResetLatencyStats => {
                self.latency_ring.clear();
                self.emit(AppEvent::Notice {
                    code: NoticeCode::Info,
                    message: "レイテンシ統計をリセットしました".to_string(),
                });
            }
            UiCommand::Shutdown => {
                self.transition_to(RecordingState::Idle);
            }
        }
    }

    /// Drains queued audio from `PcmRingBuffer` in 10ms frames, feeds `HybridVadGate`,
    /// emits `AppEvent::AudioLevel` / state events, and returns completed utterance PCM buffers.
    pub fn process_pending_audio(&mut self) -> Vec<Vec<f32>> {
        let mut ready = Vec::new();
        loop {
            let n = self.pcm_ring.pop_into(&mut self.frame_scratch);
            if n == 0 {
                break;
            }
            let frame: Vec<f32> = self.frame_scratch[..n].to_vec();
            if let Some(pcm) = self.process_audio_frame(&frame) {
                ready.push(pcm);
            }
            if n < VAD_FRAME_SAMPLES {
                break;
            }
        }
        ready
    }

    /// Feeds a single 16 kHz mono frame into `HybridVadGate` and emits live UI events.
    pub fn process_audio_frame(&mut self, frame: &[f32]) -> Option<Vec<f32>> {
        if frame.is_empty() {
            return None;
        }

        let (rms, peak) = compute_level(frame);
        let vad_events = match self.vad_gate.push_frame(frame) {
            Ok(ev) => ev,
            Err(err) => {
                self.emit(AppEvent::Error {
                    recoverable: true,
                    message: format!("VAD処理エラー: {err}"),
                });
                return None;
            }
        };

        let mut completed_pcm = None;
        let mut is_speech = matches!(self.state, RecordingState::Recording);

        for ev in vad_events {
            match ev {
                VadEvent::PreGateOnset | VadEvent::SpeechConfirmed { .. } => {
                    is_speech = true;
                    if matches!(self.state, RecordingState::Idle) {
                        self.transition_to(RecordingState::Recording);
                    }
                }
                VadEvent::PreGateFalseAlarm => {
                    is_speech = false;
                }
                VadEvent::UtteranceReady { pcm, .. } => {
                    is_speech = false;
                    self.transition_to(RecordingState::Recognizing {
                        raw_requested: self.raw_bypass_requested,
                    });
                    completed_pcm = Some(pcm);
                }
            }
        }

        self.emit(AppEvent::AudioLevel {
            rms,
            peak,
            is_speech,
        });

        completed_pcm
    }

    /// Emits a speculative streaming partial transcript when live captions are enabled.
    pub fn emit_partial(
        &mut self,
        stable_text: impl Into<String>,
        unstable_text: impl Into<String>,
        audio_duration_ms: u32,
        infer_ms: f32,
        revision: u32,
    ) {
        if !self.live_caption_enabled {
            return;
        }
        self.emit(AppEvent::PartialTranscript(PartialTranscript {
            utterance_id: self.next_utterance_id,
            revision,
            stable_text: stable_text.into(),
            unstable_text: unstable_text.into(),
            audio_duration_ms,
            infer_ms,
        }));
    }

    /// Runs Tier-0 (<1ms) formatting, optional fast text injection, and microsecond
    /// latency accounting for a finalized ASR utterance, emitting [`AppEvent`] snapshots.
    pub fn commit_utterance(
        &mut self,
        raw_asr_text: &str,
        asr_infer_ms: f32,
        vad_close_ms: f32,
        audio_duration_ms: u32,
        perform_inject: bool,
    ) -> UtteranceOutcome {
        let utterance_id = self.next_utterance_id;
        self.next_utterance_id = self.next_utterance_id.saturating_add(1);

        let mut timer = StageTimer::start(utterance_id);
        timer.record_stage_us(Stage::VadClose, (vad_close_ms.max(0.0) * 1_000.0) as u64);
        timer.record_stage_us(Stage::AsrInfer, (asr_infer_ms.max(0.0) * 1_000.0) as u64);

        self.emit(AppEvent::FinalTranscript(FinalTranscript {
            utterance_id,
            text: raw_asr_text.to_string(),
            language: Some("ja".to_string()),
            audio_duration_ms,
            asr_infer_ms,
            confidence: None,
        }));

        let bypass = !self.formatter_enabled || self.raw_bypass_requested;
        self.raw_bypass_requested = false;

        let (formatted_text, format_ms) = if bypass {
            (raw_asr_text.trim().to_string(), 0.0)
        } else {
            self.transition_to(RecordingState::Formatting);
            let profile = map_app_profile(self.context_cache.snapshot().profile);
            let out = self.formatter.format(raw_asr_text, profile);
            timer.record_stage_us(Stage::Format, out.elapsed_us);
            (out.text, out.elapsed_us as f32 / 1_000.0)
        };

        self.emit(AppEvent::FormattedResult(FormattedResult {
            utterance_id,
            raw_text: raw_asr_text.to_string(),
            formatted_text: formatted_text.clone(),
            formatter_id: if bypass {
                "raw-bypass".to_string()
            } else {
                "ohv-format-fast:tier0".to_string()
            },
            format_ms,
            was_bypassed: bypass,
        }));

        let paste_ms = if perform_inject && !formatted_text.is_empty() {
            let report = self.injector.inject(&formatted_text);
            timer.record_stage_us(Stage::Paste, (report.elapsed_ms.max(0.0) * 1_000.0) as u64);
            self.emit(AppEvent::TextInjected {
                utterance_id,
                char_count: report.chars_injected,
                paste_ms: report.elapsed_ms,
            });
            report.elapsed_ms
        } else {
            0.0
        };
        let _ = paste_ms;

        let metrics = timer.finish();
        let breakdown = metrics.to_breakdown();
        self.latency_ring.push(metrics);
        let summary = self.latency_ring.summary();

        self.emit(AppEvent::LatencyMeasured { breakdown, summary });
        self.transition_to(RecordingState::Idle);

        UtteranceOutcome {
            utterance_id,
            formatted_text,
            breakdown,
            summary,
        }
    }

    /// Drains all pending [`AppEvent`] snapshots for consumption by the GPUI UI layer.
    pub fn drain_events(&mut self) -> Vec<AppEvent> {
        self.events.drain(..).collect()
    }

    fn transition_to(&mut self, to: RecordingState) {
        if self.state == to {
            return;
        }
        let from = std::mem::replace(&mut self.state, to.clone());
        let timestamp_us = self.started_at.elapsed().as_micros() as u64;
        self.emit(AppEvent::StateChanged {
            from,
            to,
            timestamp_us,
        });
    }

    fn emit(&mut self, event: AppEvent) {
        self.events.push_back(event);
    }
}

/// Maps an [`AppEvent`] from `DesktopRuntime` into a GPUI overlay [`OverlayEvent`].
pub fn app_event_to_overlay(event: &AppEvent, dt_sec: f32) -> Option<OverlayEvent> {
    match event {
        AppEvent::StateChanged { to, .. } => match to {
            RecordingState::Idle => Some(OverlayEvent::ResetIdle),
            RecordingState::Recording | RecordingState::Editing { .. } => {
                Some(OverlayEvent::RecordingStarted)
            }
            RecordingState::Preparing
            | RecordingState::Recognizing { .. }
            | RecordingState::Formatting
            | RecordingState::EditRecognizing
            | RecordingState::EditFormatting => Some(OverlayEvent::TranscribingStarted),
            RecordingState::Error => Some(OverlayEvent::Error {
                message: "音声パイプラインエラー".to_string(),
            }),
        },
        AppEvent::AudioLevel { rms, .. } => Some(OverlayEvent::AudioLevel { rms: *rms, dt_sec }),
        AppEvent::PartialTranscript(p) => Some(OverlayEvent::PartialUpdated {
            text: p.combined_text(),
            infer_ms: Some(p.infer_ms),
        }),
        AppEvent::FormattedResult(f) => Some(OverlayEvent::Committed {
            text: f.formatted_text.clone(),
            total_ms: f.format_ms,
        }),
        AppEvent::Error { message, .. } => Some(OverlayEvent::Error {
            message: message.clone(),
        }),
        _ => None,
    }
}

/// Applies an [`AppEvent`] snapshot to [`DesktopAppState`] for live dashboard & history sync.
pub fn apply_event_to_app_state(state: &mut DesktopAppState, event: &AppEvent) {
    match event {
        AppEvent::StateChanged { to, .. } => {
            state.is_listening = matches!(
                to,
                RecordingState::Recording | RecordingState::Editing { .. }
            );
        }
        AppEvent::FormattedResult(res) => {
            state.last_format_ms = res.format_ms;
            if !res.formatted_text.is_empty() {
                state.history.insert(
                    0,
                    HistoryItem {
                        timestamp: format!("#{}", res.utterance_id),
                        text: res.formatted_text.clone(),
                        total_ms: state.last_vad_ms
                            + state.last_asr_ms
                            + res.format_ms
                            + state.last_paste_ms,
                        model_id: state.active_model_id.clone(),
                    },
                );
                if state.history.len() > 200 {
                    state.history.truncate(200);
                }
            }
        }
        AppEvent::LatencyMeasured { breakdown, .. } => {
            state.last_vad_ms = breakdown.vad_close_ms;
            state.last_asr_ms = breakdown.asr_infer_ms;
            state.last_format_ms = breakdown.format_ms;
            state.last_paste_ms = breakdown.paste_ms;
            if let Some(latest) = state.history.first_mut() {
                latest.total_ms = breakdown.total_e2e_ms;
            }
        }
        _ => {}
    }
}

fn map_app_profile(profile: AppProfile) -> FormatProfile {
    match profile {
        AppProfile::Code => FormatProfile::Code,
        AppProfile::Chat => FormatProfile::Chat,
        AppProfile::Email => FormatProfile::Email,
        AppProfile::General | AppProfile::Browser => FormatProfile::General,
    }
}

fn compute_level(frame: &[f32]) -> (f32, f32) {
    let mut sum_sq = 0.0f32;
    let mut peak = 0.0f32;
    for &s in frame {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sum_sq += s * s;
    }
    let rms = (sum_sq / frame.len().max(1) as f32).sqrt();
    (rms, peak)
}
