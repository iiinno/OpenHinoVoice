//! Platform-agnostic voice pipeline traits and streaming coordinator.
//!
//! [`VoicePipeline`] decouples the core dictation and Edit-mode workflow from
//! concrete ASR engines (`ohv-haas-ternary`, `ohv-speech-ffi`), formatters
//! (`ohv-format-fast`), platform text injectors (`ohv-win-io`, `ohv-mobile-ffi`),
//! and UI frameworks (`ohv-ui-app`, `ohv-ui-overlay`).

use crate::events::{
    AppEvent, EventSink, FinalTranscript, FormattedResult, LatencySummary, NoticeCode,
    PartialTranscript, RecordingState, UiCommand,
};
use crate::metrics::{LatencyRingBuffer, Stage, StageTimer, UtteranceMetrics};
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

/// Maximum number of characters shown in the Edit-mode HUD preview badge.
const EDIT_PREVIEW_CHARS: usize = 24;

/// Audio stream format metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcmFormat {
    pub sample_rate: u32,
    pub channels: u16,
}

impl PcmFormat {
    /// Standard 16 kHz mono format expected by Haas-ja-v1.0-Ternary and speech.cpp.
    pub const MONO_16KHZ: Self = Self {
        sample_rate: 16_000,
        channels: 1,
    };
}

/// Zero-copy borrowed view of normalized `f32` PCM samples (`[-1.0, 1.0]`).
///
/// Passed directly from the audio ring buffer into [`AsrBackend`] without
/// Base64 encoding, JSON serialization, or heap copies.
#[derive(Debug, Clone, Copy)]
pub struct PcmSlice<'a> {
    pub samples: &'a [f32],
    pub sample_rate: u32,
    /// Monotonic sample offset from the start of the active utterance.
    pub start_sample: u64,
    /// `true` when this slice is the final tail chunk closing the utterance.
    pub is_final: bool,
}

impl<'a> PcmSlice<'a> {
    /// Creates a new zero-copy PCM slice.
    pub const fn new(
        samples: &'a [f32],
        sample_rate: u32,
        start_sample: u64,
        is_final: bool,
    ) -> Self {
        Self {
            samples,
            sample_rate,
            start_sample,
            is_final,
        }
    }

    /// Creates an empty final slice for closing an utterance when no tail audio remains.
    pub const fn empty_final(sample_rate: u32, start_sample: u64) -> Self {
        Self {
            samples: &[],
            sample_rate,
            start_sample,
            is_final: true,
        }
    }

    /// Number of samples in this slice.
    pub const fn len(&self) -> usize {
        self.samples.len()
    }

    /// Returns `true` if this slice contains no samples.
    pub const fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Duration of this slice in milliseconds.
    pub fn duration_ms(&self) -> u32 {
        if self.sample_rate == 0 {
            return 0;
        }
        ((self.samples.len() as u64 * 1_000) / self.sample_rate as u64) as u32
    }

    /// Computes `(rms, peak)` amplitude for the M3E waveform visualizer.
    pub fn energy(&self) -> (f32, f32) {
        if self.samples.is_empty() {
            return (0.0, 0.0);
        }
        let mut sum_sq = 0.0_f64;
        let mut peak = 0.0_f32;
        for &s in self.samples {
            let abs = s.abs();
            if abs > peak {
                peak = abs;
            }
            sum_sq += (s as f64) * (s as f64);
        }
        let rms = (sum_sq / self.samples.len() as f64).sqrt() as f32;
        (rms, peak)
    }
}

/// Shared, reference-counted PCM block for zero-copy cross-thread handoff when
/// a borrowed slice cannot outlive the capture callback.
#[derive(Debug, Clone)]
pub struct PcmBlock {
    pub samples: Arc<[f32]>,
    pub sample_rate: u32,
    pub start_sample: u64,
}

impl PcmBlock {
    pub fn new(samples: Arc<[f32]>, sample_rate: u32, start_sample: u64) -> Self {
        Self {
            samples,
            sample_rate,
            start_sample,
        }
    }

    /// Borrows this block as a zero-copy [`PcmSlice`].
    pub fn as_slice(&self, is_final: bool) -> PcmSlice<'_> {
        PcmSlice {
            samples: &self.samples,
            sample_rate: self.sample_rate,
            start_sample: self.start_sample,
            is_final,
        }
    }
}

/// Optional recognition hints passed to [`AsrBackend`].
#[derive(Debug, Clone, Copy, Default)]
pub struct AsrDecodeHint<'a> {
    /// Domain keywords or user lexicon hints (forwarded only when supported by the model).
    pub keywords: &'a [&'a str],
    /// Target language code (e.g., `"ja"`).
    pub language: &'a str,
    /// Enables speculative partial decoding during speech.
    pub speculative: bool,
}

/// Context passed to [`TextFormatter`] for dictation vs. Edit-mode formatting.
#[derive(Debug, Clone, Copy, Default)]
pub struct FormatContext<'a> {
    /// When `Some`, the formatter should apply the spoken instruction to this selected text.
    pub edit_selection: Option<&'a str>,
    /// Optional identifier of the active foreground application (e.g., `"Code.exe"`).
    pub app_id: Option<&'a str>,
    /// `true` if the user explicitly requested raw text without formatting.
    pub raw_requested: bool,
}

/// Errors produced by pipeline stages or invalid state transitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipelineError {
    Asr(String),
    Format(String),
    Inject(String),
    InvalidState(String),
    Cancelled,
}

impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Asr(msg) => write!(f, "ASR error: {msg}"),
            Self::Format(msg) => write!(f, "Format error: {msg}"),
            Self::Inject(msg) => write!(f, "Inject error: {msg}"),
            Self::InvalidState(msg) => write!(f, "Invalid pipeline state: {msg}"),
            Self::Cancelled => write!(f, "Utterance cancelled"),
        }
    }
}

impl std::error::Error for PipelineError {}

/// Platform-agnostic speech recognition backend (implemented by
/// `ohv-haas-ternary` and `ohv-speech-ffi`).
pub trait AsrBackend: Send {
    /// Human-readable backend identifier (e.g., `"haas-ja-v1.0-ternary"`).
    fn name(&self) -> &'static str;

    /// Returns `true` if this backend supports speculative partial updates via
    /// [`AsrBackend::push_audio`].
    fn supports_streaming(&self) -> bool {
        true
    }

    /// Prepares internal streaming state for a new utterance.
    fn begin_utterance(&mut self, utterance_id: u64, sample_rate: u32)
        -> Result<(), PipelineError>;

    /// Feeds a zero-copy PCM slice during active recording. Backends that support
    /// speculative streaming may return a [`PartialTranscript`] update.
    fn push_audio(
        &mut self,
        utterance_id: u64,
        pcm: PcmSlice<'_>,
        hints: &AsrDecodeHint<'_>,
    ) -> Result<Option<PartialTranscript>, PipelineError>;

    /// Flushes the final tail PCM slice and returns the committed [`FinalTranscript`].
    fn finalize_utterance(
        &mut self,
        utterance_id: u64,
        tail: PcmSlice<'_>,
        hints: &AsrDecodeHint<'_>,
    ) -> Result<FinalTranscript, PipelineError>;

    /// Aborts any in-flight decoding state for `utterance_id`.
    fn cancel_utterance(&mut self, utterance_id: u64);
}

/// Platform-agnostic text formatter (implemented by `ohv-format-fast` or an
/// opt-in cloud Edit formatter; never `llama-server`).
pub trait TextFormatter: Send {
    /// Human-readable formatter identifier (e.g., `"ohv-format-fast"`).
    fn name(&self) -> &'static str;

    /// Formats `raw` (or rewrites `ctx.edit_selection` using `raw` as instruction).
    fn format(
        &mut self,
        utterance_id: u64,
        raw: &str,
        ctx: &FormatContext<'_>,
    ) -> Result<FormattedResult, PipelineError>;
}

/// Platform-agnostic text injector (implemented by `ohv-win-io` on Windows and
/// `ohv-mobile-ffi` on Android).
pub trait TextInjector: Send {
    /// Human-readable injector identifier (e.g., `"win32-clipboard-sendinput"`).
    fn name(&self) -> &'static str;

    /// Commits `text` into the currently focused application or input field.
    fn inject(&mut self, text: &str) -> Result<(), PipelineError>;
}

/// Platform-agnostic coordinator orchestrating audio ingestion, speculative
/// partial ASR, deterministic fast formatting, text injection, and microsecond
/// latency telemetry.
pub struct VoicePipeline<A, F, I, S> {
    asr: A,
    formatter: F,
    injector: I,
    sink: S,
    state: RecordingState,
    started_at: Instant,
    next_utterance_id: u64,
    active_utterance_id: Option<u64>,
    sample_rate: u32,
    live_caption_enabled: bool,
    formatter_enabled: bool,
    raw_requested: bool,
    edit_selection: Option<String>,
    latency_ring: LatencyRingBuffer,
}

impl<A, F, I, S> VoicePipeline<A, F, I, S>
where
    A: AsrBackend,
    F: TextFormatter,
    I: TextInjector,
    S: EventSink,
{
    /// Creates a new pipeline coordinator with the default 64-utterance latency ring.
    pub fn new(asr: A, formatter: F, injector: I, sink: S) -> Self {
        Self {
            asr,
            formatter,
            injector,
            sink,
            state: RecordingState::Idle,
            started_at: Instant::now(),
            next_utterance_id: 1,
            active_utterance_id: None,
            sample_rate: PcmFormat::MONO_16KHZ.sample_rate,
            live_caption_enabled: true,
            formatter_enabled: true,
            raw_requested: false,
            edit_selection: None,
            latency_ring: LatencyRingBuffer::default(),
        }
    }

    /// Returns the current lifecycle state.
    pub fn state(&self) -> &RecordingState {
        &self.state
    }

    /// Returns the active utterance ID if a session is in progress.
    pub fn active_utterance_id(&self) -> Option<u64> {
        self.active_utterance_id
    }

    /// Sets the expected input PCM sample rate for subsequent utterances.
    pub fn set_sample_rate(&mut self, sample_rate: u32) {
        self.sample_rate = sample_rate.max(8_000);
    }

    /// Returns the rolling p50/p95 latency summary for the GPUI live latency pill.
    pub fn latency_summary(&mut self) -> LatencySummary {
        self.latency_ring.summary()
    }

    /// Handles a [`UiCommand`] from the GPUI UI or global hotkey hook.
    pub fn handle_command(&mut self, cmd: UiCommand) -> Result<(), PipelineError> {
        match cmd {
            UiCommand::StartRecording => self.start_session(None),
            UiCommand::StartEditRecording { selection } => self.start_session(Some(selection)),
            UiCommand::ConfirmUtterance => {
                match self.state {
                    RecordingState::Recording => {
                        self.transition(RecordingState::Recognizing {
                            raw_requested: false,
                        });
                    }
                    RecordingState::Recognizing { .. } => {
                        // Second Enter during standard recognition requests raw bypass.
                        self.raw_requested = true;
                        self.transition(RecordingState::Recognizing {
                            raw_requested: true,
                        });
                    }
                    RecordingState::Editing { .. } => {
                        self.transition(RecordingState::EditRecognizing);
                    }
                    RecordingState::EditRecognizing | RecordingState::EditFormatting => {
                        // Explicitly ignored in Edit mode so the spoken instruction is
                        // never pasted over the user's selected text.
                    }
                    _ => {}
                }
                Ok(())
            }
            UiCommand::RequestRawBypass => {
                if matches!(
                    self.state,
                    RecordingState::Recording
                        | RecordingState::Recognizing { .. }
                        | RecordingState::Formatting
                ) {
                    self.raw_requested = true;
                }
                Ok(())
            }
            UiCommand::CancelSession => {
                if let Some(id) = self.active_utterance_id.take() {
                    self.asr.cancel_utterance(id);
                }
                self.raw_requested = false;
                self.edit_selection = None;
                self.transition(RecordingState::Idle);
                Ok(())
            }
            UiCommand::SetLiveCaptionEnabled(enabled) => {
                self.live_caption_enabled = enabled;
                Ok(())
            }
            UiCommand::SetFormatterEnabled(enabled) => {
                self.formatter_enabled = enabled;
                Ok(())
            }
            UiCommand::ResetLatencyStats => {
                self.latency_ring.clear();
                Ok(())
            }
            UiCommand::Shutdown => {
                if let Some(id) = self.active_utterance_id.take() {
                    self.asr.cancel_utterance(id);
                }
                self.edit_selection = None;
                self.transition(RecordingState::Idle);
                Ok(())
            }
        }
    }

    /// Feeds a zero-copy PCM audio slice during active recording.
    ///
    /// Emits [`AppEvent::AudioLevel`] and, when live captions are enabled and the
    /// backend supports speculative streaming, emits [`AppEvent::PartialTranscript`].
    pub fn feed_audio(
        &mut self,
        pcm: PcmSlice<'_>,
        hints: &AsrDecodeHint<'_>,
    ) -> Result<Option<PartialTranscript>, PipelineError> {
        let Some(utterance_id) = self.active_utterance_id else {
            return Ok(None);
        };
        if !matches!(
            self.state,
            RecordingState::Recording | RecordingState::Editing { .. }
        ) {
            return Ok(None);
        }

        let (rms, peak) = pcm.energy();
        self.sink.emit(AppEvent::AudioLevel {
            rms,
            peak,
            is_speech: rms >= 0.006,
        });

        let partial = self.asr.push_audio(utterance_id, pcm, hints)?;
        if let Some(ref p) = partial {
            if self.live_caption_enabled {
                self.sink.emit(AppEvent::PartialTranscript(p.clone()));
            }
        }
        Ok(partial)
    }

    /// Finalizes the active utterance from voice-end through ASR, fast formatting,
    /// and platform text injection, returning microsecond-accurate [`UtteranceMetrics`].
    pub fn commit_utterance(
        &mut self,
        tail: PcmSlice<'_>,
        vad_close_us: u64,
        hints: &AsrDecodeHint<'_>,
        app_id: Option<&str>,
    ) -> Result<UtteranceMetrics, PipelineError> {
        let utterance_id = self.active_utterance_id.take().ok_or_else(|| {
            PipelineError::InvalidState("no active utterance to commit".to_string())
        })?;
        let is_edit = self.edit_selection.is_some();

        let mut timer = StageTimer::start(utterance_id);
        timer.record_stage_us(Stage::VadClose, vad_close_us);

        // Stage 1: Transition into Recognizing.
        if is_edit {
            self.transition(RecordingState::EditRecognizing);
        } else {
            self.transition(RecordingState::Recognizing {
                raw_requested: self.raw_requested,
            });
        }

        // Stage 2: Zero-copy audio slice transfer bookkeeping.
        timer.begin_stage(Stage::AudioTransfer);
        let tail_slice = tail;
        timer.end_stage();

        // Stage 3: Final ASR inference.
        timer.begin_stage(Stage::AsrInfer);
        let final_transcript = match self.asr.finalize_utterance(utterance_id, tail_slice, hints) {
            Ok(t) => t,
            Err(err) => {
                self.fail_session(true, err.to_string());
                return Err(err);
            }
        };
        timer.end_stage();
        self.sink
            .emit(AppEvent::FinalTranscript(final_transcript.clone()));

        // Stage 4: Formatting (or raw bypass).
        let text_to_inject = if !is_edit && (self.raw_requested || !self.formatter_enabled) {
            let bypassed = FormattedResult {
                utterance_id,
                raw_text: final_transcript.text.clone(),
                formatted_text: final_transcript.text.clone(),
                formatter_id: "raw-bypass".to_string(),
                format_ms: 0.0,
                was_bypassed: true,
            };
            self.sink.emit(AppEvent::FormattedResult(bypassed));
            final_transcript.text
        } else {
            if is_edit {
                self.transition(RecordingState::EditFormatting);
            } else {
                self.transition(RecordingState::Formatting);
            }

            timer.begin_stage(Stage::Format);
            let ctx = FormatContext {
                edit_selection: self.edit_selection.as_deref(),
                app_id,
                raw_requested: self.raw_requested && !is_edit,
            };
            let format_res = self
                .formatter
                .format(utterance_id, &final_transcript.text, &ctx);
            let format_ms = timer.end_stage().unwrap_or(0.0);

            match format_res {
                Ok(mut formatted) => {
                    if formatted.format_ms <= 0.0 {
                        formatted.format_ms = format_ms;
                    }
                    let out = formatted.formatted_text.clone();
                    self.sink.emit(AppEvent::FormattedResult(formatted));
                    out
                }
                Err(err) => {
                    if is_edit {
                        // In Edit mode, never paste the raw spoken instruction on failure.
                        self.edit_selection = None;
                        self.raw_requested = false;
                        self.sink.emit(AppEvent::Notice {
                            code: NoticeCode::EditUnavailable,
                            message: format!("Edit failed: {err}"),
                        });
                        self.transition(RecordingState::Idle);
                        return Err(err);
                    }
                    // Standard dictation gracefully falls back to raw ASR output.
                    self.sink.emit(AppEvent::Notice {
                        code: NoticeCode::FormatSkipped,
                        message: err.to_string(),
                    });
                    final_transcript.text
                }
            }
        };

        // Stage 5: Text injection into the active app.
        timer.begin_stage(Stage::Paste);
        if let Err(err) = self.injector.inject(&text_to_inject) {
            self.fail_session(true, err.to_string());
            return Err(err);
        }
        let paste_ms = timer.end_stage().unwrap_or(0.0);

        self.sink.emit(AppEvent::TextInjected {
            utterance_id,
            char_count: text_to_inject.chars().count(),
            paste_ms,
        });

        let metrics = timer.finish();
        self.latency_ring.push(metrics);
        let summary = self.latency_ring.summary();
        self.sink.emit(AppEvent::LatencyMeasured {
            breakdown: metrics.to_breakdown(),
            summary,
        });

        self.raw_requested = false;
        self.edit_selection = None;
        self.transition(RecordingState::Idle);
        Ok(metrics)
    }

    fn start_session(&mut self, selection: Option<String>) -> Result<(), PipelineError> {
        if self.state != RecordingState::Idle && self.state != RecordingState::Error {
            return Err(PipelineError::InvalidState(format!(
                "cannot start recording from {:?}",
                self.state
            )));
        }

        let utterance_id = self.next_utterance_id;
        self.next_utterance_id = self.next_utterance_id.saturating_add(1);
        self.asr.begin_utterance(utterance_id, self.sample_rate)?;

        self.active_utterance_id = Some(utterance_id);
        self.raw_requested = false;

        match selection {
            Some(sel) => {
                let preview: String = sel.chars().take(EDIT_PREVIEW_CHARS).collect();
                self.edit_selection = Some(sel);
                self.transition(RecordingState::Editing {
                    selection_preview: preview,
                });
            }
            None => {
                self.edit_selection = None;
                self.transition(RecordingState::Recording);
            }
        }
        Ok(())
    }

    fn fail_session(&mut self, recoverable: bool, message: String) {
        self.raw_requested = false;
        self.edit_selection = None;
        self.sink.emit(AppEvent::Error {
            recoverable,
            message,
        });
        self.transition(RecordingState::Idle);
    }

    fn transition(&mut self, next: RecordingState) {
        if self.state == next {
            return;
        }
        let from = std::mem::replace(&mut self.state, next.clone());
        let timestamp_us = u64::try_from(self.started_at.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.sink.emit(AppEvent::StateChanged {
            from,
            to: next,
            timestamp_us,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct VecSink(Arc<Mutex<Vec<AppEvent>>>);

    impl EventSink for VecSink {
        fn emit(&self, event: AppEvent) -> bool {
            self.0.lock().unwrap().push(event);
            true
        }
    }

    struct MockAsr {
        partial_rev: u32,
        final_text: String,
        cancelled: Vec<u64>,
    }

    impl AsrBackend for MockAsr {
        fn name(&self) -> &'static str {
            "mock-haas-ternary"
        }

        fn begin_utterance(
            &mut self,
            _utterance_id: u64,
            _sample_rate: u32,
        ) -> Result<(), PipelineError> {
            self.partial_rev = 0;
            Ok(())
        }

        fn push_audio(
            &mut self,
            utterance_id: u64,
            pcm: PcmSlice<'_>,
            _hints: &AsrDecodeHint<'_>,
        ) -> Result<Option<PartialTranscript>, PipelineError> {
            self.partial_rev += 1;
            Ok(Some(PartialTranscript {
                utterance_id,
                revision: self.partial_rev,
                stable_text: "こんにちは".to_string(),
                unstable_text: "世界".to_string(),
                audio_duration_ms: pcm.duration_ms(),
                infer_ms: 8.5,
            }))
        }

        fn finalize_utterance(
            &mut self,
            utterance_id: u64,
            tail: PcmSlice<'_>,
            _hints: &AsrDecodeHint<'_>,
        ) -> Result<FinalTranscript, PipelineError> {
            Ok(FinalTranscript {
                utterance_id,
                text: self.final_text.clone(),
                language: Some("ja".to_string()),
                audio_duration_ms: tail.duration_ms(),
                asr_infer_ms: 24.0,
                confidence: Some(0.98),
            })
        }

        fn cancel_utterance(&mut self, utterance_id: u64) {
            self.cancelled.push(utterance_id);
        }
    }

    struct MockFormatter {
        fail: bool,
    }

    impl TextFormatter for MockFormatter {
        fn name(&self) -> &'static str {
            "mock-format-fast"
        }

        fn format(
            &mut self,
            utterance_id: u64,
            raw: &str,
            ctx: &FormatContext<'_>,
        ) -> Result<FormattedResult, PipelineError> {
            if self.fail {
                return Err(PipelineError::Format("simulated failure".into()));
            }
            let formatted_text = match ctx.edit_selection {
                Some(sel) => format!("{sel}（{raw}）"),
                None => format!("{raw}。"),
            };
            Ok(FormattedResult {
                utterance_id,
                raw_text: raw.to_string(),
                formatted_text,
                formatter_id: self.name().to_string(),
                format_ms: 1.2,
                was_bypassed: false,
            })
        }
    }

    struct MockInjector {
        injected: Arc<Mutex<Vec<String>>>,
    }

    impl TextInjector for MockInjector {
        fn name(&self) -> &'static str {
            "mock-injector"
        }

        fn inject(&mut self, text: &str) -> Result<(), PipelineError> {
            self.injected.lock().unwrap().push(text.to_string());
            Ok(())
        }
    }

    #[test]
    fn full_streaming_pipeline_records_metrics_and_injects_formatted_text() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let injected = Arc::new(Mutex::new(Vec::new()));

        let mut pipe = VoicePipeline::new(
            MockAsr {
                partial_rev: 0,
                final_text: "こんにちは世界".to_string(),
                cancelled: Vec::new(),
            },
            MockFormatter { fail: false },
            MockInjector {
                injected: injected.clone(),
            },
            VecSink(events.clone()),
        );

        pipe.handle_command(UiCommand::StartRecording).unwrap();
        assert_eq!(pipe.state(), &RecordingState::Recording);

        let samples = vec![0.1_f32; 1600]; // 100ms @ 16kHz
        let partial = pipe
            .feed_audio(
                PcmSlice::new(&samples, 16_000, 0, false),
                &AsrDecodeHint {
                    keywords: &["OpenHinoVoice"],
                    language: "ja",
                    speculative: true,
                },
            )
            .unwrap();
        assert!(partial.is_some());

        let metrics = pipe
            .commit_utterance(
                PcmSlice::empty_final(16_000, 1600),
                3_000,
                &AsrDecodeHint::default(),
                Some("notepad.exe"),
            )
            .unwrap();

        assert_eq!(pipe.state(), &RecordingState::Idle);
        assert_eq!(injected.lock().unwrap().as_slice(), &["こんにちは世界。"]);
        assert!(metrics.within_cpu_budget());
        assert_eq!(pipe.latency_summary().sample_count, 1);

        let emitted = events.lock().unwrap();
        assert!(emitted
            .iter()
            .any(|e| matches!(e, AppEvent::PartialTranscript(_))));
        assert!(emitted
            .iter()
            .any(|e| matches!(e, AppEvent::LatencyMeasured { .. })));
    }

    #[test]
    fn edit_mode_failure_never_injects_raw_instruction() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let injected = Arc::new(Mutex::new(Vec::new()));

        let mut pipe = VoicePipeline::new(
            MockAsr {
                partial_rev: 0,
                final_text: "丁寧にして".to_string(),
                cancelled: Vec::new(),
            },
            MockFormatter { fail: true },
            MockInjector {
                injected: injected.clone(),
            },
            VecSink(events.clone()),
        );

        pipe.handle_command(UiCommand::StartEditRecording {
            selection: "元の文章".to_string(),
        })
        .unwrap();

        let err = pipe.commit_utterance(
            PcmSlice::empty_final(16_000, 0),
            2_000,
            &AsrDecodeHint::default(),
            None,
        );
        assert!(err.is_err());
        assert!(injected.lock().unwrap().is_empty());
        assert_eq!(pipe.state(), &RecordingState::Idle);
    }

    #[test]
    fn cancel_session_aborts_utterance_and_returns_idle() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let injected = Arc::new(Mutex::new(Vec::new()));

        let mut pipe = VoicePipeline::new(
            MockAsr {
                partial_rev: 0,
                final_text: "unused".to_string(),
                cancelled: Vec::new(),
            },
            MockFormatter { fail: false },
            MockInjector {
                injected: injected.clone(),
            },
            VecSink(events),
        );

        pipe.handle_command(UiCommand::StartRecording).unwrap();
        pipe.handle_command(UiCommand::CancelSession).unwrap();
        assert_eq!(pipe.state(), &RecordingState::Idle);
        assert!(pipe.active_utterance_id().is_none());
        assert!(injected.lock().unwrap().is_empty());
    }
}
