//! Strongly-typed, lock-free pipeline events and UI commands.
//!
//! All types in this module are plain value objects (`Send + 'static`) designed
//! to cross thread boundaries over lock-free SPSC/MPSC channels between the
//! audio/ASR worker thread and the GPUI + M3E UI thread.
//!
//! Note: Push-to-Talk (長押し確定) commands are intentionally omitted in v1.0.
//! Recording follows the toggle-and-confirm model (`StartRecording` ->
//! `ConfirmUtterance` / `CancelSession`), with optional Edit mode.

use serde::{Deserialize, Serialize};

/// High-level lifecycle state of the voice input pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RecordingState {
    /// Waiting for the user to start a recording session.
    Idle,
    /// Warming up or loading the in-process ASR engine.
    Preparing,
    /// Actively capturing speech for standard dictation.
    Recording,
    /// Finalizing ASR inference after `ConfirmUtterance` or VAD close.
    Recognizing {
        /// When `true`, the user requested skipping formatting (second `Enter`).
        raw_requested: bool,
    },
    /// Running deterministic fast formatting (or opt-in cloud formatting).
    Formatting,
    /// Actively capturing a voice editing instruction for selected text.
    Editing {
        /// Truncated preview of the selected text for the M3E HUD badge.
        selection_preview: String,
    },
    /// Recognizing the spoken Edit instruction (raw bypass is disabled here).
    EditRecognizing,
    /// Applying the spoken Edit instruction to the selected text.
    EditFormatting,
    /// Terminal error state until acknowledged or reset to `Idle`.
    Error,
}

impl Default for RecordingState {
    fn default() -> Self {
        Self::Idle
    }
}

/// Speculative or streaming partial transcript emitted while the user is speaking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartialTranscript {
    /// Monotonic identifier of the active utterance.
    pub utterance_id: u64,
    /// Monotonic revision counter within the utterance (starts at 1).
    pub revision: u32,
    /// Confirmed prefix text that is no longer expected to change.
    pub stable_text: String,
    /// Speculative tail text that may revise as more audio arrives.
    pub unstable_text: String,
    /// Total speech audio duration covered by this partial, in milliseconds.
    pub audio_duration_ms: u32,
    /// Time spent computing this partial update, in milliseconds.
    pub infer_ms: f32,
}

impl PartialTranscript {
    /// Returns the combined `stable_text` + `unstable_text` for display.
    pub fn combined_text(&self) -> String {
        let mut out = String::with_capacity(self.stable_text.len() + self.unstable_text.len());
        out.push_str(&self.stable_text);
        out.push_str(&self.unstable_text);
        out
    }
}

/// Final committed transcript produced by an [`crate::pipeline::AsrBackend`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FinalTranscript {
    /// Monotonic identifier of the utterance.
    pub utterance_id: u64,
    /// Final recognized text.
    pub text: String,
    /// Detected or configured BCP-47 language tag (e.g., `"ja"`).
    pub language: Option<String>,
    /// Total duration of the recognized utterance audio, in milliseconds.
    pub audio_duration_ms: u32,
    /// ASR tail inference latency from voice-end to final text, in milliseconds.
    pub asr_infer_ms: f32,
    /// Optional average token/segment confidence in `[0.0, 1.0]`.
    pub confidence: Option<f32>,
}

/// Formatted output produced by a [`crate::pipeline::TextFormatter`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FormattedResult {
    /// Monotonic identifier of the utterance.
    pub utterance_id: u64,
    /// Original raw ASR transcript prior to formatting.
    pub raw_text: String,
    /// Final text ready for injection into the target application.
    pub formatted_text: String,
    /// Identifier of the formatter that produced the text (e.g. `"ohv-format-fast"`).
    pub formatter_id: String,
    /// Formatting latency in milliseconds.
    pub format_ms: f32,
    /// `true` if formatting was intentionally bypassed or skipped on fallback.
    pub was_bypassed: bool,
}

/// Per-stage millisecond latency breakdown for a single completed utterance.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LatencyBreakdown {
    pub utterance_id: u64,
    pub vad_close_ms: f32,
    pub audio_transfer_ms: f32,
    pub asr_infer_ms: f32,
    pub format_ms: f32,
    pub paste_ms: f32,
    pub total_e2e_ms: f32,
    /// `true` when `total_e2e_ms < TARGET_CPU_E2E_MS` (150 ms).
    pub within_cpu_budget: bool,
    /// `true` when `total_e2e_ms < TARGET_GPU_E2E_MS` (60 ms).
    pub within_gpu_budget: bool,
}

/// Aggregated rolling latency statistics for the GPUI live latency pill.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct LatencySummary {
    /// Number of utterances currently in the rolling ring buffer.
    pub sample_count: usize,
    /// End-to-end latency of the most recent utterance, in milliseconds.
    pub last_e2e_ms: f32,
    /// 50th percentile (median) end-to-end latency, in milliseconds.
    pub p50_e2e_ms: f32,
    /// 95th percentile end-to-end latency, in milliseconds.
    pub p95_e2e_ms: f32,
    /// 50th percentile ASR inference latency, in milliseconds.
    pub p50_asr_ms: f32,
    /// 95th percentile ASR inference latency, in milliseconds.
    pub p95_asr_ms: f32,
}

/// Categorized non-fatal notices displayed on the M3E overlay HUD.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NoticeCode {
    EngineReady,
    ApiKeyMissing,
    FormatSkipped,
    EditUnavailable,
    PcmLimitReached,
    Info,
}

/// Lock-free events emitted from the voice pipeline to the GPUI UI layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AppEvent {
    /// Pipeline transitioned between two lifecycle states.
    StateChanged {
        from: RecordingState,
        to: RecordingState,
        /// Monotonic timestamp in microseconds since pipeline start.
        timestamp_us: u64,
    },
    /// Real-time audio level meter sample for the M3E waveform visualizer.
    AudioLevel {
        rms: f32,
        peak: f32,
        is_speech: bool,
    },
    /// Speculative streaming partial transcript update.
    PartialTranscript(PartialTranscript),
    /// Final ASR transcript for an utterance.
    FinalTranscript(FinalTranscript),
    /// Formatted text ready for injection.
    FormattedResult(FormattedResult),
    /// Text was successfully injected into the active application.
    TextInjected {
        utterance_id: u64,
        char_count: usize,
        paste_ms: f32,
    },
    /// End-to-end latency measurement and updated rolling p50/p95 summary.
    LatencyMeasured {
        breakdown: LatencyBreakdown,
        summary: LatencySummary,
    },
    /// Non-fatal user-visible status or fallback notice.
    Notice {
        code: NoticeCode,
        message: String,
    },
    /// Error event emitted by ASR, formatting, or injection stages.
    Error {
        recoverable: bool,
        message: String,
    },
}

/// Commands sent from the GPUI UI or global hotkey hook into the voice pipeline.
///
/// Push-to-Talk hold/release commands are deliberately absent; recording uses
/// explicit toggle-start and confirm/cancel commands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum UiCommand {
    /// Start a standard dictation session (e.g., `F8`).
    StartRecording,
    /// Start an Edit-mode session targeting the currently selected text.
    StartEditRecording { selection: String },
    /// Confirm the active utterance (`Enter`). If already recognizing or
    /// formatting a standard dictation utterance, requests raw bypass.
    ConfirmUtterance,
    /// Cancel and discard the active session (`Esc`).
    CancelSession,
    /// Explicitly bypass formatting for the active standard utterance.
    RequestRawBypass,
    /// Toggle streaming partial caption emission.
    SetLiveCaptionEnabled(bool),
    /// Toggle post-ASR formatting.
    SetFormatterEnabled(bool),
    /// Clear the rolling p50/p95 latency ring buffer.
    ResetLatencyStats,
    /// Gracefully stop the pipeline worker.
    Shutdown,
}

/// Non-blocking sink for emitting [`AppEvent`]s without prescribing a specific
/// channel implementation (e.g., `rtrb`, `crossbeam-channel`, `flume`, or GPUI
/// async wakeups).
pub trait EventSink: Send + Sync {
    /// Attempts to enqueue an event without blocking.
    /// Returns `true` if accepted, or `false` if the downstream queue is full/closed.
    fn emit(&self, event: AppEvent) -> bool;
}
