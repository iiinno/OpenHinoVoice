//! Platform-independent core types, microsecond telemetry, and pipeline
//! coordination for OpenHinoVoice v1.0.
//!
//! This crate intentionally has zero platform, UI, audio-device, or network
//! dependencies so it can be shared identically across Windows GPUI
//! (`ohv-ui-app`, `ohv-ui-overlay`, `ohv-win-io`), native ASR/formatting
//! engines (`ohv-haas-ternary`, `ohv-speech-ffi`, `ohv-format-fast`), and
//! mobile bridges (`ohv-mobile-ffi`).

pub mod events;
pub mod metrics;
pub mod pipeline;

pub use events::{
    AppEvent, EventSink, FinalTranscript, FormattedResult, LatencyBreakdown, LatencySummary,
    NoticeCode, PartialTranscript, RecordingState, UiCommand,
};
pub use metrics::{
    LatencyRingBuffer, Stage, StageTimer, UtteranceMetrics, DEFAULT_RING_CAPACITY,
    TARGET_CPU_E2E_MS, TARGET_GPU_E2E_MS,
};
pub use pipeline::{
    AsrBackend, AsrDecodeHint, FormatContext, PcmBlock, PcmFormat, PcmSlice, PipelineError,
    TextFormatter, TextInjector, VoicePipeline,
};
