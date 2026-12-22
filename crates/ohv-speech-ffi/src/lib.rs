//! Direct in-process C-API bindings (`speech.cpp` v0.18.1–v0.20.0+ / C API `4.x`, minor `4.4`–`4.8`),
//! streaming Silero-VAD hybrid frame gate, and v1.0/v1.5 Japanese ASR model catalog.

pub mod catalog;
pub mod ffi;
pub mod vad;

pub use catalog::{
    ModelCatalogEntry, ModelFormat, ModelTask, Quantization, RuntimeBackend, V1_MODEL_CATALOG,
};
pub use ffi::{
    FallbackMetadata, FallbackReason, FfiError, LoadParams, ModelCapabilities, ModelInfoJson,
    ModelOptionSpec, SpeechDetection, SpeechLibrary, SpeechModel, SpeechStatus, StopReason,
    TranscribeOptions, TranscribeResult, TranscriptSegment, API_MINOR_CHUNK_SIZE_MS,
    API_MINOR_RIGHT_CONTEXT_MS, API_MINOR_TRANSCRIPT_MODE, EXPECTED_API_MAJOR,
    SPEECH_OPT_CHUNK_SIZE_MS, SPEECH_OPT_RIGHT_CONTEXT_MS, SPEECH_OPT_TRANSCRIPT_MODE,
};
pub use vad::{HybridVadConfig, HybridVadGate, VadBackendMode, VadEvent, VadMetrics};
