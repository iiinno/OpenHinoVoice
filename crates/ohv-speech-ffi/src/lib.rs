//! Direct in-process C-API bindings (`speech.cpp` v0.18.1 / C API `4.x`),
//! streaming Silero-VAD hybrid frame gate, and v1.0 Japanese ASR model catalog.

pub mod catalog;
pub mod ffi;
pub mod vad;

pub use catalog::{
    ModelCatalogEntry, ModelFormat, ModelTask, Quantization, RuntimeBackend, V1_MODEL_CATALOG,
};
pub use ffi::{
    FallbackMetadata, FallbackReason, FfiError, LoadParams, ModelCapabilities, ModelInfoJson,
    ModelOptionSpec, SpeechDetection, SpeechLibrary, SpeechModel, SpeechStatus, StopReason,
    TranscribeOptions, TranscribeResult, TranscriptSegment, EXPECTED_API_MAJOR,
};
pub use vad::{HybridVadConfig, HybridVadGate, VadBackendMode, VadEvent, VadMetrics};
