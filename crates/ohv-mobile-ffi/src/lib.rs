//! OpenHinoVoice Mobile FFI (`ohv-mobile-ffi`)
//!
//! Production thread-safe Rust core library powering the Android Beta app via
//! both C-ABI and Android JNI (`dev.openhinovoice.ffi.NativeVoiceBridge`), as
//! well as direct Rust consumption (`rlib`) for `ohv-tear-tests`.
//!
//! Architectural guarantees:
//! - Strictly native: zero WebView, zero Push-to-Talk assumption, zero `llama-server`.
//! - Tap-to-Toggle + energy/VAD auto-commit state machine (`Idle` -> `Listening` -> `Processing`).
//! - Real `ohv-haas-ternary::HaasTernaryEngine` zero-copy `mmap` ASR + `ohv-format-fast::FormattingPipeline`.
//! - Opaque non-zero `u64` handle registry: invalid or freed handles never cause UB or panics.
//! - Shared Material 3 Expressive (M3E) design tokens embedded verbatim from `tokens/m3e_tokens.json`.

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Instant;

use ohv_haas_ternary::{HaasConfig, HaasTernaryEngine};
use serde::{Deserialize, Serialize};

pub use ohv_format_fast::{
    FastLexicon, FormatOutput, FormatProfile, FormattingPipeline, LexiconEntry, Tier0Config,
};

#[cfg(target_os = "android")]
pub mod jni_bridge;

/// Canonical Material 3 Expressive (M3E) design tokens shared by Windows GPUI
/// and Android Jetpack Compose M3E.
pub const M3E_TOKENS_JSON: &str = include_str!("../tokens/m3e_tokens.json");

/// Expected audio sample rate for `Haas-ja-v1.0-Ternary` (16 kHz mono PCM).
pub const DEFAULT_SAMPLE_RATE_HZ: u32 = 16_000;

/// Default RMS threshold for energy-based VAD speech detection.
pub const DEFAULT_VAD_THRESHOLD: f32 = 0.015;

/// Default trailing silence duration (ms) after speech before VAD auto-commits.
pub const DEFAULT_VAD_SILENCE_MS: u32 = 900;

/// Maximum buffered utterance length (120 seconds at 16 kHz) to bound mobile RSS.
pub const MAX_UTTERANCE_SAMPLES: usize = DEFAULT_SAMPLE_RATE_HZ as usize * 120;

/// Android `ComponentCallbacks2.TRIM_MEMORY_RUNNING_MODERATE` threshold.
pub const TRIM_LEVEL_SHRINK_BUFFERS: i32 = 5;

/// Android `ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL` threshold.
pub const TRIM_LEVEL_DROP_MODEL: i32 = 15;

/// Deterministic C-ABI status codes.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OhvStatus {
    Ok = 0,
    InvalidHandle = 1,
    InvalidArgument = 2,
    InvalidUtf8 = 3,
    InvalidJson = 4,
    BufferLimitExceeded = 5,
    ModelNotLoaded = 6,
    InternalError = 7,
}

/// Tap-to-Toggle voice engine state machine (strictly NO Push-to-Talk).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EngineState {
    #[default]
    Idle,
    Listening,
    Processing,
    Error,
}

/// Structured error returned by the Rust API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MobileFfiError {
    InvalidHandle(u64),
    InvalidArgument(String),
    InvalidUtf8(String),
    InvalidJson(String),
    BufferLimitExceeded { max_samples: usize },
    ModelNotLoaded,
    ModelLoadFailed(String),
    TranscribeFailed(String),
    Internal(String),
}

impl MobileFfiError {
    pub fn status_code(&self) -> OhvStatus {
        match self {
            Self::InvalidHandle(_) => OhvStatus::InvalidHandle,
            Self::InvalidArgument(_) => OhvStatus::InvalidArgument,
            Self::InvalidUtf8(_) => OhvStatus::InvalidUtf8,
            Self::InvalidJson(_) => OhvStatus::InvalidJson,
            Self::BufferLimitExceeded { .. } => OhvStatus::BufferLimitExceeded,
            Self::ModelNotLoaded => OhvStatus::ModelNotLoaded,
            Self::ModelLoadFailed(_) | Self::TranscribeFailed(_) | Self::Internal(_) => {
                OhvStatus::InternalError
            }
        }
    }
}

impl std::fmt::Display for MobileFfiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidHandle(id) => write!(f, "invalid engine handle: {id}"),
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::InvalidUtf8(msg) => write!(f, "invalid UTF-8 string: {msg}"),
            Self::InvalidJson(msg) => write!(f, "invalid JSON payload: {msg}"),
            Self::BufferLimitExceeded { max_samples } => {
                write!(f, "utterance buffer exceeded limit of {max_samples} samples")
            }
            Self::ModelNotLoaded => {
                write!(f, "no ASR model loaded; call load_model before transcribing")
            }
            Self::ModelLoadFailed(msg) => write!(f, "failed to load ASR model: {msg}"),
            Self::TranscribeFailed(msg) => write!(f, "ASR transcription failed: {msg}"),
            Self::Internal(msg) => write!(f, "internal engine error: {msg}"),
        }
    }
}

impl std::error::Error for MobileFfiError {}

/// Runtime configuration passed when creating or updating a [`MobileVoiceEngine`].
///
/// Accepts both camelCase (Android Kotlin/JSON) and snake_case (Rust/tests) keys.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct MobileConfig {
    /// Input PCM sample rate in Hz (default: 16000).
    #[serde(default = "default_sample_rate_hz", alias = "sample_rate_hz")]
    pub sample_rate_hz: u32,
    /// Optional path to `Haas-ja-v1.0-Ternary` safetensors weights on device storage.
    #[serde(default, alias = "model_path")]
    pub model_path: Option<String>,
    /// Worker thread count for inference (default: 4; 0 resolves to 4).
    #[serde(default = "default_num_threads", alias = "num_threads", alias = "threads")]
    pub num_threads: usize,
    /// Maximum scratchpad bucket duration in seconds (default: 30).
    #[serde(default = "default_max_bucket_seconds", alias = "max_bucket_seconds")]
    pub max_bucket_seconds: usize,
    /// Energy/VAD RMS speech threshold (default: 0.015).
    #[serde(default = "default_vad_threshold", alias = "vad_threshold")]
    pub vad_threshold: f32,
    /// Trailing silence duration in milliseconds after speech before VAD auto-commits (default: 900).
    #[serde(default = "default_vad_silence_ms", alias = "vad_silence_ms")]
    pub vad_silence_ms: u32,
    /// Enable deterministic millisecond Japanese formatting (`ohv-format-fast`).
    #[serde(default = "default_true", alias = "enable_fast_format")]
    pub enable_fast_format: bool,
    /// Target formatting profile (`General`, `Code`, `Chat`, `Email`).
    #[serde(default, alias = "format_profile")]
    pub format_profile: FormatProfile,
    /// Strip common Japanese filler disfluencies in Tier-0 formatting.
    #[serde(default = "default_true", alias = "strip_fillers")]
    pub strip_fillers: bool,
    /// Normalize full-width ASCII alphanumerics to half-width in Tier-0 formatting.
    #[serde(default = "default_true", alias = "normalize_fullwidth_ascii")]
    pub normalize_fullwidth_ascii: bool,
    /// Trim trailing `。` in `FormatProfile::Chat`.
    #[serde(default = "default_true", alias = "trim_chat_trailing_period")]
    pub trim_chat_trailing_period: bool,
    /// BCP-47 language tag (default: `"ja-JP"`).
    #[serde(default = "default_language")]
    pub language: String,
}

fn default_sample_rate_hz() -> u32 {
    DEFAULT_SAMPLE_RATE_HZ
}

fn default_num_threads() -> usize {
    4
}

fn default_max_bucket_seconds() -> usize {
    30
}

fn default_vad_threshold() -> f32 {
    DEFAULT_VAD_THRESHOLD
}

fn default_vad_silence_ms() -> u32 {
    DEFAULT_VAD_SILENCE_MS
}

fn default_true() -> bool {
    true
}

fn default_language() -> String {
    "ja-JP".to_owned()
}

impl Default for MobileConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: DEFAULT_SAMPLE_RATE_HZ,
            model_path: None,
            num_threads: default_num_threads(),
            max_bucket_seconds: default_max_bucket_seconds(),
            vad_threshold: DEFAULT_VAD_THRESHOLD,
            vad_silence_ms: DEFAULT_VAD_SILENCE_MS,
            enable_fast_format: true,
            format_profile: FormatProfile::General,
            strip_fillers: true,
            normalize_fullwidth_ascii: true,
            trim_chat_trailing_period: true,
            language: default_language(),
        }
    }
}

impl MobileConfig {
    fn validate(&self) -> Result<(), MobileFfiError> {
        if self.sample_rate_hz == 0 {
            return Err(MobileFfiError::InvalidArgument(
                "sample_rate_hz must be greater than 0".to_owned(),
            ));
        }
        if !self.vad_threshold.is_finite() || self.vad_threshold < 0.0 {
            return Err(MobileFfiError::InvalidArgument(
                "vad_threshold must be finite and non-negative".to_owned(),
            ));
        }
        Ok(())
    }

    fn tier0_config(&self) -> Tier0Config {
        Tier0Config {
            strip_fillers: self.strip_fillers,
            normalize_fullwidth_ascii: self.normalize_fullwidth_ascii,
            trim_chat_trailing_period: self.trim_chat_trailing_period,
        }
    }

    #[allow(dead_code)]
    fn haas_config(&self) -> HaasConfig {
        HaasConfig {
            num_threads: if self.num_threads == 0 {
                default_num_threads()
            } else {
                self.num_threads
            },
            max_bucket_seconds: self.max_bucket_seconds.clamp(1, 120),
            prewarm: true,
        }
    }
}

/// Legacy desktop-style lexicon payload supported as an alternate JSON input format.
#[derive(Debug, Clone, Deserialize)]
struct LegacyLexiconTerm {
    canonical: String,
    #[serde(default)]
    replace_from: Vec<String>,
}

/// Result returned by [`MobileVoiceEngine::load_model`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ModelLoadResult {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_ms: Option<f64>,
}

impl ModelLoadResult {
    pub fn ok(load_ms: f64) -> Self {
        Self {
            ok: true,
            error: None,
            load_ms: Some(load_ms),
        }
    }

    pub fn err(message: impl Into<String>) -> Self {
        Self {
            ok: false,
            error: Some(message.into()),
            load_ms: None,
        }
    }
}

/// Result returned by [`MobileVoiceEngine::push_pcm16`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct PushAudioResult {
    pub state: EngineState,
    pub rms: f32,
    pub speech_active: bool,
    pub vad_committed: bool,
    pub partial_text: String,
    pub committed_text: String,
    pub raw_text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl PushAudioResult {
    pub fn error(state: EngineState, message: impl Into<String>) -> Self {
        Self {
            state,
            rms: 0.0,
            speech_active: false,
            vad_committed: false,
            partial_text: String::new(),
            committed_text: String::new(),
            raw_text: String::new(),
            error: Some(message.into()),
        }
    }
}

/// Result returned by [`MobileVoiceEngine::finish_session`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct FinishSessionResult {
    pub committed_text: String,
    pub raw_text: String,
    pub elapsed_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl FinishSessionResult {
    pub fn err(message: impl Into<String>, elapsed_ms: f64) -> Self {
        Self {
            committed_text: String::new(),
            raw_text: String::new(),
            elapsed_ms,
            error: Some(message.into()),
        }
    }
}

struct EngineInner {
    config: MobileConfig,
    state: EngineState,
    haas_engine: Option<HaasTernaryEngine>,
    model_path: Option<PathBuf>,
    lexicon_entries: Vec<LexiconEntry>,
    formatter: FormattingPipeline,
    pcm_buffer: Vec<f32>,
    speech_detected: bool,
    silence_samples: usize,
}

impl EngineInner {
    fn rebuild_formatter(&mut self) {
        let lexicon = FastLexicon::compile(&self.lexicon_entries);
        self.formatter = FormattingPipeline::new(lexicon, self.config.tier0_config());
    }

    fn reset_utterance_buffers(&mut self) {
        self.pcm_buffer.clear();
        self.speech_detected = false;
        self.silence_samples = 0;
    }

    fn ensure_model_loaded(&mut self) -> Result<(), MobileFfiError> {
        if self.haas_engine.is_some() {
            return Ok(());
        }
        let Some(path) = self.model_path.clone() else {
            return Err(MobileFfiError::ModelNotLoaded);
        };
        let engine = HaasTernaryEngine::load(&path)
            .map_err(|e| MobileFfiError::ModelLoadFailed(e.to_string()))?;
        self.haas_engine = Some(engine);
        Ok(())
    }

    fn format_transcript(&self, raw_text: &str) -> String {
        if self.config.enable_fast_format {
            self.formatter
                .format(raw_text, self.config.format_profile)
                .text
        } else {
            FastLexicon::compile(&self.lexicon_entries).apply(raw_text)
        }
    }

    fn transcribe_and_format(&mut self, pcm: &[f32]) -> Result<(String, String), MobileFfiError> {
        if pcm.is_empty() {
            return Ok((String::new(), String::new()));
        }
        self.ensure_model_loaded()?;
        let engine = self
            .haas_engine
            .as_mut()
            .ok_or(MobileFfiError::ModelNotLoaded)?;
        let result = engine
            .transcribe(pcm)
            .map_err(|e| MobileFfiError::TranscribeFailed(e.to_string()))?;
        let raw_text = result.text;
        let committed_text = self.format_transcript(&raw_text);
        Ok((raw_text, committed_text))
    }
}

/// Thread-safe mobile voice engine façade.
///
/// Designed to be shared safely across the Android `AudioRecord` capture thread
/// (`push_pcm16`) and the IME UI / coroutine dispatcher (`start_session`,
/// `finish_session`, `cancel_session`, `load_model`, `trim_memory`).
pub struct MobileVoiceEngine {
    inner: Mutex<EngineInner>,
}

impl std::fmt::Debug for MobileVoiceEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.inner.lock() {
            Ok(guard) => f
                .debug_struct("MobileVoiceEngine")
                .field("state", &guard.state)
                .field("model_loaded", &guard.haas_engine.is_some())
                .field("model_path", &guard.model_path)
                .field("buffered_samples", &guard.pcm_buffer.len())
                .field("lexicon_entries", &guard.lexicon_entries.len())
                .finish(),
            Err(_) => f
                .debug_struct("MobileVoiceEngine")
                .field("poisoned", &true)
                .finish(),
        }
    }
}

impl MobileVoiceEngine {
    /// Creates a new `MobileVoiceEngine` with validated configuration.
    ///
    /// If `config.model_path` is provided, it is stored for lazy loading on
    /// `start_session()` or explicit `load_model()`.
    pub fn new(config: MobileConfig) -> Result<Self, MobileFfiError> {
        config.validate()?;
        let model_path = config
            .model_path
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);
        let formatter = FormattingPipeline::new(FastLexicon::empty(), config.tier0_config());

        Ok(Self {
            inner: Mutex::new(EngineInner {
                config,
                state: EngineState::Idle,
                haas_engine: None,
                model_path,
                lexicon_entries: Vec::new(),
                formatter,
                pcm_buffer: Vec::with_capacity(DEFAULT_SAMPLE_RATE_HZ as usize * 4),
                speech_detected: false,
                silence_samples: 0,
            }),
        })
    }

    /// Returns the current state of the Tap-to-Toggle state machine.
    pub fn state(&self) -> EngineState {
        self.inner
            .lock()
            .map(|g| g.state)
            .unwrap_or(EngineState::Error)
    }

    /// Returns a snapshot of the active [`MobileConfig`].
    pub fn config(&self) -> Result<MobileConfig, MobileFfiError> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| MobileFfiError::Internal("engine mutex poisoned".to_owned()))?;
        Ok(guard.config.clone())
    }

    /// Loads `Haas-ja-v1.0-Ternary` safetensors weights from `model_path` via zero-copy `mmap`.
    pub fn load_model(&self, model_path: impl AsRef<Path>) -> ModelLoadResult {
        let t0 = Instant::now();
        let path_buf = model_path.as_ref().to_path_buf();
        if path_buf.as_os_str().is_empty() {
            return ModelLoadResult::err("model_path must not be empty");
        }

        match HaasTernaryEngine::load(&path_buf) {
            Ok(engine) => {
                let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
                match self.inner.lock() {
                    Ok(mut guard) => {
                        guard.haas_engine = Some(engine);
                        guard.model_path = Some(path_buf.clone());
                        guard.config.model_path = Some(path_buf.to_string_lossy().into_owned());
                        if guard.state == EngineState::Error {
                            guard.state = EngineState::Idle;
                        }
                        ModelLoadResult::ok(load_ms)
                    }
                    Err(_) => ModelLoadResult::err("engine mutex poisoned"),
                }
            }
            Err(err) => ModelLoadResult {
                ok: false,
                error: Some(err.to_string()),
                load_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
            },
        }
    }

    /// Returns `true` if `HaasTernaryEngine` weights are currently resident in memory.
    pub fn is_model_loaded(&self) -> bool {
        self.inner
            .lock()
            .map(|g| g.haas_engine.is_some())
            .unwrap_or(false)
    }

    /// Starts a Tap-to-Toggle listening session.
    ///
    /// If the model was previously unloaded by `trim_memory(level >= 15)` while
    /// retaining `model_path`, this lazily reloads the weights before listening.
    pub fn start_session(&self) -> Result<(), MobileFfiError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| MobileFfiError::Internal("engine mutex poisoned".to_owned()))?;

        if guard.haas_engine.is_none() && guard.model_path.is_some() {
            if let Err(err) = guard.ensure_model_loaded() {
                guard.state = EngineState::Error;
                return Err(err);
            }
        }

        guard.reset_utterance_buffers();
        guard.state = EngineState::Listening;
        Ok(())
    }

    /// Feeds 16 kHz mono 16-bit PCM samples into the Tap-to-Toggle + energy/VAD
    /// auto-commit state machine.
    ///
    /// Samples are normalized via `s as f32 / 32768.0`. When speech has been
    /// detected and trailing silence reaches `vad_silence_ms`, the engine
    /// automatically transcribes via `HaasTernaryEngine` and formats via
    /// `FormattingPipeline`, setting `vad_committed = true`.
    pub fn push_pcm16(&self, pcm16: &[i16]) -> Result<PushAudioResult, MobileFfiError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| MobileFfiError::Internal("engine mutex poisoned".to_owned()))?;

        if guard.state != EngineState::Listening {
            return Ok(PushAudioResult {
                state: guard.state,
                rms: 0.0,
                speech_active: false,
                vad_committed: false,
                partial_text: String::new(),
                committed_text: String::new(),
                raw_text: String::new(),
                error: None,
            });
        }

        if guard.pcm_buffer.len().saturating_add(pcm16.len()) > MAX_UTTERANCE_SAMPLES {
            guard.state = EngineState::Error;
            return Err(MobileFfiError::BufferLimitExceeded {
                max_samples: MAX_UTTERANCE_SAMPLES,
            });
        }

        let start_idx = guard.pcm_buffer.len();
        guard.pcm_buffer.reserve(pcm16.len());
        for &s in pcm16 {
            guard.pcm_buffer.push(s as f32 / 32768.0);
        }

        let rms = compute_rms(&guard.pcm_buffer[start_idx..]);
        let threshold = guard.config.vad_threshold;
        let is_loud = !pcm16.is_empty() && rms >= threshold;

        if is_loud {
            guard.speech_detected = true;
            guard.silence_samples = 0;
        } else if guard.speech_detected {
            guard.silence_samples = guard.silence_samples.saturating_add(pcm16.len());
        }

        let close_samples = ((guard.config.sample_rate_hz as usize)
            .saturating_mul(guard.config.vad_silence_ms as usize))
            / 1000;

        let should_auto_commit =
            guard.speech_detected && !is_loud && close_samples > 0 && guard.silence_samples >= close_samples;

        if !should_auto_commit {
            return Ok(PushAudioResult {
                state: EngineState::Listening,
                rms,
                speech_active: is_loud,
                vad_committed: false,
                partial_text: String::new(),
                committed_text: String::new(),
                raw_text: String::new(),
                error: None,
            });
        }

        // VAD end-of-utterance detected: commit via ASR + FormattingPipeline.
        guard.state = EngineState::Processing;
        let pcm = std::mem::take(&mut guard.pcm_buffer);
        guard.speech_detected = false;
        guard.silence_samples = 0;

        match guard.transcribe_and_format(&pcm) {
            Ok((raw_text, committed_text)) => {
                guard.state = EngineState::Idle;
                Ok(PushAudioResult {
                    state: EngineState::Idle,
                    rms,
                    speech_active: false,
                    vad_committed: true,
                    partial_text: String::new(),
                    committed_text,
                    raw_text,
                    error: None,
                })
            }
            Err(err) => {
                guard.state = EngineState::Error;
                Ok(PushAudioResult {
                    state: EngineState::Error,
                    rms,
                    speech_active: false,
                    vad_committed: false,
                    partial_text: String::new(),
                    committed_text: String::new(),
                    raw_text: String::new(),
                    error: Some(err.to_string()),
                })
            }
        }
    }

    /// Manually finishes the active Tap-to-Toggle session, running ASR +
    /// `FormattingPipeline` on any buffered audio and returning to `Idle`.
    ///
    /// If audio is buffered but no model is loaded, returns `Err(MobileFfiError::ModelNotLoaded)`
    /// cleanly without panicking.
    pub fn finish_session(&self) -> Result<FinishSessionResult, MobileFfiError> {
        let t0 = Instant::now();
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| MobileFfiError::Internal("engine mutex poisoned".to_owned()))?;

        let pcm = std::mem::take(&mut guard.pcm_buffer);
        guard.speech_detected = false;
        guard.silence_samples = 0;

        if pcm.is_empty() {
            guard.state = EngineState::Idle;
            return Ok(FinishSessionResult {
                committed_text: String::new(),
                raw_text: String::new(),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                error: None,
            });
        }

        guard.state = EngineState::Processing;
        match guard.transcribe_and_format(&pcm) {
            Ok((raw_text, committed_text)) => {
                guard.state = EngineState::Idle;
                Ok(FinishSessionResult {
                    committed_text,
                    raw_text,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    error: None,
                })
            }
            Err(err) => {
                guard.state = EngineState::Error;
                Err(err)
            }
        }
    }

    /// Convenience helper for C-ABI / JNI callers: never fails, always returns a
    /// structured [`FinishSessionResult`] (populating `error` on failure).
    pub fn finish_session_structured(&self) -> FinishSessionResult {
        let t0 = Instant::now();
        match self.finish_session() {
            Ok(res) => res,
            Err(err) => FinishSessionResult::err(err.to_string(), t0.elapsed().as_secs_f64() * 1000.0),
        }
    }

    /// Cancels the active session, discarding buffered audio and returning to `Idle`.
    pub fn cancel_session(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.reset_utterance_buffers();
            guard.state = EngineState::Idle;
        }
    }

    /// Responds to Android `ComponentCallbacks2.onTrimMemory(level)`.
    ///
    /// - `level >= 15` (`TRIM_MEMORY_RUNNING_CRITICAL`, `TRIM_MEMORY_UI_HIDDEN` >= 20,
    ///   `TRIM_MEMORY_COMPLETE` = 80): drops `haas_engine` (`None`) and clears/shrinks
    ///   the PCM buffer to free ~200 MB RAM while preserving `model_path` for lazy reload.
    /// - `level >= 5` (`TRIM_MEMORY_RUNNING_MODERATE` / `TRIM_MEMORY_RUNNING_LOW`):
    ///   shrinks PCM buffer capacity when idle.
    pub fn trim_memory(&self, level: i32) {
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };

        if level >= TRIM_LEVEL_DROP_MODEL {
            guard.haas_engine = None;
            guard.reset_utterance_buffers();
            guard.pcm_buffer.shrink_to_fit();
            guard.state = EngineState::Idle;
        } else if level >= TRIM_LEVEL_SHRINK_BUFFERS && guard.state == EngineState::Idle {
            guard.pcm_buffer.clear();
            guard.pcm_buffer.shrink_to_fit();
        }
    }

    /// Replaces the user lexicon entries and recompiles the `ohv-format-fast` Aho-Corasick pipeline.
    pub fn update_lexicon(&self, entries: Vec<LexiconEntry>) -> Result<usize, MobileFfiError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| MobileFfiError::Internal("engine mutex poisoned".to_owned()))?;
        let count = entries.len();
        guard.lexicon_entries = entries;
        guard.rebuild_formatter();
        Ok(count)
    }

    /// Replaces the user lexicon from a JSON array of [`LexiconEntry`] (`{reading, surface}`).
    /// Also accepts legacy `{canonical, replace_from}` arrays for backward compatibility.
    pub fn update_lexicon_json(&self, lexicon_json: &str) -> Result<usize, MobileFfiError> {
        let entries: Vec<LexiconEntry> =
            if let Ok(parsed) = serde_json::from_str::<Vec<LexiconEntry>>(lexicon_json) {
                parsed
            } else {
                let legacy: Vec<LegacyLexiconTerm> = serde_json::from_str(lexicon_json)
                    .map_err(|err| MobileFfiError::InvalidJson(err.to_string()))?;
                let mut converted = Vec::new();
                for term in legacy {
                    for reading in term.replace_from {
                        if !reading.is_empty() {
                            converted.push(LexiconEntry {
                                reading,
                                surface: term.canonical.clone(),
                            });
                        }
                    }
                }
                converted
            };
        self.update_lexicon(entries)
    }

    /// Updates runtime configuration (VAD thresholds, formatting profile, Tier-0 flags, model path).
    pub fn update_config(&self, config: MobileConfig) -> Result<(), MobileFfiError> {
        config.validate()?;
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| MobileFfiError::Internal("engine mutex poisoned".to_owned()))?;
        if let Some(ref p) = config.model_path {
            if !p.trim().is_empty() {
                guard.model_path = Some(PathBuf::from(p));
            }
        }
        guard.config = config;
        guard.rebuild_formatter();
        Ok(())
    }

    /// Updates runtime configuration from a JSON string.
    pub fn update_config_json(&self, config_json: &str) -> Result<(), MobileFfiError> {
        let config: MobileConfig = serde_json::from_str(config_json)
            .map_err(|err| MobileFfiError::InvalidJson(err.to_string()))?;
        self.update_config(config)
    }

    /// Formats raw transcript text through the active `FormattingPipeline` + user lexicon.
    pub fn format_text(&self, raw_text: &str) -> Result<String, MobileFfiError> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| MobileFfiError::Internal("engine mutex poisoned".to_owned()))?;
        Ok(guard.format_transcript(raw_text))
    }

    /// Returns the number of currently buffered PCM samples.
    pub fn buffered_samples(&self) -> usize {
        self.inner
            .lock()
            .map(|g| g.pcm_buffer.len())
            .unwrap_or(0)
    }

    /// Returns the stored model path (retained across `trim_memory` for lazy reload).
    pub fn model_path(&self) -> Option<PathBuf> {
        self.inner.lock().ok().and_then(|g| g.model_path.clone())
    }

    /// Returns the canonical Material 3 Expressive design token JSON string.
    pub fn m3e_tokens_json() -> &'static str {
        M3E_TOKENS_JSON
    }
}

fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    for &s in samples {
        if s.is_finite() {
            let v = f64::from(s);
            sum_sq += v * v;
        }
    }
    (sum_sq / (samples.len() as f64)).sqrt() as f32
}

// ============================================================================
// Thread-Safe Opaque Handle Registry (C-ABI & JNI Safety Boundary)
// ============================================================================

pub(crate) struct HandleRegistry {
    next_id: AtomicU64,
    engines: RwLock<HashMap<u64, Arc<MobileVoiceEngine>>>,
}

impl HandleRegistry {
    pub(crate) fn global() -> &'static Self {
        static REGISTRY: OnceLock<HandleRegistry> = OnceLock::new();
        REGISTRY.get_or_init(|| HandleRegistry {
            next_id: AtomicU64::new(1),
            engines: RwLock::new(HashMap::new()),
        })
    }

    pub(crate) fn insert(&self, engine: MobileVoiceEngine) -> Result<u64, MobileFfiError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        if id == 0 {
            return Err(MobileFfiError::Internal(
                "handle registry exhausted".to_owned(),
            ));
        }
        let mut map = self
            .engines
            .write()
            .map_err(|_| MobileFfiError::Internal("handle registry lock poisoned".to_owned()))?;
        map.insert(id, Arc::new(engine));
        Ok(id)
    }

    pub(crate) fn get(&self, id: u64) -> Result<Arc<MobileVoiceEngine>, MobileFfiError> {
        if id == 0 {
            return Err(MobileFfiError::InvalidHandle(id));
        }
        let map = self
            .engines
            .read()
            .map_err(|_| MobileFfiError::Internal("handle registry lock poisoned".to_owned()))?;
        map.get(&id)
            .cloned()
            .ok_or(MobileFfiError::InvalidHandle(id))
    }

    pub(crate) fn remove(&self, id: u64) -> Result<(), MobileFfiError> {
        if id == 0 {
            return Err(MobileFfiError::InvalidHandle(id));
        }
        let mut map = self
            .engines
            .write()
            .map_err(|_| MobileFfiError::Internal("handle registry lock poisoned".to_owned()))?;
        map.remove(&id)
            .map(|_| ())
            .ok_or(MobileFfiError::InvalidHandle(id))
    }
}

// ============================================================================
// C-ABI Exports (Android NDK / Swift / C++ callers)
// ============================================================================

#[cfg(feature = "c-abi")]
mod c_abi {
    use super::*;

    fn cstr_to_str<'a>(ptr: *const c_char) -> Result<&'a str, MobileFfiError> {
        if ptr.is_null() {
            return Err(MobileFfiError::InvalidArgument(
                "null string pointer".to_owned(),
            ));
        }
        // SAFETY: Caller guarantees `ptr` is a valid NUL-terminated C string.
        unsafe { CStr::from_ptr(ptr) }
            .to_str()
            .map_err(|err| MobileFfiError::InvalidUtf8(err.to_string()))
    }

    fn into_c_string(value: &str) -> *mut c_char {
        let sanitized = if value.contains('\0') {
            value.replace('\0', "")
        } else {
            value.to_owned()
        };
        match CString::new(sanitized) {
            Ok(cs) => cs.into_raw(),
            Err(_) => std::ptr::null_mut(),
        }
    }

    /// Creates a new `MobileVoiceEngine` from a JSON [`MobileConfig`] (or NULL for defaults).
    /// Returns a non-zero opaque handle on success, or `0` on failure.
    #[no_mangle]
    pub extern "C" fn ohv_mobile_create(config_json: *const c_char) -> u64 {
        catch_unwind(AssertUnwindSafe(|| {
            let config = if config_json.is_null() {
                MobileConfig::default()
            } else {
                let Ok(raw) = cstr_to_str(config_json) else {
                    return 0;
                };
                if raw.trim().is_empty() {
                    MobileConfig::default()
                } else {
                    match serde_json::from_str::<MobileConfig>(raw) {
                        Ok(cfg) => cfg,
                        Err(_) => return 0,
                    }
                }
            };

            let Ok(engine) = MobileVoiceEngine::new(config) else {
                return 0;
            };
            HandleRegistry::global().insert(engine).unwrap_or(0)
        }))
        .unwrap_or(0)
    }

    /// Destroys an engine handle. Safe to call with invalid or already-freed handles.
    /// Returns `OhvStatus::Ok` (0) on success or `OhvStatus::InvalidHandle` (1).
    #[no_mangle]
    pub extern "C" fn ohv_mobile_destroy(handle: u64) -> i32 {
        catch_unwind(AssertUnwindSafe(|| {
            match HandleRegistry::global().remove(handle) {
                Ok(()) => OhvStatus::Ok as i32,
                Err(err) => err.status_code() as i32,
            }
        }))
        .unwrap_or(OhvStatus::InternalError as i32)
    }

    /// Loads `Haas-ja-v1.0-Ternary` weights from `model_path` and returns a newly
    /// allocated UTF-8 JSON string (`{ok, error?, loadMs?}`). Free with [`ohv_mobile_free_string`].
    #[no_mangle]
    pub extern "C" fn ohv_mobile_load_model(
        handle: u64,
        model_path: *const c_char,
    ) -> *mut c_char {
        let json = catch_unwind(AssertUnwindSafe(|| {
            let engine = match HandleRegistry::global().get(handle) {
                Ok(e) => e,
                Err(err) => {
                    return serde_json::to_string(&ModelLoadResult::err(err.to_string()))
                        .unwrap_or_default()
                }
            };
            let path = match cstr_to_str(model_path) {
                Ok(p) => p,
                Err(err) => {
                    return serde_json::to_string(&ModelLoadResult::err(err.to_string()))
                        .unwrap_or_default()
                }
            };
            let res = engine.load_model(path);
            serde_json::to_string(&res).unwrap_or_default()
        }))
        .unwrap_or_else(|_| r#"{"ok":false,"error":"internal panic"}"#.to_owned());

        into_c_string(&json)
    }

    /// Starts a Tap-to-Toggle listening session.
    /// Returns `OhvStatus::Ok` (0) on success or a non-zero error code.
    #[no_mangle]
    pub extern "C" fn ohv_mobile_start_session(handle: u64) -> i32 {
        catch_unwind(AssertUnwindSafe(|| {
            let engine = match HandleRegistry::global().get(handle) {
                Ok(e) => e,
                Err(err) => return err.status_code() as i32,
            };
            match engine.start_session() {
                Ok(()) => OhvStatus::Ok as i32,
                Err(err) => err.status_code() as i32,
            }
        }))
        .unwrap_or(OhvStatus::InternalError as i32)
    }

    /// Pushes 16 kHz mono 16-bit PCM samples into the engine and returns a newly
    /// allocated UTF-8 JSON string (`PushAudioResult`). Free with [`ohv_mobile_free_string`].
    #[no_mangle]
    pub extern "C" fn ohv_mobile_push_pcm16(
        handle: u64,
        samples: *const i16,
        len: usize,
    ) -> *mut c_char {
        let json = catch_unwind(AssertUnwindSafe(|| {
            let engine = match HandleRegistry::global().get(handle) {
                Ok(e) => e,
                Err(err) => {
                    return serde_json::to_string(&PushAudioResult::error(
                        EngineState::Error,
                        err.to_string(),
                    ))
                    .unwrap_or_default()
                }
            };
            let slice = if len == 0 {
                &[]
            } else if samples.is_null() {
                return serde_json::to_string(&PushAudioResult::error(
                    EngineState::Error,
                    "null samples pointer with non-zero len",
                ))
                .unwrap_or_default();
            } else {
                // SAFETY: Caller guarantees `samples` points to `len` valid `i16` values.
                unsafe { std::slice::from_raw_parts(samples, len) }
            };

            let res = match engine.push_pcm16(slice) {
                Ok(r) => r,
                Err(err) => PushAudioResult::error(EngineState::Error, err.to_string()),
            };
            serde_json::to_string(&res).unwrap_or_default()
        }))
        .unwrap_or_else(|_| {
            r#"{"state":"error","rms":0.0,"speechActive":false,"vadCommitted":false,"partialText":"","committedText":"","rawText":"","error":"internal panic"}"#
                .to_owned()
        });

        into_c_string(&json)
    }

    /// Finishes the active listening session and returns a newly allocated UTF-8
    /// JSON string (`FinishSessionResult`). Free with [`ohv_mobile_free_string`].
    #[no_mangle]
    pub extern "C" fn ohv_mobile_finish_session(handle: u64) -> *mut c_char {
        let json = catch_unwind(AssertUnwindSafe(|| {
            let engine = match HandleRegistry::global().get(handle) {
                Ok(e) => e,
                Err(err) => {
                    return serde_json::to_string(&FinishSessionResult::err(err.to_string(), 0.0))
                        .unwrap_or_default()
                }
            };
            let res = engine.finish_session_structured();
            serde_json::to_string(&res).unwrap_or_default()
        }))
        .unwrap_or_else(|_| {
            r#"{"committedText":"","rawText":"","elapsedMs":0.0,"error":"internal panic"}"#
                .to_owned()
        });

        into_c_string(&json)
    }

    /// Cancels the active session and discards buffered audio.
    #[no_mangle]
    pub extern "C" fn ohv_mobile_cancel_session(handle: u64) -> i32 {
        catch_unwind(AssertUnwindSafe(|| {
            let engine = match HandleRegistry::global().get(handle) {
                Ok(e) => e,
                Err(err) => return err.status_code() as i32,
            };
            engine.cancel_session();
            OhvStatus::Ok as i32
        }))
        .unwrap_or(OhvStatus::InternalError as i32)
    }

    /// Handles Android `onTrimMemory(level)` pressure notifications.
    #[no_mangle]
    pub extern "C" fn ohv_mobile_trim_memory(handle: u64, level: i32) -> i32 {
        catch_unwind(AssertUnwindSafe(|| {
            let engine = match HandleRegistry::global().get(handle) {
                Ok(e) => e,
                Err(err) => return err.status_code() as i32,
            };
            engine.trim_memory(level);
            OhvStatus::Ok as i32
        }))
        .unwrap_or(OhvStatus::InternalError as i32)
    }

    /// Frees any UTF-8 C string allocated by `ohv_mobile_*` functions. Null pointers are a no-op.
    #[no_mangle]
    pub extern "C" fn ohv_mobile_free_string(ptr: *mut c_char) {
        if !ptr.is_null() {
            // SAFETY: `ptr` was allocated by `CString::into_raw` in this crate.
            unsafe {
                drop(CString::from_raw(ptr));
            }
        }
    }
}

#[cfg(feature = "c-abi")]
pub use c_abi::*;

// ============================================================================
// Optional UniFFI Scaffolding (Kotlin / Swift bindings)
// ============================================================================

#[cfg(feature = "uniffi-bindings")]
uniffi::setup_scaffolding!();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m3e_tokens_json_is_valid_and_has_brand_seed() {
        let parsed: serde_json::Value =
            serde_json::from_str(M3E_TOKENS_JSON).expect("m3e_tokens.json must parse");
        assert_eq!(parsed["brandSeed"], "#BC002D");
        assert_eq!(parsed["color"]["light"]["primary"], "#BC002D");
        assert_eq!(parsed["color"]["semantic"]["dark"]["recording"], "#FF8094");
    }

    #[test]
    fn tap_to_toggle_vad_auto_commit_reports_missing_model_cleanly() {
        let cfg = MobileConfig {
            vad_threshold: 0.015,
            vad_silence_ms: 200,
            ..MobileConfig::default()
        };
        let engine = MobileVoiceEngine::new(cfg).expect("create engine");
        assert_eq!(engine.state(), EngineState::Idle);

        engine.start_session().expect("start session");
        assert_eq!(engine.state(), EngineState::Listening);

        // Loud 100ms chunk (amplitude ~0.12 > 0.015)
        let speech = vec![4000_i16; 1600];
        let r1 = engine.push_pcm16(&speech).expect("push speech");
        assert_eq!(r1.state, EngineState::Listening);
        assert!(r1.speech_active);
        assert!(!r1.vad_committed);
        assert!(r1.rms > 0.1);

        // Silent 200ms chunk triggers VAD end-of-utterance auto-commit.
        // Without a loaded model, it returns a structured error rather than panicking.
        let silence = vec![0_i16; 3200];
        let r2 = engine.push_pcm16(&silence).expect("push silence");
        assert_eq!(r2.state, EngineState::Error);
        assert!(!r2.vad_committed);
        assert!(r2.error.is_some());
    }

    #[test]
    fn finish_session_without_model_returns_model_not_loaded_error() {
        let engine = MobileVoiceEngine::new(MobileConfig::default()).expect("create engine");
        engine.start_session().expect("start session");
        let speech = vec![2000_i16; 1600];
        let _ = engine.push_pcm16(&speech).expect("push");

        let err = engine
            .finish_session()
            .expect_err("must error without model");
        assert_eq!(err, MobileFfiError::ModelNotLoaded);
        assert_eq!(engine.state(), EngineState::Error);
    }

    #[test]
    fn formatting_pipeline_and_lexicon_apply_deterministically() {
        let engine = MobileVoiceEngine::new(MobileConfig::default()).expect("create engine");
        let count = engine
            .update_lexicon_json(
                r#"[
                    {"reading": "おーぷんひのぼいす", "surface": "OpenHinoVoice"},
                    {"reading": "はーす", "surface": "Haas"}
                ]"#,
            )
            .expect("update lexicon");
        assert_eq!(count, 2);

        let formatted = engine
            .format_text("えーっと、おーぷんひのぼいすとＡＢＣを使う")
            .expect("format");
        assert_eq!(formatted, "OpenHinoVoiceとABCを使う");
    }

    #[test]
    fn trim_memory_clears_buffers_and_preserves_model_path() {
        let cfg = MobileConfig {
            model_path: Some("/data/local/tmp/haas.safetensors".to_owned()),
            ..MobileConfig::default()
        };
        let engine = MobileVoiceEngine::new(cfg).expect("create engine");
        engine.trim_memory(15);
        assert!(!engine.is_model_loaded());
        assert_eq!(
            engine.model_path().as_deref(),
            Some(Path::new("/data/local/tmp/haas.safetensors"))
        );
    }

    #[test]
    fn c_abi_handle_lifecycle_and_double_destroy_safety() {
        let handle = ohv_mobile_create(std::ptr::null());
        assert_ne!(handle, 0);
        assert_eq!(ohv_mobile_start_session(handle), OhvStatus::Ok as i32);
        assert_eq!(ohv_mobile_cancel_session(handle), OhvStatus::Ok as i32);
        assert_eq!(ohv_mobile_trim_memory(handle, 15), OhvStatus::Ok as i32);
        assert_eq!(ohv_mobile_destroy(handle), OhvStatus::Ok as i32);
        assert_eq!(ohv_mobile_destroy(handle), OhvStatus::InvalidHandle as i32);
        assert_eq!(ohv_mobile_start_session(handle), OhvStatus::InvalidHandle as i32);
    }
}
