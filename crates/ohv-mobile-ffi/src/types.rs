//! Public types, constants, configuration, and structured errors for `ohv-mobile-ffi`.

use ohv_format_fast::{FormatProfile, Tier0Config};
use ohv_haas_ternary::HaasConfig;
use serde::{Deserialize, Serialize};

/// Canonical Material 3 Expressive (M3E) design tokens shared by Windows GPUI
/// and Android Jetpack Compose M3E.
pub const M3E_TOKENS_JSON: &str = include_str!("../tokens/m3e_tokens.json");

/// Expected audio sample rate for `Haas-ja-v1.0-Ternary` (16 kHz mono PCM).
pub const DEFAULT_SAMPLE_RATE_HZ: u32 = 16_000;

/// Default RMS threshold for energy-based VAD speech detection (Desktop `min_speech_rms` equivalent).
pub const DEFAULT_VAD_THRESHOLD: f32 = 0.005;

/// Default adaptive speech-to-noise ratio (Desktop `HybridVadGate::speech_ratio` equivalent).
pub const DEFAULT_VAD_SPEECH_RATIO: f32 = 1.8;

/// Default pre-roll buffer in milliseconds kept before speech onset (Desktop `preroll_ms` equivalent).
pub const DEFAULT_VAD_PREROLL_MS: u32 = 240;

/// Default trailing silence duration (ms) after speech before VAD auto-commits.
pub const DEFAULT_VAD_SILENCE_MS: u32 = 900;

/// Default max recording duration in seconds (Desktop default: 5 minutes).
pub const DEFAULT_MAX_RECORDING_SECONDS: u32 = 300;

/// Hard upper bound for buffered utterance length (60 minutes at 16 kHz) to bound mobile RSS.
pub const MAX_UTTERANCE_SAMPLES: usize = DEFAULT_SAMPLE_RATE_HZ as usize * 3_600;

/// Android `ComponentCallbacks2.TRIM_MEMORY_RUNNING_MODERATE` threshold.
pub const TRIM_LEVEL_SHRINK_BUFFERS: i32 = 5;

/// Android `ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL` threshold.
pub const TRIM_LEVEL_DROP_MODEL: i32 = 15;

#[cfg(any(feature = "c-abi", target_os = "android", test))]
pub(crate) const FALLBACK_MODEL_LOAD_ERR_JSON: &str =
    r#"{"ok":false,"error":"failed to serialize model load result"}"#;

#[cfg(any(feature = "c-abi", target_os = "android", test))]
pub(crate) const FALLBACK_PUSH_AUDIO_ERR_JSON: &str = r#"{"state":"error","rms":0.0,"speechActive":false,"vadCommitted":false,"partialText":"","committedText":"","rawText":"","error":"failed to serialize push audio result"}"#;

#[cfg(any(feature = "c-abi", target_os = "android", test))]
pub(crate) const FALLBACK_FINISH_SESSION_ERR_JSON: &str = r#"{"committedText":"","rawText":"","elapsedMs":0.0,"error":"failed to serialize finish session result"}"#;

#[cfg(any(feature = "c-abi", target_os = "android", test))]
pub(crate) fn serialize_json_or_fallback<T: Serialize>(value: &T, fallback: &str) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| fallback.to_owned())
}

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
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EngineState {
    #[default]
    Idle = 0,
    Listening = 1,
    Processing = 2,
    Error = 3,
}

impl EngineState {
    #[inline]
    pub(crate) fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub(crate) fn from_u8(raw: u8) -> Self {
        match raw {
            0 => Self::Idle,
            1 => Self::Listening,
            2 => Self::Processing,
            _ => Self::Error,
        }
    }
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
                write!(
                    f,
                    "utterance buffer exceeded limit of {max_samples} samples"
                )
            }
            Self::ModelNotLoaded => {
                write!(
                    f,
                    "no ASR model loaded; call load_model before transcribing"
                )
            }
            Self::ModelLoadFailed(msg) => write!(f, "failed to load ASR model: {msg}"),
            Self::TranscribeFailed(msg) => write!(f, "ASR transcription failed: {msg}"),
            Self::Internal(msg) => write!(f, "internal engine error: {msg}"),
        }
    }
}

impl std::error::Error for MobileFfiError {}

/// Runtime configuration passed when creating or updating a [`crate::MobileVoiceEngine`].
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
    #[serde(
        default = "default_num_threads",
        alias = "num_threads",
        alias = "threads"
    )]
    pub num_threads: usize,
    /// Maximum scratchpad bucket duration in seconds (default: 30).
    #[serde(default = "default_max_bucket_seconds", alias = "max_bucket_seconds")]
    pub max_bucket_seconds: usize,
    /// Energy/VAD RMS noise-gate floor (Desktop `min_speech_rms`, default: 0.005).
    #[serde(default = "default_vad_threshold", alias = "vad_threshold")]
    pub vad_threshold: f32,
    /// Adaptive speech-to-noise ratio (Desktop `speech_ratio`, default: 1.8).
    #[serde(default = "default_vad_speech_ratio", alias = "vad_speech_ratio")]
    pub vad_speech_ratio: f32,
    /// Pre-roll audio buffer in milliseconds before speech onset (Desktop `preroll_ms`, default: 240).
    #[serde(default = "default_vad_preroll_ms", alias = "vad_preroll_ms")]
    pub vad_preroll_ms: u32,
    /// Trailing silence duration in milliseconds after speech before VAD auto-commits (default: 900).
    #[serde(default = "default_vad_silence_ms", alias = "vad_silence_ms")]
    pub vad_silence_ms: u32,
    /// Maximum recording duration in seconds before clean auto-commit (default: 300 = 5 min).
    #[serde(
        default = "default_max_recording_seconds",
        alias = "max_recording_seconds"
    )]
    pub max_recording_seconds: u32,
    /// Enable streaming partial transcription preview during recording (Desktop `partial_caption`).
    #[serde(default = "default_true", alias = "enable_partial_caption")]
    pub enable_partial_caption: bool,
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

fn default_vad_speech_ratio() -> f32 {
    DEFAULT_VAD_SPEECH_RATIO
}

fn default_vad_preroll_ms() -> u32 {
    DEFAULT_VAD_PREROLL_MS
}

fn default_vad_silence_ms() -> u32 {
    DEFAULT_VAD_SILENCE_MS
}

fn default_max_recording_seconds() -> u32 {
    DEFAULT_MAX_RECORDING_SECONDS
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
            vad_speech_ratio: DEFAULT_VAD_SPEECH_RATIO,
            vad_preroll_ms: DEFAULT_VAD_PREROLL_MS,
            vad_silence_ms: DEFAULT_VAD_SILENCE_MS,
            max_recording_seconds: DEFAULT_MAX_RECORDING_SECONDS,
            enable_partial_caption: true,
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
    pub(crate) fn validate(&self) -> Result<(), MobileFfiError> {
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

    pub(crate) fn tier0_config(&self) -> Tier0Config {
        Tier0Config {
            strip_fillers: self.strip_fillers,
            normalize_fullwidth_ascii: self.normalize_fullwidth_ascii,
            trim_chat_trailing_period: self.trim_chat_trailing_period,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn haas_config(&self) -> HaasConfig {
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
pub(crate) struct LegacyLexiconTerm {
    pub(crate) canonical: String,
    #[serde(default)]
    pub(crate) replace_from: Vec<String>,
}

/// Result returned by [`crate::MobileVoiceEngine::load_model`].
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

/// Result returned by [`crate::MobileVoiceEngine::push_pcm16`].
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
    #[serde(default)]
    pub elapsed_ms: f64,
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
            elapsed_ms: 0.0,
            error: Some(message.into()),
        }
    }
}

/// Result returned by [`crate::MobileVoiceEngine::finish_session`].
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
