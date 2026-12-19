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
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Instant;

pub use ohv_haas_ternary::TranscriptMode;
use ohv_haas_ternary::{HaasConfig, HaasStreamingSession, HaasTernaryEngine, SpeakerVoiceprint};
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
    fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    fn from_u8(raw: u8) -> Self {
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

/// Initial pre-allocated capacity for the 16 kHz utterance PCM buffer (4 seconds).
const INITIAL_PCM_BUFFER_CAP: usize = DEFAULT_SAMPLE_RATE_HZ as usize * 4;

/// Upper bound on recycled scratch buffer capacity (16 seconds @ 16 kHz = 1 MB)
/// so mobile RSS does not stay permanently elevated after long utterances.
const MAX_RETAINED_SCRATCH_CAP: usize = DEFAULT_SAMPLE_RATE_HZ as usize * 16;

/// Zero-allocation streaming linear downsampler/resampler to 16 kHz mono `f32`.
struct LinearDownsampler16k {
    ratio: f64,
    phase: f64,
    last_sample: f32,
}

impl LinearDownsampler16k {
    fn new(input_rate_hz: u32) -> Self {
        let safe_rate = if input_rate_hz == 0 {
            DEFAULT_SAMPLE_RATE_HZ
        } else {
            input_rate_hz.max(1_000)
        };
        Self {
            ratio: safe_rate as f64 / DEFAULT_SAMPLE_RATE_HZ as f64,
            phase: 0.0,
            last_sample: 0.0,
        }
    }

    fn reset(&mut self) {
        self.phase = 0.0;
        self.last_sample = 0.0;
    }

    #[inline]
    fn is_passthrough(&self) -> bool {
        (self.ratio - 1.0).abs() < 1e-6
    }

    fn estimate_output_len(&self, input_len: usize) -> usize {
        if input_len == 0 {
            return 0;
        }
        if self.is_passthrough() {
            input_len
        } else {
            ((input_len as f64) / self.ratio).ceil() as usize + 1
        }
    }

    fn push_i16(&mut self, pcm16: &[i16], out: &mut Vec<f32>) {
        if pcm16.is_empty() {
            return;
        }
        if self.is_passthrough() {
            out.reserve(pcm16.len());
            for &s in pcm16 {
                out.push(s as f32 / 32768.0);
            }
            if let Some(&last) = pcm16.last() {
                self.last_sample = last as f32 / 32768.0;
            }
            return;
        }

        let len = pcm16.len();
        out.reserve(self.estimate_output_len(len));
        while (self.phase as usize) < len {
            let idx = self.phase as usize;
            let frac = (self.phase - idx as f64) as f32;
            let s0 = if idx == 0 {
                self.last_sample
            } else {
                pcm16[idx - 1] as f32 / 32768.0
            };
            let s1 = pcm16[idx] as f32 / 32768.0;
            let interp = s0 + (s1 - s0) * frac;
            out.push(if interp.is_finite() { interp } else { 0.0 });
            self.phase += self.ratio;
        }
        self.phase -= len as f64;
        self.last_sample = pcm16[len - 1] as f32 / 32768.0;
    }
}

/// Minimum 16 kHz samples buffered before emitting the first live streaming partial (0.4 s).
const STREAMING_MIN_SAMPLES: usize = 6_400;
/// Minimum new 16 kHz samples between incremental streaming partial ticks (300 ms).
const STREAMING_PARTIAL_STEP_SAMPLES: usize = 4_800;
/// Minimum RMS floor for triggering live partial preview even when strict VAD threshold isn't crossed yet.
const STREAMING_PARTIAL_RMS_FLOOR: f32 = 0.0025;

struct AudioState {
    config: MobileConfig,
    model_path: Option<PathBuf>,
    pcm_buffer: Vec<f32>,
    /// Persistent scratch buffer swapped with `pcm_buffer` on commit to avoid
    /// dropping and reallocating capacity on every utterance.
    scratch_pcm: Vec<f32>,
    downsampler: LinearDownsampler16k,
    speech_detected: bool,
    silence_samples: usize,
    last_partial_samples: usize,
    /// Adaptive ambient noise floor (Desktop `HybridVadGate` parity).
    noise_floor: f32,
}

impl AudioState {
    fn reset_utterance_buffers(&mut self) {
        self.pcm_buffer.clear();
        self.downsampler.reset();
        self.speech_detected = false;
        self.silence_samples = 0;
        self.last_partial_samples = 0;
        self.noise_floor = 0.004;
    }

    fn take_pcm_with_scratch(&mut self) -> Vec<f32> {
        let mut out = Vec::new();
        std::mem::swap(&mut out, &mut self.pcm_buffer);
        std::mem::swap(&mut self.pcm_buffer, &mut self.scratch_pcm);
        self.pcm_buffer.clear();
        self.downsampler.reset();
        self.speech_detected = false;
        self.silence_samples = 0;
        self.last_partial_samples = 0;
        self.noise_floor = 0.004;
        out
    }

    fn recycle_scratch(&mut self, mut buf: Vec<f32>) {
        buf.clear();
        if buf.capacity() > MAX_RETAINED_SCRATCH_CAP {
            buf.shrink_to(INITIAL_PCM_BUFFER_CAP);
        }
        if buf.capacity() > self.scratch_pcm.capacity() {
            self.scratch_pcm = buf;
        }
    }
}

struct FormatterState {
    lexicon_entries: Vec<LexiconEntry>,
    lexicon: FastLexicon,
    pipeline: FormattingPipeline,
    enable_fast_format: bool,
    format_profile: FormatProfile,
}

impl FormatterState {
    fn new(config: &MobileConfig) -> Self {
        Self {
            lexicon_entries: Vec::new(),
            lexicon: FastLexicon::empty(),
            pipeline: FormattingPipeline::new(FastLexicon::empty(), config.tier0_config()),
            enable_fast_format: config.enable_fast_format,
            format_profile: config.format_profile,
        }
    }

    fn rebuild(&mut self, tier0: Tier0Config) {
        self.lexicon = FastLexicon::compile(&self.lexicon_entries);
        let pipeline_lexicon = FastLexicon::compile(&self.lexicon_entries);
        self.pipeline = FormattingPipeline::new(pipeline_lexicon, tier0);
    }

    fn format_transcript(&self, raw_text: &str) -> String {
        if self.enable_fast_format {
            self.pipeline.format(raw_text, self.format_profile).text
        } else {
            self.lexicon.apply(raw_text)
        }
    }
}

/// Thread-safe mobile voice engine façade.
///
/// Designed to be shared safely across the Android `AudioRecord` capture thread
/// (`push_pcm16`) and the IME UI / coroutine dispatcher (`start_session`,
/// `finish_session`, `cancel_session`, `load_model`, `trim_memory`).
///
/// Lock hierarchy: `audio`, `asr`, and `formatter` are never held nested inside
/// each other, and `state` / `model_loaded` are lock-free atomics so UI polling
/// and `cancel_session()` never block on ASR inference or model loading.
struct AsrState {
    engine: Option<HaasTernaryEngine>,
    streaming: HaasStreamingSession,
    transcript_mode: TranscriptMode,
    speaker_voiceprint: Option<SpeakerVoiceprint>,
}

fn clone_voiceprint(vp: &SpeakerVoiceprint) -> Option<SpeakerVoiceprint> {
    SpeakerVoiceprint::from_slice(vp.as_slice()).ok()
}

fn effective_transcript_mode(
    engine: &HaasTernaryEngine,
    requested: TranscriptMode,
) -> TranscriptMode {
    if requested == TranscriptMode::Intended && !engine.supports_intended_mode() {
        TranscriptMode::Verbatim
    } else {
        requested
    }
}

fn apply_asr_settings(
    engine: &mut HaasTernaryEngine,
    streaming: &mut HaasStreamingSession,
    requested_mode: TranscriptMode,
    voiceprint: Option<&SpeakerVoiceprint>,
) {
    let effective_mode = effective_transcript_mode(engine, requested_mode);
    let _ = engine.set_mode(effective_mode);
    streaming.set_mode(effective_mode);
    if let Some(vp) = voiceprint {
        if engine.supports_speaker_conditioning() {
            let _ = engine.set_speaker_voiceprint(clone_voiceprint(vp));
        }
    }
}

pub struct MobileVoiceEngine {
    state: AtomicU8,
    model_loaded: AtomicBool,
    audio: Mutex<AudioState>,
    asr: Mutex<AsrState>,
    formatter: RwLock<FormatterState>,
}

impl std::fmt::Debug for MobileVoiceEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut ds = f.debug_struct("MobileVoiceEngine");
        ds.field("state", &self.state())
            .field("model_loaded", &self.model_loaded.load(Ordering::Acquire));
        if let Ok(audio) = self.audio.try_lock() {
            ds.field("model_path", &audio.model_path)
                .field("buffered_samples", &audio.pcm_buffer.len());
        }
        if let Ok(fmt) = self.formatter.try_read() {
            ds.field("lexicon_entries", &fmt.lexicon_entries.len());
        }
        ds.finish()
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
        let downsampler = LinearDownsampler16k::new(config.sample_rate_hz);
        let formatter = FormatterState::new(&config);

        Ok(Self {
            state: AtomicU8::new(EngineState::Idle.as_u8()),
            model_loaded: AtomicBool::new(false),
            audio: Mutex::new(AudioState {
                config,
                model_path,
                pcm_buffer: Vec::with_capacity(INITIAL_PCM_BUFFER_CAP),
                scratch_pcm: Vec::with_capacity(INITIAL_PCM_BUFFER_CAP),
                downsampler,
                speech_detected: false,
                silence_samples: 0,
                last_partial_samples: 0,
                noise_floor: 0.004,
            }),
            asr: Mutex::new(AsrState {
                engine: None,
                streaming: HaasStreamingSession::new(),
                transcript_mode: TranscriptMode::Verbatim,
                speaker_voiceprint: None,
            }),
            formatter: RwLock::new(formatter),
        })
    }

    #[inline]
    fn set_state(&self, next: EngineState) {
        self.state.store(next.as_u8(), Ordering::Release);
    }

    fn reset_streaming_session(&self) {
        if let Ok(mut asr_guard) = self.asr.lock() {
            asr_guard.streaming.reset();
        }
    }

    fn ensure_model_loaded(&self, model_path: Option<&Path>) -> Result<(), MobileFfiError> {
        if self.model_loaded.load(Ordering::Acquire) {
            return Ok(());
        }
        let Some(path) = model_path else {
            return Err(MobileFfiError::ModelNotLoaded);
        };
        let mut engine = HaasTernaryEngine::load(path)
            .map_err(|e| MobileFfiError::ModelLoadFailed(e.to_string()))?;
        let mut asr_guard = self
            .asr
            .lock()
            .map_err(|_| MobileFfiError::Internal("ASR mutex poisoned".to_owned()))?;
        asr_guard.streaming.reset();
        let mode = asr_guard.transcript_mode;
        let vp = asr_guard
            .speaker_voiceprint
            .as_ref()
            .and_then(clone_voiceprint);
        apply_asr_settings(&mut engine, &mut asr_guard.streaming, mode, vp.as_ref());
        asr_guard.engine = Some(engine);
        self.model_loaded.store(true, Ordering::Release);
        Ok(())
    }

    fn update_streaming_partial(&self, full_pcm: &[f32]) -> Option<String> {
        if !self.model_loaded.load(Ordering::Acquire) || full_pcm.len() < STREAMING_MIN_SAMPLES {
            return None;
        }
        let mut asr_guard = self.asr.lock().ok()?;
        let AsrState {
            ref engine,
            ref mut streaming,
            transcript_mode,
            ..
        } = *asr_guard;
        let engine = engine.as_ref()?;
        let effective_mode = effective_transcript_mode(engine, transcript_mode);
        streaming.set_mode(effective_mode);
        let partial = streaming.update_partial(engine, full_pcm).ok()?;
        let trimmed = partial.text.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        }
    }

    fn transcribe_and_format(
        &self,
        pcm: &[f32],
        model_path: Option<&Path>,
    ) -> Result<(String, String), MobileFfiError> {
        if pcm.is_empty() {
            self.reset_streaming_session();
            return Ok((String::new(), String::new()));
        }
        self.ensure_model_loaded(model_path)?;
        let raw_text = {
            let mut asr_guard = self
                .asr
                .lock()
                .map_err(|_| MobileFfiError::Internal("ASR mutex poisoned".to_owned()))?;
            let AsrState {
                ref engine,
                ref mut streaming,
                transcript_mode,
                ..
            } = *asr_guard;
            let engine = engine.as_ref().ok_or(MobileFfiError::ModelNotLoaded)?;
            let effective_mode = effective_transcript_mode(engine, transcript_mode);
            streaming.set_mode(effective_mode);
            let res = streaming
                .finalize(engine, pcm)
                .map_err(|e| MobileFfiError::TranscribeFailed(e.to_string()));
            streaming.reset();
            res?.text
        };
        let committed_text = self.format_text(&raw_text)?;
        Ok((raw_text, committed_text))
    }

    /// Returns the active transcript mode (`Verbatim` by default).
    pub fn transcript_mode(&self) -> TranscriptMode {
        self.asr
            .lock()
            .map(|g| g.transcript_mode)
            .unwrap_or(TranscriptMode::Verbatim)
    }

    /// Sets the active transcript mode (`Verbatim` or `Intended`).
    ///
    /// If a model is loaded and does not carry `mode_tags.prednet_term`, requesting
    /// `TranscriptMode::Intended` returns `Err(MobileFfiError::InvalidArgument(_))`
    /// without mutating the active mode.
    pub fn set_transcript_mode(&self, mode: TranscriptMode) -> Result<(), MobileFfiError> {
        let mut asr_guard = self
            .asr
            .lock()
            .map_err(|_| MobileFfiError::Internal("ASR mutex poisoned".to_owned()))?;
        if let Some(ref mut engine) = asr_guard.engine {
            engine
                .set_mode(mode)
                .map_err(|e| MobileFfiError::InvalidArgument(e.to_string()))?;
        }
        asr_guard.transcript_mode = mode;
        asr_guard.streaming.set_mode(mode);
        Ok(())
    }

    /// Returns `true` if a model is loaded and supports `TranscriptMode::Intended`.
    pub fn supports_intended_mode(&self) -> bool {
        self.asr
            .lock()
            .ok()
            .and_then(|g| {
                g.engine
                    .as_ref()
                    .map(HaasTernaryEngine::supports_intended_mode)
            })
            .unwrap_or(false)
    }

    /// Configures or clears the optional 192-d FiLM speaker voiceprint for focus mode.
    pub fn set_speaker_voiceprint(&self, vp: Option<Vec<f32>>) -> Result<(), MobileFfiError> {
        let validated = match vp {
            Some(values) => Some(
                SpeakerVoiceprint::from_slice(&values)
                    .map_err(|e| MobileFfiError::InvalidArgument(e.to_string()))?,
            ),
            None => None,
        };
        let mut asr_guard = self
            .asr
            .lock()
            .map_err(|_| MobileFfiError::Internal("ASR mutex poisoned".to_owned()))?;
        if let Some(ref mut engine) = asr_guard.engine {
            if validated.is_some() && !engine.supports_speaker_conditioning() {
                return Err(MobileFfiError::InvalidArgument(
                    "loaded model does not support speaker conditioning".to_owned(),
                ));
            }
            let engine_vp = validated.as_ref().and_then(clone_voiceprint);
            engine
                .set_speaker_voiceprint(engine_vp)
                .map_err(|e| MobileFfiError::InvalidArgument(e.to_string()))?;
        }
        asr_guard.speaker_voiceprint = validated;
        Ok(())
    }

    /// Returns the current state of the Tap-to-Toggle state machine.
    pub fn state(&self) -> EngineState {
        EngineState::from_u8(self.state.load(Ordering::Acquire))
    }

    /// Returns a snapshot of the active [`MobileConfig`].
    pub fn config(&self) -> Result<MobileConfig, MobileFfiError> {
        let guard = self
            .audio
            .lock()
            .map_err(|_| MobileFfiError::Internal("audio mutex poisoned".to_owned()))?;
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
            Ok(mut engine) => {
                let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
                {
                    let Ok(mut asr_guard) = self.asr.lock() else {
                        return ModelLoadResult::err("ASR mutex poisoned");
                    };
                    asr_guard.streaming.reset();
                    let mode = asr_guard.transcript_mode;
                    let vp = asr_guard
                        .speaker_voiceprint
                        .as_ref()
                        .and_then(clone_voiceprint);
                    apply_asr_settings(&mut engine, &mut asr_guard.streaming, mode, vp.as_ref());
                    asr_guard.engine = Some(engine);
                    self.model_loaded.store(true, Ordering::Release);
                }
                {
                    let Ok(mut audio_guard) = self.audio.lock() else {
                        return ModelLoadResult::err("audio mutex poisoned");
                    };
                    audio_guard.model_path = Some(path_buf.clone());
                    audio_guard.config.model_path = Some(path_buf.to_string_lossy().into_owned());
                }
                let _ = self.state.compare_exchange(
                    EngineState::Error.as_u8(),
                    EngineState::Idle.as_u8(),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                ModelLoadResult::ok(load_ms)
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
        self.model_loaded.load(Ordering::Acquire)
    }

    /// Starts a Tap-to-Toggle listening session.
    ///
    /// If the model was previously unloaded by `trim_memory(level >= 15)` while
    /// retaining `model_path`, this lazily reloads the weights before listening
    /// without holding the audio buffer lock.
    pub fn start_session(&self) -> Result<(), MobileFfiError> {
        let model_path = {
            let guard = self
                .audio
                .lock()
                .map_err(|_| MobileFfiError::Internal("audio mutex poisoned".to_owned()))?;
            guard.model_path.clone()
        };

        if !self.model_loaded.load(Ordering::Acquire) && model_path.is_some() {
            if let Err(err) = self.ensure_model_loaded(model_path.as_deref()) {
                self.set_state(EngineState::Error);
                return Err(err);
            }
        }

        self.reset_streaming_session();
        let mut guard = self
            .audio
            .lock()
            .map_err(|_| MobileFfiError::Internal("audio mutex poisoned".to_owned()))?;
        guard.reset_utterance_buffers();
        self.set_state(EngineState::Listening);
        Ok(())
    }

    /// Feeds mono 16-bit PCM samples into the Tap-to-Toggle + energy/VAD
    /// auto-commit state machine (linearly downsampling to 16 kHz when
    /// `config.sample_rate_hz != 16_000`).
    ///
    /// Samples are normalized via `s as f32 / 32768.0`. When speech has been
    /// detected and trailing silence reaches `vad_silence_ms`, the engine
    /// releases the audio lock and transcribes via `HaasTernaryEngine` +
    /// `FormattingPipeline`, setting `vad_committed = true`.
    pub fn push_pcm16(&self, pcm16: &[i16]) -> Result<PushAudioResult, MobileFfiError> {
        let cur_state = self.state();
        if cur_state != EngineState::Listening {
            return Ok(PushAudioResult {
                state: cur_state,
                rms: 0.0,
                speech_active: false,
                vad_committed: false,
                partial_text: String::new(),
                committed_text: String::new(),
                raw_text: String::new(),
                elapsed_ms: 0.0,
                error: None,
            });
        }

        let (commit_pcm, rms, model_path) = {
            let mut guard = self
                .audio
                .lock()
                .map_err(|_| MobileFfiError::Internal("audio mutex poisoned".to_owned()))?;

            let live_state = self.state();
            if live_state != EngineState::Listening {
                return Ok(PushAudioResult {
                    state: live_state,
                    rms: 0.0,
                    speech_active: false,
                    vad_committed: false,
                    partial_text: String::new(),
                    committed_text: String::new(),
                    raw_text: String::new(),
                    elapsed_ms: 0.0,
                    error: None,
                });
            }

            let est_out = guard.downsampler.estimate_output_len(pcm16.len());
            if guard.pcm_buffer.len().saturating_add(est_out) > MAX_UTTERANCE_SAMPLES {
                self.set_state(EngineState::Error);
                return Err(MobileFfiError::BufferLimitExceeded {
                    max_samples: MAX_UTTERANCE_SAMPLES,
                });
            }

            let start_idx = guard.pcm_buffer.len();
            let AudioState {
                ref mut downsampler,
                ref mut pcm_buffer,
                ..
            } = *guard;
            downsampler.push_i16(pcm16, pcm_buffer);

            let added_samples = guard.pcm_buffer.len() - start_idx;
            let frame_slice = &guard.pcm_buffer[start_idx..];
            let rms = compute_rms(frame_slice);
            let peak = frame_slice.iter().fold(0.0f32, |acc, &s| acc.max(s.abs()));
            let crest = peak / (rms + 1e-6);

            let min_gate = guard.config.vad_threshold.max(0.0005);
            let speech_ratio = guard.config.vad_speech_ratio.clamp(1.05, 6.0);
            let adaptive_threshold = (guard.noise_floor * speech_ratio).max(min_gate);
            let is_impulse = !guard.speech_detected && crest > 8.0 && rms < min_gate * 3.0;
            let is_loud = added_samples > 0 && !is_impulse && rms >= adaptive_threshold;

            if is_loud {
                guard.speech_detected = true;
                guard.silence_samples = 0;
            } else {
                // Slowly adapt ambient noise floor during non-speech frames.
                if added_samples > 0 && rms > 0.0 {
                    guard.noise_floor = (guard.noise_floor * 0.94 + rms * 0.06).clamp(0.0005, 0.05);
                }
                if guard.speech_detected {
                    guard.silence_samples = guard.silence_samples.saturating_add(added_samples);
                } else {
                    // Trim pre-speech buffer to configured preroll window so leading
                    // ambient silence isn't fed to ASR.
                    let preroll_samples = ((DEFAULT_SAMPLE_RATE_HZ as usize)
                        .saturating_mul(guard.config.vad_preroll_ms.min(2000) as usize))
                        / 1000;
                    let keep = preroll_samples.max(STREAMING_PARTIAL_STEP_SAMPLES);
                    if guard.pcm_buffer.len() > keep {
                        let drop_count = guard.pcm_buffer.len() - keep;
                        guard.pcm_buffer.drain(..drop_count);
                    }
                }
            }

            let close_samples = ((DEFAULT_SAMPLE_RATE_HZ as usize)
                .saturating_mul(guard.config.vad_silence_ms as usize))
                / 1000;
            let max_rec_samples = ((DEFAULT_SAMPLE_RATE_HZ as usize)
                .saturating_mul(guard.config.max_recording_seconds.clamp(30, 3600) as usize))
            .min(MAX_UTTERANCE_SAMPLES);

            let hit_max_duration = guard.pcm_buffer.len() >= max_rec_samples;
            let should_auto_commit = hit_max_duration
                || (guard.speech_detected
                    && !is_loud
                    && close_samples > 0
                    && guard.silence_samples >= close_samples);

            if !should_auto_commit {
                let enable_partial = guard.config.enable_partial_caption;
                let has_preview_energy = if guard.speech_detected
                    || rms >= STREAMING_PARTIAL_RMS_FLOOR
                {
                    true
                } else {
                    let window_start = guard
                        .pcm_buffer
                        .len()
                        .saturating_sub(STREAMING_PARTIAL_STEP_SAMPLES);
                    compute_rms(&guard.pcm_buffer[window_start..]) >= STREAMING_PARTIAL_RMS_FLOOR
                };
                let maybe_partial_pcm = if enable_partial
                    && has_preview_energy
                    && self.model_loaded.load(Ordering::Acquire)
                    && guard.pcm_buffer.len() >= STREAMING_MIN_SAMPLES
                    && guard
                        .pcm_buffer
                        .len()
                        .saturating_sub(guard.last_partial_samples)
                        >= STREAMING_PARTIAL_STEP_SAMPLES
                {
                    guard.last_partial_samples = guard.pcm_buffer.len();
                    Some(guard.pcm_buffer.clone())
                } else {
                    None
                };
                drop(guard);
                let partial_text = maybe_partial_pcm
                    .as_deref()
                    .and_then(|snap| self.update_streaming_partial(snap))
                    .unwrap_or_default();
                return Ok(PushAudioResult {
                    state: EngineState::Listening,
                    rms,
                    speech_active: is_loud,
                    vad_committed: false,
                    partial_text,
                    committed_text: String::new(),
                    raw_text: String::new(),
                    elapsed_ms: 0.0,
                    error: None,
                });
            }

            // VAD end-of-utterance or max duration reached: swap out PCM and release audio lock before ASR.
            self.set_state(EngineState::Processing);
            let pcm = guard.take_pcm_with_scratch();
            let model_path = guard.model_path.clone();
            (pcm, rms, model_path)
        };

        let t0 = Instant::now();
        let res = self.transcribe_and_format(&commit_pcm, model_path.as_deref());
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Ok(mut guard) = self.audio.lock() {
            guard.recycle_scratch(commit_pcm);
        }

        match res {
            Ok((raw_text, committed_text)) => {
                let _ = self.state.compare_exchange(
                    EngineState::Processing.as_u8(),
                    EngineState::Idle.as_u8(),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                Ok(PushAudioResult {
                    state: EngineState::Idle,
                    rms,
                    speech_active: false,
                    vad_committed: true,
                    partial_text: String::new(),
                    committed_text,
                    raw_text,
                    elapsed_ms,
                    error: None,
                })
            }
            Err(err) => {
                self.set_state(EngineState::Error);
                Ok(PushAudioResult {
                    state: EngineState::Error,
                    rms,
                    speech_active: false,
                    vad_committed: false,
                    partial_text: String::new(),
                    committed_text: String::new(),
                    raw_text: String::new(),
                    elapsed_ms,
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
        let (pcm, model_path) = {
            let mut guard = self
                .audio
                .lock()
                .map_err(|_| MobileFfiError::Internal("audio mutex poisoned".to_owned()))?;
            let pcm = guard.take_pcm_with_scratch();
            let model_path = guard.model_path.clone();
            (pcm, model_path)
        };

        if pcm.is_empty() {
            self.set_state(EngineState::Idle);
            if let Ok(mut guard) = self.audio.lock() {
                guard.recycle_scratch(pcm);
            }
            return Ok(FinishSessionResult {
                committed_text: String::new(),
                raw_text: String::new(),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                error: None,
            });
        }

        self.set_state(EngineState::Processing);
        let res = self.transcribe_and_format(&pcm, model_path.as_deref());
        if let Ok(mut guard) = self.audio.lock() {
            guard.recycle_scratch(pcm);
        }

        match res {
            Ok((raw_text, committed_text)) => {
                let _ = self.state.compare_exchange(
                    EngineState::Processing.as_u8(),
                    EngineState::Idle.as_u8(),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                Ok(FinishSessionResult {
                    committed_text,
                    raw_text,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    error: None,
                })
            }
            Err(err) => {
                self.set_state(EngineState::Error);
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
            Err(err) => {
                FinishSessionResult::err(err.to_string(), t0.elapsed().as_secs_f64() * 1000.0)
            }
        }
    }

    /// Cancels the active session, discarding buffered audio and returning to `Idle`.
    pub fn cancel_session(&self) {
        self.set_state(EngineState::Idle);
        if let Ok(mut guard) = self.audio.lock() {
            guard.reset_utterance_buffers();
        }
        self.reset_streaming_session();
    }

    /// Responds to Android `ComponentCallbacks2.onTrimMemory(level)`.
    ///
    /// - `level >= 15` (`TRIM_MEMORY_RUNNING_CRITICAL`, `TRIM_MEMORY_UI_HIDDEN` >= 20,
    ///   `TRIM_MEMORY_COMPLETE` = 80): drops `haas_engine` (`None`) and clears/shrinks
    ///   the PCM buffers to free ~200 MB RAM while preserving `model_path` for lazy reload.
    /// - `level >= 5` (`TRIM_MEMORY_RUNNING_MODERATE` / `TRIM_MEMORY_RUNNING_LOW`):
    ///   shrinks PCM buffer capacity when idle.
    pub fn trim_memory(&self, level: i32) {
        if level >= TRIM_LEVEL_DROP_MODEL {
            self.set_state(EngineState::Idle);
            if let Ok(mut asr_guard) = self.asr.lock() {
                asr_guard.engine = None;
                asr_guard.streaming.reset();
                self.model_loaded.store(false, Ordering::Release);
            }
            if let Ok(mut audio_guard) = self.audio.lock() {
                audio_guard.reset_utterance_buffers();
                audio_guard.pcm_buffer.shrink_to_fit();
                audio_guard.scratch_pcm.clear();
                audio_guard.scratch_pcm.shrink_to_fit();
            }
        } else if level >= TRIM_LEVEL_SHRINK_BUFFERS && self.state() == EngineState::Idle {
            if let Ok(mut audio_guard) = self.audio.lock() {
                audio_guard.pcm_buffer.clear();
                audio_guard.pcm_buffer.shrink_to_fit();
                audio_guard.scratch_pcm.clear();
                audio_guard.scratch_pcm.shrink_to_fit();
            }
        }
    }

    /// Replaces the user lexicon entries and recompiles the `ohv-format-fast` Aho-Corasick pipeline.
    pub fn update_lexicon(&self, entries: Vec<LexiconEntry>) -> Result<usize, MobileFfiError> {
        let tier0 = {
            let guard = self
                .audio
                .lock()
                .map_err(|_| MobileFfiError::Internal("audio mutex poisoned".to_owned()))?;
            guard.config.tier0_config()
        };
        let count = entries.len();
        let mut fmt_guard = self
            .formatter
            .write()
            .map_err(|_| MobileFfiError::Internal("formatter lock poisoned".to_owned()))?;
        fmt_guard.lexicon_entries = entries;
        fmt_guard.rebuild(tier0);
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
        let tier0 = config.tier0_config();
        let enable_fast_format = config.enable_fast_format;
        let format_profile = config.format_profile;
        {
            let mut guard = self
                .audio
                .lock()
                .map_err(|_| MobileFfiError::Internal("audio mutex poisoned".to_owned()))?;
            if let Some(ref p) = config.model_path {
                if !p.trim().is_empty() {
                    guard.model_path = Some(PathBuf::from(p));
                }
            }
            if guard.config.sample_rate_hz != config.sample_rate_hz {
                guard.downsampler = LinearDownsampler16k::new(config.sample_rate_hz);
            }
            guard.config = config;
        }
        {
            let mut fmt_guard = self
                .formatter
                .write()
                .map_err(|_| MobileFfiError::Internal("formatter lock poisoned".to_owned()))?;
            fmt_guard.enable_fast_format = enable_fast_format;
            fmt_guard.format_profile = format_profile;
            fmt_guard.rebuild(tier0);
        }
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
            .formatter
            .read()
            .map_err(|_| MobileFfiError::Internal("formatter lock poisoned".to_owned()))?;
        Ok(guard.format_transcript(raw_text))
    }

    /// Returns the number of currently buffered PCM samples.
    pub fn buffered_samples(&self) -> usize {
        self.audio.lock().map(|g| g.pcm_buffer.len()).unwrap_or(0)
    }

    /// Returns the stored model path (retained across `trim_memory` for lazy reload).
    pub fn model_path(&self) -> Option<PathBuf> {
        self.audio.lock().ok().and_then(|g| g.model_path.clone())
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
    pub extern "C" fn ohv_mobile_load_model(handle: u64, model_path: *const c_char) -> *mut c_char {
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
            } else if (samples as usize) % std::mem::align_of::<i16>() != 0 {
                return serde_json::to_string(&PushAudioResult::error(
                    EngineState::Error,
                    "unaligned samples pointer for i16 slice",
                ))
                .unwrap_or_default();
            } else if len > MAX_UTTERANCE_SAMPLES {
                return serde_json::to_string(&PushAudioResult::error(
                    EngineState::Error,
                    format!(
                        "samples len {len} exceeds maximum utterance limit of {MAX_UTTERANCE_SAMPLES}"
                    ),
                ))
                .unwrap_or_default();
            } else {
                // SAFETY: `samples` is verified non-null and aligned to `align_of::<i16>()`,
                // `len` is bounded by `MAX_UTTERANCE_SAMPLES` (well within `isize::MAX / 2`),
                // and the caller guarantees `samples` points to `len` valid `i16` values
                // for the duration of this call.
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

    /// Sets the active transcript mode (`"verbatim"` or `"intended"`).
    /// Returns `OhvStatus::Ok` (0) on success or a non-zero error code.
    #[no_mangle]
    pub extern "C" fn ohv_set_transcript_mode(handle: u64, mode: *const c_char) -> i32 {
        catch_unwind(AssertUnwindSafe(|| {
            let engine = match HandleRegistry::global().get(handle) {
                Ok(e) => e,
                Err(err) => return err.status_code() as i32,
            };
            let mode_str = match cstr_to_str(mode) {
                Ok(s) => s,
                Err(err) => return err.status_code() as i32,
            };
            let Some(parsed) = TranscriptMode::from_str_name(mode_str) else {
                return OhvStatus::InvalidArgument as i32;
            };
            match engine.set_transcript_mode(parsed) {
                Ok(()) => OhvStatus::Ok as i32,
                Err(err) => err.status_code() as i32,
            }
        }))
        .unwrap_or(OhvStatus::InternalError as i32)
    }

    /// Returns `1` if the loaded model supports `intended` transcript mode, `0` otherwise.
    #[no_mangle]
    pub extern "C" fn ohv_supports_intended_mode(handle: u64) -> i32 {
        catch_unwind(AssertUnwindSafe(|| {
            let Ok(engine) = HandleRegistry::global().get(handle) else {
                return 0;
            };
            i32::from(engine.supports_intended_mode())
        }))
        .unwrap_or(0)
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
        assert_eq!(
            ohv_mobile_start_session(handle),
            OhvStatus::InvalidHandle as i32
        );
    }

    #[test]
    fn c_abi_push_pcm16_rejects_unaligned_and_oversized_buffers_safely() {
        let handle = ohv_mobile_create(std::ptr::null());
        assert_ne!(handle, 0);
        assert_eq!(ohv_mobile_start_session(handle), OhvStatus::Ok as i32);

        // Unaligned pointer (odd byte address) must return a structured error, never UB.
        let backing = [0u8; 8];
        let unaligned_ptr = unsafe { backing.as_ptr().add(1) } as *const i16;
        let ptr_unaligned = ohv_mobile_push_pcm16(handle, unaligned_ptr, 2);
        assert!(!ptr_unaligned.is_null());
        let json_unaligned = unsafe { CStr::from_ptr(ptr_unaligned) }
            .to_str()
            .expect("valid utf8")
            .to_owned();
        ohv_mobile_free_string(ptr_unaligned);
        let parsed_unaligned: PushAudioResult =
            serde_json::from_str(&json_unaligned).expect("parse unaligned result");
        assert_eq!(parsed_unaligned.state, EngineState::Error);
        assert!(parsed_unaligned
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("unaligned"));

        // Oversized length (> MAX_UTTERANCE_SAMPLES) must be rejected before from_raw_parts.
        let sample = [0i16; 1];
        let ptr_oversized =
            ohv_mobile_push_pcm16(handle, sample.as_ptr(), MAX_UTTERANCE_SAMPLES + 1);
        assert!(!ptr_oversized.is_null());
        let json_oversized = unsafe { CStr::from_ptr(ptr_oversized) }
            .to_str()
            .expect("valid utf8")
            .to_owned();
        ohv_mobile_free_string(ptr_oversized);
        let parsed_oversized: PushAudioResult =
            serde_json::from_str(&json_oversized).expect("parse oversized result");
        assert_eq!(parsed_oversized.state, EngineState::Error);
        assert!(parsed_oversized
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("exceeds"));

        assert_eq!(ohv_mobile_destroy(handle), OhvStatus::Ok as i32);
    }

    #[test]
    fn linear_downsampler_converts_48khz_and_44100hz_to_16khz() {
        let cfg_48k = MobileConfig {
            sample_rate_hz: 48_000,
            ..MobileConfig::default()
        };
        let engine_48k = MobileVoiceEngine::new(cfg_48k).expect("create 48k engine");
        engine_48k.start_session().expect("start 48k session");
        let chunk_48k = vec![3276_i16; 4_800]; // 100 ms @ 48 kHz -> 1600 samples @ 16 kHz
        let r = engine_48k.push_pcm16(&chunk_48k).expect("push 48k");
        assert_eq!(r.state, EngineState::Listening);
        assert_eq!(engine_48k.buffered_samples(), 1_600);

        let cfg_44k = MobileConfig {
            sample_rate_hz: 44_100,
            ..MobileConfig::default()
        };
        let engine_44k = MobileVoiceEngine::new(cfg_44k).expect("create 44.1k engine");
        engine_44k.start_session().expect("start 44.1k session");
        let chunk_44k = vec![3276_i16; 4_410]; // 100 ms @ 44.1 kHz -> ~1600 samples @ 16 kHz
        let r44 = engine_44k.push_pcm16(&chunk_44k).expect("push 44.1k");
        assert_eq!(r44.state, EngineState::Listening);
        let buffered = engine_44k.buffered_samples();
        assert!((1_598..=1_602).contains(&buffered), "got {buffered}");
    }

    #[test]
    fn lexicon_only_mode_applies_precompiled_lexicon_without_tier0_rules() {
        let cfg = MobileConfig {
            enable_fast_format: false,
            ..MobileConfig::default()
        };
        let engine = MobileVoiceEngine::new(cfg).expect("create engine");
        engine
            .update_lexicon(vec![LexiconEntry {
                reading: "はーす".to_owned(),
                surface: "Haas".to_owned(),
            }])
            .expect("update lexicon");
        // Filler should remain untouched when enable_fast_format is false, while lexicon still applies.
        let out = engine
            .format_text("えーっと、はーすを使う")
            .expect("format");
        assert_eq!(out, "えーっと、Haasを使う");
    }

    #[test]
    fn transcript_mode_and_voiceprint_validation_work() {
        let engine = MobileVoiceEngine::new(MobileConfig::default()).expect("create engine");
        assert_eq!(engine.transcript_mode(), TranscriptMode::Verbatim);
        assert!(!engine.supports_intended_mode());

        engine
            .set_transcript_mode(TranscriptMode::Intended)
            .expect("store mode before model load");
        assert_eq!(engine.transcript_mode(), TranscriptMode::Intended);
        engine
            .set_transcript_mode(TranscriptMode::Verbatim)
            .expect("restore verbatim");
        assert_eq!(engine.transcript_mode(), TranscriptMode::Verbatim);

        assert!(engine.set_speaker_voiceprint(Some(vec![1.0; 10])).is_err());
        assert!(engine.set_speaker_voiceprint(Some(vec![0.0; 192])).is_err());
        let mut with_nan = vec![1.0; 192];
        with_nan[0] = f32::NAN;
        assert!(engine.set_speaker_voiceprint(Some(with_nan)).is_err());

        engine
            .set_speaker_voiceprint(Some(vec![1.0; 192]))
            .expect("accept valid 192-d voiceprint");
        engine
            .set_speaker_voiceprint(None)
            .expect("clear voiceprint");
    }

    #[cfg(feature = "c-abi")]
    #[test]
    fn c_abi_transcript_mode_endpoints_validate_inputs() {
        let handle = ohv_mobile_create(std::ptr::null());
        assert_ne!(handle, 0);
        assert_eq!(ohv_supports_intended_mode(handle), 0);

        let intended = CString::new("intended").expect("cstr");
        let invalid = CString::new("bogus").expect("cstr");
        assert_eq!(
            ohv_set_transcript_mode(handle, intended.as_ptr()),
            OhvStatus::Ok as i32
        );
        assert_eq!(
            ohv_set_transcript_mode(handle, invalid.as_ptr()),
            OhvStatus::InvalidArgument as i32
        );
        assert_eq!(
            ohv_set_transcript_mode(handle, std::ptr::null()),
            OhvStatus::InvalidArgument as i32
        );
        assert_eq!(
            ohv_set_transcript_mode(0, intended.as_ptr()),
            OhvStatus::InvalidHandle as i32
        );
        assert_eq!(ohv_supports_intended_mode(0), 0);
        assert_eq!(ohv_mobile_destroy(handle), OhvStatus::Ok as i32);
    }
}
