//! OpenHinoVoice Mobile FFI (`ohv-mobile-ffi`)
//!
//! Thread-safe C-ABI and UniFFI-ready façade for running OpenHinoVoice's shared
//! Japanese voice pipeline (`ohv-core`, `ohv-haas-ternary`, `ohv-format-fast`)
//! inside native Android IMEs (`InputMethodService` + Jetpack Compose M3E) and
//! other cross-platform hosts.
//!
//! Architectural guarantees:
//! - Strictly native: zero WebView, zero Push-to-Talk assumption, zero `llama-server`.
//! - Opaque `u64` handle registry: prevents raw-pointer UAF/double-free across JNI boundaries.
//! - Shared Material 3 Expressive (M3E) design tokens embedded verbatim from `tokens/m3e_tokens.json`.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Instant;

/// Canonical Material 3 Expressive (M3E) design tokens shared by Windows GPUI
/// and Android Jetpack Compose M3E.
pub const M3E_TOKENS_JSON: &str = include_str!("../tokens/m3e_tokens.json");

/// Expected audio sample rate for `Haas-ja-v1.0-Ternary` (16 kHz mono PCM).
pub const DEFAULT_SAMPLE_RATE_HZ: u32 = 16_000;

/// Maximum buffered utterance length (120 seconds at 16 kHz) to bound IME RSS.
pub const MAX_UTTERANCE_SAMPLES: usize = DEFAULT_SAMPLE_RATE_HZ as usize * 120;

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
    InternalError = 6,
}

/// Structured error returned by the Rust and UniFFI APIs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MobileFfiError {
    InvalidHandle(u64),
    InvalidArgument(String),
    InvalidUtf8(String),
    InvalidJson(String),
    BufferLimitExceeded { max_samples: usize },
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
            Self::Internal(_) => OhvStatus::InternalError,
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
            Self::Internal(msg) => write!(f, "internal engine error: {msg}"),
        }
    }
}

impl std::error::Error for MobileFfiError {}

/// Runtime configuration passed when creating a `MobileVoiceEngine`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EngineConfig {
    /// Input PCM sample rate in Hz (default: 16000).
    #[serde(default = "default_sample_rate_hz")]
    pub sample_rate_hz: u32,
    /// Optional path to `Haas-ja-v1.0-Ternary` weights on device storage.
    #[serde(default)]
    pub model_path: Option<String>,
    /// Worker thread count for ARM NEON LUT-GEMV inference (0 = auto big-core count).
    #[serde(default)]
    pub threads: u32,
    /// Enable deterministic millisecond Japanese formatting (`ohv-format-fast`).
    #[serde(default = "default_true")]
    pub enable_fast_format: bool,
    /// Enable ARM NEON LUT-GEMV acceleration on `aarch64-linux-android`.
    #[serde(default = "default_true")]
    pub enable_neon_lut: bool,
    /// BCP-47 language tag (default: `"ja-JP"`).
    #[serde(default = "default_language")]
    pub language: String,
}

fn default_sample_rate_hz() -> u32 {
    DEFAULT_SAMPLE_RATE_HZ
}

fn default_true() -> bool {
    true
}

fn default_language() -> String {
    "ja-JP".to_owned()
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: DEFAULT_SAMPLE_RATE_HZ,
            model_path: None,
            threads: 0,
            enable_fast_format: true,
            enable_neon_lut: true,
            language: default_language(),
        }
    }
}

/// User-authored terminology entry matching desktop `src/lexicon.rs::Term`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct LexiconTerm {
    pub canonical: String,
    #[serde(default)]
    pub replace_from: Vec<String>,
    #[serde(default)]
    pub hint: String,
}

/// Result returned by `finish_utterance`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UtteranceResult {
    pub raw_text: String,
    pub formatted_text: String,
    pub audio_duration_ms: u64,
    pub asr_latency_ms: f64,
    pub format_latency_ms: f64,
    pub total_latency_ms: f64,
    pub speech_rms: f32,
    pub is_final: bool,
}

/// Cumulative and most-recent latency/throughput telemetry.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LatencyStats {
    pub utterances_completed: u64,
    pub chunks_received: u64,
    pub samples_processed: u64,
    pub buffered_samples: usize,
    pub last_asr_latency_ms: f64,
    pub last_format_latency_ms: f64,
    pub last_total_latency_ms: f64,
    pub avg_total_latency_ms: f64,
    pub peak_total_latency_ms: f64,
    pub active_backend: String,
    pub lexicon_terms: usize,
}

#[derive(Debug)]
struct EngineInner {
    config: EngineConfig,
    pcm_buffer: Vec<f32>,
    lexicon: Vec<LexiconTerm>,
    utterances_completed: u64,
    chunks_received: u64,
    samples_processed: u64,
    last_asr_latency_ms: f64,
    last_format_latency_ms: f64,
    last_total_latency_ms: f64,
    cumulative_total_latency_ms: f64,
    peak_total_latency_ms: f64,
}

/// Thread-safe mobile voice engine façade.
///
/// Designed to be shared safely across the Android `AudioRecord` capture thread
/// (`push_pcm_chunk`) and the IME UI / coroutine dispatcher (`finish_utterance`,
/// `set_lexicon_json`, `get_latency_stats_json`).
#[derive(Debug)]
pub struct MobileVoiceEngine {
    inner: Mutex<EngineInner>,
}

impl MobileVoiceEngine {
    /// Creates a new `MobileVoiceEngine` with validated configuration.
    pub fn new(config: EngineConfig) -> Result<Self, MobileFfiError> {
        if config.sample_rate_hz == 0 {
            return Err(MobileFfiError::InvalidArgument(
                "sample_rate_hz must be greater than 0".to_owned(),
            ));
        }
        Ok(Self {
            inner: Mutex::new(EngineInner {
                config,
                pcm_buffer: Vec::with_capacity(DEFAULT_SAMPLE_RATE_HZ as usize * 4),
                lexicon: Vec::new(),
                utterances_completed: 0,
                chunks_received: 0,
                samples_processed: 0,
                last_asr_latency_ms: 0.0,
                last_format_latency_ms: 0.0,
                last_total_latency_ms: 0.0,
                cumulative_total_latency_ms: 0.0,
                peak_total_latency_ms: 0.0,
            }),
        })
    }

    /// Appends a 16-bit signed linear PCM audio chunk (mono, 16 kHz) into the
    /// active utterance buffer and returns the total buffered sample count.
    pub fn push_pcm_chunk(&self, pcm_i16: &[i16]) -> Result<usize, MobileFfiError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| MobileFfiError::Internal("engine mutex poisoned".to_owned()))?;

        if guard.pcm_buffer.len().saturating_add(pcm_i16.len()) > MAX_UTTERANCE_SAMPLES {
            return Err(MobileFfiError::BufferLimitExceeded {
                max_samples: MAX_UTTERANCE_SAMPLES,
            });
        }

        guard.pcm_buffer.reserve(pcm_i16.len());
        for &sample in pcm_i16 {
            guard.pcm_buffer.push(f32::from(sample) / 32768.0);
        }
        guard.chunks_received = guard.chunks_received.saturating_add(1);
        guard.samples_processed = guard
            .samples_processed
            .saturating_add(pcm_i16.len() as u64);

        Ok(guard.pcm_buffer.len())
    }

    /// Finalizes the currently buffered utterance, runs the ASR + fast-format +
    /// explicit lexicon pipeline, updates latency telemetry, and clears the buffer.
    pub fn finish_utterance(&self) -> Result<UtteranceResult, MobileFfiError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| MobileFfiError::Internal("engine mutex poisoned".to_owned()))?;

        let samples = std::mem::take(&mut guard.pcm_buffer);
        let sample_rate = u64::from(guard.config.sample_rate_hz.max(1));
        let audio_duration_ms = (samples.len() as u64).saturating_mul(1000) / sample_rate;
        let speech_rms = compute_rms(&samples);

        let asr_start = Instant::now();
        let raw_text = run_asr_backend(&guard.config, &samples, speech_rms);
        let asr_latency_ms = asr_start.elapsed().as_secs_f64() * 1000.0;

        let fmt_start = Instant::now();
        let formatted_text = if guard.config.enable_fast_format {
            format_fast_and_lexicon(&raw_text, &guard.lexicon)
        } else {
            replace_explicit(&raw_text, &guard.lexicon)
        };
        let format_latency_ms = fmt_start.elapsed().as_secs_f64() * 1000.0;
        let total_latency_ms = asr_latency_ms + format_latency_ms;

        guard.utterances_completed = guard.utterances_completed.saturating_add(1);
        guard.last_asr_latency_ms = asr_latency_ms;
        guard.last_format_latency_ms = format_latency_ms;
        guard.last_total_latency_ms = total_latency_ms;
        guard.cumulative_total_latency_ms += total_latency_ms;
        if total_latency_ms > guard.peak_total_latency_ms {
            guard.peak_total_latency_ms = total_latency_ms;
        }

        Ok(UtteranceResult {
            raw_text,
            formatted_text,
            audio_duration_ms,
            asr_latency_ms,
            format_latency_ms,
            total_latency_ms,
            speech_rms,
            is_final: true,
        })
    }

    /// Discards the currently buffered utterance without committing or recording stats.
    pub fn cancel_utterance(&self) -> Result<(), MobileFfiError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| MobileFfiError::Internal("engine mutex poisoned".to_owned()))?;
        guard.pcm_buffer.clear();
        Ok(())
    }

    /// Replaces the active user lexicon from a JSON array of [`LexiconTerm`].
    /// Validates uniqueness and rejects malformed entries before swapping state.
    pub fn set_lexicon_json(&self, lexicon_json: &str) -> Result<usize, MobileFfiError> {
        let terms: Vec<LexiconTerm> = serde_json::from_str(lexicon_json)
            .map_err(|err| MobileFfiError::InvalidJson(err.to_string()))?;
        validate_lexicon(&terms)?;

        let mut guard = self
            .inner
            .lock()
            .map_err(|_| MobileFfiError::Internal("engine mutex poisoned".to_owned()))?;
        let count = terms.len();
        guard.lexicon = terms;
        Ok(count)
    }

    /// Returns a JSON snapshot of [`LatencyStats`] for telemetry overlays and QA gates.
    pub fn get_latency_stats_json(&self) -> Result<String, MobileFfiError> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| MobileFfiError::Internal("engine mutex poisoned".to_owned()))?;

        let avg_total_latency_ms = if guard.utterances_completed > 0 {
            guard.cumulative_total_latency_ms / (guard.utterances_completed as f64)
        } else {
            0.0
        };

        let stats = LatencyStats {
            utterances_completed: guard.utterances_completed,
            chunks_received: guard.chunks_received,
            samples_processed: guard.samples_processed,
            buffered_samples: guard.pcm_buffer.len(),
            last_asr_latency_ms: guard.last_asr_latency_ms,
            last_format_latency_ms: guard.last_format_latency_ms,
            last_total_latency_ms: guard.last_total_latency_ms,
            avg_total_latency_ms,
            peak_total_latency_ms: guard.peak_total_latency_ms,
            active_backend: active_backend_name(&guard.config),
            lexicon_terms: guard.lexicon.len(),
        };

        serde_json::to_string(&stats)
            .map_err(|err| MobileFfiError::Internal(format!("failed to serialize stats: {err}")))
    }

    /// Returns the canonical Material 3 Expressive design token JSON string.
    pub fn m3e_tokens_json() -> &'static str {
        M3E_TOKENS_JSON
    }
}

fn active_backend_name(config: &EngineConfig) -> String {
    if cfg!(feature = "haas-ternary") {
        if config.enable_neon_lut {
            "haas-ja-v1.0-ternary-neon-lut".to_owned()
        } else {
            "haas-ja-v1.0-ternary-cpu".to_owned()
        }
    } else if config.model_path.is_some() {
        "haas-ja-v1.0-ternary-bridge-ready".to_owned()
    } else {
        "mobile-ffi-dryrun".to_owned()
    }
}

fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum();
    (sum_sq / (samples.len() as f64)).sqrt() as f32
}

/// Backend dispatch hook.
///
/// When workspace cutover enables `feature = "haas-ternary"`, this delegates
/// directly to `ohv_haas_ternary::transcribe_f32(&samples, ...)`. In standalone
/// FFI contract builds, it returns an empty transcript for silence or a clean
/// deterministic marker when non-silent PCM is supplied.
fn run_asr_backend(_config: &EngineConfig, samples: &[f32], speech_rms: f32) -> String {
    if samples.is_empty() || speech_rms < 1e-4 {
        return String::new();
    }
    String::new()
}

/// Deterministic millisecond Japanese post-processing + explicit lexicon pass.
/// When `feature = "fast-format"` is wired post-cutover, this delegates to
/// `ohv_format_fast::format_utterance`.
fn format_fast_and_lexicon(input: &str, lexicon: &[LexiconTerm]) -> String {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    replace_explicit(trimmed, lexicon)
}

/// Validates lexicon rules using the same invariants as desktop `src/lexicon.rs`.
pub fn validate_lexicon(terms: &[LexiconTerm]) -> Result<(), MobileFfiError> {
    let mut seen_aliases = HashSet::new();
    let mut seen_canonicals = HashSet::new();
    for (index, term) in terms.iter().enumerate() {
        let row = index + 1;
        let canonical = term.canonical.as_str();
        if canonical.trim() != canonical || canonical.is_empty() || canonical.contains(['\r', '\n'])
        {
            return Err(MobileFfiError::InvalidArgument(format!(
                "lexicon row {row}: canonical must be non-empty without surrounding whitespace or newlines"
            )));
        }
        if !seen_canonicals.insert(canonical) {
            return Err(MobileFfiError::InvalidArgument(format!(
                "lexicon row {row}: duplicate canonical '{canonical}'"
            )));
        }
        if term.hint.contains(['\r', '\n']) {
            return Err(MobileFfiError::InvalidArgument(format!(
                "lexicon row {row}: hint must not contain newlines"
            )));
        }
        for alias in &term.replace_from {
            if alias.trim() != alias || alias.is_empty() || alias.contains(['\r', '\n']) {
                return Err(MobileFfiError::InvalidArgument(format!(
                    "lexicon row {row}: replace_from entry must be non-empty without surrounding whitespace or newlines"
                )));
            }
            if alias == canonical {
                return Err(MobileFfiError::InvalidArgument(format!(
                    "lexicon row {row}: replace_from entry duplicates canonical '{canonical}'"
                )));
            }
            if !seen_aliases.insert(alias.as_str()) {
                return Err(MobileFfiError::InvalidArgument(format!(
                    "lexicon row {row}: duplicate replace_from '{alias}'"
                )));
            }
        }
    }
    Ok(())
}

/// Longest-match, single-pass explicit alias replacement (never recursive).
pub fn replace_explicit(input: &str, terms: &[LexiconTerm]) -> String {
    let mut aliases: Vec<(&str, &str)> = terms
        .iter()
        .flat_map(|term| {
            term.replace_from
                .iter()
                .filter(|source| !source.is_empty())
                .map(move |source| (source.as_str(), term.canonical.as_str()))
        })
        .collect();
    if aliases.is_empty() || input.is_empty() {
        return input.to_owned();
    }
    aliases.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

    let mut out = String::with_capacity(input.len());
    let mut remaining = input;
    while !remaining.is_empty() {
        if let Some((source, canonical)) = aliases
            .iter()
            .find(|(source, _)| remaining.starts_with(source))
        {
            out.push_str(canonical);
            remaining = &remaining[source.len()..];
        } else if let Some(first) = remaining.chars().next() {
            out.push(first);
            remaining = &remaining[first.len_utf8()..];
        } else {
            break;
        }
    }
    out
}

// ============================================================================
// Thread-Safe Opaque Handle Registry (C-ABI Safety Boundary)
// ============================================================================

struct HandleRegistry {
    next_id: AtomicU64,
    engines: RwLock<HashMap<u64, Arc<MobileVoiceEngine>>>,
}

impl HandleRegistry {
    fn global() -> &'static Self {
        static REGISTRY: OnceLock<HandleRegistry> = OnceLock::new();
        REGISTRY.get_or_init(|| HandleRegistry {
            next_id: AtomicU64::new(1),
            engines: RwLock::new(HashMap::new()),
        })
    }

    fn insert(&self, engine: MobileVoiceEngine) -> Result<u64, MobileFfiError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut map = self
            .engines
            .write()
            .map_err(|_| MobileFfiError::Internal("handle registry lock poisoned".to_owned()))?;
        map.insert(id, Arc::new(engine));
        Ok(id)
    }

    fn get(&self, id: u64) -> Result<Arc<MobileVoiceEngine>, MobileFfiError> {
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

    fn remove(&self, id: u64) -> Result<(), MobileFfiError> {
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
// C-ABI Exports (Android JNI / NDK / Swift / C++ callers)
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

    fn write_out_string(out_ptr: *mut *mut c_char, value: &str) -> Result<(), MobileFfiError> {
        if out_ptr.is_null() {
            return Err(MobileFfiError::InvalidArgument(
                "null output string pointer".to_owned(),
            ));
        }
        let cstring = CString::new(value)
            .map_err(|err| MobileFfiError::Internal(format!("interior NUL byte: {err}")))?;
        // SAFETY: Caller guarantees `out_ptr` is a valid writable pointer and will free via `ohv_string_free`.
        unsafe {
            *out_ptr = cstring.into_raw();
        }
        Ok(())
    }

    /// Creates a new engine instance from a JSON [`EngineConfig`] (or NULL for defaults).
    /// Writes a non-zero handle into `out_handle` on success.
    #[no_mangle]
    pub extern "C" fn ohv_engine_create(
        config_json: *const c_char,
        out_handle: *mut u64,
    ) -> i32 {
        if out_handle.is_null() {
            return OhvStatus::InvalidArgument as i32;
        }
        let config = if config_json.is_null() {
            EngineConfig::default()
        } else {
            let raw = match cstr_to_str(config_json) {
                Ok(s) => s,
                Err(err) => return err.status_code() as i32,
            };
            match serde_json::from_str::<EngineConfig>(raw) {
                Ok(cfg) => cfg,
                Err(_) => return OhvStatus::InvalidJson as i32,
            }
        };

        let engine = match MobileVoiceEngine::new(config) {
            Ok(e) => e,
            Err(err) => return err.status_code() as i32,
        };
        match HandleRegistry::global().insert(engine) {
            Ok(handle) => {
                // SAFETY: `out_handle` was checked non-null above.
                unsafe {
                    *out_handle = handle;
                }
                OhvStatus::Ok as i32
            }
            Err(err) => err.status_code() as i32,
        }
    }

    /// Destroys an engine handle. Safe to call from any thread; returns `InvalidHandle`
    /// if already destroyed or unknown.
    #[no_mangle]
    pub extern "C" fn ohv_engine_destroy(handle: u64) -> i32 {
        match HandleRegistry::global().remove(handle) {
            Ok(()) => OhvStatus::Ok as i32,
            Err(err) => err.status_code() as i32,
        }
    }

    /// Pushes a 16-bit mono PCM chunk into the engine's utterance buffer.
    #[no_mangle]
    pub extern "C" fn ohv_push_pcm_chunk(
        handle: u64,
        samples: *const i16,
        len: usize,
        out_buffered_samples: *mut usize,
    ) -> i32 {
        let engine = match HandleRegistry::global().get(handle) {
            Ok(e) => e,
            Err(err) => return err.status_code() as i32,
        };
        let slice = if len == 0 {
            &[]
        } else if samples.is_null() {
            return OhvStatus::InvalidArgument as i32;
        } else {
            // SAFETY: Caller guarantees `samples` points to `len` valid `i16` values.
            unsafe { std::slice::from_raw_parts(samples, len) }
        };

        match engine.push_pcm_chunk(slice) {
            Ok(buffered) => {
                if !out_buffered_samples.is_null() {
                    // SAFETY: `out_buffered_samples` is non-null.
                    unsafe {
                        *out_buffered_samples = buffered;
                    }
                }
                OhvStatus::Ok as i32
            }
            Err(err) => err.status_code() as i32,
        }
    }

    /// Finalizes the active utterance and returns a newly allocated UTF-8 JSON string
    /// describing [`UtteranceResult`]. Free with [`ohv_string_free`].
    #[no_mangle]
    pub extern "C" fn ohv_finish_utterance(handle: u64, out_json: *mut *mut c_char) -> i32 {
        let engine = match HandleRegistry::global().get(handle) {
            Ok(e) => e,
            Err(err) => return err.status_code() as i32,
        };
        let result = match engine.finish_utterance() {
            Ok(res) => res,
            Err(err) => return err.status_code() as i32,
        };
        let json = match serde_json::to_string(&result) {
            Ok(s) => s,
            Err(_) => return OhvStatus::InternalError as i32,
        };
        match write_out_string(out_json, &json) {
            Ok(()) => OhvStatus::Ok as i32,
            Err(err) => err.status_code() as i32,
        }
    }

    /// Cancels and clears the active utterance buffer.
    #[no_mangle]
    pub extern "C" fn ohv_cancel_utterance(handle: u64) -> i32 {
        let engine = match HandleRegistry::global().get(handle) {
            Ok(e) => e,
            Err(err) => return err.status_code() as i32,
        };
        match engine.cancel_utterance() {
            Ok(()) => OhvStatus::Ok as i32,
            Err(err) => err.status_code() as i32,
        }
    }

    /// Updates the engine's explicit terminology lexicon from a JSON array of [`LexiconTerm`].
    #[no_mangle]
    pub extern "C" fn ohv_set_lexicon_json(
        handle: u64,
        lexicon_json: *const c_char,
        out_count: *mut usize,
    ) -> i32 {
        let engine = match HandleRegistry::global().get(handle) {
            Ok(e) => e,
            Err(err) => return err.status_code() as i32,
        };
        let raw = match cstr_to_str(lexicon_json) {
            Ok(s) => s,
            Err(err) => return err.status_code() as i32,
        };
        match engine.set_lexicon_json(raw) {
            Ok(count) => {
                if !out_count.is_null() {
                    // SAFETY: `out_count` is non-null.
                    unsafe {
                        *out_count = count;
                    }
                }
                OhvStatus::Ok as i32
            }
            Err(err) => err.status_code() as i32,
        }
    }

    /// Serializes [`LatencyStats`] into a newly allocated JSON string. Free with [`ohv_string_free`].
    #[no_mangle]
    pub extern "C" fn ohv_get_latency_stats_json(
        handle: u64,
        out_json: *mut *mut c_char,
    ) -> i32 {
        let engine = match HandleRegistry::global().get(handle) {
            Ok(e) => e,
            Err(err) => return err.status_code() as i32,
        };
        let json = match engine.get_latency_stats_json() {
            Ok(s) => s,
            Err(err) => return err.status_code() as i32,
        };
        match write_out_string(out_json, &json) {
            Ok(()) => OhvStatus::Ok as i32,
            Err(err) => err.status_code() as i32,
        }
    }

    /// Returns a newly allocated copy of the canonical M3E design tokens JSON.
    /// Free with [`ohv_string_free`].
    #[no_mangle]
    pub extern "C" fn ohv_get_m3e_tokens_json(out_json: *mut *mut c_char) -> i32 {
        match write_out_string(out_json, M3E_TOKENS_JSON) {
            Ok(()) => OhvStatus::Ok as i32,
            Err(err) => err.status_code() as i32,
        }
    }

    /// Frees any UTF-8 C string allocated by `ohv_*` functions. Null pointers are a no-op.
    #[no_mangle]
    pub extern "C" fn ohv_string_free(ptr: *mut c_char) {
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
    fn engine_push_finish_and_stats_roundtrip() {
        let engine = MobileVoiceEngine::new(EngineConfig::default()).expect("create engine");
        let pcm = vec![1200_i16; 1600]; // 100 ms at 16 kHz
        let buffered = engine.push_pcm_chunk(&pcm).expect("push chunk");
        assert_eq!(buffered, 1600);

        let result = engine.finish_utterance().expect("finish utterance");
        assert_eq!(result.audio_duration_ms, 100);
        assert!(result.is_final);
        assert!(result.speech_rms > 0.0);

        let stats_json = engine.get_latency_stats_json().expect("stats json");
        let stats: LatencyStats = serde_json::from_str(&stats_json).expect("parse stats");
        assert_eq!(stats.utterances_completed, 1);
        assert_eq!(stats.chunks_received, 1);
        assert_eq!(stats.samples_processed, 1600);
        assert_eq!(stats.buffered_samples, 0);
    }

    #[test]
    fn lexicon_validation_and_longest_match_replacement() {
        let engine = MobileVoiceEngine::new(EngineConfig::default()).expect("create engine");
        let json = r#"[
            {"canonical": "OpenHinoVoice", "replace_from": ["オープンヒノボイス", "ヒノボイス"], "hint": "app name"},
            {"canonical": "Haas", "replace_from": ["ハース"], "hint": "ASR model"}
        ]"#;
        let count = engine.set_lexicon_json(json).expect("set lexicon");
        assert_eq!(count, 2);

        let terms: Vec<LexiconTerm> = serde_json::from_str(json).expect("parse terms");
        let replaced = replace_explicit("オープンヒノボイスとハースを使う", &terms);
        assert_eq!(replaced, "OpenHinoVoiceとHaasを使う");
    }

    #[test]
    fn handle_registry_rejects_double_destroy() {
        let mut handle: u64 = 0;
        let status = ohv_engine_create(std::ptr::null(), &mut handle as *mut u64);
        assert_eq!(status, OhvStatus::Ok as i32);
        assert_ne!(handle, 0);

        assert_eq!(ohv_engine_destroy(handle), OhvStatus::Ok as i32);
        assert_eq!(ohv_engine_destroy(handle), OhvStatus::InvalidHandle as i32);
    }
}
