//! Safe Rust wrapper over dynamically loaded (`libloading`) `nyosegawa/speech.cpp`
//! C API `4.x` (`speech.dll` / `libspeech.so.4` / `libspeech.4.dylib`), compatible with
//! `speech.cpp` v0.18.1 / v0.19.0 through v0.20.0+ (C API minor `4.4`–`4.8`).

use std::ffi::{c_char, c_double, c_float, c_int, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;

use libloading::Library;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const EXPECTED_API_MAJOR: i32 = 4;

/// Minimum `speech.cpp` C API 4.x minor version introducing `chunk_size_ms`.
pub const API_MINOR_CHUNK_SIZE_MS: i32 = 4;
/// Minimum `speech.cpp` C API 4.x minor version introducing `transcript_mode`.
pub const API_MINOR_TRANSCRIPT_MODE: i32 = 5;
/// Minimum `speech.cpp` C API 4.x minor version introducing `right_context_ms`.
pub const API_MINOR_RIGHT_CONTEXT_MS: i32 = 8;

/// `enum speech_option` ID from `include/speech.h` for `chunk_size_ms` (API 4.4+).
pub const SPEECH_OPT_CHUNK_SIZE_MS: i32 = 76;
/// `enum speech_option` ID from `include/speech.h` for `transcript_mode` (API 4.5+).
pub const SPEECH_OPT_TRANSCRIPT_MODE: i32 = 77;
/// `enum speech_option` ID from `include/speech.h` for `right_context_ms` (API 4.8+).
pub const SPEECH_OPT_RIGHT_CONTEXT_MS: i32 = 86;

#[repr(C)]
pub struct CSpeechModel {
    _private: [u8; 0],
}
#[repr(C)]
pub struct CSpeechModelInfo {
    _private: [u8; 0],
}
#[repr(C)]
pub struct CSpeechLoadParams {
    _private: [u8; 0],
}
#[repr(C)]
pub struct CSpeechRequest {
    _private: [u8; 0],
}
#[repr(C)]
pub struct CSpeechResult {
    _private: [u8; 0],
}
#[repr(C)]
pub struct CSpeechDetection {
    _private: [u8; 0],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpeechStatus {
    Ok,
    Cancelled,
    InvalidArgument,
    Unsupported,
    OutOfRange,
    ModelFile,
    Device,
    OutOfMemory,
    Io,
    Internal,
    Unknown(i32),
}

impl SpeechStatus {
    pub fn from_raw(code: c_int) -> Self {
        match code {
            0 => Self::Ok,
            1 => Self::Cancelled,
            -1 => Self::InvalidArgument,
            -2 => Self::Unsupported,
            -3 => Self::OutOfRange,
            -4 => Self::ModelFile,
            -5 => Self::Device,
            -6 => Self::OutOfMemory,
            -7 => Self::Io,
            -8 => Self::Internal,
            other => Self::Unknown(other),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StopReason {
    Complete,
    MaxSeconds,
    ModelLimit,
    Cancelled,
    Other(String),
}

impl StopReason {
    fn from_name(name: &str) -> Self {
        match name {
            "complete" => Self::Complete,
            "max_seconds" => Self::MaxSeconds,
            "model_limit" => Self::ModelLimit,
            "cancelled" => Self::Cancelled,
            other => Self::Other(other.to_string()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FallbackReason {
    LibraryNotFound,
    MissingRequiredSymbol(String),
    IncompatibleAbiMajor { expected: i32, found: i32 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FallbackMetadata {
    pub reason: FallbackReason,
    pub searched_paths: Vec<PathBuf>,
    pub recommended_fallback: &'static str,
    pub detail: String,
}

#[derive(Debug, Error)]
pub enum FfiError {
    #[error("speech.cpp direct C-API unavailable ({0:?}); fall back to JSON-RPC worker")]
    Unavailable(FallbackMetadata),
    #[error("speech.cpp API error [{status:?}] (option: {option:?}): {message}")]
    Api {
        status: SpeechStatus,
        option: Option<String>,
        message: String,
    },
    #[error("invalid NUL byte in string argument")]
    NulString(#[from] std::ffi::NulError),
    #[error("invalid model info JSON: {0}")]
    InvalidModelInfoJson(#[from] serde_json::Error),
    #[error("invalid audio input: {0}")]
    InvalidAudio(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadParams {
    pub device: String,
    pub threads: i32,
    pub warmup: bool,
}

impl Default for LoadParams {
    fn default() -> Self {
        Self {
            device: "auto".to_string(),
            threads: 0,
            warmup: true,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelOptionSpec {
    pub name: String,
    #[serde(rename = "type")]
    pub value_type: String,
    #[serde(default)]
    pub required: bool,
    #[serde(default)]
    pub choices: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelInfoJson {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub architecture: String,
    #[serde(default)]
    pub task: String,
    #[serde(default)]
    pub sample_rate: u32,
    #[serde(default)]
    pub options: Vec<ModelOptionSpec>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCapabilities {
    pub supports_keywords: bool,
    pub supports_timestamps: bool,
    pub supports_decoding: bool,
    pub supports_decode_on_cpu: bool,
    pub supports_vad_options: bool,
    #[serde(default)]
    pub supports_transcript_mode: bool,
    #[serde(default)]
    pub supports_chunk_size_ms: bool,
    #[serde(default)]
    pub supports_right_context_ms: bool,
    #[serde(default)]
    pub supports_voice: bool,
    #[serde(default)]
    pub transcript_modes: Vec<String>,
}

impl ModelCapabilities {
    pub fn from_info(info: &ModelInfoJson) -> Self {
        let has = |opt: &str| info.options.iter().any(|o| o.name == opt);
        let transcript_modes = info
            .options
            .iter()
            .find(|o| o.name == "transcript_mode")
            .map(|o| o.choices.clone())
            .unwrap_or_default();
        Self {
            supports_keywords: has("keywords"),
            supports_timestamps: has("timestamps"),
            supports_decoding: has("decoding"),
            supports_decode_on_cpu: has("decode_on_cpu"),
            supports_vad_options: has("threshold") && has("min_silence_duration_ms"),
            supports_transcript_mode: has("transcript_mode"),
            supports_chunk_size_ms: has("chunk_size_ms"),
            supports_right_context_ms: has("right_context_ms"),
            supports_voice: has("voice"),
            transcript_modes,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscribeOptions {
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub timestamps: bool,
    #[serde(default)]
    pub keywords: Option<String>,
    #[serde(default)]
    pub decoding: Option<String>,
    #[serde(default)]
    pub decode_on_cpu: Option<bool>,
    /// Optional transcript mode (`"verbatim"` or `"intended"` / `"clean"`, API 4.5+).
    #[serde(default)]
    pub transcript_mode: Option<String>,
    /// Optional streaming chunk size in milliseconds (API 4.4+).
    #[serde(default)]
    pub chunk_size_ms: Option<i32>,
    /// Optional streaming right-context lookahead in milliseconds (API 4.8+).
    #[serde(default)]
    pub right_context_ms: Option<i32>,
    /// Optional voice identifier for models declaring the `voice` option.
    #[serde(default)]
    pub voice: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscribeResult {
    pub text: String,
    pub segments: Vec<TranscriptSegment>,
    pub stop_reason: StopReason,
}

#[allow(non_snake_case)]
struct SpeechApiInner {
    _library: Library,
    speech_version: unsafe extern "C" fn() -> *const c_char,
    speech_api_version_major: unsafe extern "C" fn() -> c_int,
    speech_api_version_minor: unsafe extern "C" fn() -> c_int,
    speech_status_name: unsafe extern "C" fn(c_int) -> *const c_char,
    speech_stop_name: unsafe extern "C" fn(c_int) -> *const c_char,
    speech_last_error: unsafe extern "C" fn() -> *const c_char,
    speech_last_error_option: unsafe extern "C" fn() -> *const c_char,
    speech_load_params_new: unsafe extern "C" fn(*mut *mut CSpeechLoadParams) -> c_int,
    speech_load_params_free: unsafe extern "C" fn(*mut CSpeechLoadParams),
    speech_load_params_set_device:
        Option<unsafe extern "C" fn(*mut CSpeechLoadParams, *const c_char) -> c_int>,
    speech_load_params_set_threads:
        Option<unsafe extern "C" fn(*mut CSpeechLoadParams, c_int) -> c_int>,
    speech_load_params_set_warmup:
        Option<unsafe extern "C" fn(*mut CSpeechLoadParams, c_int) -> c_int>,
    speech_model_load: unsafe extern "C" fn(
        *const c_char,
        *const CSpeechLoadParams,
        *mut *mut CSpeechModel,
    ) -> c_int,
    speech_model_free: unsafe extern "C" fn(*mut CSpeechModel),
    speech_model_get_info:
        unsafe extern "C" fn(*const CSpeechModel, *mut *mut CSpeechModelInfo) -> c_int,
    speech_model_info_free: unsafe extern "C" fn(*mut CSpeechModelInfo),
    speech_model_info_json: unsafe extern "C" fn(*const CSpeechModelInfo) -> *const c_char,
    speech_option_from_name: unsafe extern "C" fn(*const c_char, *mut c_int) -> c_int,
    speech_request_new: unsafe extern "C" fn(*mut CSpeechModel, *mut *mut CSpeechRequest) -> c_int,
    speech_request_free: unsafe extern "C" fn(*mut CSpeechRequest),
    speech_request_set_audio:
        unsafe extern "C" fn(*mut CSpeechRequest, *const c_float, usize, c_int) -> c_int,
    speech_request_set_string:
        unsafe extern "C" fn(*mut CSpeechRequest, c_int, *const c_char) -> c_int,
    speech_request_set_bool: unsafe extern "C" fn(*mut CSpeechRequest, c_int, c_int) -> c_int,
    speech_request_set_int: Option<unsafe extern "C" fn(*mut CSpeechRequest, c_int, i64) -> c_int>,
    speech_transcribe: unsafe extern "C" fn(*mut CSpeechRequest) -> c_int,
    speech_request_result: unsafe extern "C" fn(*const CSpeechRequest) -> *const CSpeechResult,
    speech_result_text: unsafe extern "C" fn(*const CSpeechResult) -> *const c_char,
    speech_result_stop: unsafe extern "C" fn(*const CSpeechResult) -> c_int,
    speech_result_segment_count: unsafe extern "C" fn(*const CSpeechResult) -> usize,
    speech_result_segment: unsafe extern "C" fn(
        *const CSpeechResult,
        usize,
        *mut c_double,
        *mut c_double,
        *mut *const c_char,
    ) -> c_int,
    speech_detection_start:
        unsafe extern "C" fn(*mut CSpeechRequest, c_int, *mut *mut CSpeechDetection) -> c_int,
    speech_detection_push:
        unsafe extern "C" fn(*mut CSpeechDetection, *const c_float, usize) -> c_int,
    speech_detection_end: unsafe extern "C" fn(*mut CSpeechDetection) -> c_int,
    speech_detection_speaking:
        unsafe extern "C" fn(*const CSpeechDetection, *mut c_double, *mut c_int) -> c_int,
    speech_detection_region_count: unsafe extern "C" fn(*const CSpeechDetection) -> usize,
    speech_detection_region:
        unsafe extern "C" fn(*const CSpeechDetection, usize, *mut c_double, *mut c_double) -> c_int,
    speech_detection_free: unsafe extern "C" fn(*mut CSpeechDetection),
}

// SAFETY: speech.cpp C API symbols are process-global and model calls serialize internally.
unsafe impl Send for SpeechApiInner {}
unsafe impl Sync for SpeechApiInner {}

impl SpeechApiInner {
    unsafe fn check(&self, raw: c_int) -> Result<SpeechStatus, FfiError> {
        let status = SpeechStatus::from_raw(raw);
        if raw >= 0 {
            return Ok(status);
        }
        let message = cstr_opt((self.speech_last_error)())
            .or_else(|| cstr_opt((self.speech_status_name)(raw)))
            .unwrap_or_else(|| format!("status {raw}"));
        let option = cstr_opt((self.speech_last_error_option)());
        Err(FfiError::Api {
            status,
            option,
            message,
        })
    }

    fn api_version_minor(&self) -> i32 {
        unsafe { (self.speech_api_version_minor)() }
    }

    fn resolve_option(&self, name: &str) -> Result<Option<c_int>, FfiError> {
        let cname = CString::new(name)?;
        let mut opt: c_int = -1;
        let status = unsafe { (self.speech_option_from_name)(cname.as_ptr(), &mut opt) };
        Ok(if status == 0 && opt >= 0 {
            Some(opt)
        } else {
            None
        })
    }

    fn resolve_option_with_fallback(
        &self,
        name: &str,
        fallback_id: c_int,
        min_minor: i32,
    ) -> Result<Option<c_int>, FfiError> {
        if let Some(opt_id) = self.resolve_option(name)? {
            return Ok(Some(opt_id));
        }
        if self.api_version_minor() >= min_minor {
            Ok(Some(fallback_id))
        } else {
            Ok(None)
        }
    }
}

#[derive(Clone)]
pub struct SpeechLibrary {
    api: Arc<SpeechApiInner>,
    loaded_path: PathBuf,
}

impl SpeechLibrary {
    pub fn try_load(explicit_path: Option<&Path>) -> Result<Self, FfiError> {
        let candidates = candidate_library_paths(explicit_path);
        let mut last_err = String::new();
        for path in &candidates {
            match unsafe { Library::new(path) } {
                Ok(lib) => return Self::from_library(lib, path.clone(), candidates),
                Err(e) => last_err = e.to_string(),
            }
        }
        Err(FfiError::Unavailable(FallbackMetadata {
            reason: FallbackReason::LibraryNotFound,
            searched_paths: candidates,
            recommended_fallback: "speech worker JSON-RPC + RMS VAD fallback",
            detail: last_err,
        }))
    }

    fn from_library(
        lib: Library,
        loaded_path: PathBuf,
        searched_paths: Vec<PathBuf>,
    ) -> Result<Self, FfiError> {
        macro_rules! req {
            ($sym:ident, $ty:ty) => {{
                let name = stringify!($sym);
                match unsafe { lib.get::<$ty>(name.as_bytes()) } {
                    Ok(s) => *s,
                    Err(e) => {
                        return Err(FfiError::Unavailable(FallbackMetadata {
                            reason: FallbackReason::MissingRequiredSymbol(name.to_string()),
                            searched_paths,
                            recommended_fallback: "speech worker JSON-RPC",
                            detail: format!("{name}: {e}"),
                        }));
                    }
                }
            }};
        }
        macro_rules! opt {
            ($sym:ident, $ty:ty) => {{
                unsafe { lib.get::<$ty>(stringify!($sym).as_bytes()).ok().map(|s| *s) }
            }};
        }

        let speech_version = req!(speech_version, unsafe extern "C" fn() -> *const c_char);
        let speech_api_version_major =
            req!(speech_api_version_major, unsafe extern "C" fn() -> c_int);
        let speech_api_version_minor =
            req!(speech_api_version_minor, unsafe extern "C" fn() -> c_int);

        let major = unsafe { speech_api_version_major() };
        if major != EXPECTED_API_MAJOR {
            return Err(FfiError::Unavailable(FallbackMetadata {
                reason: FallbackReason::IncompatibleAbiMajor {
                    expected: EXPECTED_API_MAJOR,
                    found: major,
                },
                searched_paths,
                recommended_fallback: "speech worker JSON-RPC",
                detail: format!("ABI major mismatch: expected {EXPECTED_API_MAJOR}, found {major}"),
            }));
        }

        let api = SpeechApiInner {
            speech_version,
            speech_api_version_major,
            speech_api_version_minor,
            speech_status_name: req!(
                speech_status_name,
                unsafe extern "C" fn(c_int) -> *const c_char
            ),
            speech_stop_name: req!(
                speech_stop_name,
                unsafe extern "C" fn(c_int) -> *const c_char
            ),
            speech_last_error: req!(speech_last_error, unsafe extern "C" fn() -> *const c_char),
            speech_last_error_option: req!(
                speech_last_error_option,
                unsafe extern "C" fn() -> *const c_char
            ),
            speech_load_params_new: req!(
                speech_load_params_new,
                unsafe extern "C" fn(*mut *mut CSpeechLoadParams) -> c_int
            ),
            speech_load_params_free: req!(
                speech_load_params_free,
                unsafe extern "C" fn(*mut CSpeechLoadParams)
            ),
            speech_load_params_set_device: opt!(
                speech_load_params_set_device,
                unsafe extern "C" fn(*mut CSpeechLoadParams, *const c_char) -> c_int
            ),
            speech_load_params_set_threads: opt!(
                speech_load_params_set_threads,
                unsafe extern "C" fn(*mut CSpeechLoadParams, c_int) -> c_int
            ),
            speech_load_params_set_warmup: opt!(
                speech_load_params_set_warmup,
                unsafe extern "C" fn(*mut CSpeechLoadParams, c_int) -> c_int
            ),
            speech_model_load: req!(
                speech_model_load,
                unsafe extern "C" fn(
                    *const c_char,
                    *const CSpeechLoadParams,
                    *mut *mut CSpeechModel,
                ) -> c_int
            ),
            speech_model_free: req!(speech_model_free, unsafe extern "C" fn(*mut CSpeechModel)),
            speech_model_get_info: req!(
                speech_model_get_info,
                unsafe extern "C" fn(*const CSpeechModel, *mut *mut CSpeechModelInfo) -> c_int
            ),
            speech_model_info_free: req!(
                speech_model_info_free,
                unsafe extern "C" fn(*mut CSpeechModelInfo)
            ),
            speech_model_info_json: req!(
                speech_model_info_json,
                unsafe extern "C" fn(*const CSpeechModelInfo) -> *const c_char
            ),
            speech_option_from_name: req!(
                speech_option_from_name,
                unsafe extern "C" fn(*const c_char, *mut c_int) -> c_int
            ),
            speech_request_new: req!(
                speech_request_new,
                unsafe extern "C" fn(*mut CSpeechModel, *mut *mut CSpeechRequest) -> c_int
            ),
            speech_request_free: req!(
                speech_request_free,
                unsafe extern "C" fn(*mut CSpeechRequest)
            ),
            speech_request_set_audio: req!(
                speech_request_set_audio,
                unsafe extern "C" fn(*mut CSpeechRequest, *const c_float, usize, c_int) -> c_int
            ),
            speech_request_set_string: req!(
                speech_request_set_string,
                unsafe extern "C" fn(*mut CSpeechRequest, c_int, *const c_char) -> c_int
            ),
            speech_request_set_bool: req!(
                speech_request_set_bool,
                unsafe extern "C" fn(*mut CSpeechRequest, c_int, c_int) -> c_int
            ),
            speech_request_set_int: opt!(
                speech_request_set_int,
                unsafe extern "C" fn(*mut CSpeechRequest, c_int, i64) -> c_int
            ),
            speech_transcribe: req!(
                speech_transcribe,
                unsafe extern "C" fn(*mut CSpeechRequest) -> c_int
            ),
            speech_request_result: req!(
                speech_request_result,
                unsafe extern "C" fn(*const CSpeechRequest) -> *const CSpeechResult
            ),
            speech_result_text: req!(
                speech_result_text,
                unsafe extern "C" fn(*const CSpeechResult) -> *const c_char
            ),
            speech_result_stop: req!(
                speech_result_stop,
                unsafe extern "C" fn(*const CSpeechResult) -> c_int
            ),
            speech_result_segment_count: req!(
                speech_result_segment_count,
                unsafe extern "C" fn(*const CSpeechResult) -> usize
            ),
            speech_result_segment: req!(
                speech_result_segment,
                unsafe extern "C" fn(
                    *const CSpeechResult,
                    usize,
                    *mut c_double,
                    *mut c_double,
                    *mut *const c_char,
                ) -> c_int
            ),
            speech_detection_start: req!(
                speech_detection_start,
                unsafe extern "C" fn(
                    *mut CSpeechRequest,
                    c_int,
                    *mut *mut CSpeechDetection,
                ) -> c_int
            ),
            speech_detection_push: req!(
                speech_detection_push,
                unsafe extern "C" fn(*mut CSpeechDetection, *const c_float, usize) -> c_int
            ),
            speech_detection_end: req!(
                speech_detection_end,
                unsafe extern "C" fn(*mut CSpeechDetection) -> c_int
            ),
            speech_detection_speaking: req!(
                speech_detection_speaking,
                unsafe extern "C" fn(*const CSpeechDetection, *mut c_double, *mut c_int) -> c_int
            ),
            speech_detection_region_count: req!(
                speech_detection_region_count,
                unsafe extern "C" fn(*const CSpeechDetection) -> usize
            ),
            speech_detection_region: req!(
                speech_detection_region,
                unsafe extern "C" fn(
                    *const CSpeechDetection,
                    usize,
                    *mut c_double,
                    *mut c_double,
                ) -> c_int
            ),
            speech_detection_free: req!(
                speech_detection_free,
                unsafe extern "C" fn(*mut CSpeechDetection)
            ),
            _library: lib,
        };

        Ok(Self {
            api: Arc::new(api),
            loaded_path,
        })
    }

    pub fn version(&self) -> String {
        unsafe { cstr_opt((self.api.speech_version)()).unwrap_or_default() }
    }

    pub fn api_version(&self) -> (i32, i32) {
        unsafe {
            (
                (self.api.speech_api_version_major)(),
                (self.api.speech_api_version_minor)(),
            )
        }
    }

    pub fn api_version_minor(&self) -> i32 {
        self.api.api_version_minor()
    }

    pub fn loaded_path(&self) -> &Path {
        &self.loaded_path
    }

    pub fn load_model(
        &self,
        model_path: &Path,
        params: &LoadParams,
    ) -> Result<SpeechModel, FfiError> {
        let c_path = CString::new(model_path.to_string_lossy().as_ref())?;
        let mut raw_params: *mut CSpeechLoadParams = ptr::null_mut();
        unsafe {
            self.api
                .check((self.api.speech_load_params_new)(&mut raw_params))?;
        }
        let _params_guard = LoadParamsGuard {
            api: &self.api,
            ptr: raw_params,
        };
        if let Some(f) = self.api.speech_load_params_set_device {
            let c_dev = CString::new(params.device.as_str())?;
            unsafe { self.api.check(f(raw_params, c_dev.as_ptr()))? };
        }
        if params.threads > 0 {
            if let Some(f) = self.api.speech_load_params_set_threads {
                unsafe { self.api.check(f(raw_params, params.threads))? };
            }
        }
        if let Some(f) = self.api.speech_load_params_set_warmup {
            unsafe { self.api.check(f(raw_params, i32::from(params.warmup)))? };
        }

        let mut model_ptr: *mut CSpeechModel = ptr::null_mut();
        unsafe {
            let code = (self.api.speech_model_load)(c_path.as_ptr(), raw_params, &mut model_ptr);
            self.api.check(code)?;
        }
        if model_ptr.is_null() {
            return Err(FfiError::Api {
                status: SpeechStatus::Internal,
                option: None,
                message: "speech_model_load returned null model pointer".to_string(),
            });
        }
        let inner = Arc::new(SpeechModelInner {
            api: Arc::clone(&self.api),
            ptr: model_ptr,
        });

        let mut info_ptr: *mut CSpeechModelInfo = ptr::null_mut();
        unsafe {
            self.api
                .check((self.api.speech_model_get_info)(inner.ptr, &mut info_ptr))?;
        }
        let _info_guard = ModelInfoGuard {
            api: &self.api,
            ptr: info_ptr,
        };
        let info_str = if info_ptr.is_null() {
            String::new()
        } else {
            unsafe { cstr_opt((self.api.speech_model_info_json)(info_ptr)).unwrap_or_default() }
        };
        let info: ModelInfoJson = if info_str.is_empty() {
            ModelInfoJson::default()
        } else {
            serde_json::from_str(&info_str)?
        };
        let capabilities = ModelCapabilities::from_info(&info);

        Ok(SpeechModel {
            inner,
            info,
            capabilities,
        })
    }
}

struct SpeechModelInner {
    api: Arc<SpeechApiInner>,
    ptr: *mut CSpeechModel,
}

unsafe impl Send for SpeechModelInner {}
unsafe impl Sync for SpeechModelInner {}

impl Drop for SpeechModelInner {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.api.speech_model_free)(self.ptr) };
        }
    }
}

#[derive(Clone)]
pub struct SpeechModel {
    inner: Arc<SpeechModelInner>,
    info: ModelInfoJson,
    capabilities: ModelCapabilities,
}

impl SpeechModel {
    pub fn info(&self) -> &ModelInfoJson {
        &self.info
    }

    pub fn capabilities(&self) -> &ModelCapabilities {
        &self.capabilities
    }

    pub fn api_version_minor(&self) -> i32 {
        self.inner.api.api_version_minor()
    }

    /// Zero-copy `&[f32]` transcription with automatic `model.options` negotiation.
    pub fn transcribe(
        &self,
        pcm: &[f32],
        sample_rate: u32,
        opts: &TranscribeOptions,
    ) -> Result<TranscribeResult, FfiError> {
        if pcm.is_empty() {
            return Err(FfiError::InvalidAudio("empty PCM slice".into()));
        }
        let api = &self.inner.api;
        let mut req: *mut CSpeechRequest = ptr::null_mut();
        unsafe { api.check((api.speech_request_new)(self.inner.ptr, &mut req))? };

        let _guard = RequestGuard { api, req };
        unsafe {
            api.check((api.speech_request_set_audio)(
                req,
                pcm.as_ptr(),
                pcm.len(),
                sample_rate as c_int,
            ))?;
        }

        let has_keywords = opts
            .keywords
            .as_deref()
            .is_some_and(|k| !k.trim().is_empty())
            && self.capabilities.supports_keywords;

        if has_keywords {
            if let Some(opt_id) = api.resolve_option("keywords")? {
                let c_kw = CString::new(opts.keywords.as_deref().unwrap_or_default())?;
                unsafe { api.check((api.speech_request_set_string)(req, opt_id, c_kw.as_ptr()))? };
            }
        }

        // Haas two-pass keyword decoding is mutually exclusive with timestamps.
        if opts.timestamps && self.capabilities.supports_timestamps && !has_keywords {
            if let Some(opt_id) = api.resolve_option("timestamps")? {
                unsafe { api.check((api.speech_request_set_bool)(req, opt_id, 1))? };
            }
        }

        if let Some(lang) = opts.language.as_deref().filter(|l| !l.trim().is_empty()) {
            if let Some(opt_id) = api.resolve_option("language")? {
                let c_lang = CString::new(lang)?;
                unsafe {
                    api.check((api.speech_request_set_string)(
                        req,
                        opt_id,
                        c_lang.as_ptr(),
                    ))?
                };
            }
        }

        if let (Some(dec), true) = (&opts.decoding, self.capabilities.supports_decoding) {
            if let Some(opt_id) = api.resolve_option("decoding")? {
                let c_dec = CString::new(dec.as_str())?;
                unsafe { api.check((api.speech_request_set_string)(req, opt_id, c_dec.as_ptr()))? };
            }
        }

        if let (Some(decode_on_cpu), true) =
            (opts.decode_on_cpu, self.capabilities.supports_decode_on_cpu)
        {
            if let Some(opt_id) = api.resolve_option("decode_on_cpu")? {
                unsafe {
                    api.check((api.speech_request_set_bool)(
                        req,
                        opt_id,
                        i32::from(decode_on_cpu),
                    ))?
                };
            }
        }

        let api_minor = api.api_version_minor();
        let has_option_manifest = !self.info.options.is_empty();

        if let Some(mode) = opts
            .transcript_mode
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty())
        {
            if should_apply_transcript_mode(
                self.capabilities.supports_transcript_mode,
                has_option_manifest,
                api_minor,
                mode,
            ) {
                if let Some(opt_id) = api.resolve_option_with_fallback(
                    "transcript_mode",
                    SPEECH_OPT_TRANSCRIPT_MODE,
                    API_MINOR_TRANSCRIPT_MODE,
                )? {
                    let c_mode = CString::new(mode)?;
                    unsafe {
                        api.check((api.speech_request_set_string)(
                            req,
                            opt_id,
                            c_mode.as_ptr(),
                        ))?
                    };
                }
            }
        }

        let mut chunk_size_applied = false;
        if let Some(chunk_ms) = opts.chunk_size_ms {
            if should_apply_chunk_size_ms(
                self.capabilities.supports_chunk_size_ms,
                has_option_manifest,
                api_minor,
                chunk_ms,
            ) {
                if let Some(set_int) = api.speech_request_set_int {
                    if let Some(opt_id) = api.resolve_option_with_fallback(
                        "chunk_size_ms",
                        SPEECH_OPT_CHUNK_SIZE_MS,
                        API_MINOR_CHUNK_SIZE_MS,
                    )? {
                        unsafe { api.check(set_int(req, opt_id, i64::from(chunk_ms)))? };
                        chunk_size_applied = true;
                    }
                }
            }
        }

        if let Some(right_ms) = opts.right_context_ms.filter(|_| chunk_size_applied) {
            if should_apply_right_context_ms(
                self.capabilities.supports_right_context_ms,
                has_option_manifest,
                api_minor,
                right_ms,
            ) {
                if let Some(set_int) = api.speech_request_set_int {
                    if let Some(opt_id) = api.resolve_option_with_fallback(
                        "right_context_ms",
                        SPEECH_OPT_RIGHT_CONTEXT_MS,
                        API_MINOR_RIGHT_CONTEXT_MS,
                    )? {
                        unsafe { api.check(set_int(req, opt_id, i64::from(right_ms)))? };
                    }
                }
            }
        }

        if let (Some(voice), true) = (
            opts.voice
                .as_deref()
                .map(str::trim)
                .filter(|v| !v.is_empty()),
            self.capabilities.supports_voice,
        ) {
            if let Some(opt_id) = api.resolve_option("voice")? {
                let c_voice = CString::new(voice)?;
                unsafe {
                    api.check((api.speech_request_set_string)(
                        req,
                        opt_id,
                        c_voice.as_ptr(),
                    ))?
                };
            }
        }

        unsafe { api.check((api.speech_transcribe)(req))? };
        let res = unsafe { (api.speech_request_result)(req) };
        if res.is_null() {
            return Err(FfiError::Api {
                status: SpeechStatus::Internal,
                option: None,
                message: "speech_request_result returned null pointer".to_string(),
            });
        }
        let text = unsafe { cstr_opt((api.speech_result_text)(res)).unwrap_or_default() };
        let stop_code = unsafe { (api.speech_result_stop)(res) };
        let stop_name = unsafe { cstr_opt((api.speech_stop_name)(stop_code)).unwrap_or_default() };
        let seg_count = unsafe { (api.speech_result_segment_count)(res) };
        let mut segments = Vec::with_capacity(seg_count);
        for i in 0..seg_count {
            let (mut s, mut e, mut t_ptr) = (0.0f64, 0.0f64, ptr::null());
            unsafe {
                api.check((api.speech_result_segment)(
                    res, i, &mut s, &mut e, &mut t_ptr,
                ))?;
            }
            segments.push(TranscriptSegment {
                start_sec: s,
                end_sec: e,
                text: unsafe { cstr_opt(t_ptr).unwrap_or_default() },
            });
        }

        Ok(TranscribeResult {
            text,
            segments,
            stop_reason: StopReason::from_name(&stop_name),
        })
    }

    pub fn start_detection(&self, sample_rate: u32) -> Result<SpeechDetection, FfiError> {
        let api = &self.inner.api;
        let mut req: *mut CSpeechRequest = ptr::null_mut();
        unsafe { api.check((api.speech_request_new)(self.inner.ptr, &mut req))? };
        let mut det: *mut CSpeechDetection = ptr::null_mut();
        let res = unsafe {
            api.check((api.speech_detection_start)(
                req,
                sample_rate as c_int,
                &mut det,
            ))
        };
        if let Err(e) = res {
            unsafe { (api.speech_request_free)(req) };
            return Err(e);
        }
        Ok(SpeechDetection {
            model: Arc::clone(&self.inner),
            req,
            det,
        })
    }
}

struct LoadParamsGuard<'a> {
    api: &'a SpeechApiInner,
    ptr: *mut CSpeechLoadParams,
}

impl Drop for LoadParamsGuard<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.api.speech_load_params_free)(self.ptr) };
        }
    }
}

struct ModelInfoGuard<'a> {
    api: &'a SpeechApiInner,
    ptr: *mut CSpeechModelInfo,
}

impl Drop for ModelInfoGuard<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.api.speech_model_info_free)(self.ptr) };
        }
    }
}

struct RequestGuard<'a> {
    api: &'a SpeechApiInner,
    req: *mut CSpeechRequest,
}

impl Drop for RequestGuard<'_> {
    fn drop(&mut self) {
        if !self.req.is_null() {
            unsafe { (self.api.speech_request_free)(self.req) };
        }
    }
}

/// Streaming Silero-VAD detection session with guaranteed teardown order before `SpeechModel`.
pub struct SpeechDetection {
    model: Arc<SpeechModelInner>,
    req: *mut CSpeechRequest,
    det: *mut CSpeechDetection,
}

// SAFETY: `SpeechDetection` exclusively owns its C-API request/detection handles,
// all mutating operations require `&mut self`, and `Arc<SpeechModelInner>` keeps
// the underlying speech.cpp library alive until after `Drop`.
unsafe impl Send for SpeechDetection {}

impl SpeechDetection {
    pub fn push(&mut self, pcm: &[f32]) -> Result<(), FfiError> {
        let api = &self.model.api;
        unsafe {
            api.check((api.speech_detection_push)(
                self.det,
                pcm.as_ptr(),
                pcm.len(),
            ))?
        };
        Ok(())
    }

    pub fn end(&mut self) -> Result<(), FfiError> {
        let api = &self.model.api;
        unsafe { api.check((api.speech_detection_end)(self.det))? };
        Ok(())
    }

    pub fn speaking(&self) -> (bool, f64, bool) {
        let api = &self.model.api;
        let (mut start_sec, mut kept) = (0.0f64, 0i32);
        let active =
            unsafe { (api.speech_detection_speaking)(self.det, &mut start_sec, &mut kept) };
        (active != 0, start_sec, kept != 0)
    }

    pub fn region_count(&self) -> usize {
        unsafe { (self.model.api.speech_detection_region_count)(self.det) }
    }

    pub fn region(&self, index: usize) -> Result<(f64, f64), FfiError> {
        let (mut start, mut end) = (0.0f64, 0.0f64);
        unsafe {
            self.model
                .api
                .check((self.model.api.speech_detection_region)(
                    self.det, index, &mut start, &mut end,
                ))?;
        }
        Ok((start, end))
    }
}

impl Drop for SpeechDetection {
    fn drop(&mut self) {
        let api = &self.model.api;
        if !self.det.is_null() {
            unsafe { (api.speech_detection_free)(self.det) };
        }
        if !self.req.is_null() {
            unsafe { (api.speech_request_free)(self.req) };
        }
    }
}

unsafe fn cstr_opt(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        None
    } else {
        Some(CStr::from_ptr(ptr).to_string_lossy().into_owned())
    }
}

fn candidate_library_paths(explicit: Option<&Path>) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(p) = explicit {
        paths.push(p.to_path_buf());
    }
    if let Ok(env_p) = std::env::var("OHV_SPEECH_LIB_PATH") {
        if !env_p.trim().is_empty() {
            paths.push(PathBuf::from(env_p));
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            paths.push(PathBuf::from(local).join("Programs/speech.cpp/current/speech.dll"));
        }
        paths.push(PathBuf::from("speech.dll"));
    }
    #[cfg(target_os = "linux")]
    {
        paths.push(PathBuf::from("libspeech.so.4"));
        paths.push(PathBuf::from("libspeech.so"));
    }
    #[cfg(target_os = "macos")]
    {
        paths.push(PathBuf::from("libspeech.4.dylib"));
        paths.push(PathBuf::from("libspeech.dylib"));
    }
    paths
}

fn should_apply_transcript_mode(
    declared: bool,
    has_option_manifest: bool,
    api_minor: i32,
    mode: &str,
) -> bool {
    if declared {
        return true;
    }
    !has_option_manifest
        && api_minor >= API_MINOR_TRANSCRIPT_MODE
        && !mode.eq_ignore_ascii_case("verbatim")
}

fn should_apply_chunk_size_ms(
    declared: bool,
    has_option_manifest: bool,
    api_minor: i32,
    chunk_size_ms: i32,
) -> bool {
    if chunk_size_ms <= 0 {
        return false;
    }
    declared || (!has_option_manifest && api_minor >= API_MINOR_CHUNK_SIZE_MS)
}

fn should_apply_right_context_ms(
    declared: bool,
    has_option_manifest: bool,
    api_minor: i32,
    right_context_ms: i32,
) -> bool {
    if right_context_ms < 0 {
        return false;
    }
    if declared {
        return true;
    }
    !has_option_manifest && api_minor >= API_MINOR_RIGHT_CONTEXT_MS && right_context_ms > 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn option_ids_and_api_minor_constants_match_speech_h() {
        assert_eq!(EXPECTED_API_MAJOR, 4);
        assert_eq!(API_MINOR_CHUNK_SIZE_MS, 4);
        assert_eq!(API_MINOR_TRANSCRIPT_MODE, 5);
        assert_eq!(API_MINOR_RIGHT_CONTEXT_MS, 8);
        assert_eq!(SPEECH_OPT_CHUNK_SIZE_MS, 76);
        assert_eq!(SPEECH_OPT_TRANSCRIPT_MODE, 77);
        assert_eq!(SPEECH_OPT_RIGHT_CONTEXT_MS, 86);
    }

    #[test]
    fn capabilities_from_v10_model_info_json() {
        let json = r#"{
            "name": "Haas-616M-ja-v1.0",
            "architecture": "haas",
            "task": "transcribe",
            "sample_rate": 16000,
            "options": [
                {"name": "keywords", "type": "string", "required": false},
                {"name": "timestamps", "type": "bool"},
                {"name": "decoding", "type": "string"},
                {"name": "decode_on_cpu", "type": "bool"}
            ]
        }"#;
        let info: ModelInfoJson = serde_json::from_str(json).expect("parse v1.0 info");
        let caps = ModelCapabilities::from_info(&info);
        assert!(caps.supports_keywords);
        assert!(caps.supports_timestamps);
        assert!(caps.supports_decoding);
        assert!(caps.supports_decode_on_cpu);
        assert!(!caps.supports_vad_options);
        assert!(!caps.supports_transcript_mode);
        assert!(!caps.supports_chunk_size_ms);
        assert!(!caps.supports_right_context_ms);
        assert!(!caps.supports_voice);
        assert!(caps.transcript_modes.is_empty());
    }

    #[test]
    fn capabilities_from_v15_model_info_json_with_choices() {
        let json = r#"{
            "name": "Haas-629M-ja-v1.5",
            "architecture": "haas",
            "task": "transcribe",
            "sample_rate": 16000,
            "options": [
                {"name": "keywords", "type": "string"},
                {"name": "timestamps", "type": "bool"},
                {"name": "transcript_mode", "type": "string", "choices": ["verbatim", "intended"]},
                {"name": "chunk_size_ms", "type": "int"},
                {"name": "right_context_ms", "type": "int"},
                {"name": "voice", "type": "string", "choices": ["speaker_a"]}
            ]
        }"#;
        let info: ModelInfoJson = serde_json::from_str(json).expect("parse v1.5 info");
        let caps = ModelCapabilities::from_info(&info);
        assert!(caps.supports_keywords);
        assert!(caps.supports_timestamps);
        assert!(caps.supports_transcript_mode);
        assert!(caps.supports_chunk_size_ms);
        assert!(caps.supports_right_context_ms);
        assert!(caps.supports_voice);
        assert_eq!(caps.transcript_modes, vec!["verbatim", "intended"]);
    }

    #[test]
    fn transcribe_options_defaults_and_serde_backwards_compat() {
        let def = TranscribeOptions::default();
        assert_eq!(def.language, None);
        assert!(!def.timestamps);
        assert_eq!(def.keywords, None);
        assert_eq!(def.decoding, None);
        assert_eq!(def.decode_on_cpu, None);
        assert_eq!(def.transcript_mode, None);
        assert_eq!(def.chunk_size_ms, None);
        assert_eq!(def.right_context_ms, None);
        assert_eq!(def.voice, None);

        let legacy_json = r#"{"language":"ja","timestamps":true,"keywords":"foo","decoding":"greedy","decode_on_cpu":false}"#;
        let parsed: TranscribeOptions =
            serde_json::from_str(legacy_json).expect("parse legacy options");
        assert_eq!(parsed.language.as_deref(), Some("ja"));
        assert!(parsed.timestamps);
        assert_eq!(parsed.keywords.as_deref(), Some("foo"));
        assert_eq!(parsed.decoding.as_deref(), Some("greedy"));
        assert_eq!(parsed.decode_on_cpu, Some(false));
        assert_eq!(parsed.transcript_mode, None);
        assert_eq!(parsed.chunk_size_ms, None);
        assert_eq!(parsed.right_context_ms, None);
        assert_eq!(parsed.voice, None);

        let empty: TranscribeOptions = serde_json::from_str("{}").expect("parse empty options");
        assert_eq!(empty, TranscribeOptions::default());
    }

    #[test]
    fn option_negotiation_guards_older_dlls_and_undeclared_models() {
        // Declared on model: always apply valid values.
        assert!(should_apply_transcript_mode(true, true, 0, "verbatim"));
        assert!(should_apply_transcript_mode(true, true, 8, "intended"));
        assert!(should_apply_chunk_size_ms(true, true, 4, 160));
        assert!(!should_apply_chunk_size_ms(true, true, 8, 0));
        assert!(!should_apply_chunk_size_ms(true, true, 8, -80));
        assert!(should_apply_right_context_ms(true, true, 8, 0));
        assert!(should_apply_right_context_ms(true, true, 8, 640));
        assert!(!should_apply_right_context_ms(true, true, 8, -1));

        // Populated manifest that omits the option (e.g. Haas v1.0 on speech.cpp 4.8): never send.
        assert!(!should_apply_transcript_mode(false, true, 8, "intended"));
        assert!(!should_apply_chunk_size_ms(false, true, 8, 160));
        assert!(!should_apply_right_context_ms(false, true, 8, 640));

        // Empty manifest: gate on API minor version AND non-neutral value.
        assert!(!should_apply_transcript_mode(false, false, 4, "intended"));
        assert!(!should_apply_transcript_mode(false, false, 5, "verbatim"));
        assert!(should_apply_transcript_mode(false, false, 5, "intended"));
        assert!(!should_apply_chunk_size_ms(false, false, 3, 160));
        assert!(should_apply_chunk_size_ms(false, false, 4, 160));
        assert!(!should_apply_right_context_ms(false, false, 7, 640));
        assert!(!should_apply_right_context_ms(false, false, 8, 0));
        assert!(should_apply_right_context_ms(false, false, 8, 640));
    }

    #[test]
    fn legacy_model_capabilities_json_deserializes_with_defaults() {
        let legacy = r#"{
            "supports_keywords": true,
            "supports_timestamps": true,
            "supports_decoding": false,
            "supports_decode_on_cpu": false,
            "supports_vad_options": false
        }"#;
        let caps: ModelCapabilities = serde_json::from_str(legacy).expect("parse legacy caps");
        assert!(caps.supports_keywords);
        assert!(caps.supports_timestamps);
        assert!(!caps.supports_transcript_mode);
        assert!(!caps.supports_chunk_size_ms);
        assert!(!caps.supports_right_context_ms);
        assert!(!caps.supports_voice);
        assert!(caps.transcript_modes.is_empty());
    }
}
