//! C-ABI exports for Android NDK / Swift / C++ callers.
//!
//! Every exported function catches Rust panics at the FFI boundary and validates
//! opaque handles, pointers, alignment, and buffer sizes before dereferencing.

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};

use ohv_haas_ternary::TranscriptMode;

use crate::types::{
    serialize_json_or_fallback, EngineState, FinishSessionResult, MobileConfig, MobileFfiError,
    ModelLoadResult, OhvStatus, PushAudioResult, FALLBACK_FINISH_SESSION_ERR_JSON,
    FALLBACK_MODEL_LOAD_ERR_JSON, FALLBACK_PUSH_AUDIO_ERR_JSON, MAX_UTTERANCE_SAMPLES,
};
use crate::{HandleRegistry, MobileVoiceEngine};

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
                return serialize_json_or_fallback(
                    &ModelLoadResult::err(err.to_string()),
                    FALLBACK_MODEL_LOAD_ERR_JSON,
                );
            }
        };
        let path = match cstr_to_str(model_path) {
            Ok(p) => p,
            Err(err) => {
                return serialize_json_or_fallback(
                    &ModelLoadResult::err(err.to_string()),
                    FALLBACK_MODEL_LOAD_ERR_JSON,
                );
            }
        };
        let res = engine.load_model(path);
        serialize_json_or_fallback(&res, FALLBACK_MODEL_LOAD_ERR_JSON)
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
                return serialize_json_or_fallback(
                    &PushAudioResult::error(EngineState::Error, err.to_string()),
                    FALLBACK_PUSH_AUDIO_ERR_JSON,
                );
            }
        };
        let slice = if len == 0 {
            &[]
        } else if samples.is_null() {
            return serialize_json_or_fallback(
                &PushAudioResult::error(EngineState::Error, "null samples pointer with non-zero len"),
                FALLBACK_PUSH_AUDIO_ERR_JSON,
            );
        } else if (samples as usize) % std::mem::align_of::<i16>() != 0 {
            return serialize_json_or_fallback(
                &PushAudioResult::error(EngineState::Error, "unaligned samples pointer for i16 slice"),
                FALLBACK_PUSH_AUDIO_ERR_JSON,
            );
        } else if len > MAX_UTTERANCE_SAMPLES {
            return serialize_json_or_fallback(
                &PushAudioResult::error(
                    EngineState::Error,
                    format!(
                        "samples len {len} exceeds maximum utterance limit of {MAX_UTTERANCE_SAMPLES}"
                    ),
                ),
                FALLBACK_PUSH_AUDIO_ERR_JSON,
            );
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
        serialize_json_or_fallback(&res, FALLBACK_PUSH_AUDIO_ERR_JSON)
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
                return serialize_json_or_fallback(
                    &FinishSessionResult::err(err.to_string(), 0.0),
                    FALLBACK_FINISH_SESSION_ERR_JSON,
                );
            }
        };
        let res = engine.finish_session_structured();
        serialize_json_or_fallback(&res, FALLBACK_FINISH_SESSION_ERR_JSON)
    }))
    .unwrap_or_else(|_| {
        r#"{"committedText":"","rawText":"","elapsedMs":0.0,"error":"internal panic"}"#.to_owned()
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
