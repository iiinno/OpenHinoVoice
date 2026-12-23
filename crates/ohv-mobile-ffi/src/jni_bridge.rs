//! Android JNI bridge for `dev.openhinovoice.ffi.NativeVoiceBridge`.
//!
//! All exported JNI entrypoints are wrapped in `std::panic::catch_unwind` so
//! Rust panics can never unwind across the JNI boundary. Engine instances are
//! referenced through the global non-zero `u64` [`HandleRegistry`], eliminating
//! raw-pointer UAF and double-free hazards.

use std::cell::RefCell;
use std::panic::{catch_unwind, AssertUnwindSafe};

use jni::objects::{JClass, JShortArray, JString};
use jni::sys::{jboolean, jint, jlong, jstring, JNI_FALSE, JNI_TRUE};
use jni::JNIEnv;

use crate::types::{
    serialize_json_or_fallback, FALLBACK_FINISH_SESSION_ERR_JSON, FALLBACK_MODEL_LOAD_ERR_JSON,
    FALLBACK_PUSH_AUDIO_ERR_JSON,
};
use crate::{
    EngineState, FinishSessionResult, HandleRegistry, MobileConfig, MobileVoiceEngine,
    ModelLoadResult, PushAudioResult, M3E_TOKENS_JSON, MAX_UTTERANCE_SAMPLES,
};

const INITIAL_PCM16_SCRATCH_CAP: usize = 4096;
const MAX_RETAINED_PCM16_SCRATCH_CAP: usize = 65_536;

thread_local! {
    /// Reusable per-thread `i16` scratch buffer for `nativePushPcm16` so the
    /// `AudioRecord` capture thread avoids heap allocations on every audio frame.
    static PCM16_SCRATCH: RefCell<Vec<i16>> = RefCell::new(Vec::with_capacity(INITIAL_PCM16_SCRATCH_CAP));
}

fn clear_pending_exception(env: &mut JNIEnv<'_>) {
    if matches!(env.exception_check(), Ok(true)) {
        let _ = env.exception_clear();
    }
}

fn jlong_to_handle(handle: jlong) -> Option<u64> {
    u64::try_from(handle).ok().filter(|&id| id != 0)
}

fn jstring_to_rust<'local>(
    env: &mut JNIEnv<'local>,
    input: JString<'local>,
) -> Result<String, String> {
    if input.is_null() {
        return Err("null JString".to_owned());
    }
    env.get_string(&input).map(String::from).map_err(|e| {
        clear_pending_exception(env);
        format!("failed to read JString: {e}")
    })
}

fn rust_to_jstring<'local>(env: &mut JNIEnv<'local>, value: &str) -> jstring {
    clear_pending_exception(env);
    match env.new_string(value) {
        Ok(s) => s.into_raw(),
        Err(_) => {
            clear_pending_exception(env);
            std::ptr::null_mut()
        }
    }
}

fn with_jshort_array_slice<'local, R>(
    env: &mut JNIEnv<'local>,
    samples: JShortArray<'local>,
    f: impl FnOnce(&[i16]) -> R,
) -> Result<R, String> {
    if samples.is_null() {
        return Ok(f(&[]));
    }
    let len = env.get_array_length(&samples).map_err(|e| {
        clear_pending_exception(env);
        format!("failed to get JShortArray length: {e}")
    })?;
    if len <= 0 {
        return Ok(f(&[]));
    }
    let len_usize = len as usize;
    if len_usize > MAX_UTTERANCE_SAMPLES {
        return Err(format!(
            "JShortArray length {len_usize} exceeds maximum limit of {MAX_UTTERANCE_SAMPLES}"
        ));
    }
    PCM16_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < len_usize {
            buf.resize(len_usize, 0);
        }
        let read_res = env.get_short_array_region(&samples, 0, &mut buf[..len_usize]);
        if let Err(e) = read_res {
            clear_pending_exception(env);
            return Err(format!("failed to read JShortArray region: {e}"));
        }
        let out = f(&buf[..len_usize]);
        if buf.capacity() > MAX_RETAINED_PCM16_SCRATCH_CAP {
            buf.clear();
            buf.shrink_to(INITIAL_PCM16_SCRATCH_CAP);
        }
        Ok(out)
    })
}

/// `external fun nativeCreateEngine(configJson: String?): Long`
#[no_mangle]
pub extern "system" fn Java_dev_openhinovoice_ffi_NativeVoiceBridge_nativeCreateEngine<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    config_json: JString<'local>,
) -> jlong {
    catch_unwind(AssertUnwindSafe(|| {
        let config = if config_json.is_null() {
            MobileConfig::default()
        } else {
            let Ok(raw) = jstring_to_rust(&mut env, config_json) else {
                return 0;
            };
            if raw.trim().is_empty() {
                MobileConfig::default()
            } else {
                match serde_json::from_str::<MobileConfig>(&raw) {
                    Ok(cfg) => cfg,
                    Err(_) => return 0,
                }
            }
        };

        let Ok(engine) = MobileVoiceEngine::new(config) else {
            return 0;
        };
        let Ok(handle) = HandleRegistry::global().insert(engine) else {
            return 0;
        };
        i64::try_from(handle).unwrap_or(0)
    }))
    .unwrap_or(0)
}

/// `external fun nativeDestroyEngine(handle: Long)`
#[no_mangle]
pub extern "system" fn Java_dev_openhinovoice_ffi_NativeVoiceBridge_nativeDestroyEngine<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Some(id) = jlong_to_handle(handle) {
            let _ = HandleRegistry::global().remove(id);
        }
    }));
}

/// `external fun nativeLoadModel(handle: Long, modelPath: String): String`
///
/// Returns JSON `{ok, error?, loadMs?}`.
#[no_mangle]
pub extern "system" fn Java_dev_openhinovoice_ffi_NativeVoiceBridge_nativeLoadModel<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    model_path: JString<'local>,
) -> jstring {
    let json = catch_unwind(AssertUnwindSafe(|| {
        let Some(id) = jlong_to_handle(handle) else {
            return serialize_json_or_fallback(
                &ModelLoadResult::err("invalid engine handle"),
                FALLBACK_MODEL_LOAD_ERR_JSON,
            );
        };
        let engine = match HandleRegistry::global().get(id) {
            Ok(e) => e,
            Err(err) => {
                return serialize_json_or_fallback(
                    &ModelLoadResult::err(err.to_string()),
                    FALLBACK_MODEL_LOAD_ERR_JSON,
                );
            }
        };
        let path = match jstring_to_rust(&mut env, model_path) {
            Ok(p) => p,
            Err(err) => {
                return serialize_json_or_fallback(
                    &ModelLoadResult::err(err),
                    FALLBACK_MODEL_LOAD_ERR_JSON,
                );
            }
        };
        let res = engine.load_model(path);
        serialize_json_or_fallback(&res, FALLBACK_MODEL_LOAD_ERR_JSON)
    }))
    .unwrap_or_else(|_| r#"{"ok":false,"error":"internal panic in nativeLoadModel"}"#.to_owned());

    rust_to_jstring(&mut env, &json)
}

/// `external fun nativeIsModelLoaded(handle: Long): Boolean`
#[no_mangle]
pub extern "system" fn Java_dev_openhinovoice_ffi_NativeVoiceBridge_nativeIsModelLoaded<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
) -> jboolean {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(id) = jlong_to_handle(handle) else {
            return JNI_FALSE;
        };
        match HandleRegistry::global().get(id) {
            Ok(engine) if engine.is_model_loaded() => JNI_TRUE,
            _ => JNI_FALSE,
        }
    }))
    .unwrap_or(JNI_FALSE)
}

/// `external fun nativeStartSession(handle: Long): Boolean`
#[no_mangle]
pub extern "system" fn Java_dev_openhinovoice_ffi_NativeVoiceBridge_nativeStartSession<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
) -> jboolean {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(id) = jlong_to_handle(handle) else {
            return JNI_FALSE;
        };
        match HandleRegistry::global().get(id) {
            Ok(engine) if engine.start_session().is_ok() => JNI_TRUE,
            _ => JNI_FALSE,
        }
    }))
    .unwrap_or(JNI_FALSE)
}

/// `external fun nativePushPcm16(handle: Long, samples: ShortArray): String`
///
/// Returns JSON `{state, rms, speechActive, vadCommitted, partialText, committedText, rawText, error?}`.
#[no_mangle]
pub extern "system" fn Java_dev_openhinovoice_ffi_NativeVoiceBridge_nativePushPcm16<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    samples: JShortArray<'local>,
) -> jstring {
    let json = catch_unwind(AssertUnwindSafe(|| {
        let Some(id) = jlong_to_handle(handle) else {
            return serialize_json_or_fallback(
                &PushAudioResult::error(EngineState::Error, "invalid engine handle"),
                FALLBACK_PUSH_AUDIO_ERR_JSON,
            );
        };
        let engine = match HandleRegistry::global().get(id) {
            Ok(e) => e,
            Err(err) => {
                return serialize_json_or_fallback(
                    &PushAudioResult::error(EngineState::Error, err.to_string()),
                    FALLBACK_PUSH_AUDIO_ERR_JSON,
                );
            }
        };
        let res = match with_jshort_array_slice(&mut env, samples, |pcm16| engine.push_pcm16(pcm16)) {
            Ok(Ok(r)) => r,
            Ok(Err(err)) => PushAudioResult::error(EngineState::Error, err.to_string()),
            Err(err) => PushAudioResult::error(EngineState::Error, err),
        };
        serialize_json_or_fallback(&res, FALLBACK_PUSH_AUDIO_ERR_JSON)
    }))
    .unwrap_or_else(|_| {
        r#"{"state":"error","rms":0.0,"speechActive":false,"vadCommitted":false,"partialText":"","committedText":"","rawText":"","error":"internal panic in nativePushPcm16"}"#
            .to_owned()
    });

    rust_to_jstring(&mut env, &json)
}

/// `external fun nativeFinishSession(handle: Long): String`
///
/// Returns JSON `{committedText, rawText, elapsedMs, error?}`.
#[no_mangle]
pub extern "system" fn Java_dev_openhinovoice_ffi_NativeVoiceBridge_nativeFinishSession<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
) -> jstring {
    let json = catch_unwind(AssertUnwindSafe(|| {
        let Some(id) = jlong_to_handle(handle) else {
            return serialize_json_or_fallback(
                &FinishSessionResult::err("invalid engine handle", 0.0),
                FALLBACK_FINISH_SESSION_ERR_JSON,
            );
        };
        let engine = match HandleRegistry::global().get(id) {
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
        r#"{"committedText":"","rawText":"","elapsedMs":0.0,"error":"internal panic in nativeFinishSession"}"#
            .to_owned()
    });

    rust_to_jstring(&mut env, &json)
}

/// `external fun nativeCancelSession(handle: Long)`
#[no_mangle]
pub extern "system" fn Java_dev_openhinovoice_ffi_NativeVoiceBridge_nativeCancelSession<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Some(id) = jlong_to_handle(handle) {
            if let Ok(engine) = HandleRegistry::global().get(id) {
                engine.cancel_session();
            }
        }
    }));
}

/// `external fun nativeTrimMemory(handle: Long, level: Int)`
#[no_mangle]
pub extern "system" fn Java_dev_openhinovoice_ffi_NativeVoiceBridge_nativeTrimMemory<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    level: jint,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Some(id) = jlong_to_handle(handle) {
            if let Ok(engine) = HandleRegistry::global().get(id) {
                engine.trim_memory(level);
            }
        }
    }));
}

/// `external fun nativeUpdateLexicon(handle: Long, lexiconJson: String): Boolean`
#[no_mangle]
pub extern "system" fn Java_dev_openhinovoice_ffi_NativeVoiceBridge_nativeUpdateLexicon<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    lexicon_json: JString<'local>,
) -> jboolean {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(id) = jlong_to_handle(handle) else {
            return JNI_FALSE;
        };
        let Ok(engine) = HandleRegistry::global().get(id) else {
            return JNI_FALSE;
        };
        let Ok(raw) = jstring_to_rust(&mut env, lexicon_json) else {
            return JNI_FALSE;
        };
        if engine.update_lexicon_json(&raw).is_ok() {
            JNI_TRUE
        } else {
            JNI_FALSE
        }
    }))
    .unwrap_or(JNI_FALSE)
}

/// `external fun nativeUpdateConfig(handle: Long, configJson: String): Boolean`
#[no_mangle]
pub extern "system" fn Java_dev_openhinovoice_ffi_NativeVoiceBridge_nativeUpdateConfig<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    config_json: JString<'local>,
) -> jboolean {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(id) = jlong_to_handle(handle) else {
            return JNI_FALSE;
        };
        let Ok(engine) = HandleRegistry::global().get(id) else {
            return JNI_FALSE;
        };
        let Ok(raw) = jstring_to_rust(&mut env, config_json) else {
            return JNI_FALSE;
        };
        if engine.update_config_json(&raw).is_ok() {
            JNI_TRUE
        } else {
            JNI_FALSE
        }
    }))
    .unwrap_or(JNI_FALSE)
}

/// `external fun nativeGetM3eTokensJson(): String`
#[no_mangle]
pub extern "system" fn Java_dev_openhinovoice_ffi_NativeVoiceBridge_nativeGetM3eTokensJson<
    'local,
>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> jstring {
    let tokens = catch_unwind(AssertUnwindSafe(|| M3E_TOKENS_JSON)).unwrap_or("{}");
    rust_to_jstring(&mut env, tokens)
}
