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

mod audio;
#[cfg(feature = "c-abi")]
mod c_abi;
mod engine;
mod types;

#[cfg(target_os = "android")]
pub mod jni_bridge;

pub use ohv_format_fast::{
    FastLexicon, FormatOutput, FormatProfile, FormattingPipeline, LexiconEntry, Tier0Config,
};
pub use ohv_haas_ternary::TranscriptMode;

#[cfg(feature = "c-abi")]
pub use c_abi::*;
#[cfg(any(feature = "c-abi", target_os = "android"))]
pub(crate) use engine::HandleRegistry;
pub use engine::MobileVoiceEngine;
pub use types::{
    EngineState, FinishSessionResult, MobileConfig, MobileFfiError, ModelLoadResult, OhvStatus,
    PushAudioResult, DEFAULT_MAX_RECORDING_SECONDS, DEFAULT_SAMPLE_RATE_HZ, DEFAULT_VAD_PREROLL_MS,
    DEFAULT_VAD_SILENCE_MS, DEFAULT_VAD_SPEECH_RATIO, DEFAULT_VAD_THRESHOLD, M3E_TOKENS_JSON,
    MAX_UTTERANCE_SAMPLES, TRIM_LEVEL_DROP_MODEL, TRIM_LEVEL_SHRINK_BUFFERS,
};

// ============================================================================
// Optional UniFFI Scaffolding (Kotlin / Swift bindings)
// ============================================================================

#[cfg(feature = "uniffi-bindings")]
uniffi::setup_scaffolding!();

#[cfg(test)]
mod tests {
    use std::path::Path;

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
    fn config_validation_rejects_zero_rate_and_invalid_vad_threshold() {
        let zero_rate = MobileConfig {
            sample_rate_hz: 0,
            ..MobileConfig::default()
        };
        assert!(matches!(
            MobileVoiceEngine::new(zero_rate),
            Err(MobileFfiError::InvalidArgument(_))
        ));

        let neg_vad = MobileConfig {
            vad_threshold: -0.01,
            ..MobileConfig::default()
        };
        assert!(matches!(
            MobileVoiceEngine::new(neg_vad),
            Err(MobileFfiError::InvalidArgument(_))
        ));

        let nan_vad = MobileConfig {
            vad_threshold: f32::NAN,
            ..MobileConfig::default()
        };
        assert!(matches!(
            MobileVoiceEngine::new(nan_vad),
            Err(MobileFfiError::InvalidArgument(_))
        ));
    }

    #[test]
    fn fallback_json_constants_are_valid_json() {
        let load: ModelLoadResult = serde_json::from_str(types::FALLBACK_MODEL_LOAD_ERR_JSON)
            .expect("fallback model load json");
        assert!(!load.ok);
        assert!(load.error.is_some());

        let push: PushAudioResult = serde_json::from_str(types::FALLBACK_PUSH_AUDIO_ERR_JSON)
            .expect("fallback push audio json");
        assert_eq!(push.state, EngineState::Error);
        assert!(push.error.is_some());

        let fin: FinishSessionResult =
            serde_json::from_str(types::FALLBACK_FINISH_SESSION_ERR_JSON)
                .expect("fallback finish session json");
        assert!(fin.error.is_some());
    }

    #[cfg(feature = "c-abi")]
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

    #[cfg(feature = "c-abi")]
    #[test]
    fn c_abi_push_pcm16_rejects_unaligned_and_oversized_buffers_safely() {
        use std::ffi::CStr;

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

    #[cfg(feature = "c-abi")]
    #[test]
    fn c_abi_load_model_rejects_invalid_handle_and_null_path() {
        use std::ffi::CStr;

        let ptr_bad_handle = ohv_mobile_load_model(0, std::ptr::null());
        assert!(!ptr_bad_handle.is_null());
        let json_bad_handle = unsafe { CStr::from_ptr(ptr_bad_handle) }
            .to_str()
            .expect("valid utf8")
            .to_owned();
        ohv_mobile_free_string(ptr_bad_handle);
        let res_bad_handle: ModelLoadResult =
            serde_json::from_str(&json_bad_handle).expect("parse load model result");
        assert!(!res_bad_handle.ok);
        assert!(res_bad_handle.error.is_some());

        let handle = ohv_mobile_create(std::ptr::null());
        assert_ne!(handle, 0);
        let ptr_null_path = ohv_mobile_load_model(handle, std::ptr::null());
        assert!(!ptr_null_path.is_null());
        let json_null_path = unsafe { CStr::from_ptr(ptr_null_path) }
            .to_str()
            .expect("valid utf8")
            .to_owned();
        ohv_mobile_free_string(ptr_null_path);
        let res_null_path: ModelLoadResult =
            serde_json::from_str(&json_null_path).expect("parse null path result");
        assert!(!res_null_path.ok);
        assert!(res_null_path.error.is_some());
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
        use std::ffi::CString;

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
