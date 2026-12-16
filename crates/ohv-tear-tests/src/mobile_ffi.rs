//! anomalyco/tear model-based state-machine test suite for `ohv-mobile-ffi`.
//!
//! Exercises BOTH the real C-ABI boundary (`ohv_mobile_create`, `ohv_mobile_destroy`,
//! `ohv_mobile_start_session`, `ohv_mobile_push_pcm16`, `ohv_mobile_finish_session`,
//! `ohv_mobile_cancel_session`, `ohv_mobile_trim_memory`, `ohv_mobile_free_string`)
//! and the Rust `MobileVoiceEngine` façade:
//! - Valid Tap-to-Toggle state transitions (`Idle` <-> `Listening`, `Error` recovery)
//! - Silence & speech PCM16 bursts + zero-length chunks + VAD auto-commit behavior
//! - Android memory-trim recovery (`trim_memory(5 | 15 | 80)`)
//! - Lexicon updates (`update_lexicon_json` + `format_text`) & invalid JSON rejection
//! - Config updates (`update_config_json`) & invalid config rejection
//! - Invalid / stale / zero handle safety with zero panics
//! - M3E design tokens JSON integrity (`brandSeed == "#BC002D"`)

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::ptr;

use ohv_mobile_ffi::{
    ohv_mobile_cancel_session, ohv_mobile_create, ohv_mobile_destroy, ohv_mobile_finish_session,
    ohv_mobile_free_string, ohv_mobile_push_pcm16, ohv_mobile_start_session,
    ohv_mobile_trim_memory, EngineState, FinishSessionResult, MobileConfig, MobileVoiceEngine,
    OhvStatus, PushAudioResult, MAX_UTTERANCE_SAMPLES,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tear_host::{
    expect_eq, Choice, Failure, Host, HostCtx, Hosts, Sent, Test, TestInfo, World,
};

const BUG_STALE_BUFFER: &str = "mobile-stale-buffer-after-cancel";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MobileFfiAction {
    StartSession,
    PushSilenceBurst(usize),
    PushSpeechBurst(usize),
    PushEmptyChunk,
    FinishSession,
    CancelSession,
    TrimMemory(i32),
    UpdateLexiconValid(u8),
    UpdateLexiconInvalid,
    UpdateConfig(u8),
    InvalidHandleProbe,
    VerifyM3eTokens,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct MobileFfiSnapshot {
    pub state: String,
    pub handle_nonzero: bool,
    pub buffered_samples: usize,
    pub lexicon_terms: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct MobileFfiOracle {
    pub steps: usize,
}

pub struct MobileFfiApp {
    handle: u64,
    engine: MobileVoiceEngine,
    stale_handles: Vec<u64>,
    expected_state: EngineState,
    expected_buffered: usize,
    expected_speech_detected: bool,
    expected_silence_samples: usize,
    expected_lexicon_terms: usize,
    last_error: Option<String>,
    plant_stale_buffer_bug: bool,
}

impl Drop for MobileFfiApp {
    fn drop(&mut self) {
        if self.handle != 0 {
            let _ = ohv_mobile_destroy(self.handle);
            self.handle = 0;
        }
    }
}

unsafe fn take_c_string(ptr: *mut c_char) -> Result<String, String> {
    if ptr.is_null() {
        return Err("C-ABI returned null output string".to_owned());
    }
    let res = CStr::from_ptr(ptr)
        .to_str()
        .map(|s| s.to_owned())
        .map_err(|e| format!("invalid UTF-8 from C-ABI: {e}"));
    ohv_mobile_free_string(ptr);
    res
}

fn create_handle(config: Option<&MobileConfig>) -> Result<u64, String> {
    let handle = match config {
        None => ohv_mobile_create(ptr::null()),
        Some(cfg) => {
            let json = serde_json::to_string(cfg).map_err(|e| e.to_string())?;
            let cstr = CString::new(json).map_err(|e| e.to_string())?;
            ohv_mobile_create(cstr.as_ptr())
        }
    };
    if handle == 0 {
        return Err("ohv_mobile_create returned 0 handle".to_owned());
    }
    Ok(handle)
}

impl MobileFfiApp {
    fn new(plant_stale_buffer_bug: bool) -> Result<Self, Failure> {
        let handle = create_handle(None).map_err(|e| Failure::assert("create-handle", e))?;
        let engine = MobileVoiceEngine::new(MobileConfig::default())
            .map_err(|e| Failure::assert("create-engine", e.to_string()))?;
        Ok(Self {
            handle,
            engine,
            stale_handles: Vec::new(),
            expected_state: EngineState::Idle,
            expected_buffered: 0,
            expected_speech_detected: false,
            expected_silence_samples: 0,
            expected_lexicon_terms: 0,
            last_error: None,
            plant_stale_buffer_bug,
        })
    }

    fn recreate_handle(&mut self, config: Option<&MobileConfig>) -> Result<(), String> {
        if self.handle != 0 {
            let old = self.handle;
            let status = ohv_mobile_destroy(old);
            if status != OhvStatus::Ok as i32 {
                return Err(format!("ohv_mobile_destroy({old}) failed: status={status}"));
            }
            let dup = ohv_mobile_destroy(old);
            if dup != OhvStatus::InvalidHandle as i32 {
                return Err(format!(
                    "double destroy({old}) returned {dup}, expected InvalidHandle"
                ));
            }
            self.stale_handles.push(old);
            if self.stale_handles.len() > 16 {
                self.stale_handles.remove(0);
            }
            self.handle = 0;
        }

        let cfg = config.cloned().unwrap_or_default();
        self.handle = create_handle(Some(&cfg))?;
        self.engine = MobileVoiceEngine::new(cfg).map_err(|e| e.to_string())?;
        self.expected_state = EngineState::Idle;
        self.expected_buffered = 0;
        self.expected_speech_detected = false;
        self.expected_silence_samples = 0;
        self.expected_lexicon_terms = 0;
        Ok(())
    }

    fn push_pcm(&mut self, pcm: &[i16]) -> Result<String, String> {
        let ptr_samples = if pcm.is_empty() {
            ptr::null()
        } else {
            pcm.as_ptr()
        };

        // Exercise C-ABI
        let out_ptr = ohv_mobile_push_pcm16(self.handle, ptr_samples, pcm.len());
        // SAFETY: `ohv_mobile_push_pcm16` always allocates a CString.
        let c_json = unsafe { take_c_string(out_ptr)? };
        let c_res: PushAudioResult = serde_json::from_str(&c_json)
            .map_err(|e| format!("failed to parse C-ABI PushAudioResult JSON: {e}"))?;

        // Mirror on Rust MobileVoiceEngine
        let r_res = self
            .engine
            .push_pcm16(pcm)
            .map_err(|e| format!("rust push_pcm16 error: {e}"))?;

        if c_res.state != r_res.state
            || c_res.speech_active != r_res.speech_active
            || c_res.vad_committed != r_res.vad_committed
        {
            return Err(format!(
                "C-ABI vs Rust push_pcm16 divergence: c={c_res:?} rust={r_res:?}"
            ));
        }

        if !c_res.rms.is_finite() || c_res.rms < 0.0 {
            return Err(format!("invalid rms from push_pcm16: {}", c_res.rms));
        }

        // Update oracle state from deterministic rules
        if self.expected_state == EngineState::Listening {
            if self.expected_buffered.saturating_add(pcm.len()) > MAX_UTTERANCE_SAMPLES {
                self.expected_state = EngineState::Error;
            } else {
                self.expected_buffered += pcm.len();
                let is_loud = !pcm.is_empty() && c_res.speech_active;
                if is_loud {
                    self.expected_speech_detected = true;
                    self.expected_silence_samples = 0;
                } else if self.expected_speech_detected {
                    self.expected_silence_samples += pcm.len();
                }

                // If VAD auto-commit triggered without a loaded model, engine clears buffer and transitions to Error.
                if c_res.state == EngineState::Error || c_res.vad_committed {
                    self.expected_buffered = 0;
                    self.expected_speech_detected = false;
                    self.expected_silence_samples = 0;
                    self.expected_state = c_res.state;
                }
            }
        }

        Ok(format!("pushed:{}:{:?}", pcm.len(), c_res.state))
    }

    fn apply(&mut self, action: MobileFfiAction) -> Result<String, Failure> {
        let res = match action {
            MobileFfiAction::StartSession => {
                let status = ohv_mobile_start_session(self.handle);
                let r_res = self.engine.start_session();
                if status != OhvStatus::Ok as i32 || r_res.is_err() {
                    Err(format!(
                        "start_session failed: c_status={status}, rust={r_res:?}"
                    ))
                } else {
                    self.expected_state = EngineState::Listening;
                    self.expected_buffered = 0;
                    self.expected_speech_detected = false;
                    self.expected_silence_samples = 0;
                    Ok("session_started".to_owned())
                }
            }
            MobileFfiAction::PushSilenceBurst(len) => {
                let silence = vec![0_i16; len];
                self.push_pcm(&silence)
            }
            MobileFfiAction::PushSpeechBurst(len) => {
                let speech: Vec<i16> = (0..len)
                    .map(|i| if i % 2 == 0 { 4200 } else { -4200 })
                    .collect();
                self.push_pcm(&speech)
            }
            MobileFfiAction::PushEmptyChunk => self.push_pcm(&[]),
            MobileFfiAction::FinishSession => {
                let had_audio = self.expected_buffered > 0;
                let out_ptr = ohv_mobile_finish_session(self.handle);
                // SAFETY: `ohv_mobile_finish_session` always allocates a CString.
                let c_json = unsafe { take_c_string(out_ptr) };
                let r_res = self.engine.finish_session_structured();

                match c_json.and_then(|s| {
                    serde_json::from_str::<FinishSessionResult>(&s)
                        .map_err(|e| format!("invalid FinishSessionResult JSON: {e}"))
                }) {
                    Ok(c_res) => {
                        if !c_res.elapsed_ms.is_finite() || c_res.elapsed_ms < 0.0 {
                            Err(format!("invalid elapsed_ms: {}", c_res.elapsed_ms))
                        } else if c_res.error.is_some() != r_res.error.is_some() {
                            Err(format!(
                                "C-ABI vs Rust finish_session error parity mismatch: c={c_res:?} rust={r_res:?}"
                            ))
                        } else {
                            // Without a loaded model, finishing with buffered audio returns ModelNotLoaded (Error state);
                            // finishing with empty buffer returns Idle with no error.
                            self.expected_buffered = 0;
                            self.expected_speech_detected = false;
                            self.expected_silence_samples = 0;
                            self.expected_state = if had_audio {
                                EngineState::Error
                            } else {
                                EngineState::Idle
                            };
                            Ok(format!("finished:had_audio={had_audio}"))
                        }
                    }
                    Err(e) => Err(e),
                }
            }
            MobileFfiAction::CancelSession => {
                if self.plant_stale_buffer_bug && self.expected_buffered > 0 {
                    // Planted bug: updates oracle to Idle/0 without cancelling engine.
                    self.expected_state = EngineState::Idle;
                    self.expected_buffered = 0;
                    Ok("planted_stale_cancel".to_owned())
                } else {
                    let status = ohv_mobile_cancel_session(self.handle);
                    self.engine.cancel_session();
                    if status != OhvStatus::Ok as i32 {
                        Err(format!("ohv_mobile_cancel_session failed: status={status}"))
                    } else {
                        self.expected_state = EngineState::Idle;
                        self.expected_buffered = 0;
                        self.expected_speech_detected = false;
                        self.expected_silence_samples = 0;
                        Ok("cancelled".to_owned())
                    }
                }
            }
            MobileFfiAction::TrimMemory(level) => {
                let status = ohv_mobile_trim_memory(self.handle, level);
                self.engine.trim_memory(level);
                if status != OhvStatus::Ok as i32 {
                    Err(format!("ohv_mobile_trim_memory({level}) failed: status={status}"))
                } else {
                    if level >= 15 {
                        self.expected_state = EngineState::Idle;
                        self.expected_buffered = 0;
                        self.expected_speech_detected = false;
                        self.expected_silence_samples = 0;
                    }
                    Ok(format!("trim_{level}_ok"))
                }
            }
            MobileFfiAction::UpdateLexiconValid(variant) => {
                let (json, expected_count) = match variant % 3 {
                    0 => ("[]", 0usize),
                    1 => (
                        r#"[{"canonical":"OpenHinoVoice","replace_from":["オープンヒノボイス","ヒノボイス"]}]"#,
                        2usize,
                    ),
                    _ => (
                        r#"[{"canonical":"OpenHinoVoice","replace_from":["ヒノボイス"]},{"canonical":"Haas","replace_from":["ハース"]}]"#,
                        2usize,
                    ),
                };
                match self.engine.update_lexicon_json(json) {
                    Ok(count) if count == expected_count => {
                        self.expected_lexicon_terms = expected_count;
                        if variant % 3 == 2 {
                            match self.engine.format_text("ヒノボイスとハース") {
                                Ok(formatted)
                                    if formatted.contains("OpenHinoVoice")
                                        && formatted.contains("Haas") =>
                                {
                                    Ok(format!("lexicon:{expected_count}"))
                                }
                                Ok(formatted) => Err(format!(
                                    "lexicon replacement did not apply: {formatted}"
                                )),
                                Err(e) => Err(format!("format_text failed: {e}")),
                            }
                        } else {
                            Ok(format!("lexicon:{expected_count}"))
                        }
                    }
                    Ok(count) => Err(format!(
                        "lexicon count mismatch: got {count}, expected {expected_count}"
                    )),
                    Err(e) => Err(format!("valid lexicon update failed: {e}")),
                }
            }
            MobileFfiAction::UpdateLexiconInvalid => {
                let res = self.engine.update_lexicon_json("{not-valid-json");
                if res.is_ok() {
                    Err("malformed lexicon JSON unexpectedly succeeded".to_owned())
                } else {
                    Ok("invalid_lexicon_rejected".to_owned())
                }
            }
            MobileFfiAction::UpdateConfig(variant) => {
                // Verify invalid configs are rejected cleanly by both C-ABI and Rust API.
                let bad_sr = CString::new(r#"{"sampleRateHz":0}"#).unwrap();
                let h_sr = ohv_mobile_create(bad_sr.as_ptr());
                let bad_json = CString::new("{broken").unwrap();
                let h_json = ohv_mobile_create(bad_json.as_ptr());
                let r_bad = self.engine.update_config_json(r#"{"sampleRateHz":0}"#);

                if h_sr != 0 || h_json != 0 || r_bad.is_ok() {
                    Err(format!(
                        "invalid config was not rejected: h_sr={h_sr}, h_json={h_json}, r_bad={r_bad:?}"
                    ))
                } else {
                    let cfg = match variant % 3 {
                        0 => MobileConfig::default(),
                        1 => MobileConfig {
                            enable_fast_format: false,
                            num_threads: 4,
                            ..MobileConfig::default()
                        },
                        _ => MobileConfig {
                            vad_threshold: 0.02,
                            vad_silence_ms: 900,
                            ..MobileConfig::default()
                        },
                    };
                    self.recreate_handle(Some(&cfg))
                        .map(|()| format!("config_updated:{variant}"))
                }
            }
            MobileFfiAction::InvalidHandleProbe => {
                let mut probes = vec![0u64, u64::MAX, 999_999_999];
                if let Some(&stale) = self.stale_handles.last() {
                    probes.push(stale);
                }
                let sample = [100_i16; 8];
                for bad in probes {
                    let s_start = ohv_mobile_start_session(bad);
                    let s_cancel = ohv_mobile_cancel_session(bad);
                    let s_trim = ohv_mobile_trim_memory(bad, 15);
                    let s_destroy = ohv_mobile_destroy(bad);
                    if [s_start, s_cancel, s_trim, s_destroy]
                        .iter()
                        .any(|&c| c != OhvStatus::InvalidHandle as i32)
                    {
                        return Ok(self.record_err(format!(
                            "invalid handle {bad} not rejected: [{s_start}, {s_cancel}, {s_trim}, {s_destroy}]"
                        )));
                    }
                    let push_ptr = ohv_mobile_push_pcm16(bad, sample.as_ptr(), sample.len());
                    // SAFETY: allocated by C-ABI.
                    let push_json = unsafe { take_c_string(push_ptr) };
                    let Ok(push_str) = push_json else {
                        return Ok(self.record_err("null push response on invalid handle".into()));
                    };
                    if !push_str.contains("\"error\"") {
                        return Ok(self.record_err(format!(
                            "invalid handle push did not report error: {push_str}"
                        )));
                    }
                    let fin_ptr = ohv_mobile_finish_session(bad);
                    // SAFETY: allocated by C-ABI.
                    let fin_json = unsafe { take_c_string(fin_ptr) };
                    let Ok(fin_str) = fin_json else {
                        return Ok(self.record_err("null finish response on invalid handle".into()));
                    };
                    if !fin_str.contains("\"error\"") {
                        return Ok(self.record_err(format!(
                            "invalid handle finish did not report error: {fin_str}"
                        )));
                    }
                }
                // Null string free must be a safe no-op; null PCM with len > 0 must report an error safely.
                ohv_mobile_free_string(ptr::null_mut());
                let null_ptr = ohv_mobile_push_pcm16(self.handle, ptr::null(), 16);
                // SAFETY: allocated by C-ABI.
                let null_json = unsafe { take_c_string(null_ptr) };
                match null_json {
                    Ok(s) if s.contains("\"error\"") => Ok("invalid_handles_rejected".to_owned()),
                    Ok(s) => Err(format!("null PCM with len=16 did not report error: {s}")),
                    Err(e) => Err(e),
                }
            }
            MobileFfiAction::VerifyM3eTokens => {
                let json = MobileVoiceEngine::m3e_tokens_json();
                serde_json::from_str::<Value>(json)
                    .map_err(|e| format!("invalid m3e tokens JSON: {e}"))
                    .and_then(|parsed| {
                        if parsed["brandSeed"] != "#BC002D" {
                            Err("unexpected brandSeed in m3e tokens".to_owned())
                        } else {
                            Ok("m3e_ok".to_owned())
                        }
                    })
            }
        };

        match res {
            Ok(msg) => Ok(msg),
            Err(err) => Ok(self.record_err(err)),
        }
    }

    fn record_err(&mut self, err: String) -> String {
        self.last_error = Some(err.clone());
        format!("err:{err}")
    }
}

pub struct MobileFfiHost;

impl Host for MobileFfiHost {
    type App = MobileFfiApp;
    type Action = MobileFfiAction;
    type Reply = String;
    type Snap = MobileFfiSnapshot;

    fn open(&self, ctx: &HostCtx) -> Result<MobileFfiApp, Failure> {
        MobileFfiApp::new(ctx.bug.as_deref() == Some(BUG_STALE_BUFFER))
    }

    fn act(
        &self,
        app: &mut MobileFfiApp,
        action: MobileFfiAction,
        _ctx: &HostCtx,
    ) -> Result<String, Failure> {
        app.apply(action)
    }

    fn observe(&self, app: &MobileFfiApp, _ctx: &HostCtx) -> Option<MobileFfiSnapshot> {
        Some(MobileFfiSnapshot {
            state: format!("{:?}", app.engine.state()),
            handle_nonzero: app.handle != 0,
            buffered_samples: app.engine.buffered_samples(),
            lexicon_terms: app.expected_lexicon_terms,
        })
    }
}

pub struct MobileFfiTest;

impl Test for MobileFfiTest {
    type State = MobileFfiOracle;
    type Action = MobileFfiAction;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "mobile-ffi".to_owned(),
            description: Some(
                "MobileVoiceEngine C-ABI lifecycle, Idle/Listening transitions, trim_memory(5|15|80), lexicon/config updates, and invalid handle safety".to_owned(),
            ),
            max_steps: Some(40),
            bug: Some(BUG_STALE_BUFFER.to_owned()),
            services: None,
            hosts: vec!["mobile".to_owned()],
            concurrency: None,
            allow_pending: None,
            processes: None,
        }
    }

    fn hosts(&self) -> Hosts {
        Hosts::new().host("mobile", MobileFfiHost)
    }

    fn state(&self) -> MobileFfiOracle {
        MobileFfiOracle::default()
    }

    fn choices(&self, _w: &World<'_, MobileFfiOracle>) -> Vec<Choice<MobileFfiAction>> {
        vec![
            Choice::exact(MobileFfiAction::StartSession).weight(3),
            Choice::exact(MobileFfiAction::PushSilenceBurst(640)).weight(3),
            Choice::exact(MobileFfiAction::PushSpeechBurst(1600)).weight(3),
            Choice::exact(MobileFfiAction::PushEmptyChunk),
            Choice::exact(MobileFfiAction::FinishSession).weight(2),
            Choice::exact(MobileFfiAction::CancelSession).weight(2),
            Choice::exact(MobileFfiAction::TrimMemory(5)).weight(2),
            Choice::exact(MobileFfiAction::TrimMemory(15)).weight(2),
            Choice::exact(MobileFfiAction::TrimMemory(80)).weight(2),
            Choice::exact(MobileFfiAction::UpdateLexiconValid(0)),
            Choice::exact(MobileFfiAction::UpdateLexiconValid(1)).weight(2),
            Choice::exact(MobileFfiAction::UpdateLexiconValid(2)).weight(2),
            Choice::exact(MobileFfiAction::UpdateLexiconInvalid).weight(2),
            Choice::exact(MobileFfiAction::UpdateConfig(0)),
            Choice::exact(MobileFfiAction::UpdateConfig(1)),
            Choice::exact(MobileFfiAction::UpdateConfig(2)),
            Choice::exact(MobileFfiAction::InvalidHandleProbe).weight(3),
            Choice::exact(MobileFfiAction::VerifyM3eTokens),
        ]
    }

    fn act(&self, w: &mut World<'_, MobileFfiOracle>, action: MobileFfiAction) -> Result<(), Failure> {
        w.state.steps += 1;
        w.send("mobile", action);
        Ok(())
    }

    fn reply(
        &self,
        _w: &mut World<'_, MobileFfiOracle>,
        _sent: &Sent,
        _reply: Value,
    ) -> Result<(), Failure> {
        Ok(())
    }

    fn check(&self, w: &World<'_, MobileFfiOracle>) -> Result<(), Failure> {
        let app = w.app::<MobileFfiApp>("mobile");
        if let Some(ref err) = app.last_error {
            return Err(Failure::assert("mobile-ffi-action", err.clone()));
        }

        // Invariant 1: Exact oracle parity on engine state and buffered sample count
        expect_eq!("engine-state", app.engine.state(), app.expected_state);
        expect_eq!(
            "buffered-samples",
            app.engine.buffered_samples(),
            app.expected_buffered
        );

        // Invariant 2: Buffer bounded by MAX_UTTERANCE_SAMPLES
        if app.engine.buffered_samples() > MAX_UTTERANCE_SAMPLES {
            return Err(Failure::assert(
                "bounded-buffer",
                "buffered_samples exceeded MAX_UTTERANCE_SAMPLES",
            ));
        }

        // Invariant 3: Idle and Error states must never hold stale buffered samples
        if matches!(app.engine.state(), EngineState::Idle | EngineState::Error)
            && app.engine.buffered_samples() != 0
        {
            return Err(Failure::assert(
                "no-stale-buffer",
                format!(
                    "state {:?} retained {} buffered samples",
                    app.engine.state(),
                    app.engine.buffered_samples()
                ),
            ));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mbt_mobile_ffi_random_lifecycle_sequences() {
        let actions = [
            MobileFfiAction::StartSession,
            MobileFfiAction::PushSilenceBurst(320),
            MobileFfiAction::PushSpeechBurst(1600),
            MobileFfiAction::PushEmptyChunk,
            MobileFfiAction::FinishSession,
            MobileFfiAction::CancelSession,
            MobileFfiAction::TrimMemory(5),
            MobileFfiAction::TrimMemory(15),
            MobileFfiAction::TrimMemory(80),
            MobileFfiAction::UpdateLexiconValid(0),
            MobileFfiAction::UpdateLexiconValid(1),
            MobileFfiAction::UpdateLexiconValid(2),
            MobileFfiAction::UpdateLexiconInvalid,
            MobileFfiAction::UpdateConfig(0),
            MobileFfiAction::UpdateConfig(1),
            MobileFfiAction::UpdateConfig(2),
            MobileFfiAction::InvalidHandleProbe,
            MobileFfiAction::VerifyM3eTokens,
        ];

        let mut seed = 0x2026_1216_CAFE_0001u64;
        for _trial in 0..16 {
            let mut app = MobileFfiApp::new(false).expect("open MobileFfiApp");
            for _step in 0..50 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let action = actions[(seed >> 33) as usize % actions.len()];
                app.apply(action).expect("apply action");
                assert!(
                    app.last_error.is_none(),
                    "unexpected mobile FFI error on {action:?}: {:?}",
                    app.last_error
                );
                assert_eq!(app.engine.state(), app.expected_state);
                assert_eq!(app.engine.buffered_samples(), app.expected_buffered);
            }
        }
    }
}
