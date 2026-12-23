//! Thread-safe [`MobileVoiceEngine`] session/state manager, ASR inference
//! pipeline coordination, and global opaque [`HandleRegistry`].

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Instant;

use ohv_format_fast::LexiconEntry;
use ohv_haas_ternary::{
    HaasStreamingSession, HaasTernaryEngine, SpeakerVoiceprint, TranscriptMode,
};

use crate::audio::{
    compute_rms, AudioState, FormatterState, LinearDownsampler16k, STREAMING_MIN_SAMPLES,
    STREAMING_PARTIAL_RMS_FLOOR, STREAMING_PARTIAL_STEP_SAMPLES,
};
use crate::types::{
    EngineState, FinishSessionResult, LegacyLexiconTerm, MobileConfig, MobileFfiError,
    ModelLoadResult, PushAudioResult, DEFAULT_SAMPLE_RATE_HZ, M3E_TOKENS_JSON,
    MAX_UTTERANCE_SAMPLES, TRIM_LEVEL_DROP_MODEL, TRIM_LEVEL_SHRINK_BUFFERS,
};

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

/// Thread-safe mobile voice engine façade.
///
/// Designed to be shared safely across the Android `AudioRecord` capture thread
/// (`push_pcm16`) and the IME UI / coroutine dispatcher (`start_session`,
/// `finish_session`, `cancel_session`, `load_model`, `trim_memory`).
///
/// Lock hierarchy: `audio`, `asr`, and `formatter` are never held nested inside
/// each other, and `state` / `model_loaded` are lock-free atomics so UI polling
/// and `cancel_session()` never block on ASR inference or model loading.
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
        let formatter = FormatterState::new(&config);

        Ok(Self {
            state: AtomicU8::new(EngineState::Idle.as_u8()),
            model_loaded: AtomicBool::new(false),
            audio: Mutex::new(AudioState::new(config, model_path)),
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
