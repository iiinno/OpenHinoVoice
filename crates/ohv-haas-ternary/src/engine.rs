//! `HaasTernaryEngine` — end-to-end pure-Rust Haas-ja v1.0/v1.5 Ternary & Q4 ASR inference engine
//! (16 kHz Log-Mel frontend -> 24-layer FastConformer encoder -> 2-layer KDA predictor ->
//! TDT greedy duration-skip decoder -> embedded SentencePiece tokenizer).

use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use thiserror::Error;

use crate::decoder::{DecoderScratch, HaasDecoder, TranscriptMode};
use crate::encoder::{EncoderScratchpad, HaasEncoder, SpeakerVoiceprint, StreamConfig};
use crate::frontend::{
    segment_audio_ranges, FrontendScratchpad, HaasFrontend, MIN_SAMPLES, N_FFT, SAMPLE_RATE,
    WIN_LENGTH,
};
use crate::packing::FORMAT;
use crate::tokenizer::SentencePieceTokenizer;
use crate::weights::HaasWeights;

pub const D_MODEL: usize = 1024;
pub const ENCODER_LAYERS: usize = 24;
pub const NUM_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const KDA_LAYERS: usize = 2;
pub const KDA_HEADS: usize = 5;
pub const KDA_HEAD_DIM: usize = 64;
pub const BLANK_TOKEN_ID: usize = 3072;

const DEFAULT_N_MELS: usize = 80;

#[derive(Debug, Error)]
pub enum HaasError {
    #[error("I/O error loading model: {0}")]
    Io(#[from] std::io::Error),
    #[error("safetensors parse error: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),
    #[error("invalid model format: expected `{FORMAT}`, found `{0}`")]
    InvalidFormat(String),
    #[error("missing required metadata key `{0}`")]
    MissingMetadata(&'static str),
    #[error("invalid spec JSON: {0}")]
    InvalidSpec(#[from] serde_json::Error),
    #[error("missing tensor `{0}`")]
    MissingTensor(String),
    #[error("tensor shape mismatch: {0}")]
    ShapeMismatch(String),
    #[error("invalid embedded SentencePiece protobuf: {0}")]
    InvalidTokenizer(String),
    #[error("tokenizer error: {0}")]
    TokenizerError(String),
    #[error("model not loaded")]
    ModelNotLoaded,
    #[error("inference error: {0}")]
    InferenceError(String),
}

#[derive(Debug, Clone)]
pub struct HaasConfig {
    pub num_threads: usize,
    pub max_bucket_seconds: usize,
    pub prewarm: bool,
}

impl Default for HaasConfig {
    fn default() -> Self {
        Self {
            // 0 = auto: respect `RAYON_NUM_THREADS` if set, else Rayon's `available_parallelism()`.
            num_threads: 0,
            max_bucket_seconds: 30,
            prewarm: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EngineStats {
    pub mmap_bytes: usize,
    pub quantized_tensor_count: usize,
    pub vocab_size: usize,
    pub load_ms: f32,
}

/// Transcription output returned by [`HaasTernaryEngine::transcribe`].
#[derive(Debug, Clone)]
pub struct HaasTranscript {
    pub text: String,
    pub token_ids: Vec<usize>,
    pub elapsed_ms: f64,
    pub audio_duration_secs: f64,
    pub rtf: f64,
}

/// Backwards-compatible transcription result structure.
#[derive(Debug, Clone)]
pub struct TranscriptionResult {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub frontend_ms: f32,
    pub infer_ms: f32,
    pub total_ms: f32,
}

impl From<&HaasTranscript> for TranscriptionResult {
    fn from(t: &HaasTranscript) -> Self {
        Self {
            text: t.text.clone(),
            token_ids: t.token_ids.iter().map(|&id| id as u32).collect(),
            frontend_ms: 0.0,
            infer_ms: t.elapsed_ms as f32,
            total_ms: t.elapsed_ms as f32,
        }
    }
}

/// Backwards-compatible wrapper around [`SentencePieceTokenizer`].
#[derive(Debug, Clone)]
pub struct EmbeddedSentencePiece {
    inner: SentencePieceTokenizer,
}

impl EmbeddedSentencePiece {
    pub fn from_model_proto(bytes: &[u8]) -> Result<Self, HaasError> {
        Ok(Self {
            inner: SentencePieceTokenizer::from_model_proto(bytes)?,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    pub fn decode(&self, token_ids: &[u32]) -> String {
        let ids: Vec<usize> = token_ids.iter().map(|&id| id as usize).collect();
        self.inner.decode(&ids)
    }
}

/// Pre-allocated bucketed scratchpad (2s / 5s / 10s / 15s / 30s) eliminating per-utterance allocs.
pub struct BucketedScratchpad {
    pub frontend: FrontendScratchpad,
    pub encoder_hidden: Vec<f32>,
    pub kda_hist: Vec<f32>,
    pub kda_memory: Vec<f32>,
}

impl BucketedScratchpad {
    pub fn new(frontend: &HaasFrontend, max_seconds: usize) -> Self {
        let max_samples = max_seconds * SAMPLE_RATE as usize;
        let max_subsampled_frames = (max_samples / 160 / 8) + 8;
        Self {
            frontend: frontend.new_scratchpad(max_samples),
            encoder_hidden: vec![0.0f32; max_subsampled_frames * D_MODEL],
            kda_hist: vec![0.0f32; KDA_LAYERS * 960 * 3],
            kda_memory: vec![0.0f32; KDA_LAYERS * KDA_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM],
        }
    }

    pub fn reset_predictor_state(&mut self) {
        self.kda_hist.fill(0.0);
        self.kda_memory.fill(0.0);
    }
}

/// Persistent scratchpad owned by `HaasTernaryEngine` to reuse frontend, encoder, and
/// decoder buffers across repeated `transcribe()` calls and streaming partial ticks.
struct EngineScratchpad {
    frontend: FrontendScratchpad,
    encoder: EncoderScratchpad,
    decoder: DecoderScratch,
}

/// Splits long 16 kHz audio (> 30 s / 480,000 samples) into `(start, end)` sample ranges
/// by scanning 640-sample windows from `22 s` (`352,000`) to `min(30 s, rem - 1 s)` and
/// cutting at the minimum sum-of-squares energy window, matching `haas.py::segments`.
pub fn segment_audio(pcm_16k: &[f32]) -> Vec<(usize, usize)> {
    segment_audio_ranges(pcm_16k)
}

/// End-to-end pure-Rust Haas-ja v1.0/v1.5 Ternary & Q4 inference engine.
pub struct HaasTernaryEngine {
    frontend: HaasFrontend,
    encoder: HaasEncoder,
    decoder: HaasDecoder,
    tokenizer: SentencePieceTokenizer,
    scratch: Mutex<EngineScratchpad>,
    stats: EngineStats,
    mode: TranscriptMode,
    speaker_voiceprint: Option<SpeakerVoiceprint>,
}

impl HaasTernaryEngine {
    /// Opens and loads `haas-ja-ternary.safetensors` from disk using default [`HaasConfig`].
    pub fn load(path: impl AsRef<Path>) -> Result<Self, HaasError> {
        Self::load_with_config(path, HaasConfig::default())
    }

    /// Opens and loads `haas-ja-ternary.safetensors` from disk with an explicit [`HaasConfig`].
    pub fn load_with_config(
        path: impl AsRef<Path>,
        config: HaasConfig,
    ) -> Result<Self, HaasError> {
        let t0 = Instant::now();
        // Let explicit `RAYON_NUM_THREADS` win; otherwise apply `config.num_threads` if > 0,
        // or leave Rayon on its default `available_parallelism()` when `num_threads == 0`.
        let rayon_env_set = std::env::var_os("RAYON_NUM_THREADS")
            .is_some_and(|v| !v.is_empty());
        if !rayon_env_set && config.num_threads > 0 {
            let _ = rayon::ThreadPoolBuilder::new()
                .num_threads(config.num_threads)
                .build_global();
        }
        let path_ref = path.as_ref();
        let mmap_bytes = std::fs::metadata(path_ref)
            .map(|m| m.len() as usize)
            .unwrap_or(0);
        let weights = HaasWeights::load(path_ref)?;
        Self::from_weights_inner(&weights, mmap_bytes, t0, &config)
    }

    /// Loads `HaasTernaryEngine` from an in-memory safetensors byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, HaasError> {
        let t0 = Instant::now();
        let weights = HaasWeights::from_bytes(bytes)?;
        Self::from_weights_inner(&weights, bytes.len(), t0, &HaasConfig::default())
    }

    /// Constructs `HaasTernaryEngine` from already-parsed [`HaasWeights`].
    pub fn from_weights(weights: &HaasWeights) -> Result<Self, HaasError> {
        Self::from_weights_inner(weights, 0, Instant::now(), &HaasConfig::default())
    }

    fn from_weights_inner(
        weights: &HaasWeights,
        mmap_bytes: usize,
        t0: Instant,
        config: &HaasConfig,
    ) -> Result<Self, HaasError> {
        let tokenizer = SentencePieceTokenizer::from_model_proto(weights.vocab_bytes()?)?;

        let window = weights
            .get_f32_opt("preprocessor.featurizer.window")
            .filter(|w| w.len() == WIN_LENGTH)
            .unwrap_or_else(|| build_hann_window(WIN_LENGTH));

        let (fb, n_mels) = if weights.has_tensor("preprocessor.featurizer.fb") {
            let fb_shape = weights.get_shape("preprocessor.featurizer.fb")?;
            let n_mels = *fb_shape.iter().rev().nth(1).unwrap_or(&DEFAULT_N_MELS);
            let fb = weights.get_f32("preprocessor.featurizer.fb")?;
            (fb, n_mels)
        } else {
            let n_mels = DEFAULT_N_MELS;
            (build_mel_filterbank(n_mels, N_FFT, SAMPLE_RATE), n_mels)
        };

        let frontend = HaasFrontend::new(window, fb, n_mels);
        let encoder = HaasEncoder::from_weights(weights)?;
        let decoder = HaasDecoder::load(weights)?;

        let bucket_secs = config.max_bucket_seconds.clamp(1, 30);
        let max_samples = (bucket_secs * SAMPLE_RATE as usize).max(MIN_SAMPLES);
        let prewarm_seq = if config.prewarm {
            // Pre-fault encoder scratchpad pages up to 10s (128 frames) to avoid first-utterance spikes.
            ((bucket_secs.min(10) * SAMPLE_RATE as usize) / 160 / 8) + 2
        } else {
            0
        };
        let scratch = Mutex::new(EngineScratchpad {
            frontend: frontend.new_scratchpad(max_samples),
            encoder: encoder.new_scratchpad(prewarm_seq),
            decoder: decoder.new_scratch(),
        });

        let stats = EngineStats {
            mmap_bytes,
            quantized_tensor_count: weights.quantized_tensor_count(),
            vocab_size: tokenizer.vocab_size(),
            load_ms: t0.elapsed().as_secs_f32() * 1000.0,
        };

        Ok(Self {
            frontend,
            encoder,
            decoder,
            tokenizer,
            scratch,
            stats,
            mode: TranscriptMode::Verbatim,
            speaker_voiceprint: None,
        })
    }

    pub fn stats(&self) -> &EngineStats {
        &self.stats
    }

    pub fn frontend(&self) -> &HaasFrontend {
        &self.frontend
    }

    pub fn encoder(&self) -> &HaasEncoder {
        &self.encoder
    }

    pub fn decoder(&self) -> &HaasDecoder {
        &self.decoder
    }

    pub fn tokenizer(&self) -> &SentencePieceTokenizer {
        &self.tokenizer
    }

    /// Returns the currently selected default [`TranscriptMode`] for [`Self::transcribe`].
    pub fn mode(&self) -> TranscriptMode {
        self.mode
    }

    /// Sets the default [`TranscriptMode`] used by [`Self::transcribe`] and streaming sessions
    /// that do not override mode explicitly.
    pub fn set_mode(&mut self, mode: TranscriptMode) -> Result<(), HaasError> {
        if mode == TranscriptMode::Intended && !self.decoder.supports_intended_mode() {
            return Err(HaasError::InferenceError(
                "model archive does not carry mode_tags.prednet_term".into(),
            ));
        }
        self.mode = mode;
        Ok(())
    }

    /// Returns `true` when the loaded model supports [`TranscriptMode::Intended`].
    pub fn supports_intended_mode(&self) -> bool {
        self.decoder.supports_intended_mode()
    }

    /// Returns `true` when the loaded model supports Focus Mode FiLM speaker conditioning.
    pub fn supports_speaker_conditioning(&self) -> bool {
        self.encoder.supports_speaker_conditioning()
    }

    /// Returns the currently configured Focus Mode speaker voiceprint, if any.
    pub fn speaker_voiceprint(&self) -> Option<&SpeakerVoiceprint> {
        self.speaker_voiceprint.as_ref()
    }

    /// Configures or clears the Focus Mode FiLM speaker voiceprint (192-d ReDimNet2-B6 embedding).
    ///
    /// Note: The `haas-ja-speaker.safetensors` embedder is not yet uploaded on StudioYebisu's
    /// Hugging Face repository, so callers supply precomputed 192-d `f32` voiceprints directly.
    pub fn set_speaker_voiceprint(
        &mut self,
        vp: Option<SpeakerVoiceprint>,
    ) -> Result<(), HaasError> {
        if vp.is_some() && !self.encoder.supports_speaker_conditioning() {
            return Err(HaasError::InferenceError(
                "model archive does not carry speaker_modulation.proj.0.{weight,bias}".into(),
            ));
        }
        self.speaker_voiceprint = vp;
        Ok(())
    }

    fn validate_request(&self, mode: TranscriptMode) -> Result<(), HaasError> {
        if mode == TranscriptMode::Intended && !self.decoder.supports_intended_mode() {
            return Err(HaasError::InferenceError(
                "model archive does not carry mode_tags.prednet_term".into(),
            ));
        }
        if self.speaker_voiceprint.is_some() && !self.encoder.supports_speaker_conditioning() {
            return Err(HaasError::InferenceError(
                "model archive does not carry speaker_modulation.proj.0.{weight,bias}".into(),
            ));
        }
        Ok(())
    }

    /// Transcribes 16 kHz mono `f32` PCM audio end-to-end using the engine's current [`TranscriptMode`].
    ///
    /// Empty or all-silent inputs return an empty transcript cleanly. Short non-silent
    /// clips (< 480 samples) are zero-padded to `MIN_SAMPLES` by the frontend. Audio longer
    /// than 30 seconds is segmented at minimum-energy windows via [`segment_audio`].
    pub fn transcribe(&self, pcm_16k: &[f32]) -> Result<HaasTranscript, HaasError> {
        self.transcribe_with_mode(pcm_16k, self.mode)
    }

    /// Transcribes 16 kHz mono `f32` PCM audio end-to-end with an explicit [`TranscriptMode`].
    pub fn transcribe_with_mode(
        &self,
        pcm_16k: &[f32],
        mode: TranscriptMode,
    ) -> Result<HaasTranscript, HaasError> {
        self.validate_request(mode)?;
        let t0 = Instant::now();
        let audio_duration_secs = pcm_16k.len() as f64 / SAMPLE_RATE as f64;

        if pcm_16k.is_empty() || pcm_16k.iter().all(|&s| s == 0.0) {
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let rtf = if audio_duration_secs > 0.0 {
                (elapsed_ms / 1000.0) / audio_duration_secs
            } else {
                0.0
            };
            return Ok(HaasTranscript {
                text: String::new(),
                token_ids: Vec::new(),
                elapsed_ms,
                audio_duration_secs,
                rtf,
            });
        }

        let segments = segment_audio(pcm_16k);
        let mut all_tokens: Vec<usize> = Vec::new();
        let mut chunk_texts: Vec<String> = Vec::with_capacity(segments.len());

        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        for (start, end) in segments {
            let chunk = &pcm_16k[start..end];
            if chunk.is_empty() || chunk.iter().all(|&s| s == 0.0) {
                continue;
            }
            let mel = self.frontend.extract(chunk, &mut scratch.frontend);
            let (enc_proj, out_len) = self.encoder.encode_mel_features_with_options(
                &mel,
                None,
                self.speaker_voiceprint.as_ref(),
                &mut scratch.encoder,
            )?;
            if out_len == 0 {
                continue;
            }
            let tokens = self.decoder.decode_greedy_with_mode_and_scratch(
                &enc_proj,
                out_len,
                mode,
                &mut scratch.decoder,
            )?;
            let chunk_text = self.tokenizer.decode(&tokens);
            if !chunk_text.is_empty() {
                chunk_texts.push(chunk_text);
            }
            all_tokens.extend(tokens);
        }

        drop(scratch);

        let text = chunk_texts.concat();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let rtf = if audio_duration_secs > 0.0 {
            (elapsed_ms / 1000.0) / audio_duration_secs
        } else {
            0.0
        };

        Ok(HaasTranscript {
            text,
            token_ids: all_tokens,
            elapsed_ms,
            audio_duration_secs,
            rtf,
        })
    }

    /// Transcribes 16 kHz mono `f32` PCM audio using Haas-ja-v1.5 buffered streaming masks
    /// (attention visibility window + depthwise-conv future-leak correction) and chunk-by-chunk
    /// TDT decoding with persistent recurrent state and `carry_t` duration carry-over,
    /// mirroring `haas.py::stream_transcribe`.
    pub fn transcribe_buffered_streaming(
        &self,
        pcm_16k: &[f32],
        cfg: StreamConfig,
        mode: TranscriptMode,
    ) -> Result<HaasTranscript, HaasError> {
        if cfg.chunk_frames == 0 {
            return Err(HaasError::InferenceError(
                "stream chunk_frames must be > 0".into(),
            ));
        }
        self.validate_request(mode)?;
        let t0 = Instant::now();
        let audio_duration_secs = pcm_16k.len() as f64 / SAMPLE_RATE as f64;

        if pcm_16k.is_empty() || pcm_16k.iter().all(|&s| s == 0.0) {
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let rtf = if audio_duration_secs > 0.0 {
                (elapsed_ms / 1000.0) / audio_duration_secs
            } else {
                0.0
            };
            return Ok(HaasTranscript {
                text: String::new(),
                token_ids: Vec::new(),
                elapsed_ms,
                audio_duration_secs,
                rtf,
            });
        }

        let segments = segment_audio(pcm_16k);
        let mut all_tokens: Vec<usize> = Vec::new();
        let mut chunk_texts: Vec<String> = Vec::with_capacity(segments.len());
        let joint_dim = self.decoder.joint_dim();

        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        for (start, end) in segments {
            let chunk = &pcm_16k[start..end];
            if chunk.is_empty() || chunk.iter().all(|&s| s == 0.0) {
                continue;
            }
            let mel = self.frontend.extract(chunk, &mut scratch.frontend);
            let (enc_proj, out_len) = self.encoder.encode_mel_features_with_options(
                &mel,
                Some((cfg, 0)),
                self.speaker_voiceprint.as_ref(),
                &mut scratch.encoder,
            )?;
            if out_len == 0 {
                continue;
            }

            self.decoder
                .init_stream_scratch(mode, &mut scratch.decoder)?;
            let mut carry_t = 0usize;
            let mut seg_tokens: Vec<usize> = Vec::new();
            let mut pos = 0usize;
            while pos < out_len {
                let win_end = (pos + cfg.chunk_frames).min(out_len);
                let chunk_len = win_end - pos;
                let chunk_enc = &enc_proj[pos * joint_dim..win_end * joint_dim];
                let (tokens, next_carry) = self.decoder.decode_chunk_with_mode_and_scratch(
                    chunk_enc,
                    chunk_len,
                    carry_t,
                    mode,
                    &mut scratch.decoder,
                )?;
                carry_t = next_carry;
                seg_tokens.extend(tokens);
                pos = win_end;
            }

            let seg_text = self.tokenizer.decode(&seg_tokens);
            if !seg_text.is_empty() {
                chunk_texts.push(seg_text);
            }
            all_tokens.extend(seg_tokens);
        }

        drop(scratch);

        let text = chunk_texts.concat();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let rtf = if audio_duration_secs > 0.0 {
            (elapsed_ms / 1000.0) / audio_duration_secs
        } else {
            0.0
        };

        Ok(HaasTranscript {
            text,
            token_ids: all_tokens,
            elapsed_ms,
            audio_duration_secs,
            rtf,
        })
    }
}

/// Output of a single incremental streaming partial tick.
#[derive(Debug, Clone)]
pub struct StreamingPartial {
    /// Full hypothesis text (`committed_text + tail_text`).
    pub text: String,
    /// Stable prefix already locked at natural silence/pause boundaries.
    pub committed_text: String,
    /// Active uncommitted tail hypothesis.
    pub tail_text: String,
    /// Inference latency of this incremental update in milliseconds.
    pub elapsed_ms: f64,
    /// Number of 16 kHz samples permanently committed into `committed_text`.
    pub committed_samples: usize,
}

/// Computes root-mean-square amplitude of a PCM slice.
fn pcm_rms(pcm: &[f32]) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = pcm.iter().map(|&s| (s as f64) * (s as f64)).sum();
    (sum_sq / pcm.len() as f64).sqrt() as f32
}

/// Finds a stable natural silence/pause boundary inside `uncommitted_pcm` (16 kHz)
/// where a completed clause can be committed without clipping words or losing Conformer context.
///
/// - Requires at least 2.0 s of uncommitted audio (`32_000` samples) and keeps a `350 ms`
///   (`5_600` sample) right-edge guard so ongoing articulation is never split.
/// - Scans backward in 20 ms (`320`-sample) hops for a contiguous `>= 320 ms` (16-hop)
///   quiet window (`rms < max(0.008, 0.06 * peak_rms)` capped at `0.015`), returning its
///   midpoint so ~160 ms of clean silence padding remains on both sides.
/// - Fallback for continuous non-stop speech (`>= 14 s`): selects the lowest-energy 200 ms
///   window inside `[len - 4s .. len - 350ms]` so tail latency stays bounded.
pub fn find_stable_pause_boundary(uncommitted_pcm: &[f32]) -> Option<usize> {
    const MIN_UNCOMMITTED: usize = SAMPLE_RATE as usize * 2; // 2.0 s
    const MIN_CLAUSE: usize = SAMPLE_RATE as usize; // 1.0 s
    const RIGHT_GUARD: usize = 5_600; // 350 ms
    const HOP: usize = 320; // 20 ms
    const SILENCE_HOPS: usize = 16; // 320 ms contiguous silence
    const FORCE_SPLIT_SAMPLES: usize = SAMPLE_RATE as usize * 14; // 14 s

    let len = uncommitted_pcm.len();
    if len < MIN_UNCOMMITTED || len <= MIN_CLAUSE + RIGHT_GUARD {
        return None;
    }

    let search_end = len - RIGHT_GUARD;
    let n_hops = search_end / HOP;
    if n_hops < SILENCE_HOPS {
        return None;
    }

    let mut hop_rms = Vec::with_capacity(n_hops);
    let mut peak_rms = 0.0f32;
    for h in 0..n_hops {
        let rms = pcm_rms(&uncommitted_pcm[h * HOP..(h + 1) * HOP]);
        if rms > peak_rms {
            peak_rms = rms;
        }
        hop_rms.push(rms);
    }

    // Don't split all-silent buffers prematurely
    if peak_rms < 0.005 {
        return None;
    }

    let silence_thresh = (peak_rms * 0.06).clamp(0.008, 0.015);
    let min_start_hop = MIN_CLAUSE / HOP;

    // Scan backward from the right guard to commit the longest stable prefix.
    let mut run = 0usize;
    for h in (min_start_hop..n_hops).rev() {
        if hop_rms[h] < silence_thresh {
            run += 1;
            if run >= SILENCE_HOPS {
                // Midpoint of the detected quiet span `[h .. h + run]`
                let mid_hop = h + run / 2;
                let split = mid_hop * HOP;
                if split >= MIN_CLAUSE && split <= search_end {
                    return Some(split);
                }
            }
        } else {
            run = 0;
        }
    }

    // Bounded-tail fallback for continuous speech without natural pauses (>14s)
    if len >= FORCE_SPLIT_SAMPLES {
        let win_hops = 10usize; // 200 ms
        let start_hop = (len.saturating_sub(SAMPLE_RATE as usize * 4)) / HOP;
        let end_hop = search_end / HOP;
        if end_hop > start_hop + win_hops {
            let mut best_hop = start_hop;
            let mut best_energy = f32::INFINITY;
            for h in start_hop..=(end_hop - win_hops) {
                let avg: f32 = hop_rms[h..h + win_hops].iter().sum::<f32>() / win_hops as f32;
                if avg < best_energy {
                    best_energy = avg;
                    best_hop = h + win_hops / 2;
                }
            }
            return Some(best_hop * HOP);
        }
    }

    None
}

/// Incremental streaming session for low-latency live partial captions and near-instant
/// Stop-to-Text finalization on top of [`HaasTernaryEngine`].
///
/// During speech, completed clauses preceding natural silence pauses (`>= 320 ms`) are
/// committed once into `committed_text`. Both partial updates and `finalize()` only
/// encode the short uncommitted tail (typically 0.5–3 s), and `finalize()` returns in
/// ~0 ms when only trailing silence (`<= 350 ms`) arrived after the last partial tick.
#[derive(Debug, Default, Clone)]
pub struct HaasStreamingSession {
    mode: Option<TranscriptMode>,
    committed_offset: usize,
    committed_text: String,
    committed_tokens: Vec<usize>,
    last_partial_len: usize,
    last_tail_text: String,
    last_tail_tokens: Vec<usize>,
}

impl HaasStreamingSession {
    /// Creates an empty streaming session that inherits `engine.mode()` unless overridden.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the explicit mode override for this session, or `None` if inheriting `engine.mode()`.
    pub fn mode(&self) -> Option<TranscriptMode> {
        self.mode
    }

    /// Sets an explicit [`TranscriptMode`] override for this session.
    ///
    /// Clears committed prefix state when the override changes so verbatim and intended
    /// segments are never mixed inside a single utterance.
    pub fn set_mode(&mut self, mode: TranscriptMode) {
        if self.mode != Some(mode) {
            self.mode = Some(mode);
            self.reset();
        }
    }

    /// Resets all committed prefix state for a new utterance (preserving any mode override).
    pub fn reset(&mut self) {
        self.committed_offset = 0;
        self.committed_text.clear();
        self.committed_tokens.clear();
        self.last_partial_len = 0;
        self.last_tail_text.clear();
        self.last_tail_tokens.clear();
    }

    /// Number of 16 kHz PCM samples already committed as stable prefix.
    pub fn committed_samples(&self) -> usize {
        self.committed_offset
    }

    /// Runs an incremental partial update on the full growing recording buffer `full_pcm_16k`.
    pub fn update_partial(
        &mut self,
        engine: &HaasTernaryEngine,
        full_pcm_16k: &[f32],
    ) -> Result<StreamingPartial, HaasError> {
        let mode = self.mode.unwrap_or_else(|| engine.mode());
        engine.validate_request(mode)?;
        let t0 = Instant::now();
        if full_pcm_16k.len() < self.committed_offset {
            self.reset();
        }

        // Lock any newly completed clauses ending at a stable pause boundary.
        while let Some(rel_split) = find_stable_pause_boundary(&full_pcm_16k[self.committed_offset..])
        {
            let abs_split = self.committed_offset + rel_split;
            let clause = &full_pcm_16k[self.committed_offset..abs_split];
            if clause.len() >= MIN_SAMPLES && pcm_rms(clause) >= 0.002 {
                let res = engine.transcribe_with_mode(clause, mode)?;
                if !res.text.is_empty() {
                    self.committed_text.push_str(&res.text);
                }
                self.committed_tokens.extend(res.token_ids);
            }
            self.committed_offset = abs_split;
        }

        // Decode only the active uncommitted tail.
        let tail = &full_pcm_16k[self.committed_offset..];
        if tail.len() >= MIN_SAMPLES && pcm_rms(tail) >= 0.002 {
            let res = engine.transcribe_with_mode(tail, mode)?;
            self.last_tail_text = res.text;
            self.last_tail_tokens = res.token_ids;
        } else {
            self.last_tail_text.clear();
            self.last_tail_tokens.clear();
        }
        self.last_partial_len = full_pcm_16k.len();

        let mut full_text =
            String::with_capacity(self.committed_text.len() + self.last_tail_text.len());
        full_text.push_str(&self.committed_text);
        full_text.push_str(&self.last_tail_text);

        Ok(StreamingPartial {
            text: full_text,
            committed_text: self.committed_text.clone(),
            tail_text: self.last_tail_text.clone(),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            committed_samples: self.committed_offset,
        })
    }

    /// Finalizes the utterance on recording stop, reusing the committed prefix and
    /// taking a 0 ms fast path when only brief trailing silence arrived since the last partial.
    pub fn finalize(
        &mut self,
        engine: &HaasTernaryEngine,
        full_pcm_16k: &[f32],
    ) -> Result<HaasTranscript, HaasError> {
        let mode = self.mode.unwrap_or_else(|| engine.mode());
        engine.validate_request(mode)?;
        let t0 = Instant::now();
        let audio_duration_secs = full_pcm_16k.len() as f64 / SAMPLE_RATE as f64;

        if full_pcm_16k.len() < self.committed_offset {
            self.reset();
        }

        // 0 ms fast path: trailing audio since last partial is <= 350 ms of pure silence.
        if self.last_partial_len > 0 && full_pcm_16k.len() >= self.last_partial_len {
            let new_samples = &full_pcm_16k[self.last_partial_len..];
            if new_samples.len() <= 5_600
                && pcm_rms(new_samples) < 0.010
                && (!self.committed_text.is_empty() || !self.last_tail_text.is_empty())
            {
                let mut text =
                    String::with_capacity(self.committed_text.len() + self.last_tail_text.len());
                text.push_str(&self.committed_text);
                text.push_str(&self.last_tail_text);
                let mut token_ids = Vec::with_capacity(
                    self.committed_tokens.len() + self.last_tail_tokens.len(),
                );
                token_ids.extend_from_slice(&self.committed_tokens);
                token_ids.extend_from_slice(&self.last_tail_tokens);
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let rtf = if audio_duration_secs > 0.0 {
                    (elapsed_ms / 1000.0) / audio_duration_secs
                } else {
                    0.0
                };
                return Ok(HaasTranscript {
                    text,
                    token_ids,
                    elapsed_ms,
                    audio_duration_secs,
                    rtf,
                });
            }
        }

        // Incremental tail path: decode only the uncommitted suffix.
        let tail = &full_pcm_16k[self.committed_offset..];
        let mut text = self.committed_text.clone();
        let mut token_ids = self.committed_tokens.clone();
        if tail.len() >= MIN_SAMPLES && !tail.iter().all(|&s| s == 0.0) {
            let res = engine.transcribe_with_mode(tail, mode)?;
            text.push_str(&res.text);
            token_ids.extend(res.token_ids);
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let rtf = if audio_duration_secs > 0.0 {
            (elapsed_ms / 1000.0) / audio_duration_secs
        } else {
            0.0
        };

        Ok(HaasTranscript {
            text,
            token_ids,
            elapsed_ms,
            audio_duration_secs,
            rtf,
        })
    }
}

/// Computes a periodic Hann window of length `win_length` (fallback when weight tensor is absent).
fn build_hann_window(win_length: usize) -> Vec<f32> {
    use std::f32::consts::PI;
    (0..win_length)
        .map(|n| 0.5 - 0.5 * (2.0 * PI * (n as f32) / (win_length as f32)).cos())
        .collect()
}

/// Computes a Slaney-normalized triangular Mel filterbank `[n_mels, n_fft / 2 + 1]`
/// as a fallback when `preprocessor.featurizer.fb` is absent from weights.
fn build_mel_filterbank(n_mels: usize, n_fft: usize, sample_rate: u32) -> Vec<f32> {
    let n_freqs = n_fft / 2 + 1;
    let f_min = 0.0_f64;
    let f_max = (sample_rate as f64) * 0.5;

    let hz_to_mel = |hz: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = (6.4_f64).ln() / 27.0;
        if hz >= min_log_hz {
            min_log_mel + (hz / min_log_hz).ln() / logstep
        } else {
            hz / f_sp
        }
    };
    let mel_to_hz = |mel: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = (6.4_f64).ln() / 27.0;
        if mel >= min_log_mel {
            min_log_hz * (logstep * (mel - min_log_mel)).exp()
        } else {
            mel * f_sp
        }
    };

    let m_min = hz_to_mel(f_min);
    let m_max = hz_to_mel(f_max);
    let mel_points: Vec<f64> = (0..=n_mels + 1)
        .map(|i| m_min + (m_max - m_min) * (i as f64) / ((n_mels + 1) as f64))
        .map(mel_to_hz)
        .collect();

    let fft_freqs: Vec<f64> = (0..n_freqs)
        .map(|k| (sample_rate as f64) * (k as f64) / (n_fft as f64))
        .collect();

    let mut fb = vec![0.0_f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let f_left = mel_points[m];
        let f_center = mel_points[m + 1];
        let f_right = mel_points[m + 2];
        let enorm = 2.0 / (f_right - f_left).max(1e-12);
        let row = &mut fb[m * n_freqs..(m + 1) * n_freqs];
        for (k, &freq) in fft_freqs.iter().enumerate() {
            let lower = (freq - f_left) / (f_center - f_left).max(1e-12);
            let upper = (f_right - freq) / (f_right - f_center).max(1e-12);
            let val = lower.min(upper).max(0.0) * enorm;
            row[k] = val as f32;
        }
    }
    fb
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_audio_splits_at_minimum_energy_window() {
        assert!(segment_audio(&[]).is_empty());

        let short = vec![0.1f32; 16_000 * 10];
        assert_eq!(segment_audio(&short), vec![(0, short.len())]);

        // 45s audio with loud signal everywhere except a silent dip around 25.0s
        let mut long = vec![0.5f32; 45 * 16_000];
        let silence_start = 25 * 16_000;
        for s in &mut long[silence_start..silence_start + 1600] {
            *s = 0.0;
        }
        let segs = segment_audio(&long);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].0, 0);
        assert!(
            segs[0].1 >= silence_start && segs[0].1 <= silence_start + 1600,
            "expected split inside quiet dip, got {}",
            segs[0].1
        );
        assert_eq!(segs[1].0, segs[0].1);
        assert_eq!(segs[1].1, long.len());
    }

    #[test]
    fn fallback_frontend_builders_have_valid_shapes() {
        let win = build_hann_window(WIN_LENGTH);
        assert_eq!(win.len(), WIN_LENGTH);
        assert!(win.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));

        let fb = build_mel_filterbank(DEFAULT_N_MELS, N_FFT, SAMPLE_RATE);
        assert_eq!(fb.len(), DEFAULT_N_MELS * (N_FFT / 2 + 1));
        assert!(fb.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    fn default_config_uses_auto_threads() {
        let cfg = HaasConfig::default();
        assert_eq!(cfg.num_threads, 0);
    }

    #[test]
    fn stable_pause_boundary_detects_silence_and_respects_guard() {
        // Too short (< 2.0s) -> None
        let short = vec![0.2f32; 16_000];
        assert_eq!(find_stable_pause_boundary(&short), None);

        // 4.0s speech with a 400 ms silence gap at [2.0s .. 2.4s]
        let mut pcm = vec![0.25f32; 16_000 * 4];
        for s in &mut pcm[16_000 * 2..16_000 * 2 + 6_400] {
            *s = 0.0;
        }
        let split = find_stable_pause_boundary(&pcm).expect("expected pause split");
        assert!(
            split >= 16_000 * 2 && split <= 16_000 * 2 + 6_400,
            "split {split} should fall inside [32000..38400]"
        );

        // Short 100 ms plosive dip should NOT split
        let mut plosive = vec![0.25f32; 16_000 * 4];
        for s in &mut plosive[16_000 * 2..16_000 * 2 + 1_600] {
            *s = 0.0;
        }
        assert_eq!(find_stable_pause_boundary(&plosive), None);

        // Silence only inside the final 350 ms right guard should NOT split
        let mut right_edge = vec![0.25f32; 16_000 * 4];
        let edge_start = right_edge.len() - 5_000;
        for s in &mut right_edge[edge_start..] {
            *s = 0.0;
        }
        assert_eq!(find_stable_pause_boundary(&right_edge), None);
    }

    #[test]
    fn streaming_session_reset_clears_state() {
        let mut sess = HaasStreamingSession::new();
        sess.committed_offset = 32_000;
        sess.committed_text.push_str("テスト");
        sess.committed_tokens.push(42);
        sess.last_partial_len = 40_000;
        sess.last_tail_text.push_str("中");
        sess.reset();
        assert_eq!(sess.committed_samples(), 0);
        assert!(sess.committed_text.is_empty());
        assert!(sess.committed_tokens.is_empty());
        assert_eq!(sess.last_partial_len, 0);
    }

    #[test]
    fn transcript_mode_from_str_name_parses_case_insensitively() {
        assert_eq!(TranscriptMode::default(), TranscriptMode::Verbatim);
        assert_eq!(TranscriptMode::Verbatim.as_str(), "verbatim");
        assert_eq!(TranscriptMode::Intended.as_str(), "intended");

        assert_eq!(
            TranscriptMode::from_str_name("verbatim"),
            Some(TranscriptMode::Verbatim)
        );
        assert_eq!(
            TranscriptMode::from_str_name("  VeRbAtIm "),
            Some(TranscriptMode::Verbatim)
        );
        assert_eq!(
            TranscriptMode::from_str_name("intended"),
            Some(TranscriptMode::Intended)
        );
        assert_eq!(
            TranscriptMode::from_str_name(" INTENDED\t"),
            Some(TranscriptMode::Intended)
        );
        assert_eq!(TranscriptMode::from_str_name(""), None);
        assert_eq!(TranscriptMode::from_str_name("unknown"), None);
    }

    #[test]
    fn speaker_voiceprint_validates_and_normalizes() {
        use crate::encoder::SPEAKER_EMBED_DIM;

        assert!(SpeakerVoiceprint::from_slice(&[]).is_err());
        assert!(SpeakerVoiceprint::from_slice(&[1.0; SPEAKER_EMBED_DIM - 1]).is_err());
        assert!(SpeakerVoiceprint::from_slice(&[1.0; SPEAKER_EMBED_DIM + 1]).is_err());

        let mut bad_nan = [1.0_f32; SPEAKER_EMBED_DIM];
        bad_nan[7] = f32::NAN;
        assert!(SpeakerVoiceprint::from_slice(&bad_nan).is_err());

        let mut bad_inf = [1.0_f32; SPEAKER_EMBED_DIM];
        bad_inf[3] = f32::INFINITY;
        assert!(SpeakerVoiceprint::from_slice(&bad_inf).is_err());

        assert!(SpeakerVoiceprint::from_slice(&[0.0; SPEAKER_EMBED_DIM]).is_err());
        assert!(SpeakerVoiceprint::from_slice(&[1e-8; SPEAKER_EMBED_DIM]).is_err());

        let raw: Vec<f32> = (0..SPEAKER_EMBED_DIM)
            .map(|i| (i as f32 + 1.0) * 0.25)
            .collect();
        let vp = SpeakerVoiceprint::from_slice(&raw).unwrap();
        let norm_sq: f64 = vp.as_slice().iter().map(|&v| (v as f64) * (v as f64)).sum();
        assert!((norm_sq.sqrt() - 1.0).abs() < 1e-5);

        let mut bytes = Vec::with_capacity(SPEAKER_EMBED_DIM * 4);
        for &v in &raw {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        assert!(SpeakerVoiceprint::from_f32_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert!(SpeakerVoiceprint::from_f32_bytes(&[0u8; 4]).is_err());
        let vp_from_bytes = SpeakerVoiceprint::from_f32_bytes(&bytes).unwrap();
        assert_eq!(vp_from_bytes, vp);
    }

    #[test]
    fn stream_config_default_and_session_set_mode() {
        let cfg = StreamConfig::default();
        assert_eq!(cfg.left_context_frames, 70);
        assert_eq!(cfg.chunk_frames, 2);
        assert_eq!(cfg.right_context_frames, 8);

        let mut sess = HaasStreamingSession::new();
        assert_eq!(sess.mode(), None);
        sess.committed_offset = 16_000;
        sess.committed_text.push_str("前");
        sess.set_mode(TranscriptMode::Intended);
        assert_eq!(sess.mode(), Some(TranscriptMode::Intended));
        assert_eq!(sess.committed_samples(), 0);
        assert!(sess.committed_text.is_empty());
        sess.committed_offset = 8_000;
        sess.reset();
        assert_eq!(sess.committed_samples(), 0);
        assert_eq!(sess.mode(), Some(TranscriptMode::Intended));
    }
}
