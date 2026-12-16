//! `HaasTernaryEngine` — end-to-end pure-Rust Haas-ja-v1.0-Ternary ASR inference engine
//! (16 kHz Log-Mel frontend -> 24-layer FastConformer encoder -> 2-layer KDA predictor ->
//! TDT greedy duration-skip decoder -> embedded SentencePiece tokenizer).

use std::path::Path;
use std::time::Instant;

use thiserror::Error;

use crate::decoder::HaasDecoder;
use crate::encoder::HaasEncoder;
use crate::frontend::{
    FrontendScratchpad, HaasFrontend, MIN_SAMPLES, N_FFT, SAMPLE_RATE, WIN_LENGTH,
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
const MAX_CHUNK_SAMPLES: usize = 30 * SAMPLE_RATE as usize; // 480,000
const MIN_SPLIT_SAMPLES: usize = 22 * SAMPLE_RATE as usize; // 352,000
const TAIL_GUARD_SAMPLES: usize = SAMPLE_RATE as usize; // 16,000
const ENERGY_WIN_SAMPLES: usize = 640;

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
            num_threads: 4,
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

/// Splits long 16 kHz audio (> 30 s / 480,000 samples) into `(start, end)` sample ranges
/// by scanning 640-sample windows from `22 s` (`352,000`) to `min(30 s, rem - 1 s)` and
/// cutting at the minimum sum-of-squares energy window, matching `haas.py::segments`.
pub fn segment_audio(pcm_16k: &[f32]) -> Vec<(usize, usize)> {
    if pcm_16k.is_empty() {
        return Vec::new();
    }
    if pcm_16k.len() <= MAX_CHUNK_SAMPLES {
        return vec![(0, pcm_16k.len())];
    }

    let mut ranges = Vec::new();
    let mut offset = 0usize;
    while offset < pcm_16k.len() {
        let rem = pcm_16k.len() - offset;
        if rem <= MAX_CHUNK_SAMPLES {
            ranges.push((offset, pcm_16k.len()));
            break;
        }
        let hi = MAX_CHUNK_SAMPLES.min(rem.saturating_sub(TAIL_GUARD_SAMPLES));
        let lo = MIN_SPLIT_SAMPLES.min(hi.saturating_sub(ENERGY_WIN_SAMPLES));
        let mut best_pos = hi;
        let mut best_energy = f32::INFINITY;
        let mut pos = lo;
        while pos + ENERGY_WIN_SAMPLES <= hi {
            let energy: f32 = pcm_16k[offset + pos..offset + pos + ENERGY_WIN_SAMPLES]
                .iter()
                .map(|&s| s * s)
                .sum();
            if energy < best_energy {
                best_energy = energy;
                best_pos = pos + ENERGY_WIN_SAMPLES / 2;
            }
            pos += ENERGY_WIN_SAMPLES / 2;
        }
        let split_at = best_pos.max(1).min(rem);
        ranges.push((offset, offset + split_at));
        offset += split_at;
    }
    ranges
}

/// End-to-end pure-Rust Haas-ja-v1.0-Ternary inference engine.
pub struct HaasTernaryEngine {
    frontend: HaasFrontend,
    encoder: HaasEncoder,
    decoder: HaasDecoder,
    tokenizer: SentencePieceTokenizer,
    stats: EngineStats,
}

impl HaasTernaryEngine {
    /// Opens and loads `haas-ja-ternary.safetensors` from disk.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, HaasError> {
        let t0 = Instant::now();
        let path_ref = path.as_ref();
        let mmap_bytes = std::fs::metadata(path_ref)
            .map(|m| m.len() as usize)
            .unwrap_or(0);
        let weights = HaasWeights::load(path_ref)?;
        Self::from_weights_inner(&weights, mmap_bytes, t0)
    }

    /// Loads `HaasTernaryEngine` from an in-memory safetensors byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, HaasError> {
        let t0 = Instant::now();
        let weights = HaasWeights::from_bytes(bytes)?;
        Self::from_weights_inner(&weights, bytes.len(), t0)
    }

    /// Constructs `HaasTernaryEngine` from already-parsed [`HaasWeights`].
    pub fn from_weights(weights: &HaasWeights) -> Result<Self, HaasError> {
        Self::from_weights_inner(weights, 0, Instant::now())
    }

    fn from_weights_inner(
        weights: &HaasWeights,
        mmap_bytes: usize,
        t0: Instant,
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

        let stats = EngineStats {
            mmap_bytes,
            quantized_tensor_count: 0,
            vocab_size: tokenizer.vocab_size(),
            load_ms: t0.elapsed().as_secs_f32() * 1000.0,
        };

        Ok(Self {
            frontend,
            encoder,
            decoder,
            tokenizer,
            stats,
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

    /// Transcribes 16 kHz mono `f32` PCM audio end-to-end.
    ///
    /// Empty or all-silent inputs return an empty transcript cleanly. Short non-silent
    /// clips (< 480 samples) are zero-padded to `MIN_SAMPLES` by the frontend. Audio longer
    /// than 30 seconds is segmented at minimum-energy windows via [`segment_audio`].
    pub fn transcribe(&self, pcm_16k: &[f32]) -> Result<HaasTranscript, HaasError> {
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

        for (start, end) in segments {
            let chunk = &pcm_16k[start..end];
            if chunk.is_empty() || chunk.iter().all(|&s| s == 0.0) {
                continue;
            }
            let mut scratch = self.frontend.new_scratchpad(chunk.len().max(MIN_SAMPLES));
            let mel = self.frontend.extract(chunk, &mut scratch);
            let (enc_proj, out_len) = self.encoder.encode_mel_features(&mel)?;
            if out_len == 0 {
                continue;
            }
            let tokens = self.decoder.decode_greedy(&enc_proj, out_len);
            let chunk_text = self.tokenizer.decode(&tokens);
            if !chunk_text.is_empty() {
                chunk_texts.push(chunk_text);
            }
            all_tokens.extend(tokens);
        }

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
}
