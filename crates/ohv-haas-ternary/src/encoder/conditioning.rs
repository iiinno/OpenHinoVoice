//! Speaker FiLM conditioning (`SpeakerVoiceprint`) and Haas-ja-v1.5 buffered streaming masks.

use rayon::prelude::*;

use crate::HaasError;

/// Dimensionality of precomputed speaker voiceprint embeddings (ReDimNet2-B6).
pub const SPEAKER_EMBED_DIM: usize = 192;

/// Validated, L2-normalized 192-dimensional speaker voiceprint for Focus Mode (FiLM conditioning).
///
/// Note: The `haas-ja-speaker.safetensors` (ReDimNet2-B6 embedder) is not yet uploaded on the
/// StudioYebisu Hugging Face repository, so this API accepts precomputed 192-d `f32` voiceprints
/// directly.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerVoiceprint([f32; SPEAKER_EMBED_DIM]);

impl SpeakerVoiceprint {
    /// Validates and L2-normalizes a 192-element `f32` speaker embedding slice.
    ///
    /// Rejects slices whose length is not [`SPEAKER_EMBED_DIM`], that contain non-finite
    /// values (`NaN` / `±inf`), or whose L2 norm is `<= 1e-6`.
    pub fn from_slice(values: &[f32]) -> Result<Self, HaasError> {
        if values.len() != SPEAKER_EMBED_DIM {
            return Err(HaasError::InferenceError(format!(
                "speaker voiceprint length must be {SPEAKER_EMBED_DIM}, got {}",
                values.len()
            )));
        }
        let mut sum_sq = 0.0_f64;
        for (i, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(HaasError::InferenceError(format!(
                    "speaker voiceprint contains non-finite value at index {i}"
                )));
            }
            sum_sq += (v as f64) * (v as f64);
        }
        let norm = sum_sq.sqrt();
        if norm <= 1e-6 {
            return Err(HaasError::InferenceError(format!(
                "speaker voiceprint L2 norm ({norm}) must be > 1e-6"
            )));
        }
        let inv_norm = (1.0_f64 / norm) as f32;
        let mut out = [0.0_f32; SPEAKER_EMBED_DIM];
        for (dst, &src) in out.iter_mut().zip(values.iter()) {
            *dst = src * inv_norm;
        }
        Ok(Self(out))
    }

    /// Parses little-endian IEEE 754 `f32` bytes (`192 * 4 = 768` bytes) and validates/normalizes.
    pub fn from_f32_bytes(bytes: &[u8]) -> Result<Self, HaasError> {
        let expected_bytes = SPEAKER_EMBED_DIM * std::mem::size_of::<f32>();
        if bytes.len() != expected_bytes {
            return Err(HaasError::InferenceError(format!(
                "speaker voiceprint byte length must be {expected_bytes}, got {}",
                bytes.len()
            )));
        }
        let mut values = [0.0_f32; SPEAKER_EMBED_DIM];
        for (dst, chunk) in values.iter_mut().zip(bytes.chunks_exact(4)) {
            *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        Self::from_slice(&values)
    }

    /// Returns the unit-normalized 192-dimensional embedding array.
    pub fn as_slice(&self) -> &[f32; SPEAKER_EMBED_DIM] {
        &self.0
    }
}

/// Configuration for buffered streaming inference matching `Haas-ja-v1.5`.
///
/// Default values `(left=70, chunk=2, right=8)` correspond to 5.6 s left context,
/// 160 ms emit chunk, and 640 ms right lookahead (800 ms algorithmic latency at 80 ms/frame).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamConfig {
    pub left_context_frames: usize,
    pub chunk_frames: usize,
    pub right_context_frames: usize,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            left_context_frames: 70,
            chunk_frames: 2,
            right_context_frames: 8,
        }
    }
}

/// Per-frame streaming attention visibility mask and depthwise-conv future horizon
/// produced by [`streaming_masks`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamingMasks {
    /// Flattened `[n_frames * n_frames]` mask where `attn_blocked[i * n_frames + j]` is `true`
    /// iff key frame `j` is blocked for query frame `i` (`j < start || j > end`).
    pub attn_blocked: Vec<bool>,
    /// Per-frame inclusive start index `[n_frames]` of visible attention keys.
    pub visible_start: Vec<usize>,
    /// Per-frame inclusive end index `[n_frames]` of visible attention keys and depthwise conv.
    pub visible_end: Vec<usize>,
    pub n_frames: usize,
}

/// Computes Haas-ja-v1.5 buffered-streaming attention and depthwise-conv visibility masks,
/// matching `haas.py::streaming_masks(n_frames, left, chunk, right, offset)`.
pub fn streaming_masks(
    n_frames: usize,
    left: usize,
    chunk: usize,
    right: usize,
    offset: usize,
) -> StreamingMasks {
    if n_frames == 0 {
        return StreamingMasks {
            attn_blocked: Vec::new(),
            visible_start: Vec::new(),
            visible_end: Vec::new(),
            n_frames: 0,
        };
    }
    assert!(chunk > 0, "streaming_masks: chunk must be > 0");
    let offset_mod = offset % chunk;
    let chunk_i = chunk as isize;
    let offset_i = offset_mod as isize;
    let left_i = left as isize;
    let right_i = right as isize;

    let mut visible_start = Vec::with_capacity(n_frames);
    let mut visible_end = Vec::with_capacity(n_frames);
    let mut attn_blocked = vec![false; n_frames * n_frames];

    for i in 0..n_frames {
        let t = i as isize - offset_i;
        let cs = t.div_euclid(chunk_i) * chunk_i + offset_i;
        let start = (cs - left_i).max(0) as usize;
        let end = (cs + chunk_i - 1 + right_i).max(0) as usize;
        visible_start.push(start);
        visible_end.push(end);

        let row = &mut attn_blocked[i * n_frames..(i + 1) * n_frames];
        for (j, blocked) in row.iter_mut().enumerate() {
            *blocked = j < start || j > end;
        }
    }

    StreamingMasks {
        attn_blocked,
        visible_start,
        visible_end,
        n_frames,
    }
}

/// Applies FiLM speaker conditioning (`x = x + x * gamma + beta` with `[gamma; beta] = W * vp + b`)
/// in-place to encoder frames `[t, d_model]`.
pub(super) fn apply_film_with_params(
    x: &mut [f32],
    t: usize,
    d_model: usize,
    weight: &[f32],
    bias: &[f32],
    vp: &SpeakerVoiceprint,
) -> Result<(), HaasError> {
    if x.len() < t * d_model {
        return Err(HaasError::ShapeMismatch(format!(
            "apply_film input len {} < t ({t}) * d_model ({d_model})",
            x.len()
        )));
    }
    let expected_out = 2 * d_model;
    if bias.len() != expected_out || weight.len() != expected_out * SPEAKER_EMBED_DIM {
        return Err(HaasError::ShapeMismatch(format!(
            "speaker_modulation shape mismatch: weight len {}, bias len {}, expected {} and {}",
            weight.len(),
            bias.len(),
            expected_out * SPEAKER_EMBED_DIM,
            expected_out
        )));
    }

    let emb = vp.as_slice();
    let mut params = vec![0.0_f32; expected_out];
    for (r, dst) in params.iter_mut().enumerate() {
        let row = &weight[r * SPEAKER_EMBED_DIM..(r + 1) * SPEAKER_EMBED_DIM];
        let mut acc = bias[r];
        for (&w, &e) in row.iter().zip(emb.iter()) {
            acc += w * e;
        }
        *dst = acc;
    }

    let (gamma, beta) = params.split_at(d_model);
    x[..t * d_model].par_chunks_mut(d_model).for_each(|frame| {
        for d in 0..d_model {
            let v = frame[d];
            frame[d] = v + v * gamma[d] + beta[d];
        }
    });
    Ok(())
}
