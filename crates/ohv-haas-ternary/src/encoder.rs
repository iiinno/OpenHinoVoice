//! Pure-Rust 8x Conv2d Pre-Encoder and 24-layer FastConformer Encoder
//! matching `StudioYebisu-ship-it/Haas-ja-v1.0-Ternary` and `Haas-ja-v1.5-Ternary-4bit` (`haas.py`).

use rayon::prelude::*;

use crate::weights::{HaasWeights, LinearWeight, TernaryLutPanel};
use crate::{HaasError, D_MODEL, ENCODER_LAYERS, HEAD_DIM, NUM_HEADS};

const LAYER_NORM_EPS: f32 = 1e-5;
const BATCH_NORM_EPS: f32 = 1e-5;
const PRE_ENCODE_CONV_INDICES: [usize; 5] = [0, 2, 3, 5, 6];
/// Precomputed relative sinusoidal positional embedding capacity (covers up to ~41s @ 80ms/frame).
const MAX_POS_SEQ: usize = 512;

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
fn apply_film_with_params(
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

/// Reusable scratch buffers for `HaasEncoder::encode_with_scratch` to eliminate
/// per-utterance `mmap`/`munmap` allocations and per-head heap allocations.
#[derive(Debug, Default)]
pub struct EncoderScratchpad {
    pre_buf_a: Vec<f32>,
    pre_buf_b: Vec<f32>,
    pre_flat: Vec<f32>,
    norm_buf: Vec<f32>,
    ffn_hidden_buf: Vec<f32>,
    proj_out_buf: Vec<f32>,
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    p_buf: Vec<f32>,
    k_heads: Vec<f32>,
    v_heads: Vec<f32>,
    p_heads: Vec<f32>,
    scores_buf: Vec<f32>,
    attn_concat_buf: Vec<f32>,
    conv_pw1_buf: Vec<f32>,
    conv_glu_buf: Vec<f32>,
    conv_dw_buf: Vec<f32>,
}

impl EncoderScratchpad {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(max_seq_len: usize, d_model: usize, ffn_dim: usize) -> Self {
        let mut s = Self::default();
        if max_seq_len > 0 {
            s.ensure(max_seq_len, 2 * max_seq_len - 1, d_model, ffn_dim);
            // Pre-size ping-pong buffers for 8x pre-encode (conv.0: 256 * (4 * max_seq_len) * 40).
            resize_zero(&mut s.pre_buf_a, 256 * (max_seq_len * 4) * 40);
            resize_zero(&mut s.pre_buf_b, 256 * (max_seq_len * 2) * 20);
            resize_zero(&mut s.pre_flat, max_seq_len * 256 * 10);
        }
        s
    }

    fn ensure(&mut self, seq_len: usize, pos_len: usize, d_model: usize, ffn_dim: usize) {
        let td = seq_len * d_model;
        let pd = pos_len * d_model;
        let head_td = NUM_HEADS * seq_len * HEAD_DIM;
        let head_pd = NUM_HEADS * pos_len * HEAD_DIM;
        resize_zero(&mut self.norm_buf, td);
        resize_zero(&mut self.ffn_hidden_buf, seq_len * ffn_dim);
        resize_zero(&mut self.proj_out_buf, td);
        resize_zero(&mut self.q_buf, td);
        resize_zero(&mut self.k_buf, td);
        resize_zero(&mut self.v_buf, td);
        resize_zero(&mut self.p_buf, pd);
        resize_zero(&mut self.k_heads, head_td);
        resize_zero(&mut self.v_heads, head_td);
        resize_zero(&mut self.p_heads, head_pd);
        // 4 query score rows per head for 4-query register-blocked attention.
        resize_zero(&mut self.scores_buf, NUM_HEADS * 4 * seq_len);
        resize_zero(&mut self.attn_concat_buf, td);
        resize_zero(&mut self.conv_pw1_buf, seq_len * 2 * d_model);
        resize_zero(&mut self.conv_glu_buf, td);
        resize_zero(&mut self.conv_dw_buf, td);
    }
}

#[inline]
fn resize_zero(buf: &mut Vec<f32>, len: usize) {
    if buf.len() < len {
        buf.resize(len, 0.0);
    }
}

struct Conv2dLayer {
    weight: Vec<f32>, // [c_out, c_in_per_group, kh, kw]
    bias: Option<Vec<f32>>,
    c_out: usize,
    c_in_per_group: usize,
    kh: usize,
    kw: usize,
    stride: usize,
    padding: usize,
    groups: usize,
    relu: bool,
}

struct PreEncode {
    convs: Vec<Conv2dLayer>,
    out: LinearWeight,
    out_bias: Option<Vec<f32>>,
    scale: f32,
}

struct LayerNormWeights {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

struct FeedForward {
    norm: LayerNormWeights,
    linear1: LinearWeight,
    bias1: Option<Vec<f32>>,
    linear2: LinearWeight,
    bias2: Option<Vec<f32>>,
}

struct RelPosAttention {
    norm: LayerNormWeights,
    linear_q: LinearWeight,
    bias_q: Option<Vec<f32>>,
    linear_k: LinearWeight,
    bias_k: Option<Vec<f32>>,
    linear_v: LinearWeight,
    bias_v: Option<Vec<f32>>,
    linear_out: LinearWeight,
    bias_out: Option<Vec<f32>>,
    linear_pos: LinearWeight,
    pos_bias_u: Vec<f32>, // [NUM_HEADS * HEAD_DIM]
    pos_bias_v: Vec<f32>, // [NUM_HEADS * HEAD_DIM]
    scale: f32,
}

struct ConvModule {
    norm: LayerNormWeights,
    pointwise_conv1: LinearWeight,
    pw1_bias: Option<Vec<f32>>,
    /// Depthwise conv weights transposed to `[kernel_size, d_model]` with BatchNorm scale folded in.
    depthwise_weight_kd: Vec<f32>,
    /// Depthwise conv bias with BatchNorm scale & shift folded in (`dw_bias * bn_scale + bn_shift`).
    fused_bias: Vec<f32>,
    kernel_size: usize,
    pointwise_conv2: LinearWeight,
    pw2_bias: Option<Vec<f32>>,
}

struct FastConformerLayer {
    ff1: FeedForward,
    attn: RelPosAttention,
    conv: ConvModule,
    ff2: FeedForward,
    norm_out: LayerNormWeights,
}

pub struct HaasEncoder {
    pre_encode: PreEncode,
    speaker_mod: Option<(Vec<f32>, Vec<f32>)>,
    layers: Vec<FastConformerLayer>,
    joint_enc: LinearWeight,
    joint_enc_bias: Option<Vec<f32>>,
    /// Precomputed relative positional embeddings `[2 * MAX_POS_SEQ - 1, d_model]`.
    pos_emb_table: Vec<f32>,
    d_model: usize,
}

/// Folds BatchNorm1d (`weight`, `bias`, `running_mean`, `running_var`) into a depthwise Conv1d
/// weight `[d_model, kernel_size]` (transposed to `[kernel_size, d_model]`) and bias `[d_model]`.
#[allow(clippy::too_many_arguments)]
fn fold_depthwise_bn(
    depthwise_weight_raw: &[f32],
    depthwise_bias: Option<&[f32]>,
    kernel_size: usize,
    d_model: usize,
    bn_weight: &[f32],
    bn_bias: &[f32],
    bn_mean: &[f32],
    bn_var: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let mut depthwise_weight_kd = vec![0.0_f32; kernel_size * d_model];
    let mut fused_bias = Vec::with_capacity(d_model);

    for c in 0..d_model {
        let scale = bn_weight[c] / (bn_var[c] + BATCH_NORM_EPS).sqrt();
        let shift = bn_bias[c] - bn_mean[c] * scale;
        let dw_b = depthwise_bias.map_or(0.0, |b| b[c]);
        fused_bias.push(dw_b * scale + shift);
        for ki in 0..kernel_size {
            depthwise_weight_kd[ki * d_model + c] =
                depthwise_weight_raw[c * kernel_size + ki] * scale;
        }
    }

    (depthwise_weight_kd, fused_bias)
}

/// Generates relative sinusoidal positional embeddings of shape `[2 * n - 1, d_model]`.
///
/// Relative positions `p` run from `+(n - 1)` down to `-(n - 1)`.
/// For each `i in 0..(d_model / 2)`:
/// - `div = exp(-(2 * i) * ln(10000.0) / d_model)`
/// - `pe[idx, 2 * i] = sin(p * div)`
/// - `pe[idx, 2 * i + 1] = cos(p * div)`
pub fn sinusoidal_positions(n: usize, d_model: usize) -> Vec<f32> {
    if n == 0 || d_model == 0 {
        return Vec::new();
    }
    let total_pos = 2 * n - 1;
    let half = d_model / 2;
    let neg_ln_10000_over_d = -(10000.0_f32.ln()) / (d_model as f32);

    let div_term: Vec<f32> = (0..half)
        .map(|i| ((2 * i) as f32 * neg_ln_10000_over_d).exp())
        .collect();

    let mut pe = vec![0.0_f32; total_pos * d_model];
    for idx in 0..total_pos {
        let p = (n as isize - 1 - idx as isize) as f32;
        let row = &mut pe[idx * d_model..(idx + 1) * d_model];
        for (i, &div) in div_term.iter().enumerate() {
            let (s, c) = (p * div).sin_cos();
            row[2 * i] = s;
            row[2 * i + 1] = c;
        }
    }
    pe
}

impl HaasEncoder {
    pub fn from_weights(weights: &HaasWeights) -> Result<Self, HaasError> {
        let mut convs = Vec::with_capacity(PRE_ENCODE_CONV_INDICES.len());
        for &j in &PRE_ENCODE_CONV_INDICES {
            let w_key = format!("encoder.pre_encode.conv.{j}.weight");
            let b_key = format!("encoder.pre_encode.conv.{j}.bias");
            let shape = weights.get_shape(&w_key)?;
            if shape.len() != 4 {
                return Err(HaasError::InvalidFormat(format!(
                    "{w_key}: expected 4D Conv2d weight, got {shape:?}"
                )));
            }
            let (c_out, c_in_per_group, kh, kw) = (shape[0], shape[1], shape[2], shape[3]);
            let weight = weights.get_f32(&w_key)?;
            let bias = weights.get_f32_opt(&b_key);

            let down = matches!(j, 0 | 2 | 5);
            let stride = if down { 2 } else { 1 };
            let padding = if kh == 3 { 1 } else { 0 };
            let groups = if matches!(j, 2 | 5) { 256 } else { 1 };
            let relu = matches!(j, 0 | 3 | 6);

            convs.push(Conv2dLayer {
                weight,
                bias,
                c_out,
                c_in_per_group,
                kh,
                kw,
                stride,
                padding,
                groups,
                relu,
            });
        }

        let pre_out = weights.get_linear("encoder.pre_encode.out.weight")?;
        let pre_out_bias = weights.get_f32_opt("encoder.pre_encode.out.bias");
        let d_model = pre_out.rows();
        if d_model != D_MODEL {
            return Err(HaasError::InvalidFormat(format!(
                "encoder.pre_encode.out.weight: expected d_model={D_MODEL}, got {d_model}"
            )));
        }

        let pre_encode = PreEncode {
            convs,
            out: pre_out,
            out_bias: pre_out_bias,
            scale: (d_model as f32).sqrt(), // 32.0 for d_model = 1024
        };

        let mut layers = Vec::with_capacity(ENCODER_LAYERS);
        for l in 0..ENCODER_LAYERS {
            let p = format!("encoder.layers.{l}");

            let ff1 = load_ffn(
                weights,
                &format!("{p}.norm_feed_forward1"),
                &format!("{p}.feed_forward1"),
            )?;
            let ff2 = load_ffn(
                weights,
                &format!("{p}.norm_feed_forward2"),
                &format!("{p}.feed_forward2"),
            )?;

            let attn_norm = load_layer_norm(weights, &format!("{p}.norm_self_att"))?;
            let sa = format!("{p}.self_attn");
            let attn = RelPosAttention {
                norm: attn_norm,
                linear_q: weights.get_linear(&format!("{sa}.linear_q.weight"))?,
                bias_q: weights.get_f32_opt(&format!("{sa}.linear_q.bias")),
                linear_k: weights.get_linear(&format!("{sa}.linear_k.weight"))?,
                bias_k: weights.get_f32_opt(&format!("{sa}.linear_k.bias")),
                linear_v: weights.get_linear(&format!("{sa}.linear_v.weight"))?,
                bias_v: weights.get_f32_opt(&format!("{sa}.linear_v.bias")),
                linear_out: weights.get_linear(&format!("{sa}.linear_out.weight"))?,
                bias_out: weights.get_f32_opt(&format!("{sa}.linear_out.bias")),
                linear_pos: weights.get_linear(&format!("{sa}.linear_pos.weight"))?,
                pos_bias_u: weights.get_f32(&format!("{sa}.pos_bias_u"))?,
                pos_bias_v: weights.get_f32(&format!("{sa}.pos_bias_v"))?,
                scale: (HEAD_DIM as f32).powf(-0.5),
            };

            let conv_norm = load_layer_norm(weights, &format!("{p}.norm_conv"))?;
            let cm = format!("{p}.conv");
            let dw_key = format!("{cm}.depthwise_conv.weight");
            let dw_shape = weights.get_shape(&dw_key)?;
            if dw_shape.len() != 3 || dw_shape[0] != d_model || dw_shape[1] != 1 {
                return Err(HaasError::InvalidFormat(format!(
                    "{dw_key}: expected [{d_model}, 1, k], got {dw_shape:?}"
                )));
            }
            let kernel_size = dw_shape[2];
            let depthwise_weight_raw = weights.get_f32(&dw_key)?;
            let depthwise_bias = weights.get_f32_opt(&format!("{cm}.depthwise_conv.bias"));

            let bn_weight = weights.get_f32(&format!("{cm}.batch_norm.weight"))?;
            let bn_bias = weights.get_f32(&format!("{cm}.batch_norm.bias"))?;
            let bn_mean = weights.get_f32(&format!("{cm}.batch_norm.running_mean"))?;
            let bn_var = weights.get_f32(&format!("{cm}.batch_norm.running_var"))?;

            let (depthwise_weight_kd, fused_bias) = fold_depthwise_bn(
                &depthwise_weight_raw,
                depthwise_bias.as_deref(),
                kernel_size,
                d_model,
                &bn_weight,
                &bn_bias,
                &bn_mean,
                &bn_var,
            );

            let conv = ConvModule {
                norm: conv_norm,
                pointwise_conv1: load_pointwise_linear(
                    weights,
                    &format!("{cm}.pointwise_conv1.weight"),
                )?,
                pw1_bias: weights.get_f32_opt(&format!("{cm}.pointwise_conv1.bias")),
                depthwise_weight_kd,
                fused_bias,
                kernel_size,
                pointwise_conv2: load_pointwise_linear(
                    weights,
                    &format!("{cm}.pointwise_conv2.weight"),
                )?,
                pw2_bias: weights.get_f32_opt(&format!("{cm}.pointwise_conv2.bias")),
            };

            let norm_out = load_layer_norm(weights, &format!("{p}.norm_out"))?;

            layers.push(FastConformerLayer {
                ff1,
                attn,
                conv,
                ff2,
                norm_out,
            });
        }

        let speaker_mod = weights.speaker_modulation()?;
        if let Some((ref w, ref b)) = speaker_mod {
            let expected_out = 2 * d_model;
            if b.len() != expected_out || w.len() != expected_out * SPEAKER_EMBED_DIM {
                return Err(HaasError::ShapeMismatch(format!(
                    "speaker_modulation shape mismatch: weight len {}, bias len {}, expected {} and {}",
                    w.len(),
                    b.len(),
                    expected_out * SPEAKER_EMBED_DIM,
                    expected_out
                )));
            }
        }

        let joint_enc = weights.get_linear("joint.enc.weight")?;
        let joint_enc_bias = weights.get_f32_opt("joint.enc.bias");
        let pos_emb_table = sinusoidal_positions(MAX_POS_SEQ, d_model);

        Ok(Self {
            pre_encode,
            speaker_mod,
            layers,
            joint_enc,
            joint_enc_bias,
            pos_emb_table,
            d_model,
        })
    }

    pub fn joint_dim(&self) -> usize {
        self.joint_enc.rows()
    }

    /// Returns `true` when the loaded archive provides `speaker_modulation.proj.0.{weight,bias}`
    /// for Focus Mode (FiLM speaker conditioning).
    pub fn supports_speaker_conditioning(&self) -> bool {
        self.speaker_mod.is_some()
    }

    /// Applies FiLM speaker conditioning in-place to encoder input features `x` (`[t, d_model]`).
    ///
    /// Computes `[gamma; beta] = W * vp + b` (length `2 * d_model = 2048`) and applies
    /// `x = x + x * gamma[d] + beta[d]` for every frame and feature dimension.
    ///
    /// Note: The `haas-ja-speaker.safetensors` (ReDimNet2-B6 embedder) is not yet uploaded on
    /// StudioYebisu's Hugging Face repo, so callers must pass a precomputed 192-d voiceprint.
    pub fn apply_film(
        &self,
        x: &mut [f32],
        t: usize,
        d_model: usize,
        vp: &SpeakerVoiceprint,
    ) -> Result<(), HaasError> {
        let Some((ref weight, ref bias)) = self.speaker_mod else {
            return Err(HaasError::InferenceError(
                "model archive does not carry speaker_modulation.proj.0.{weight,bias}".into(),
            ));
        };
        if d_model != self.d_model {
            return Err(HaasError::ShapeMismatch(format!(
                "apply_film d_model mismatch: expected {}, got {d_model}",
                self.d_model
            )));
        }
        apply_film_with_params(x, t, d_model, weight, bias, vp)
    }

    pub fn new_scratchpad(&self, max_seq_len: usize) -> EncoderScratchpad {
        let ffn_dim = self
            .layers
            .first()
            .map_or(self.d_model * 4, |l| l.ff1.linear1.rows());
        EncoderScratchpad::with_capacity(max_seq_len, self.d_model, ffn_dim)
    }

    /// Runs the 8x Conv2d pre-encoder, 24 FastConformer layers, and `joint.enc` projection
    /// using a reusable `EncoderScratchpad` (offline mode, no speaker conditioning).
    pub fn encode_with_scratch(
        &self,
        mel: &[f32],
        n_mels: usize,
        t_padded: usize,
        valid_len: usize,
        scratch: &mut EncoderScratchpad,
    ) -> Result<(Vec<f32>, usize), HaasError> {
        self.encode_with_scratch_options(mel, n_mels, t_padded, valid_len, None, None, scratch)
    }

    /// Runs the 8x Conv2d pre-encoder, optional FiLM speaker conditioning, 24 FastConformer
    /// layers (with optional buffered streaming masks and depthwise-conv future-leak cut),
    /// and `joint.enc` projection using a reusable `EncoderScratchpad`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_with_scratch_options(
        &self,
        mel: &[f32],
        n_mels: usize,
        t_padded: usize,
        valid_len: usize,
        stream: Option<(StreamConfig, usize)>,
        voiceprint: Option<&SpeakerVoiceprint>,
        scratch: &mut EncoderScratchpad,
    ) -> Result<(Vec<f32>, usize), HaasError> {
        if let Some((cfg, _)) = stream {
            if cfg.chunk_frames == 0 {
                return Err(HaasError::InferenceError(
                    "stream chunk_frames must be > 0".into(),
                ));
            }
        }
        if voiceprint.is_some() && self.speaker_mod.is_none() {
            return Err(HaasError::InferenceError(
                "model archive does not carry speaker_modulation.proj.0.{weight,bias}".into(),
            ));
        }
        if mel.len() != n_mels * t_padded {
            return Err(HaasError::InvalidFormat(format!(
                "mel length {} does not match n_mels ({n_mels}) * t_padded ({t_padded})",
                mel.len()
            )));
        }
        if t_padded == 0 || valid_len == 0 || n_mels == 0 {
            return Ok((Vec::new(), 0));
        }

        let valid_len = valid_len.min(t_padded);

        let prof = std::env::var_os("OHV_PROFILE").is_some();
        let t0 = std::time::Instant::now();

        // 1. Pre-encode: `mel` is already [C=1, H=t_padded, W=n_mels] from `frontend.rs`
        let (mut x, seq_len) = self.run_pre_encode(mel, n_mels, t_padded, scratch)?;
        let pre_ms = t0.elapsed().as_secs_f64() * 1e3;
        if seq_len == 0 {
            return Ok((Vec::new(), 0));
        }

        let out_len = valid_len.div_ceil(8).min(seq_len);
        if out_len == 0 {
            return Ok((Vec::new(), 0));
        }

        // 1b. Optional Focus Mode FiLM speaker conditioning right after pre_encode (x32)
        //     and before encoder layer 0.
        if let Some(vp) = voiceprint {
            self.apply_film(&mut x, seq_len, self.d_model, vp)?;
        }

        // 1c. Optional buffered streaming attention/conv masks.
        let stream_masks = stream.map(|(cfg, offset)| {
            streaming_masks(
                seq_len,
                cfg.left_context_frames,
                cfg.chunk_frames,
                cfg.right_context_frames,
                offset,
            )
        });
        let stream_window = stream_masks
            .as_ref()
            .map(|m| (m.visible_start.as_slice(), m.visible_end.as_slice()));
        let visible_end = stream_masks.as_ref().map(|m| m.visible_end.as_slice());

        // 2. Slice precomputed relative positional embeddings `[2 * seq_len - 1, d_model]`
        let t_pos = std::time::Instant::now();
        let pos_len = 2 * seq_len - 1;
        let owned_pos_emb: Vec<f32>;
        let pos_emb: &[f32] = if seq_len <= MAX_POS_SEQ {
            let start_row = MAX_POS_SEQ - seq_len;
            let end_row = MAX_POS_SEQ + seq_len - 1;
            &self.pos_emb_table[start_row * self.d_model..end_row * self.d_model]
        } else {
            owned_pos_emb = sinusoidal_positions(seq_len, self.d_model);
            &owned_pos_emb
        };
        let pos_panel = if pos_len >= 2
            && self.d_model % 32 == 0
            && self
                .layers
                .first()
                .is_some_and(|l| l.attn.linear_pos.supports_lut_panel())
        {
            Some(TernaryLutPanel::from_f32(pos_emb, pos_len, self.d_model))
        } else {
            None
        };
        let pos_ms = t_pos.elapsed().as_secs_f64() * 1e3;

        // Ensure persistent scratch buffers are sized for `seq_len`
        let ffn_dim = self
            .layers
            .first()
            .map_or(self.d_model * 4, |l| l.ff1.linear1.rows());
        scratch.ensure(seq_len, pos_len, self.d_model, ffn_dim);

        let td = seq_len * self.d_model;
        let pd = pos_len * self.d_model;
        let head_td = NUM_HEADS * seq_len * HEAD_DIM;
        let head_pd = NUM_HEADS * pos_len * HEAD_DIM;

        let (mut ff1_ms, mut attn_ms, mut conv_ms, mut ff2_ms, mut ln_ms) =
            (0.0, 0.0, 0.0, 0.0, 0.0);

        // 3. 24 FastConformer layers
        for layer in &self.layers {
            let s = std::time::Instant::now();
            run_ffn(
                &layer.ff1,
                &mut x,
                seq_len,
                self.d_model,
                &mut scratch.norm_buf[..td],
                &mut scratch.ffn_hidden_buf[..seq_len * ffn_dim],
                &mut scratch.proj_out_buf[..td],
            );
            if prof {
                ff1_ms += s.elapsed().as_secs_f64() * 1e3;
            }

            let s = std::time::Instant::now();
            run_rel_pos_attn(
                &layer.attn,
                &mut x,
                pos_emb,
                pos_panel.as_ref(),
                seq_len,
                out_len,
                self.d_model,
                stream_window,
                &mut scratch.norm_buf[..td],
                &mut scratch.q_buf[..td],
                &mut scratch.k_buf[..td],
                &mut scratch.v_buf[..td],
                &mut scratch.p_buf[..pd],
                &mut scratch.k_heads[..head_td],
                &mut scratch.v_heads[..head_td],
                &mut scratch.p_heads[..head_pd],
                &mut scratch.scores_buf[..NUM_HEADS * 4 * seq_len],
                &mut scratch.attn_concat_buf[..td],
                &mut scratch.proj_out_buf[..td],
            );
            if prof {
                attn_ms += s.elapsed().as_secs_f64() * 1e3;
            }

            let s = std::time::Instant::now();
            run_conv_module(
                &layer.conv,
                &mut x,
                seq_len,
                out_len,
                self.d_model,
                visible_end,
                &mut scratch.norm_buf[..td],
                &mut scratch.conv_pw1_buf[..seq_len * 2 * self.d_model],
                &mut scratch.conv_glu_buf[..td],
                &mut scratch.conv_dw_buf[..td],
                &mut scratch.proj_out_buf[..td],
            );
            if prof {
                conv_ms += s.elapsed().as_secs_f64() * 1e3;
            }

            let s = std::time::Instant::now();
            run_ffn(
                &layer.ff2,
                &mut x,
                seq_len,
                self.d_model,
                &mut scratch.norm_buf[..td],
                &mut scratch.ffn_hidden_buf[..seq_len * ffn_dim],
                &mut scratch.proj_out_buf[..td],
            );
            if prof {
                ff2_ms += s.elapsed().as_secs_f64() * 1e3;
            }

            let s = std::time::Instant::now();
            layer_norm(
                &x,
                seq_len,
                self.d_model,
                &layer.norm_out,
                &mut scratch.norm_buf[..td],
            );
            x[..td].copy_from_slice(&scratch.norm_buf[..td]);
            if prof {
                ln_ms += s.elapsed().as_secs_f64() * 1e3;
            }
        }

        // 4. Joint encoder projection over valid frames [0..out_len]
        let s = std::time::Instant::now();
        let enc_proj = self.joint_enc.linear_batch(
            &x[..out_len * self.d_model],
            self.joint_enc_bias.as_deref(),
            out_len,
        );
        if prof {
            let je_ms = s.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "PROF seq={seq_len} out={out_len} pre_encode={pre_ms:.1}ms pos_panel={pos_ms:.1}ms ff1={ff1_ms:.1}ms attn={attn_ms:.1}ms conv={conv_ms:.1}ms ff2={ff2_ms:.1}ms norm_out={ln_ms:.1}ms joint_enc={je_ms:.1}ms"
            );
        }

        Ok((enc_proj, out_len))
    }

    /// Runs the 8x Conv2d pre-encoder, 24 FastConformer layers, and `joint.enc` projection.
    ///
    /// - `mel`: `[t_padded, n_mels]` row-major (`mel[t * n_mels + m]`), matching
    ///   `crate::frontend::MelFeatures::data` (already laid out as 1-channel `[C=1, H=t_padded, W=n_mels]`).
    /// - Returns `(enc_proj, out_len)` where `enc_proj` has length `out_len * self.joint_dim()`.
    pub fn encode(
        &self,
        mel: &[f32],
        n_mels: usize,
        t_padded: usize,
        valid_len: usize,
    ) -> Result<(Vec<f32>, usize), HaasError> {
        let mut scratch = EncoderScratchpad::new();
        self.encode_with_scratch(mel, n_mels, t_padded, valid_len, &mut scratch)
    }

    /// Convenience wrapper accepting `crate::frontend::MelFeatures` directly.
    pub fn encode_mel_features(
        &self,
        mel: &crate::frontend::MelFeatures,
    ) -> Result<(Vec<f32>, usize), HaasError> {
        self.encode(&mel.data, mel.n_mels, mel.padded_frames, mel.valid_frames)
    }

    /// Convenience wrapper accepting `MelFeatures` and a reusable `EncoderScratchpad`.
    pub fn encode_mel_features_with_scratch(
        &self,
        mel: &crate::frontend::MelFeatures,
        scratch: &mut EncoderScratchpad,
    ) -> Result<(Vec<f32>, usize), HaasError> {
        self.encode_with_scratch(
            &mel.data,
            mel.n_mels,
            mel.padded_frames,
            mel.valid_frames,
            scratch,
        )
    }

    /// Convenience wrapper accepting `MelFeatures`, optional buffered streaming configuration
    /// `(StreamConfig, offset)`, optional [`SpeakerVoiceprint`], and a reusable `EncoderScratchpad`.
    pub fn encode_mel_features_with_options(
        &self,
        mel: &crate::frontend::MelFeatures,
        stream: Option<(StreamConfig, usize)>,
        voiceprint: Option<&SpeakerVoiceprint>,
        scratch: &mut EncoderScratchpad,
    ) -> Result<(Vec<f32>, usize), HaasError> {
        self.encode_with_scratch_options(
            &mel.data,
            mel.n_mels,
            mel.padded_frames,
            mel.valid_frames,
            stream,
            voiceprint,
            scratch,
        )
    }

    fn run_pre_encode(
        &self,
        mel: &[f32],
        n_mels: usize,
        t_padded: usize,
        scratch: &mut EncoderScratchpad,
    ) -> Result<(Vec<f32>, usize), HaasError> {
        // `mel` is [t_padded, n_mels] == [C=1, H=t_padded, W=n_mels].
        // Ping-pong between `scratch.pre_buf_a` and `scratch.pre_buf_b` with zero per-call allocs.
        let mut c = 1usize;
        let mut h = t_padded;
        let mut w = n_mels;
        let mut out_in_a = false;

        for (idx, conv) in self.pre_encode.convs.iter().enumerate() {
            let (next_h, next_w) = if idx == 0 {
                out_in_a = true;
                conv2d_into(mel, c, h, w, conv, &mut scratch.pre_buf_a)?
            } else if out_in_a {
                out_in_a = false;
                let in_len = c * h * w;
                conv2d_into(
                    &scratch.pre_buf_a[..in_len],
                    c,
                    h,
                    w,
                    conv,
                    &mut scratch.pre_buf_b,
                )?
            } else {
                out_in_a = true;
                let in_len = c * h * w;
                conv2d_into(
                    &scratch.pre_buf_b[..in_len],
                    c,
                    h,
                    w,
                    conv,
                    &mut scratch.pre_buf_a,
                )?
            };
            c = conv.c_out;
            h = next_h;
            w = next_w;
            if h == 0 || w == 0 {
                return Ok((Vec::new(), 0));
            }
        }

        let feat: &[f32] = if out_in_a {
            &scratch.pre_buf_a[..c * h * w]
        } else {
            &scratch.pre_buf_b[..c * h * w]
        };

        // Parallel transpose [C, H, W] -> [H, C * W] into reusable `scratch.pre_flat`
        let flat_dim = c * w;
        resize_zero(&mut scratch.pre_flat, h * flat_dim);
        let flat = &mut scratch.pre_flat[..h * flat_dim];
        let hw = h * w;
        flat.par_chunks_mut(flat_dim)
            .enumerate()
            .for_each(|(t, dst_row)| {
                let row_off = t * w;
                for ch in 0..c {
                    let src_row = &feat[ch * hw + row_off..ch * hw + row_off + w];
                    dst_row[ch * w..(ch + 1) * w].copy_from_slice(src_row);
                }
            });

        let mut out =
            self.pre_encode
                .out
                .linear_batch(flat, self.pre_encode.out_bias.as_deref(), h);

        let scale = self.pre_encode.scale;
        out.par_chunks_mut(4096).for_each(|chunk| {
            for v in chunk.iter_mut() {
                *v *= scale;
            }
        });

        Ok((out, h))
    }
}

fn load_layer_norm(weights: &HaasWeights, prefix: &str) -> Result<LayerNormWeights, HaasError> {
    Ok(LayerNormWeights {
        weight: weights.get_f32(&format!("{prefix}.weight"))?,
        bias: weights.get_f32(&format!("{prefix}.bias"))?,
    })
}

fn load_ffn(
    weights: &HaasWeights,
    norm_prefix: &str,
    ffn_prefix: &str,
) -> Result<FeedForward, HaasError> {
    Ok(FeedForward {
        norm: load_layer_norm(weights, norm_prefix)?,
        linear1: weights.get_linear(&format!("{ffn_prefix}.linear1.weight"))?,
        bias1: weights.get_f32_opt(&format!("{ffn_prefix}.linear1.bias")),
        linear2: weights.get_linear(&format!("{ffn_prefix}.linear2.weight"))?,
        bias2: weights.get_f32_opt(&format!("{ffn_prefix}.linear2.bias")),
    })
}

/// Loads a Conv1d k=1 pointwise weight as a `LinearWeight`, keeping ternary/int8 compression intact.
fn load_pointwise_linear(weights: &HaasWeights, name: &str) -> Result<LinearWeight, HaasError> {
    weights.get_linear(name)
}

#[cfg(test)]
fn conv2d(
    input: &[f32],
    c_in: usize,
    h_in: usize,
    w_in: usize,
    layer: &Conv2dLayer,
) -> Result<(Vec<f32>, usize, usize), HaasError> {
    let mut output = Vec::new();
    let (h_out, w_out) = conv2d_into(input, c_in, h_in, w_in, layer, &mut output)?;
    output.truncate(layer.c_out * h_out * w_out);
    Ok((output, h_out, w_out))
}

fn conv2d_into(
    input: &[f32],
    c_in: usize,
    h_in: usize,
    w_in: usize,
    layer: &Conv2dLayer,
    output_buf: &mut Vec<f32>,
) -> Result<(usize, usize), HaasError> {
    if c_in != layer.c_in_per_group * layer.groups {
        return Err(HaasError::InvalidFormat(format!(
            "conv2d channel mismatch: c_in={c_in}, c_in_per_group={}, groups={}",
            layer.c_in_per_group, layer.groups
        )));
    }
    let pad = layer.padding;
    let stride = layer.stride;
    if h_in + 2 * pad < layer.kh || w_in + 2 * pad < layer.kw {
        return Ok((0, 0));
    }
    let h_out = (h_in + 2 * pad - layer.kh) / stride + 1;
    let w_out = (w_in + 2 * pad - layer.kw) / stride + 1;
    let out_hw = h_out * w_out;
    let in_hw = h_in * w_in;

    let out_total = layer.c_out * out_hw;
    resize_zero(output_buf, out_total);
    let output = &mut output_buf[..out_total];

    let c_out_per_group = layer.c_out / layer.groups;
    let c_in_per_group = layer.c_in_per_group;
    let kh = layer.kh;
    let kw = layer.kw;
    let bias = layer.bias.as_deref();
    let relu = layer.relu;

    // Fast path for 1x1 pointwise convolutions (j = 3, 6):
    // Cache/TLB-blocked 16-output-channel (POS_TILE=128, IC_TILE=32) AVX2 FMA / NEON GEMM,
    // falling back to 4-output-channel SIMD when c_out is not a multiple of 16.
    if kh == 1 && kw == 1 && stride == 1 && pad == 0 && layer.groups == 1 {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if use_avx2 && layer.c_out % 16 == 0 {
            output
                .par_chunks_mut(16 * out_hw)
                .enumerate()
                .for_each(|(oc16, out_planes)| {
                    let oc = oc16 * 16;
                    // SAFETY: AVX2 + FMA checked above; out_planes has 16 * out_hw floats.
                    unsafe {
                        conv2d_1x1_16oc_avx2(
                            input,
                            &layer.weight[oc * c_in..(oc + 16) * c_in],
                            bias.map(|v| &v[oc..oc + 16]),
                            out_planes,
                            c_in,
                            out_hw,
                            relu,
                        );
                    }
                });
            return Ok((h_out, w_out));
        }

        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if layer.c_out % 16 == 0 {
            output
                .par_chunks_mut(16 * out_hw)
                .enumerate()
                .for_each(|(oc16, out_planes)| {
                    let oc = oc16 * 16;
                    // SAFETY: NEON is mandatory on aarch64; out_planes has 16 * out_hw floats.
                    unsafe {
                        conv2d_1x1_16oc_neon(
                            input,
                            &layer.weight[oc * c_in..(oc + 16) * c_in],
                            bias.map(|v| &v[oc..oc + 16]),
                            out_planes,
                            c_in,
                            out_hw,
                            relu,
                        );
                    }
                });
            return Ok((h_out, w_out));
        }

        if layer.c_out % 4 == 0 {
            output
                .par_chunks_mut(4 * out_hw)
                .enumerate()
                .for_each(|(oc4, out_planes)| {
                    let oc = oc4 * 4;
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    if use_avx2 {
                        // SAFETY: AVX2 + FMA checked above; out_planes has 4 * out_hw floats.
                        unsafe {
                            conv2d_1x1_4oc_avx2(
                                input,
                                &layer.weight[oc * c_in..(oc + 4) * c_in],
                                bias.map(|v| &v[oc..oc + 4]),
                                out_planes,
                                c_in,
                                out_hw,
                                relu,
                            );
                        }
                        return;
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    {
                        // SAFETY: NEON is mandatory on aarch64; out_planes has 4 * out_hw floats.
                        unsafe {
                            conv2d_1x1_4oc_neon(
                                input,
                                &layer.weight[oc * c_in..(oc + 4) * c_in],
                                bias.map(|v| &v[oc..oc + 4]),
                                out_planes,
                                c_in,
                                out_hw,
                                relu,
                            );
                        }
                        return;
                    }
                    #[allow(unreachable_code)]
                    for r in 0..4 {
                        let out_plane = &mut out_planes[r * out_hw..(r + 1) * out_hw];
                        let b = bias.map_or(0.0, |v| v[oc + r]);
                        out_plane.fill(b);
                        let w_row = &layer.weight[(oc + r) * c_in..(oc + r + 1) * c_in];
                        for ic in 0..c_in {
                            let w_val = w_row[ic];
                            let src = &input[ic * in_hw..(ic + 1) * in_hw];
                            axpy_slice(out_plane, src, w_val);
                        }
                        if relu {
                            for o in out_plane.iter_mut() {
                                if *o < 0.0 {
                                    *o = 0.0;
                                }
                            }
                        }
                    }
                });
            return Ok((h_out, w_out));
        }
    }

    // Fast path for conv.0 (c_in == 1, 3x3 stride-2 pad-1, c_out % 4 == 0):
    // Load & deinterleave shared 1-channel input rows ONCE per 4 output channels!
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if kh == 3
        && kw == 3
        && stride == 2
        && pad == 1
        && c_in == 1
        && layer.groups == 1
        && layer.c_out % 4 == 0
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        output
            .par_chunks_mut(4 * out_hw)
            .enumerate()
            .for_each(|(oc4, out_planes)| {
                let oc = oc4 * 4;
                // SAFETY: AVX2 + FMA checked above; out_planes has 4 * out_hw floats.
                unsafe {
                    conv2d_3x3_s2_4oc_c1_avx2(
                        input,
                        h_in,
                        w_in,
                        h_out,
                        w_out,
                        &layer.weight[oc * 9..(oc + 4) * 9],
                        bias.map(|v| &v[oc..oc + 4]),
                        relu,
                        out_planes,
                    );
                }
            });
        return Ok((h_out, w_out));
    }

    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if kh == 3
        && kw == 3
        && stride == 2
        && pad == 1
        && c_in == 1
        && layer.groups == 1
        && layer.c_out % 4 == 0
    {
        output
            .par_chunks_mut(4 * out_hw)
            .enumerate()
            .for_each(|(oc4, out_planes)| {
                let oc = oc4 * 4;
                // SAFETY: NEON is mandatory on aarch64; out_planes has 4 * out_hw floats.
                unsafe {
                    conv2d_3x3_s2_4oc_c1_neon(
                        input,
                        h_in,
                        w_in,
                        h_out,
                        w_out,
                        &layer.weight[oc * 9..(oc + 4) * 9],
                        bias.map(|v| &v[oc..oc + 4]),
                        relu,
                        out_planes,
                    );
                }
            });
        return Ok((h_out, w_out));
    }

    // Fast path for 3x3 stride-2 pad-1 depthwise or single-input-channel convolutions (j = 0, 2, 5)
    // Parallelized in chunks of 4 output channels to minimize Rayon overhead.
    if kh == 3 && kw == 3 && stride == 2 && pad == 1 && c_in_per_group == 1 {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");

        let chunk_oc = if layer.c_out % 4 == 0 { 4 } else { 1 };
        output
            .par_chunks_mut(chunk_oc * out_hw)
            .enumerate()
            .for_each(|(blk, out_planes)| {
                for r in 0..chunk_oc {
                    let oc = blk * chunk_oc + r;
                    let out_plane = &mut out_planes[r * out_hw..(r + 1) * out_hw];
                    let ic = oc / c_out_per_group;
                    let in_plane = &input[ic * in_hw..(ic + 1) * in_hw];
                    let w = &layer.weight[oc * 9..(oc + 1) * 9];
                    let b = bias.map_or(0.0, |v| v[oc]);

                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    if use_avx2 {
                        // SAFETY: AVX2 + FMA checked above; slice lengths match h/w dimensions.
                        unsafe {
                            conv2d_3x3_s2_plane_avx2(
                                in_plane, h_in, w_in, h_out, w_out, w, b, relu, out_plane,
                            );
                        }
                        continue;
                    }

                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    {
                        // SAFETY: NEON is mandatory on aarch64; slice lengths match h/w dimensions.
                        unsafe {
                            conv2d_3x3_s2_plane_neon(
                                in_plane, h_in, w_in, h_out, w_out, w, b, relu, out_plane,
                            );
                        }
                        continue;
                    }

                    #[allow(unreachable_code)]
                    {
                        let (w0, w1, w2, w3, w4, w5, w6, w7, w8) =
                            (w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8]);

                        for oh in 0..h_out {
                            let ih = (oh * 2) as isize - 1;
                            let interior_h = ih >= 0 && (ih as usize + 2) < h_in;
                            let out_row = &mut out_plane[oh * w_out..(oh + 1) * w_out];

                            if interior_h && w_out >= 2 {
                                let r0 = &in_plane[(ih as usize) * w_in..(ih as usize + 1) * w_in];
                                let r1 =
                                    &in_plane[(ih as usize + 1) * w_in..(ih as usize + 2) * w_in];
                                let r2 =
                                    &in_plane[(ih as usize + 2) * w_in..(ih as usize + 3) * w_in];

                                // Left border (ow = 0, iw_base = -1)
                                {
                                    let mut s = b + r0[0] * w1 + r1[0] * w4 + r2[0] * w7;
                                    if w_in > 1 {
                                        s += r0[1] * w2 + r1[1] * w5 + r2[1] * w8;
                                    }
                                    out_row[0] = if relu && s < 0.0 { 0.0 } else { s };
                                }

                                let ow_end = if (w_out - 1) * 2 + 1 < w_in {
                                    w_out
                                } else {
                                    w_out - 1
                                };

                                for ow in 1..ow_end {
                                    let c = ow * 2 - 1;
                                    let s = b
                                        + r0[c] * w0
                                        + r0[c + 1] * w1
                                        + r0[c + 2] * w2
                                        + r1[c] * w3
                                        + r1[c + 1] * w4
                                        + r1[c + 2] * w5
                                        + r2[c] * w6
                                        + r2[c + 1] * w7
                                        + r2[c + 2] * w8;
                                    out_row[ow] = if relu && s < 0.0 { 0.0 } else { s };
                                }

                                // Right border (if needed)
                                if ow_end < w_out {
                                    let ow = w_out - 1;
                                    let c = ow * 2 - 1;
                                    let mut s = b + r0[c] * w0 + r1[c] * w3 + r2[c] * w6;
                                    if c + 1 < w_in {
                                        s += r0[c + 1] * w1 + r1[c + 1] * w4 + r2[c + 1] * w7;
                                    }
                                    if c + 2 < w_in {
                                        s += r0[c + 2] * w2 + r1[c + 2] * w5 + r2[c + 2] * w8;
                                    }
                                    out_row[ow] = if relu && s < 0.0 { 0.0 } else { s };
                                }
                            } else {
                                for ow in 0..w_out {
                                    let iw_base = (ow * 2) as isize - 1;
                                    let mut sum = b;
                                    for ki in 0..3 {
                                        let ih_k = ih + ki as isize;
                                        if ih_k < 0 || ih_k >= h_in as isize {
                                            continue;
                                        }
                                        let row_off = (ih_k as usize) * w_in;
                                        for kj in 0..3 {
                                            let iw_k = iw_base + kj as isize;
                                            if iw_k < 0 || iw_k >= w_in as isize {
                                                continue;
                                            }
                                            sum +=
                                                in_plane[row_off + iw_k as usize] * w[ki * 3 + kj];
                                        }
                                    }
                                    out_row[ow] = if relu && sum < 0.0 { 0.0 } else { sum };
                                }
                            }
                        }
                    }
                }
            });
        return Ok((h_out, w_out));
    }

    output
        .par_chunks_mut(out_hw)
        .enumerate()
        .for_each(|(oc, out_plane)| {
            let g = oc / c_out_per_group;
            let ic_start = g * c_in_per_group;
            let b = bias.map_or(0.0, |v| v[oc]);
            let w_oc_base = oc * c_in_per_group * kh * kw;

            for oh in 0..h_out {
                let ih_base = (oh * stride) as isize - pad as isize;
                for ow in 0..w_out {
                    let iw_base = (ow * stride) as isize - pad as isize;
                    let mut sum = b;

                    for ic_rel in 0..c_in_per_group {
                        let ic_offset = (ic_start + ic_rel) * in_hw;
                        let w_ic_base = w_oc_base + ic_rel * kh * kw;
                        for ki in 0..kh {
                            let ih = ih_base + ki as isize;
                            if ih < 0 || ih >= h_in as isize {
                                continue;
                            }
                            let in_row = ic_offset + (ih as usize) * w_in;
                            let w_row = w_ic_base + ki * kw;
                            for kj in 0..kw {
                                let iw = iw_base + kj as isize;
                                if iw < 0 || iw >= w_in as isize {
                                    continue;
                                }
                                sum += input[in_row + iw as usize] * layer.weight[w_row + kj];
                            }
                        }
                    }

                    if relu && sum < 0.0 {
                        sum = 0.0;
                    }
                    out_plane[oh * w_out + ow] = sum;
                }
            }
        });

    Ok((h_out, w_out))
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn deinterleave_3tap_avx2(
    p: *const f32,
    c: usize,
) -> (
    std::arch::x86_64::__m256,
    std::arch::x86_64::__m256,
    std::arch::x86_64::__m256,
) {
    use std::arch::x86_64::*;
    let a = _mm256_loadu_ps(p.add(c));
    let b = _mm256_loadu_ps(p.add(c + 8));
    let a2 = _mm256_loadu_ps(p.add(c + 2));
    let b2 = _mm256_loadu_ps(p.add(c + 10));

    let e_tmp = _mm256_shuffle_ps::<0x88>(a, b);
    let o_tmp = _mm256_shuffle_ps::<0xDD>(a, b);
    let e2_tmp = _mm256_shuffle_ps::<0x88>(a2, b2);

    let even = _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(e_tmp)));
    let odd = _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(o_tmp)));
    let even2 = _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(
        e2_tmp,
    )));
    (even, odd, even2)
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn deinterleave_3tap_sse(
    p: *const f32,
    c: usize,
) -> (
    std::arch::x86_64::__m128,
    std::arch::x86_64::__m128,
    std::arch::x86_64::__m128,
) {
    use std::arch::x86_64::*;
    let a = _mm_loadu_ps(p.add(c));
    let b = _mm_loadu_ps(p.add(c + 4));
    let a2 = _mm_loadu_ps(p.add(c + 2));
    let b2 = _mm_loadu_ps(p.add(c + 6));
    let even = _mm_shuffle_ps::<0x88>(a, b);
    let odd = _mm_shuffle_ps::<0xDD>(a, b);
    let even2 = _mm_shuffle_ps::<0x88>(a2, b2);
    (even, odd, even2)
}

/// 4-output-channel fused AVX2 kernel for `conv.0` (`c_in=1, 3x3, stride=2, pad=1`),
/// loading and deinterleaving the shared input rows ONCE per 4 output channels.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn conv2d_3x3_s2_4oc_c1_avx2(
    in_plane: &[f32],
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    w4: &[f32],
    bias4: Option<&[f32]>,
    relu: bool,
    out_planes: &mut [f32],
) {
    use std::arch::x86_64::*;

    let out_hw = h_out * w_out;
    let zero = _mm256_setzero_ps();
    let zero128 = _mm_setzero_ps();
    let b = [
        bias4.map_or(0.0, |v| v[0]),
        bias4.map_or(0.0, |v| v[1]),
        bias4.map_or(0.0, |v| v[2]),
        bias4.map_or(0.0, |v| v[3]),
    ];
    let bv = [
        _mm256_set1_ps(b[0]),
        _mm256_set1_ps(b[1]),
        _mm256_set1_ps(b[2]),
        _mm256_set1_ps(b[3]),
    ];
    let bv128 = [
        _mm_set1_ps(b[0]),
        _mm_set1_ps(b[1]),
        _mm_set1_ps(b[2]),
        _mm_set1_ps(b[3]),
    ];

    let op0 = out_planes.as_mut_ptr();
    let op1 = op0.add(out_hw);
    let op2 = op0.add(2 * out_hw);
    let op3 = op0.add(3 * out_hw);
    let ops = [op0, op1, op2, op3];

    let w_slice = [&w4[0..9], &w4[9..18], &w4[18..27], &w4[27..36]];

    let ow_end = if w_out >= 2 && (w_out - 1) * 2 + 1 < w_in {
        w_out
    } else {
        w_out.saturating_sub(1)
    };

    for oh in 0..h_out {
        let ih = (oh * 2) as isize - 1;
        let interior_h = ih >= 0 && (ih as usize + 2) < h_in;
        let row_off = oh * w_out;

        if interior_h && w_out >= 2 {
            let r0 = &in_plane[(ih as usize) * w_in..(ih as usize + 1) * w_in];
            let r1 = &in_plane[(ih as usize + 1) * w_in..(ih as usize + 2) * w_in];
            let r2 = &in_plane[(ih as usize + 2) * w_in..(ih as usize + 3) * w_in];

            // Left border (ow = 0)
            for (r, op) in ops.iter().enumerate() {
                let w = w_slice[r];
                let mut s = b[r] + r0[0] * w[1] + r1[0] * w[4] + r2[0] * w[7];
                if w_in > 1 {
                    s += r0[1] * w[2] + r1[1] * w[5] + r2[1] * w[8];
                }
                *op.add(row_off) = if relu && s < 0.0 { 0.0 } else { s };
            }

            // Interior: 8 pixels x 4 output channels sharing deinterleaved inputs
            let p0 = r0.as_ptr();
            let p1 = r1.as_ptr();
            let p2 = r2.as_ptr();
            let mut ow = 1usize;
            while ow + 8 <= ow_end && (ow * 2 - 1) + 18 <= w_in {
                let c = ow * 2 - 1;
                let (r0e, r0o, r0e2) = deinterleave_3tap_avx2(p0, c);
                let (r1e, r1o, r1e2) = deinterleave_3tap_avx2(p1, c);
                let (r2e, r2o, r2e2) = deinterleave_3tap_avx2(p2, c);

                for r in 0..4 {
                    let wp = w_slice[r].as_ptr();
                    let mut acc = bv[r];
                    acc = _mm256_fmadd_ps(r0e, _mm256_broadcast_ss(&*wp), acc);
                    acc = _mm256_fmadd_ps(r0o, _mm256_broadcast_ss(&*wp.add(1)), acc);
                    acc = _mm256_fmadd_ps(r0e2, _mm256_broadcast_ss(&*wp.add(2)), acc);
                    acc = _mm256_fmadd_ps(r1e, _mm256_broadcast_ss(&*wp.add(3)), acc);
                    acc = _mm256_fmadd_ps(r1o, _mm256_broadcast_ss(&*wp.add(4)), acc);
                    acc = _mm256_fmadd_ps(r1e2, _mm256_broadcast_ss(&*wp.add(5)), acc);
                    acc = _mm256_fmadd_ps(r2e, _mm256_broadcast_ss(&*wp.add(6)), acc);
                    acc = _mm256_fmadd_ps(r2o, _mm256_broadcast_ss(&*wp.add(7)), acc);
                    acc = _mm256_fmadd_ps(r2e2, _mm256_broadcast_ss(&*wp.add(8)), acc);
                    if relu {
                        acc = _mm256_max_ps(acc, zero);
                    }
                    _mm256_storeu_ps(ops[r].add(row_off + ow), acc);
                }
                ow += 8;
            }

            // 4-pixel 128-bit tail
            while ow + 4 <= ow_end && (ow * 2 - 1) + 10 <= w_in {
                let c = ow * 2 - 1;
                let (r0e, r0o, r0e2) = deinterleave_3tap_sse(p0, c);
                let (r1e, r1o, r1e2) = deinterleave_3tap_sse(p1, c);
                let (r2e, r2o, r2e2) = deinterleave_3tap_sse(p2, c);

                for r in 0..4 {
                    let wp = w_slice[r].as_ptr();
                    let mut acc = bv128[r];
                    acc = _mm_fmadd_ps(r0e, _mm_broadcast_ss(&*wp), acc);
                    acc = _mm_fmadd_ps(r0o, _mm_broadcast_ss(&*wp.add(1)), acc);
                    acc = _mm_fmadd_ps(r0e2, _mm_broadcast_ss(&*wp.add(2)), acc);
                    acc = _mm_fmadd_ps(r1e, _mm_broadcast_ss(&*wp.add(3)), acc);
                    acc = _mm_fmadd_ps(r1o, _mm_broadcast_ss(&*wp.add(4)), acc);
                    acc = _mm_fmadd_ps(r1e2, _mm_broadcast_ss(&*wp.add(5)), acc);
                    acc = _mm_fmadd_ps(r2e, _mm_broadcast_ss(&*wp.add(6)), acc);
                    acc = _mm_fmadd_ps(r2o, _mm_broadcast_ss(&*wp.add(7)), acc);
                    acc = _mm_fmadd_ps(r2e2, _mm_broadcast_ss(&*wp.add(8)), acc);
                    if relu {
                        acc = _mm_max_ps(acc, zero128);
                    }
                    _mm_storeu_ps(ops[r].add(row_off + ow), acc);
                }
                ow += 4;
            }

            // Scalar tail for remaining interior pixels
            while ow < ow_end {
                let c = ow * 2 - 1;
                let (v0, v1, v2) = (r0[c], r0[c + 1], r0[c + 2]);
                let (v3, v4, v5) = (r1[c], r1[c + 1], r1[c + 2]);
                let (v6, v7, v8) = (r2[c], r2[c + 1], r2[c + 2]);
                for (r, op) in ops.iter().enumerate() {
                    let w = w_slice[r];
                    let s = b[r]
                        + v0 * w[0]
                        + v1 * w[1]
                        + v2 * w[2]
                        + v3 * w[3]
                        + v4 * w[4]
                        + v5 * w[5]
                        + v6 * w[6]
                        + v7 * w[7]
                        + v8 * w[8];
                    *op.add(row_off + ow) = if relu && s < 0.0 { 0.0 } else { s };
                }
                ow += 1;
            }

            // Right border
            if ow_end < w_out {
                let ow = w_out - 1;
                let c = ow * 2 - 1;
                for (r, op) in ops.iter().enumerate() {
                    let w = w_slice[r];
                    let mut s = b[r] + r0[c] * w[0] + r1[c] * w[3] + r2[c] * w[6];
                    if c + 1 < w_in {
                        s += r0[c + 1] * w[1] + r1[c + 1] * w[4] + r2[c + 1] * w[7];
                    }
                    if c + 2 < w_in {
                        s += r0[c + 2] * w[2] + r1[c + 2] * w[5] + r2[c + 2] * w[8];
                    }
                    *op.add(row_off + ow) = if relu && s < 0.0 { 0.0 } else { s };
                }
            }
        } else {
            for ow in 0..w_out {
                let iw_base = (ow * 2) as isize - 1;
                let mut sums = b;
                for ki in 0..3 {
                    let ih_k = ih + ki as isize;
                    if ih_k < 0 || ih_k >= h_in as isize {
                        continue;
                    }
                    let in_row = (ih_k as usize) * w_in;
                    for kj in 0..3 {
                        let iw_k = iw_base + kj as isize;
                        if iw_k < 0 || iw_k >= w_in as isize {
                            continue;
                        }
                        let v = in_plane[in_row + iw_k as usize];
                        let kidx = ki * 3 + kj;
                        sums[0] += v * w_slice[0][kidx];
                        sums[1] += v * w_slice[1][kidx];
                        sums[2] += v * w_slice[2][kidx];
                        sums[3] += v * w_slice[3][kidx];
                    }
                }
                for (r, op) in ops.iter().enumerate() {
                    let s = sums[r];
                    *op.add(row_off + ow) = if relu && s < 0.0 { 0.0 } else { s };
                }
            }
        }
    }
}

/// Whole-plane hoisted AVX2 kernel for 3x3 stride-2 pad-1 depthwise convolutions (`conv.2`, `conv.5`).
/// Broadcasts bias and all 9 kernel weights ONCE per channel instead of once per output row.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn conv2d_3x3_s2_plane_avx2(
    in_plane: &[f32],
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    w: &[f32],
    b: f32,
    relu: bool,
    out_plane: &mut [f32],
) {
    use std::arch::x86_64::*;

    let (ws0, ws1, ws2, ws3, ws4, ws5, ws6, ws7, ws8) =
        (w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8]);

    let bv = _mm256_set1_ps(b);
    let zero = _mm256_setzero_ps();
    let w0 = _mm256_set1_ps(ws0);
    let w1 = _mm256_set1_ps(ws1);
    let w2 = _mm256_set1_ps(ws2);
    let w3 = _mm256_set1_ps(ws3);
    let w4 = _mm256_set1_ps(ws4);
    let w5 = _mm256_set1_ps(ws5);
    let w6 = _mm256_set1_ps(ws6);
    let w7 = _mm256_set1_ps(ws7);
    let w8 = _mm256_set1_ps(ws8);

    let bv128 = _mm256_castps256_ps128(bv);
    let zero128 = _mm_setzero_ps();

    let ow_end = if w_out >= 2 && (w_out - 1) * 2 + 1 < w_in {
        w_out
    } else {
        w_out.saturating_sub(1)
    };

    for oh in 0..h_out {
        let ih = (oh * 2) as isize - 1;
        let interior_h = ih >= 0 && (ih as usize + 2) < h_in;
        let out_row = &mut out_plane[oh * w_out..(oh + 1) * w_out];

        if interior_h && w_out >= 2 {
            let r0 = &in_plane[(ih as usize) * w_in..(ih as usize + 1) * w_in];
            let r1 = &in_plane[(ih as usize + 1) * w_in..(ih as usize + 2) * w_in];
            let r2 = &in_plane[(ih as usize + 2) * w_in..(ih as usize + 3) * w_in];

            // Left border (ow = 0)
            {
                let mut s = b + r0[0] * ws1 + r1[0] * ws4 + r2[0] * ws7;
                if w_in > 1 {
                    s += r0[1] * ws2 + r1[1] * ws5 + r2[1] * ws8;
                }
                out_row[0] = if relu && s < 0.0 { 0.0 } else { s };
            }

            let p0 = r0.as_ptr();
            let p1 = r1.as_ptr();
            let p2 = r2.as_ptr();
            let op = out_row.as_mut_ptr();
            let mut ow = 1usize;

            while ow + 8 <= ow_end && (ow * 2 - 1) + 18 <= w_in {
                let c = ow * 2 - 1;
                let (r0e, r0o, r0e2) = deinterleave_3tap_avx2(p0, c);
                let (r1e, r1o, r1e2) = deinterleave_3tap_avx2(p1, c);
                let (r2e, r2o, r2e2) = deinterleave_3tap_avx2(p2, c);

                let mut acc = bv;
                acc = _mm256_fmadd_ps(r0e, w0, acc);
                acc = _mm256_fmadd_ps(r0o, w1, acc);
                acc = _mm256_fmadd_ps(r0e2, w2, acc);
                acc = _mm256_fmadd_ps(r1e, w3, acc);
                acc = _mm256_fmadd_ps(r1o, w4, acc);
                acc = _mm256_fmadd_ps(r1e2, w5, acc);
                acc = _mm256_fmadd_ps(r2e, w6, acc);
                acc = _mm256_fmadd_ps(r2o, w7, acc);
                acc = _mm256_fmadd_ps(r2e2, w8, acc);

                if relu {
                    acc = _mm256_max_ps(acc, zero);
                }
                _mm256_storeu_ps(op.add(ow), acc);
                ow += 8;
            }

            while ow + 4 <= ow_end && (ow * 2 - 1) + 10 <= w_in {
                let c = ow * 2 - 1;
                let (r0e, r0o, r0e2) = deinterleave_3tap_sse(p0, c);
                let (r1e, r1o, r1e2) = deinterleave_3tap_sse(p1, c);
                let (r2e, r2o, r2e2) = deinterleave_3tap_sse(p2, c);

                let mut acc = bv128;
                acc = _mm_fmadd_ps(r0e, _mm256_castps256_ps128(w0), acc);
                acc = _mm_fmadd_ps(r0o, _mm256_castps256_ps128(w1), acc);
                acc = _mm_fmadd_ps(r0e2, _mm256_castps256_ps128(w2), acc);
                acc = _mm_fmadd_ps(r1e, _mm256_castps256_ps128(w3), acc);
                acc = _mm_fmadd_ps(r1o, _mm256_castps256_ps128(w4), acc);
                acc = _mm_fmadd_ps(r1e2, _mm256_castps256_ps128(w5), acc);
                acc = _mm_fmadd_ps(r2e, _mm256_castps256_ps128(w6), acc);
                acc = _mm_fmadd_ps(r2o, _mm256_castps256_ps128(w7), acc);
                acc = _mm_fmadd_ps(r2e2, _mm256_castps256_ps128(w8), acc);

                if relu {
                    acc = _mm_max_ps(acc, zero128);
                }
                _mm_storeu_ps(op.add(ow), acc);
                ow += 4;
            }

            while ow < ow_end {
                let c = ow * 2 - 1;
                let s = b
                    + r0[c] * ws0
                    + r0[c + 1] * ws1
                    + r0[c + 2] * ws2
                    + r1[c] * ws3
                    + r1[c + 1] * ws4
                    + r1[c + 2] * ws5
                    + r2[c] * ws6
                    + r2[c + 1] * ws7
                    + r2[c + 2] * ws8;
                *op.add(ow) = if relu && s < 0.0 { 0.0 } else { s };
                ow += 1;
            }

            if ow_end < w_out {
                let ow = w_out - 1;
                let c = ow * 2 - 1;
                let mut s = b + r0[c] * ws0 + r1[c] * ws3 + r2[c] * ws6;
                if c + 1 < w_in {
                    s += r0[c + 1] * ws1 + r1[c + 1] * ws4 + r2[c + 1] * ws7;
                }
                if c + 2 < w_in {
                    s += r0[c + 2] * ws2 + r1[c + 2] * ws5 + r2[c + 2] * ws8;
                }
                out_row[ow] = if relu && s < 0.0 { 0.0 } else { s };
            }
        } else {
            for ow in 0..w_out {
                let iw_base = (ow * 2) as isize - 1;
                let mut sum = b;
                for ki in 0..3 {
                    let ih_k = ih + ki as isize;
                    if ih_k < 0 || ih_k >= h_in as isize {
                        continue;
                    }
                    let row_off = (ih_k as usize) * w_in;
                    for kj in 0..3 {
                        let iw_k = iw_base + kj as isize;
                        if iw_k < 0 || iw_k >= w_in as isize {
                            continue;
                        }
                        sum += in_plane[row_off + iw_k as usize] * w[ki * 3 + kj];
                    }
                }
                out_row[ow] = if relu && sum < 0.0 { 0.0 } else { sum };
            }
        }
    }
}

/// Cache- and TLB-blocked 16-output-channel 1x1 pointwise convolution kernel (AVX2 + FMA).
///
/// Tiles spatial positions in blocks of `POS_TILE = 128` (512 B/channel) and input channels in
/// blocks of `IC_TILE = 32` (16 KB total input working set across 32 pages — fits inside both
/// the 32 KB L1D cache and 64-entry L1 DTLB), reusing each L1-resident input tile across 16
/// output channels (4x less L3/DRAM traffic than 4-oc unblocked streaming) while accumulating
/// `ic` in exact `0..c_in` order for numerical equivalence.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn conv2d_1x1_16oc_avx2(
    input: &[f32],
    w16: &[f32],
    bias16: Option<&[f32]>,
    out_planes: &mut [f32],
    c_in: usize,
    hw: usize,
    relu: bool,
) {
    use std::arch::x86_64::*;

    const OC_BLK: usize = 16;
    const POS_TILE: usize = 128;
    const IC_TILE: usize = 32;

    let mut tile = [0.0f32; OC_BLK * POS_TILE];
    let zero = _mm256_setzero_ps();
    let inp = input.as_ptr();
    let wp_base = w16.as_ptr();
    let op_base = out_planes.as_mut_ptr();
    let tp_base = tile.as_mut_ptr();

    let mut pos_base = 0usize;
    while pos_base < hw {
        let pos_len = (hw - pos_base).min(POS_TILE);

        // Initialize L1-resident accumulator tile with bias
        for r in 0..OC_BLK {
            let b = bias16.map_or(0.0, |v| v[r]);
            let bv = _mm256_set1_ps(b);
            let dst = tp_base.add(r * POS_TILE);
            let mut p = 0usize;
            while p + 8 <= pos_len {
                _mm256_storeu_ps(dst.add(p), bv);
                p += 8;
            }
            while p < pos_len {
                *dst.add(p) = b;
                p += 1;
            }
        }

        // Accumulate input channels in L1/TLB-resident blocks of IC_TILE = 32
        let mut ic_base = 0usize;
        while ic_base < c_in {
            let ic_end = (ic_base + IC_TILE).min(c_in);

            for oc4 in 0..4 {
                let r0 = oc4 * 4;
                let wp0 = wp_base.add(r0 * c_in);
                let wp1 = wp0.add(c_in);
                let wp2 = wp0.add(2 * c_in);
                let wp3 = wp0.add(3 * c_in);

                let tp0 = tp_base.add(r0 * POS_TILE);
                let tp1 = tp0.add(POS_TILE);
                let tp2 = tp0.add(2 * POS_TILE);
                let tp3 = tp0.add(3 * POS_TILE);

                let mut p = 0usize;
                while p + 16 <= pos_len {
                    let mut a0_0 = _mm256_loadu_ps(tp0.add(p));
                    let mut a0_1 = _mm256_loadu_ps(tp0.add(p + 8));
                    let mut a1_0 = _mm256_loadu_ps(tp1.add(p));
                    let mut a1_1 = _mm256_loadu_ps(tp1.add(p + 8));
                    let mut a2_0 = _mm256_loadu_ps(tp2.add(p));
                    let mut a2_1 = _mm256_loadu_ps(tp2.add(p + 8));
                    let mut a3_0 = _mm256_loadu_ps(tp3.add(p));
                    let mut a3_1 = _mm256_loadu_ps(tp3.add(p + 8));

                    let gpos = pos_base + p;
                    for ic in ic_base..ic_end {
                        let src = inp.add(ic * hw + gpos);
                        let x0 = _mm256_loadu_ps(src);
                        let x1 = _mm256_loadu_ps(src.add(8));

                        let w0 = _mm256_broadcast_ss(&*wp0.add(ic));
                        a0_0 = _mm256_fmadd_ps(x0, w0, a0_0);
                        a0_1 = _mm256_fmadd_ps(x1, w0, a0_1);

                        let w1 = _mm256_broadcast_ss(&*wp1.add(ic));
                        a1_0 = _mm256_fmadd_ps(x0, w1, a1_0);
                        a1_1 = _mm256_fmadd_ps(x1, w1, a1_1);

                        let w2 = _mm256_broadcast_ss(&*wp2.add(ic));
                        a2_0 = _mm256_fmadd_ps(x0, w2, a2_0);
                        a2_1 = _mm256_fmadd_ps(x1, w2, a2_1);

                        let w3 = _mm256_broadcast_ss(&*wp3.add(ic));
                        a3_0 = _mm256_fmadd_ps(x0, w3, a3_0);
                        a3_1 = _mm256_fmadd_ps(x1, w3, a3_1);
                    }

                    _mm256_storeu_ps(tp0.add(p), a0_0);
                    _mm256_storeu_ps(tp0.add(p + 8), a0_1);
                    _mm256_storeu_ps(tp1.add(p), a1_0);
                    _mm256_storeu_ps(tp1.add(p + 8), a1_1);
                    _mm256_storeu_ps(tp2.add(p), a2_0);
                    _mm256_storeu_ps(tp2.add(p + 8), a2_1);
                    _mm256_storeu_ps(tp3.add(p), a3_0);
                    _mm256_storeu_ps(tp3.add(p + 8), a3_1);
                    p += 16;
                }

                while p + 8 <= pos_len {
                    let mut a0 = _mm256_loadu_ps(tp0.add(p));
                    let mut a1 = _mm256_loadu_ps(tp1.add(p));
                    let mut a2 = _mm256_loadu_ps(tp2.add(p));
                    let mut a3 = _mm256_loadu_ps(tp3.add(p));

                    let gpos = pos_base + p;
                    for ic in ic_base..ic_end {
                        let x0 = _mm256_loadu_ps(inp.add(ic * hw + gpos));
                        a0 = _mm256_fmadd_ps(x0, _mm256_broadcast_ss(&*wp0.add(ic)), a0);
                        a1 = _mm256_fmadd_ps(x0, _mm256_broadcast_ss(&*wp1.add(ic)), a1);
                        a2 = _mm256_fmadd_ps(x0, _mm256_broadcast_ss(&*wp2.add(ic)), a2);
                        a3 = _mm256_fmadd_ps(x0, _mm256_broadcast_ss(&*wp3.add(ic)), a3);
                    }

                    _mm256_storeu_ps(tp0.add(p), a0);
                    _mm256_storeu_ps(tp1.add(p), a1);
                    _mm256_storeu_ps(tp2.add(p), a2);
                    _mm256_storeu_ps(tp3.add(p), a3);
                    p += 8;
                }

                while p < pos_len {
                    let mut s0 = *tp0.add(p);
                    let mut s1 = *tp1.add(p);
                    let mut s2 = *tp2.add(p);
                    let mut s3 = *tp3.add(p);
                    let gpos = pos_base + p;
                    for ic in ic_base..ic_end {
                        let x = *inp.add(ic * hw + gpos);
                        s0 += x * *wp0.add(ic);
                        s1 += x * *wp1.add(ic);
                        s2 += x * *wp2.add(ic);
                        s3 += x * *wp3.add(ic);
                    }
                    *tp0.add(p) = s0;
                    *tp1.add(p) = s1;
                    *tp2.add(p) = s2;
                    *tp3.add(p) = s3;
                    p += 1;
                }
            }

            ic_base = ic_end;
        }

        // Write completed tile out to `out_planes` with optional ReLU
        for r in 0..OC_BLK {
            let src = tp_base.add(r * POS_TILE);
            let dst = op_base.add(r * hw + pos_base);
            let mut p = 0usize;
            if relu {
                while p + 8 <= pos_len {
                    let v = _mm256_max_ps(_mm256_loadu_ps(src.add(p)), zero);
                    _mm256_storeu_ps(dst.add(p), v);
                    p += 8;
                }
                while p < pos_len {
                    *dst.add(p) = (*src.add(p)).max(0.0);
                    p += 1;
                }
            } else {
                while p + 8 <= pos_len {
                    _mm256_storeu_ps(dst.add(p), _mm256_loadu_ps(src.add(p)));
                    p += 8;
                }
                while p < pos_len {
                    *dst.add(p) = *src.add(p);
                    p += 1;
                }
            }
        }

        pos_base += pos_len;
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn conv2d_1x1_4oc_avx2(
    input: &[f32],
    w4: &[f32],
    bias4: Option<&[f32]>,
    out_planes: &mut [f32],
    c_in: usize,
    hw: usize,
    relu: bool,
) {
    use std::arch::x86_64::*;

    let b0 = bias4.map_or(0.0, |b| b[0]);
    let b1 = bias4.map_or(0.0, |b| b[1]);
    let b2 = bias4.map_or(0.0, |b| b[2]);
    let b3 = bias4.map_or(0.0, |b| b[3]);
    let bv0 = _mm256_set1_ps(b0);
    let bv1 = _mm256_set1_ps(b1);
    let bv2 = _mm256_set1_ps(b2);
    let bv3 = _mm256_set1_ps(b3);
    let zero = _mm256_setzero_ps();

    let inp = input.as_ptr();
    let wp0 = w4.as_ptr();
    let wp1 = wp0.add(c_in);
    let wp2 = wp0.add(2 * c_in);
    let wp3 = wp0.add(3 * c_in);

    let op0 = out_planes.as_mut_ptr();
    let op1 = op0.add(hw);
    let op2 = op0.add(2 * hw);
    let op3 = op0.add(3 * hw);

    let mut pos = 0usize;
    while pos + 16 <= hw {
        let mut a0_0 = bv0;
        let mut a0_1 = bv0;
        let mut a1_0 = bv1;
        let mut a1_1 = bv1;
        let mut a2_0 = bv2;
        let mut a2_1 = bv2;
        let mut a3_0 = bv3;
        let mut a3_1 = bv3;

        for ic in 0..c_in {
            let src = inp.add(ic * hw + pos);
            let x0 = _mm256_loadu_ps(src);
            let x1 = _mm256_loadu_ps(src.add(8));

            let w0 = _mm256_broadcast_ss(&*wp0.add(ic));
            a0_0 = _mm256_fmadd_ps(x0, w0, a0_0);
            a0_1 = _mm256_fmadd_ps(x1, w0, a0_1);

            let w1 = _mm256_broadcast_ss(&*wp1.add(ic));
            a1_0 = _mm256_fmadd_ps(x0, w1, a1_0);
            a1_1 = _mm256_fmadd_ps(x1, w1, a1_1);

            let w2 = _mm256_broadcast_ss(&*wp2.add(ic));
            a2_0 = _mm256_fmadd_ps(x0, w2, a2_0);
            a2_1 = _mm256_fmadd_ps(x1, w2, a2_1);

            let w3 = _mm256_broadcast_ss(&*wp3.add(ic));
            a3_0 = _mm256_fmadd_ps(x0, w3, a3_0);
            a3_1 = _mm256_fmadd_ps(x1, w3, a3_1);
        }

        if relu {
            a0_0 = _mm256_max_ps(a0_0, zero);
            a0_1 = _mm256_max_ps(a0_1, zero);
            a1_0 = _mm256_max_ps(a1_0, zero);
            a1_1 = _mm256_max_ps(a1_1, zero);
            a2_0 = _mm256_max_ps(a2_0, zero);
            a2_1 = _mm256_max_ps(a2_1, zero);
            a3_0 = _mm256_max_ps(a3_0, zero);
            a3_1 = _mm256_max_ps(a3_1, zero);
        }

        _mm256_storeu_ps(op0.add(pos), a0_0);
        _mm256_storeu_ps(op0.add(pos + 8), a0_1);
        _mm256_storeu_ps(op1.add(pos), a1_0);
        _mm256_storeu_ps(op1.add(pos + 8), a1_1);
        _mm256_storeu_ps(op2.add(pos), a2_0);
        _mm256_storeu_ps(op2.add(pos + 8), a2_1);
        _mm256_storeu_ps(op3.add(pos), a3_0);
        _mm256_storeu_ps(op3.add(pos + 8), a3_1);

        pos += 16;
    }

    while pos + 8 <= hw {
        let mut a0 = bv0;
        let mut a1 = bv1;
        let mut a2 = bv2;
        let mut a3 = bv3;

        for ic in 0..c_in {
            let x0 = _mm256_loadu_ps(inp.add(ic * hw + pos));
            a0 = _mm256_fmadd_ps(x0, _mm256_broadcast_ss(&*wp0.add(ic)), a0);
            a1 = _mm256_fmadd_ps(x0, _mm256_broadcast_ss(&*wp1.add(ic)), a1);
            a2 = _mm256_fmadd_ps(x0, _mm256_broadcast_ss(&*wp2.add(ic)), a2);
            a3 = _mm256_fmadd_ps(x0, _mm256_broadcast_ss(&*wp3.add(ic)), a3);
        }

        if relu {
            a0 = _mm256_max_ps(a0, zero);
            a1 = _mm256_max_ps(a1, zero);
            a2 = _mm256_max_ps(a2, zero);
            a3 = _mm256_max_ps(a3, zero);
        }

        _mm256_storeu_ps(op0.add(pos), a0);
        _mm256_storeu_ps(op1.add(pos), a1);
        _mm256_storeu_ps(op2.add(pos), a2);
        _mm256_storeu_ps(op3.add(pos), a3);
        pos += 8;
    }

    while pos < hw {
        let (mut s0, mut s1, mut s2, mut s3) = (b0, b1, b2, b3);
        for ic in 0..c_in {
            let x = *inp.add(ic * hw + pos);
            s0 += x * *wp0.add(ic);
            s1 += x * *wp1.add(ic);
            s2 += x * *wp2.add(ic);
            s3 += x * *wp3.add(ic);
        }
        if relu {
            s0 = s0.max(0.0);
            s1 = s1.max(0.0);
            s2 = s2.max(0.0);
            s3 = s3.max(0.0);
        }
        *op0.add(pos) = s0;
        *op1.add(pos) = s1;
        *op2.add(pos) = s2;
        *op3.add(pos) = s3;
        pos += 1;
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[inline]
unsafe fn deinterleave_3tap_neon(
    p: *const f32,
    c: usize,
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    let pair = vld2q_f32(p.add(c));
    let even = pair.0;
    let odd = pair.1;
    let even2 = vextq_f32::<1>(even, vdupq_n_f32(*p.add(c + 8)));
    (even, odd, even2)
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
unsafe fn conv2d_3x3_s2_4oc_c1_neon(
    in_plane: &[f32],
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    w4: &[f32],
    bias4: Option<&[f32]>,
    relu: bool,
    out_planes: &mut [f32],
) {
    use std::arch::aarch64::*;

    let out_hw = h_out * w_out;
    let zero = vdupq_n_f32(0.0);
    let b = [
        bias4.map_or(0.0, |v| v[0]),
        bias4.map_or(0.0, |v| v[1]),
        bias4.map_or(0.0, |v| v[2]),
        bias4.map_or(0.0, |v| v[3]),
    ];
    let bv = [
        vdupq_n_f32(b[0]),
        vdupq_n_f32(b[1]),
        vdupq_n_f32(b[2]),
        vdupq_n_f32(b[3]),
    ];

    let op0 = out_planes.as_mut_ptr();
    let ops = [
        op0,
        op0.add(out_hw),
        op0.add(2 * out_hw),
        op0.add(3 * out_hw),
    ];
    let w_slice = [&w4[0..9], &w4[9..18], &w4[18..27], &w4[27..36]];

    let ow_end = if w_out >= 2 && (w_out - 1) * 2 + 1 < w_in {
        w_out
    } else {
        w_out.saturating_sub(1)
    };

    for oh in 0..h_out {
        let ih = (oh * 2) as isize - 1;
        let interior_h = ih >= 0 && (ih as usize + 2) < h_in;
        let row_off = oh * w_out;

        if interior_h && w_out >= 2 {
            let r0 = &in_plane[(ih as usize) * w_in..(ih as usize + 1) * w_in];
            let r1 = &in_plane[(ih as usize + 1) * w_in..(ih as usize + 2) * w_in];
            let r2 = &in_plane[(ih as usize + 2) * w_in..(ih as usize + 3) * w_in];

            for (r, op) in ops.iter().enumerate() {
                let w = w_slice[r];
                let mut s = b[r] + r0[0] * w[1] + r1[0] * w[4] + r2[0] * w[7];
                if w_in > 1 {
                    s += r0[1] * w[2] + r1[1] * w[5] + r2[1] * w[8];
                }
                *op.add(row_off) = if relu && s < 0.0 { 0.0 } else { s };
            }

            let p0 = r0.as_ptr();
            let p1 = r1.as_ptr();
            let p2 = r2.as_ptr();
            let mut ow = 1usize;
            while ow + 4 <= ow_end && (ow * 2 - 1) + 9 <= w_in {
                let c = ow * 2 - 1;
                let (r0e, r0o, r0e2) = deinterleave_3tap_neon(p0, c);
                let (r1e, r1o, r1e2) = deinterleave_3tap_neon(p1, c);
                let (r2e, r2o, r2e2) = deinterleave_3tap_neon(p2, c);

                for r in 0..4 {
                    let w = w_slice[r];
                    let mut acc = bv[r];
                    acc = vfmaq_n_f32(acc, r0e, w[0]);
                    acc = vfmaq_n_f32(acc, r0o, w[1]);
                    acc = vfmaq_n_f32(acc, r0e2, w[2]);
                    acc = vfmaq_n_f32(acc, r1e, w[3]);
                    acc = vfmaq_n_f32(acc, r1o, w[4]);
                    acc = vfmaq_n_f32(acc, r1e2, w[5]);
                    acc = vfmaq_n_f32(acc, r2e, w[6]);
                    acc = vfmaq_n_f32(acc, r2o, w[7]);
                    acc = vfmaq_n_f32(acc, r2e2, w[8]);
                    if relu {
                        acc = vmaxq_f32(acc, zero);
                    }
                    vst1q_f32(ops[r].add(row_off + ow), acc);
                }
                ow += 4;
            }

            while ow < ow_end {
                let c = ow * 2 - 1;
                let (v0, v1, v2) = (r0[c], r0[c + 1], r0[c + 2]);
                let (v3, v4, v5) = (r1[c], r1[c + 1], r1[c + 2]);
                let (v6, v7, v8) = (r2[c], r2[c + 1], r2[c + 2]);
                for (r, op) in ops.iter().enumerate() {
                    let w = w_slice[r];
                    let s = b[r]
                        + v0 * w[0]
                        + v1 * w[1]
                        + v2 * w[2]
                        + v3 * w[3]
                        + v4 * w[4]
                        + v5 * w[5]
                        + v6 * w[6]
                        + v7 * w[7]
                        + v8 * w[8];
                    *op.add(row_off + ow) = if relu && s < 0.0 { 0.0 } else { s };
                }
                ow += 1;
            }

            if ow_end < w_out {
                let ow = w_out - 1;
                let c = ow * 2 - 1;
                for (r, op) in ops.iter().enumerate() {
                    let w = w_slice[r];
                    let mut s = b[r] + r0[c] * w[0] + r1[c] * w[3] + r2[c] * w[6];
                    if c + 1 < w_in {
                        s += r0[c + 1] * w[1] + r1[c + 1] * w[4] + r2[c + 1] * w[7];
                    }
                    if c + 2 < w_in {
                        s += r0[c + 2] * w[2] + r1[c + 2] * w[5] + r2[c + 2] * w[8];
                    }
                    *op.add(row_off + ow) = if relu && s < 0.0 { 0.0 } else { s };
                }
            }
        } else {
            for ow in 0..w_out {
                let iw_base = (ow * 2) as isize - 1;
                let mut sums = b;
                for ki in 0..3 {
                    let ih_k = ih + ki as isize;
                    if ih_k < 0 || ih_k >= h_in as isize {
                        continue;
                    }
                    let in_row = (ih_k as usize) * w_in;
                    for kj in 0..3 {
                        let iw_k = iw_base + kj as isize;
                        if iw_k < 0 || iw_k >= w_in as isize {
                            continue;
                        }
                        let v = in_plane[in_row + iw_k as usize];
                        let kidx = ki * 3 + kj;
                        sums[0] += v * w_slice[0][kidx];
                        sums[1] += v * w_slice[1][kidx];
                        sums[2] += v * w_slice[2][kidx];
                        sums[3] += v * w_slice[3][kidx];
                    }
                }
                for (r, op) in ops.iter().enumerate() {
                    let s = sums[r];
                    *op.add(row_off + ow) = if relu && s < 0.0 { 0.0 } else { s };
                }
            }
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
unsafe fn conv2d_3x3_s2_plane_neon(
    in_plane: &[f32],
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    w: &[f32],
    b: f32,
    relu: bool,
    out_plane: &mut [f32],
) {
    use std::arch::aarch64::*;

    let (ws0, ws1, ws2, ws3, ws4, ws5, ws6, ws7, ws8) =
        (w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8]);
    let bv = vdupq_n_f32(b);
    let zero = vdupq_n_f32(0.0);

    let ow_end = if w_out >= 2 && (w_out - 1) * 2 + 1 < w_in {
        w_out
    } else {
        w_out.saturating_sub(1)
    };

    for oh in 0..h_out {
        let ih = (oh * 2) as isize - 1;
        let interior_h = ih >= 0 && (ih as usize + 2) < h_in;
        let out_row = &mut out_plane[oh * w_out..(oh + 1) * w_out];

        if interior_h && w_out >= 2 {
            let r0 = &in_plane[(ih as usize) * w_in..(ih as usize + 1) * w_in];
            let r1 = &in_plane[(ih as usize + 1) * w_in..(ih as usize + 2) * w_in];
            let r2 = &in_plane[(ih as usize + 2) * w_in..(ih as usize + 3) * w_in];

            {
                let mut s = b + r0[0] * ws1 + r1[0] * ws4 + r2[0] * ws7;
                if w_in > 1 {
                    s += r0[1] * ws2 + r1[1] * ws5 + r2[1] * ws8;
                }
                out_row[0] = if relu && s < 0.0 { 0.0 } else { s };
            }

            let p0 = r0.as_ptr();
            let p1 = r1.as_ptr();
            let p2 = r2.as_ptr();
            let op = out_row.as_mut_ptr();
            let mut ow = 1usize;

            while ow + 4 <= ow_end && (ow * 2 - 1) + 9 <= w_in {
                let c = ow * 2 - 1;
                let (r0e, r0o, r0e2) = deinterleave_3tap_neon(p0, c);
                let (r1e, r1o, r1e2) = deinterleave_3tap_neon(p1, c);
                let (r2e, r2o, r2e2) = deinterleave_3tap_neon(p2, c);

                let mut acc = bv;
                acc = vfmaq_n_f32(acc, r0e, ws0);
                acc = vfmaq_n_f32(acc, r0o, ws1);
                acc = vfmaq_n_f32(acc, r0e2, ws2);
                acc = vfmaq_n_f32(acc, r1e, ws3);
                acc = vfmaq_n_f32(acc, r1o, ws4);
                acc = vfmaq_n_f32(acc, r1e2, ws5);
                acc = vfmaq_n_f32(acc, r2e, ws6);
                acc = vfmaq_n_f32(acc, r2o, ws7);
                acc = vfmaq_n_f32(acc, r2e2, ws8);

                if relu {
                    acc = vmaxq_f32(acc, zero);
                }
                vst1q_f32(op.add(ow), acc);
                ow += 4;
            }

            while ow < ow_end {
                let c = ow * 2 - 1;
                let s = b
                    + r0[c] * ws0
                    + r0[c + 1] * ws1
                    + r0[c + 2] * ws2
                    + r1[c] * ws3
                    + r1[c + 1] * ws4
                    + r1[c + 2] * ws5
                    + r2[c] * ws6
                    + r2[c + 1] * ws7
                    + r2[c + 2] * ws8;
                *op.add(ow) = if relu && s < 0.0 { 0.0 } else { s };
                ow += 1;
            }

            if ow_end < w_out {
                let ow = w_out - 1;
                let c = ow * 2 - 1;
                let mut s = b + r0[c] * ws0 + r1[c] * ws3 + r2[c] * ws6;
                if c + 1 < w_in {
                    s += r0[c + 1] * ws1 + r1[c + 1] * ws4 + r2[c + 1] * ws7;
                }
                if c + 2 < w_in {
                    s += r0[c + 2] * ws2 + r1[c + 2] * ws5 + r2[c + 2] * ws8;
                }
                out_row[ow] = if relu && s < 0.0 { 0.0 } else { s };
            }
        } else {
            for ow in 0..w_out {
                let iw_base = (ow * 2) as isize - 1;
                let mut sum = b;
                for ki in 0..3 {
                    let ih_k = ih + ki as isize;
                    if ih_k < 0 || ih_k >= h_in as isize {
                        continue;
                    }
                    let row_off = (ih_k as usize) * w_in;
                    for kj in 0..3 {
                        let iw_k = iw_base + kj as isize;
                        if iw_k < 0 || iw_k >= w_in as isize {
                            continue;
                        }
                        sum += in_plane[row_off + iw_k as usize] * w[ki * 3 + kj];
                    }
                }
                out_row[ow] = if relu && sum < 0.0 { 0.0 } else { sum };
            }
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
unsafe fn conv2d_1x1_16oc_neon(
    input: &[f32],
    w16: &[f32],
    bias16: Option<&[f32]>,
    out_planes: &mut [f32],
    c_in: usize,
    hw: usize,
    relu: bool,
) {
    use std::arch::aarch64::*;

    const OC_BLK: usize = 16;
    const POS_TILE: usize = 128;
    const IC_TILE: usize = 32;

    let mut tile = [0.0f32; OC_BLK * POS_TILE];
    let zero = vdupq_n_f32(0.0);
    let inp = input.as_ptr();
    let wp_base = w16.as_ptr();
    let op_base = out_planes.as_mut_ptr();
    let tp_base = tile.as_mut_ptr();

    let mut pos_base = 0usize;
    while pos_base < hw {
        let pos_len = (hw - pos_base).min(POS_TILE);

        for r in 0..OC_BLK {
            let b = bias16.map_or(0.0, |v| v[r]);
            let bv = vdupq_n_f32(b);
            let dst = tp_base.add(r * POS_TILE);
            let mut p = 0usize;
            while p + 4 <= pos_len {
                vst1q_f32(dst.add(p), bv);
                p += 4;
            }
            while p < pos_len {
                *dst.add(p) = b;
                p += 1;
            }
        }

        let mut ic_base = 0usize;
        while ic_base < c_in {
            let ic_end = (ic_base + IC_TILE).min(c_in);

            for oc4 in 0..4 {
                let r0 = oc4 * 4;
                let wp0 = wp_base.add(r0 * c_in);
                let wp1 = wp0.add(c_in);
                let wp2 = wp0.add(2 * c_in);
                let wp3 = wp0.add(3 * c_in);

                let tp0 = tp_base.add(r0 * POS_TILE);
                let tp1 = tp0.add(POS_TILE);
                let tp2 = tp0.add(2 * POS_TILE);
                let tp3 = tp0.add(3 * POS_TILE);

                let mut p = 0usize;
                while p + 8 <= pos_len {
                    let mut a0_0 = vld1q_f32(tp0.add(p));
                    let mut a0_1 = vld1q_f32(tp0.add(p + 4));
                    let mut a1_0 = vld1q_f32(tp1.add(p));
                    let mut a1_1 = vld1q_f32(tp1.add(p + 4));
                    let mut a2_0 = vld1q_f32(tp2.add(p));
                    let mut a2_1 = vld1q_f32(tp2.add(p + 4));
                    let mut a3_0 = vld1q_f32(tp3.add(p));
                    let mut a3_1 = vld1q_f32(tp3.add(p + 4));

                    let gpos = pos_base + p;
                    for ic in ic_base..ic_end {
                        let src = inp.add(ic * hw + gpos);
                        let x0 = vld1q_f32(src);
                        let x1 = vld1q_f32(src.add(4));

                        let w0 = *wp0.add(ic);
                        a0_0 = vfmaq_n_f32(a0_0, x0, w0);
                        a0_1 = vfmaq_n_f32(a0_1, x1, w0);

                        let w1 = *wp1.add(ic);
                        a1_0 = vfmaq_n_f32(a1_0, x0, w1);
                        a1_1 = vfmaq_n_f32(a1_1, x1, w1);

                        let w2 = *wp2.add(ic);
                        a2_0 = vfmaq_n_f32(a2_0, x0, w2);
                        a2_1 = vfmaq_n_f32(a2_1, x1, w2);

                        let w3 = *wp3.add(ic);
                        a3_0 = vfmaq_n_f32(a3_0, x0, w3);
                        a3_1 = vfmaq_n_f32(a3_1, x1, w3);
                    }

                    vst1q_f32(tp0.add(p), a0_0);
                    vst1q_f32(tp0.add(p + 4), a0_1);
                    vst1q_f32(tp1.add(p), a1_0);
                    vst1q_f32(tp1.add(p + 4), a1_1);
                    vst1q_f32(tp2.add(p), a2_0);
                    vst1q_f32(tp2.add(p + 4), a2_1);
                    vst1q_f32(tp3.add(p), a3_0);
                    vst1q_f32(tp3.add(p + 4), a3_1);
                    p += 8;
                }

                while p + 4 <= pos_len {
                    let mut a0 = vld1q_f32(tp0.add(p));
                    let mut a1 = vld1q_f32(tp1.add(p));
                    let mut a2 = vld1q_f32(tp2.add(p));
                    let mut a3 = vld1q_f32(tp3.add(p));

                    let gpos = pos_base + p;
                    for ic in ic_base..ic_end {
                        let x0 = vld1q_f32(inp.add(ic * hw + gpos));
                        a0 = vfmaq_n_f32(a0, x0, *wp0.add(ic));
                        a1 = vfmaq_n_f32(a1, x0, *wp1.add(ic));
                        a2 = vfmaq_n_f32(a2, x0, *wp2.add(ic));
                        a3 = vfmaq_n_f32(a3, x0, *wp3.add(ic));
                    }

                    vst1q_f32(tp0.add(p), a0);
                    vst1q_f32(tp1.add(p), a1);
                    vst1q_f32(tp2.add(p), a2);
                    vst1q_f32(tp3.add(p), a3);
                    p += 4;
                }

                while p < pos_len {
                    let mut s0 = *tp0.add(p);
                    let mut s1 = *tp1.add(p);
                    let mut s2 = *tp2.add(p);
                    let mut s3 = *tp3.add(p);
                    let gpos = pos_base + p;
                    for ic in ic_base..ic_end {
                        let x = *inp.add(ic * hw + gpos);
                        s0 += x * *wp0.add(ic);
                        s1 += x * *wp1.add(ic);
                        s2 += x * *wp2.add(ic);
                        s3 += x * *wp3.add(ic);
                    }
                    *tp0.add(p) = s0;
                    *tp1.add(p) = s1;
                    *tp2.add(p) = s2;
                    *tp3.add(p) = s3;
                    p += 1;
                }
            }

            ic_base = ic_end;
        }

        for r in 0..OC_BLK {
            let src = tp_base.add(r * POS_TILE);
            let dst = op_base.add(r * hw + pos_base);
            let mut p = 0usize;
            if relu {
                while p + 4 <= pos_len {
                    vst1q_f32(dst.add(p), vmaxq_f32(vld1q_f32(src.add(p)), zero));
                    p += 4;
                }
                while p < pos_len {
                    *dst.add(p) = (*src.add(p)).max(0.0);
                    p += 1;
                }
            } else {
                while p + 4 <= pos_len {
                    vst1q_f32(dst.add(p), vld1q_f32(src.add(p)));
                    p += 4;
                }
                while p < pos_len {
                    *dst.add(p) = *src.add(p);
                    p += 1;
                }
            }
        }

        pos_base += pos_len;
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
unsafe fn conv2d_1x1_4oc_neon(
    input: &[f32],
    w4: &[f32],
    bias4: Option<&[f32]>,
    out_planes: &mut [f32],
    c_in: usize,
    hw: usize,
    relu: bool,
) {
    use std::arch::aarch64::*;

    let b0 = bias4.map_or(0.0, |b| b[0]);
    let b1 = bias4.map_or(0.0, |b| b[1]);
    let b2 = bias4.map_or(0.0, |b| b[2]);
    let b3 = bias4.map_or(0.0, |b| b[3]);
    let bv0 = vdupq_n_f32(b0);
    let bv1 = vdupq_n_f32(b1);
    let bv2 = vdupq_n_f32(b2);
    let bv3 = vdupq_n_f32(b3);
    let zero = vdupq_n_f32(0.0);

    let inp = input.as_ptr();
    let wp0 = w4.as_ptr();
    let wp1 = wp0.add(c_in);
    let wp2 = wp0.add(2 * c_in);
    let wp3 = wp0.add(3 * c_in);

    let op0 = out_planes.as_mut_ptr();
    let op1 = op0.add(hw);
    let op2 = op0.add(2 * hw);
    let op3 = op0.add(3 * hw);

    let mut pos = 0usize;
    while pos + 8 <= hw {
        let mut a0_0 = bv0;
        let mut a0_1 = bv0;
        let mut a1_0 = bv1;
        let mut a1_1 = bv1;
        let mut a2_0 = bv2;
        let mut a2_1 = bv2;
        let mut a3_0 = bv3;
        let mut a3_1 = bv3;

        for ic in 0..c_in {
            let src = inp.add(ic * hw + pos);
            let x0 = vld1q_f32(src);
            let x1 = vld1q_f32(src.add(4));

            let w0 = *wp0.add(ic);
            a0_0 = vfmaq_n_f32(a0_0, x0, w0);
            a0_1 = vfmaq_n_f32(a0_1, x1, w0);

            let w1 = *wp1.add(ic);
            a1_0 = vfmaq_n_f32(a1_0, x0, w1);
            a1_1 = vfmaq_n_f32(a1_1, x1, w1);

            let w2 = *wp2.add(ic);
            a2_0 = vfmaq_n_f32(a2_0, x0, w2);
            a2_1 = vfmaq_n_f32(a2_1, x1, w2);

            let w3 = *wp3.add(ic);
            a3_0 = vfmaq_n_f32(a3_0, x0, w3);
            a3_1 = vfmaq_n_f32(a3_1, x1, w3);
        }

        if relu {
            a0_0 = vmaxq_f32(a0_0, zero);
            a0_1 = vmaxq_f32(a0_1, zero);
            a1_0 = vmaxq_f32(a1_0, zero);
            a1_1 = vmaxq_f32(a1_1, zero);
            a2_0 = vmaxq_f32(a2_0, zero);
            a2_1 = vmaxq_f32(a2_1, zero);
            a3_0 = vmaxq_f32(a3_0, zero);
            a3_1 = vmaxq_f32(a3_1, zero);
        }

        vst1q_f32(op0.add(pos), a0_0);
        vst1q_f32(op0.add(pos + 4), a0_1);
        vst1q_f32(op1.add(pos), a1_0);
        vst1q_f32(op1.add(pos + 4), a1_1);
        vst1q_f32(op2.add(pos), a2_0);
        vst1q_f32(op2.add(pos + 4), a2_1);
        vst1q_f32(op3.add(pos), a3_0);
        vst1q_f32(op3.add(pos + 4), a3_1);
        pos += 8;
    }

    while pos + 4 <= hw {
        let mut a0 = bv0;
        let mut a1 = bv1;
        let mut a2 = bv2;
        let mut a3 = bv3;

        for ic in 0..c_in {
            let x0 = vld1q_f32(inp.add(ic * hw + pos));
            a0 = vfmaq_n_f32(a0, x0, *wp0.add(ic));
            a1 = vfmaq_n_f32(a1, x0, *wp1.add(ic));
            a2 = vfmaq_n_f32(a2, x0, *wp2.add(ic));
            a3 = vfmaq_n_f32(a3, x0, *wp3.add(ic));
        }

        if relu {
            a0 = vmaxq_f32(a0, zero);
            a1 = vmaxq_f32(a1, zero);
            a2 = vmaxq_f32(a2, zero);
            a3 = vmaxq_f32(a3, zero);
        }

        vst1q_f32(op0.add(pos), a0);
        vst1q_f32(op1.add(pos), a1);
        vst1q_f32(op2.add(pos), a2);
        vst1q_f32(op3.add(pos), a3);
        pos += 4;
    }

    while pos < hw {
        let (mut s0, mut s1, mut s2, mut s3) = (b0, b1, b2, b3);
        for ic in 0..c_in {
            let x = *inp.add(ic * hw + pos);
            s0 += x * *wp0.add(ic);
            s1 += x * *wp1.add(ic);
            s2 += x * *wp2.add(ic);
            s3 += x * *wp3.add(ic);
        }
        if relu {
            s0 = s0.max(0.0);
            s1 = s1.max(0.0);
            s2 = s2.max(0.0);
            s3 = s3.max(0.0);
        }
        *op0.add(pos) = s0;
        *op1.add(pos) = s1;
        *op2.add(pos) = s2;
        *op3.add(pos) = s3;
        pos += 1;
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s4);
    let s2 = _mm_add_ps(s4, shuf);
    let shuf2 = _mm_movehl_ps(shuf, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, shuf2))
}

/// Shared AVX2 fast accurate `exp(x)` for 8 `f32` lanes using range reduction `x = k*ln(2) + r`
/// (`|r| <= ln(2)/2`) and degree-5 Horner polynomial (max relative error `< 2.5e-6`).
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn exp_f32x8_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let lo_clamp = _mm256_set1_ps(-88.0);
    let hi_clamp = _mm256_set1_ps(88.0);
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2 = _mm256_set1_ps(std::f32::consts::LN_2);
    let one = _mm256_set1_ps(1.0);
    let c2 = _mm256_set1_ps(0.5);
    let c3 = _mm256_set1_ps(0.16666667);
    let c4 = _mm256_set1_ps(0.041666668);
    let c5 = _mm256_set1_ps(0.008333334);
    let bias127 = _mm256_set1_epi32(127);

    let xc = _mm256_max_ps(lo_clamp, _mm256_min_ps(hi_clamp, x));
    let kf = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        xc, log2e,
    ));
    let r = _mm256_fnmadd_ps(kf, ln2, xc);
    let poly = _mm256_fmadd_ps(
        r,
        _mm256_fmadd_ps(r, _mm256_fmadd_ps(r, _mm256_fmadd_ps(r, c5, c4), c3), c2),
        one,
    );
    let poly = _mm256_fmadd_ps(r, poly, one);
    let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvtps_epi32(kf), bias127),
        23,
    ));
    _mm256_mul_ps(poly, pow2k)
}

#[inline]
fn layer_norm_row_scalar(src: &[f32], weight: &[f32], bias: &[f32], dst: &mut [f32]) {
    let d_model = src.len();
    let inv_d = 1.0_f64 / (d_model as f64);
    let mut sum = 0.0_f64;
    for &v in src {
        sum += v as f64;
    }
    let mean = sum * inv_d;

    let mut var_sum = 0.0_f64;
    for &v in src {
        let d = (v as f64) - mean;
        var_sum += d * d;
    }
    let inv_std = (1.0_f64 / (var_sum * inv_d + LAYER_NORM_EPS as f64).sqrt()) as f32;
    let mean_f32 = mean as f32;

    for i in 0..d_model {
        dst[i] = (src[i] - mean_f32) * inv_std * weight[i] + bias[i];
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn layer_norm_row_avx2(src: &[f32], weight: &[f32], bias: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;

    let n = src.len();
    let sp = src.as_ptr();
    let wp = weight.as_ptr();
    let bp = bias.as_ptr();
    let dp = dst.as_mut_ptr();

    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut s2 = _mm256_setzero_ps();
    let mut s3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        s0 = _mm256_add_ps(s0, _mm256_loadu_ps(sp.add(i)));
        s1 = _mm256_add_ps(s1, _mm256_loadu_ps(sp.add(i + 8)));
        s2 = _mm256_add_ps(s2, _mm256_loadu_ps(sp.add(i + 16)));
        s3 = _mm256_add_ps(s3, _mm256_loadu_ps(sp.add(i + 24)));
        i += 32;
    }
    let mut s_acc = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    while i + 8 <= n {
        s_acc = _mm256_add_ps(s_acc, _mm256_loadu_ps(sp.add(i)));
        i += 8;
    }
    let mut sum = hsum256_ps(s_acc) as f64;
    while i < n {
        sum += (*sp.add(i)) as f64;
        i += 1;
    }
    let inv_n = 1.0_f64 / (n as f64);
    let mean = (sum * inv_n) as f32;
    let mean_v = _mm256_set1_ps(mean);

    let mut v0 = _mm256_setzero_ps();
    let mut v1 = _mm256_setzero_ps();
    let mut v2 = _mm256_setzero_ps();
    let mut v3 = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 32 <= n {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(sp.add(j)), mean_v);
        let d1 = _mm256_sub_ps(_mm256_loadu_ps(sp.add(j + 8)), mean_v);
        let d2 = _mm256_sub_ps(_mm256_loadu_ps(sp.add(j + 16)), mean_v);
        let d3 = _mm256_sub_ps(_mm256_loadu_ps(sp.add(j + 24)), mean_v);
        v0 = _mm256_fmadd_ps(d0, d0, v0);
        v1 = _mm256_fmadd_ps(d1, d1, v1);
        v2 = _mm256_fmadd_ps(d2, d2, v2);
        v3 = _mm256_fmadd_ps(d3, d3, v3);
        j += 32;
    }
    let mut v_acc = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
    while j + 8 <= n {
        let d = _mm256_sub_ps(_mm256_loadu_ps(sp.add(j)), mean_v);
        v_acc = _mm256_fmadd_ps(d, d, v_acc);
        j += 8;
    }
    let mut var_sum = hsum256_ps(v_acc) as f64;
    while j < n {
        let d = (*sp.add(j) - mean) as f64;
        var_sum += d * d;
        j += 1;
    }

    let inv_std = (1.0_f64 / (var_sum * inv_n + LAYER_NORM_EPS as f64).sqrt()) as f32;
    let inv_std_v = _mm256_set1_ps(inv_std);

    let mut k = 0usize;
    while k + 16 <= n {
        let x0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(sp.add(k)), mean_v), inv_std_v);
        let x1 = _mm256_mul_ps(
            _mm256_sub_ps(_mm256_loadu_ps(sp.add(k + 8)), mean_v),
            inv_std_v,
        );
        let o0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(wp.add(k)), _mm256_loadu_ps(bp.add(k)));
        let o1 = _mm256_fmadd_ps(
            x1,
            _mm256_loadu_ps(wp.add(k + 8)),
            _mm256_loadu_ps(bp.add(k + 8)),
        );
        _mm256_storeu_ps(dp.add(k), o0);
        _mm256_storeu_ps(dp.add(k + 8), o1);
        k += 16;
    }
    while k + 8 <= n {
        let x0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(sp.add(k)), mean_v), inv_std_v);
        let o0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(wp.add(k)), _mm256_loadu_ps(bp.add(k)));
        _mm256_storeu_ps(dp.add(k), o0);
        k += 8;
    }
    while k < n {
        *dp.add(k) = (*sp.add(k) - mean) * inv_std * (*wp.add(k)) + (*bp.add(k));
        k += 1;
    }
}

fn layer_norm(x: &[f32], seq_len: usize, d_model: usize, ln: &LayerNormWeights, out: &mut [f32]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let use_avx2 = d_model >= 8
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma");

    out.par_chunks_mut(d_model)
        .enumerate()
        .take(seq_len)
        .for_each(|(t, dst)| {
            let src = &x[t * d_model..(t + 1) * d_model];
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if use_avx2 {
                // SAFETY: AVX2 + FMA checked above; all slices have length d_model.
                unsafe { layer_norm_row_avx2(src, &ln.weight, &ln.bias, dst) };
                return;
            }
            layer_norm_row_scalar(src, &ln.weight, &ln.bias, dst);
        });
}

#[allow(clippy::too_many_arguments)]
fn run_ffn(
    ffn: &FeedForward,
    x: &mut [f32],
    seq_len: usize,
    d_model: usize,
    norm_buf: &mut [f32],
    hidden_buf: &mut [f32],
    out_buf: &mut [f32],
) {
    layer_norm(x, seq_len, d_model, &ffn.norm, norm_buf);
    let hidden_len = seq_len * ffn.linear1.rows();
    let hidden = &mut hidden_buf[..hidden_len];
    ffn.linear1
        .linear_batch_into(norm_buf, None, ffn.bias1.as_deref(), seq_len, hidden);
    silu_in_place_par(hidden);
    ffn.linear2
        .linear_batch_into(hidden, None, ffn.bias2.as_deref(), seq_len, out_buf);
    axpy_slice(x, out_buf, 0.5);
}

#[allow(clippy::too_many_arguments)]
fn run_rel_pos_attn(
    attn: &RelPosAttention,
    x: &mut [f32],
    pos_emb: &[f32],
    pos_panel: Option<&TernaryLutPanel>,
    seq_len: usize,
    valid_out_len: usize,
    d_model: usize,
    stream_window: Option<(&[usize], &[usize])>,
    norm_buf: &mut [f32],
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    p: &mut [f32],
    k_heads: &mut [f32],
    v_heads: &mut [f32],
    p_heads: &mut [f32],
    scores_buf: &mut [f32],
    concat_buf: &mut [f32],
    attn_out: &mut [f32],
) {
    layer_norm(x, seq_len, d_model, &attn.norm, norm_buf);

    // Share ONE TernaryLutPanel across linear_q, linear_k, and linear_v (all consume `norm_buf`).
    let shared_panel = if seq_len >= 2
        && d_model % 32 == 0
        && (attn.linear_q.supports_lut_panel()
            || attn.linear_k.supports_lut_panel()
            || attn.linear_v.supports_lut_panel())
    {
        Some(TernaryLutPanel::from_f32(norm_buf, seq_len, d_model))
    } else {
        None
    };

    attn.linear_q.linear_batch_into(
        norm_buf,
        shared_panel.as_ref(),
        attn.bias_q.as_deref(),
        seq_len,
        q,
    );
    attn.linear_k.linear_batch_into(
        norm_buf,
        shared_panel.as_ref(),
        attn.bias_k.as_deref(),
        seq_len,
        k,
    );
    attn.linear_v.linear_batch_into(
        norm_buf,
        shared_panel.as_ref(),
        attn.bias_v.as_deref(),
        seq_len,
        v,
    );
    let pos_len = 2 * seq_len - 1;
    attn.linear_pos
        .linear_batch_into(pos_emb, pos_panel, None, pos_len, p);

    let scale = attn.scale;
    let head_stride = seq_len * HEAD_DIM;
    let pos_head_stride = pos_len * HEAD_DIM;
    let valid_j = valid_out_len.min(seq_len);

    // Each head `h` writes strictly to disjoint columns `[h*HEAD_DIM .. (h+1)*HEAD_DIM]`
    // of every row `i in 0..seq_len` in `concat_buf` (512-byte aligned, zero false sharing),
    // completely eliminating the separate `heads_buf -> concat_buf` transpose copy.
    #[derive(Clone, Copy)]
    struct SendMutPtr(*mut f32);
    // SAFETY: Parallel tasks are indexed by `h in 0..NUM_HEADS` and write strictly to disjoint
    // column ranges `concat_buf[i * d_model + h * HEAD_DIM .. +HEAD_DIM]`.
    unsafe impl Send for SendMutPtr {}
    unsafe impl Sync for SendMutPtr {}

    let concat_ptr = SendMutPtr(concat_buf.as_mut_ptr());

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let use_avx2 =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");

    k_heads
        .par_chunks_mut(head_stride)
        .zip(v_heads.par_chunks_mut(head_stride))
        .zip(p_heads.par_chunks_mut(pos_head_stride))
        .zip(scores_buf.par_chunks_mut(4 * seq_len))
        .enumerate()
        .for_each(|(h, (((k_h, v_h), p_h), scores_4))| {
            let h_off = h * HEAD_DIM;
            let bias_u = &attn.pos_bias_u[h_off..h_off + HEAD_DIM];
            let bias_v = &attn.pos_bias_v[h_off..h_off + HEAD_DIM];
            let dst_base = concat_ptr;

            // Pack head-major K, V (valid frames) and P (all relative positions)
            for j in 0..valid_j {
                let src_off = j * d_model + h_off;
                let dst_off = j * HEAD_DIM;
                k_h[dst_off..dst_off + HEAD_DIM].copy_from_slice(&k[src_off..src_off + HEAD_DIM]);
                v_h[dst_off..dst_off + HEAD_DIM].copy_from_slice(&v[src_off..src_off + HEAD_DIM]);
            }
            for m in 0..pos_len {
                let src_off = m * d_model + h_off;
                let dst_off = m * HEAD_DIM;
                p_h[dst_off..dst_off + HEAD_DIM].copy_from_slice(&p[src_off..src_off + HEAD_DIM]);
            }

            // Offline fast path is completely unchanged when `stream_window` is `None`.
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if use_avx2 && stream_window.is_none() {
                // SAFETY: AVX2 + FMA checked once outside parallel loop; each head writes to
                // disjoint column ranges `[h_off .. h_off + HEAD_DIM]` of `concat_buf`.
                unsafe {
                    run_attn_head_avx2(
                        q, k_h, v_h, p_h, bias_u, bias_v, seq_len, valid_j, d_model, h_off, scale,
                        scores_4, dst_base.0,
                    );
                }
                return;
            }

            let mut u_vec = [0.0_f32; HEAD_DIM];
            let mut r_vec = [0.0_f32; HEAD_DIM];
            let scores = &mut scores_4[..seq_len];

            for i in 0..seq_len {
                let (lo, hi) = if let Some((v_start, v_end)) = stream_window {
                    if valid_j == 0 {
                        (0, 0)
                    } else {
                        let s = v_start[i].min(valid_j);
                        let e = v_end[i].saturating_add(1).min(valid_j);
                        (s, e)
                    }
                } else {
                    (0, valid_j)
                };

                // SAFETY: Disjoint column slice `[h_off .. h_off + HEAD_DIM]` for row `i`.
                let out_slice = unsafe {
                    std::slice::from_raw_parts_mut(dst_base.0.add(i * d_model + h_off), HEAD_DIM)
                };
                out_slice.fill(0.0);

                if lo >= hi {
                    continue;
                }

                let q_slice = &q[i * d_model + h_off..i * d_model + h_off + HEAD_DIM];
                for d in 0..HEAD_DIM {
                    u_vec[d] = q_slice[d] + bias_u[d];
                    r_vec[d] = q_slice[d] + bias_v[d];
                }

                let mut max_score = f32::NEG_INFINITY;
                for j in lo..hi {
                    let k_slice = &k_h[j * HEAD_DIM..(j + 1) * HEAD_DIM];
                    let m = (seq_len - 1) + j - i;
                    let p_slice = &p_h[m * HEAD_DIM..(m + 1) * HEAD_DIM];

                    let mut ac = 0.0_f32;
                    let mut bd = 0.0_f32;
                    for d in 0..HEAD_DIM {
                        ac += u_vec[d] * k_slice[d];
                        bd += r_vec[d] * p_slice[d];
                    }
                    let sc = (ac + bd) * scale;
                    scores[j] = sc;
                    if sc > max_score {
                        max_score = sc;
                    }
                }

                let mut exp_sum = 0.0_f32;
                for s in &mut scores[lo..hi] {
                    *s = (*s - max_score).exp();
                    exp_sum += *s;
                }
                let inv_sum = 1.0 / exp_sum;

                for (j, &s_val) in scores[lo..hi].iter().enumerate() {
                    let w = s_val * inv_sum;
                    if w == 0.0 {
                        continue;
                    }
                    let key_idx = lo + j;
                    let v_slice = &v_h[key_idx * HEAD_DIM..(key_idx + 1) * HEAD_DIM];
                    for d in 0..HEAD_DIM {
                        out_slice[d] += w * v_slice[d];
                    }
                }
            }
        });

    attn.linear_out.linear_batch_into(
        concat_buf,
        None,
        attn.bias_out.as_deref(),
        seq_len,
        attn_out,
    );
    axpy_slice(x, attn_out, 1.0);
}

/// Depthwise Conv1d (with BatchNorm already folded into `dw_kd` and `fused_bias`) followed by SiLU.
///
/// When `visible_end` is `Some(ve)` (buffered streaming mode), future kernel taps where
/// `ti > ve[t]` are excluded prior to SiLU — algebraically exact with subtracting the leaked
/// future taps `fused_dw_weight[pad + o] * h[t + o]` before bias/activation, without float
/// cancellation or reading beyond the visible horizon.
#[allow(clippy::too_many_arguments)]
fn depthwise_conv_1d_folded(
    glu_buf: &[f32],
    dw_kd: &[f32],
    fused_bias: &[f32],
    seq_len: usize,
    d_model: usize,
    kernel_size: usize,
    visible_end: Option<&[usize]>,
    dw_buf: &mut [f32],
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let use_avx2 =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");

    let pad = kernel_size / 2;
    dw_buf
        .par_chunks_mut(d_model)
        .enumerate()
        .take(seq_len)
        .for_each(|(t, dst)| {
            dst.copy_from_slice(fused_bias);
            let max_ti = match visible_end {
                Some(ve) => ve[t].min(seq_len - 1) as isize,
                None => (seq_len - 1) as isize,
            };
            for ki in 0..kernel_size {
                let ti = t as isize + ki as isize - pad as isize;
                if ti >= 0 && ti <= max_ti {
                    let src_row = &glu_buf[(ti as usize) * d_model..(ti as usize + 1) * d_model];
                    let w_row = &dw_kd[ki * d_model..(ki + 1) * d_model];
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    if use_avx2 {
                        // SAFETY: AVX2 + FMA checked above; all slices have length d_model.
                        unsafe { mul_add_slice_avx2(dst, src_row, w_row) };
                        continue;
                    }
                    for c in 0..d_model {
                        dst[c] += src_row[c] * w_row[c];
                    }
                }
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if use_avx2 {
                // SAFETY: AVX2 + FMA checked above; dst has length d_model.
                unsafe {
                    silu_slice_avx2(dst);
                }
                return;
            }
            for v in dst.iter_mut() {
                *v = silu(*v);
            }
        });
}

#[allow(clippy::too_many_arguments)]
fn run_conv_module(
    conv: &ConvModule,
    x: &mut [f32],
    seq_len: usize,
    valid_out_len: usize,
    d_model: usize,
    visible_end: Option<&[usize]>,
    norm_buf: &mut [f32],
    pw1: &mut [f32],
    glu_buf: &mut [f32],
    dw_buf: &mut [f32],
    pw2_out: &mut [f32],
) {
    layer_norm(x, seq_len, d_model, &conv.norm, norm_buf);

    // Pointwise conv1: [T, d_model] -> [T, 2 * d_model]
    conv.pointwise_conv1
        .linear_batch_into(norm_buf, None, conv.pw1_bias.as_deref(), seq_len, pw1);

    // GLU + zero out padded frames (t >= valid_out_len) BEFORE depthwise conv (parallelized + AVX2)
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let use_avx2 =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");

    let double_d = 2 * d_model;
    glu_buf
        .par_chunks_mut(d_model)
        .enumerate()
        .take(seq_len)
        .for_each(|(t, dst)| {
            if t >= valid_out_len {
                dst.fill(0.0);
            } else {
                let src = &pw1[t * double_d..(t + 1) * double_d];
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if use_avx2 {
                    // SAFETY: AVX2 + FMA checked above; src has 2*d_model, dst has d_model.
                    unsafe { glu_row_avx2(&src[..d_model], &src[d_model..], dst) };
                    return;
                }
                for c in 0..d_model {
                    dst[c] = src[c] * sigmoid(src[d_model + c]);
                }
            }
        });

    // Depthwise Conv1d (k=9, pad=4, groups=d_model) with load-time folded BatchNorm1d + AVX2 SiLU
    // Contiguous over `d_model` (outer `ki`, inner `c`) for full vectorization.
    depthwise_conv_1d_folded(
        glu_buf,
        &conv.depthwise_weight_kd,
        &conv.fused_bias,
        seq_len,
        d_model,
        conv.kernel_size,
        visible_end,
        dw_buf,
    );

    // Pointwise conv2: [T, d_model] -> [T, d_model]
    conv.pointwise_conv2.linear_batch_into(
        dw_buf,
        None,
        conv.pw2_bias.as_deref(),
        seq_len,
        pw2_out,
    );
    axpy_slice(x, pw2_out, 1.0);
}

/// Vectorized AVX2 dot product of two contiguous `HEAD_DIM` (128) f32 vectors.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot128_avx2(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut s2 = _mm256_setzero_ps();
    let mut s3 = _mm256_setzero_ps();
    let mut d = 0usize;
    while d < HEAD_DIM {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(d)), _mm256_loadu_ps(b.add(d)), s0);
        s1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.add(d + 8)),
            _mm256_loadu_ps(b.add(d + 8)),
            s1,
        );
        s2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.add(d + 16)),
            _mm256_loadu_ps(b.add(d + 16)),
            s2,
        );
        s3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.add(d + 24)),
            _mm256_loadu_ps(b.add(d + 24)),
            s3,
        );
        d += 32;
    }
    hsum256_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)))
}

/// Scales `scores[0..valid_j]` by `scale` and applies in-place AVX2 softmax.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn scale_softmax_inplace_avx2(sp: *mut f32, valid_j: usize, scale: f32) {
    use std::arch::x86_64::*;

    let scale_v = _mm256_set1_ps(scale);
    let mut max_v = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut j = 0usize;
    while j + 8 <= valid_j {
        let sv = _mm256_mul_ps(_mm256_loadu_ps(sp.add(j)), scale_v);
        _mm256_storeu_ps(sp.add(j), sv);
        max_v = _mm256_max_ps(max_v, sv);
        j += 8;
    }
    let hi = _mm256_extractf128_ps(max_v, 1);
    let lo = _mm256_castps256_ps128(max_v);
    let m4 = _mm_max_ps(lo, hi);
    let m2 = _mm_max_ps(m4, _mm_movehdup_ps(m4));
    let mut max_score = _mm_cvtss_f32(_mm_max_ss(m2, _mm_movehl_ps(m2, m2)));
    while j < valid_j {
        let sc = (*sp.add(j)) * scale;
        *sp.add(j) = sc;
        if sc > max_score {
            max_score = sc;
        }
        j += 1;
    }

    let max_b = _mm256_set1_ps(max_score);
    let mut exp_sum_v = _mm256_setzero_ps();
    j = 0;
    while j + 8 <= valid_j {
        let sv = _mm256_sub_ps(_mm256_loadu_ps(sp.add(j)), max_b);
        let ev = exp_f32x8_avx2(sv);
        _mm256_storeu_ps(sp.add(j), ev);
        exp_sum_v = _mm256_add_ps(exp_sum_v, ev);
        j += 8;
    }
    let mut exp_sum = hsum256_ps(exp_sum_v);
    while j < valid_j {
        let ev = (*sp.add(j) - max_score).exp();
        *sp.add(j) = ev;
        exp_sum += ev;
        j += 1;
    }

    let inv_sum = 1.0 / exp_sum;
    let inv_v = _mm256_set1_ps(inv_sum);
    j = 0;
    while j + 8 <= valid_j {
        _mm256_storeu_ps(sp.add(j), _mm256_mul_ps(_mm256_loadu_ps(sp.add(j)), inv_v));
        j += 8;
    }
    while j < valid_j {
        *sp.add(j) *= inv_sum;
        j += 1;
    }
}

/// 4-Query Register-Blocked AVX2 Relative-Position Self-Attention for a single head.
///
/// - Loads each `K[j]` once for 4 queries (`u0..u3`).
/// - Loads each `P[m]` once for up to 4 queries (`r0..r3`) via inverted relative-index loop.
/// - Tiles `V` accumulation across 16-dim YMM register blocks (8 accumulators for 4 queries)
///   and writes directly into `concat_ptr[i * d_model + h_off ..]`.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn run_attn_head_avx2(
    q: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    p_h: &[f32],
    bias_u: &[f32],
    bias_v: &[f32],
    seq_len: usize,
    valid_j: usize,
    d_model: usize,
    h_off: usize,
    scale: f32,
    scores_4: &mut [f32],
    concat_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    if valid_j == 0 {
        let z = _mm256_setzero_ps();
        for i in 0..seq_len {
            let out_ptr = concat_ptr.add(i * d_model + h_off);
            let mut d = 0usize;
            while d < HEAD_DIM {
                _mm256_storeu_ps(out_ptr.add(d), z);
                d += 8;
            }
        }
        return;
    }

    let qp = q.as_ptr();
    let kp = k_h.as_ptr();
    let vp = v_h.as_ptr();
    let pp = p_h.as_ptr();
    let bup = bias_u.as_ptr();
    let bvp = bias_v.as_ptr();

    let sp0 = scores_4.as_mut_ptr();
    let sp1 = sp0.add(seq_len);
    let sp2 = sp0.add(2 * seq_len);
    let sp3 = sp0.add(3 * seq_len);
    let sps = [sp0, sp1, sp2, sp3];

    let mut u4 = [[0.0_f32; HEAD_DIM]; 4];
    let mut r4 = [[0.0_f32; HEAD_DIM]; 4];

    let mut i = 0usize;
    while i + 4 <= seq_len {
        // 1. Prepare 4 biased query vectors `u4[0..4]` and `r4[0..4]`
        for r in 0..4 {
            let q_row = qp.add((i + r) * d_model + h_off);
            let up = u4[r].as_mut_ptr();
            let rp = r4[r].as_mut_ptr();
            let mut d = 0usize;
            while d < HEAD_DIM {
                let qv = _mm256_loadu_ps(q_row.add(d));
                _mm256_storeu_ps(up.add(d), _mm256_add_ps(qv, _mm256_loadu_ps(bup.add(d))));
                _mm256_storeu_ps(rp.add(d), _mm256_add_ps(qv, _mm256_loadu_ps(bvp.add(d))));
                d += 8;
            }
        }

        let u0p = u4[0].as_ptr();
        let u1p = u4[1].as_ptr();
        let u2p = u4[2].as_ptr();
        let u3p = u4[3].as_ptr();

        // 2. Q·K^T: Load K[j] ONCE, compute 4 query dot products simultaneously
        for j in 0..valid_j {
            let k_row = kp.add(j * HEAD_DIM);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut d = 0usize;
            while d < HEAD_DIM {
                let kv = _mm256_loadu_ps(k_row.add(d));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(u0p.add(d)), kv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(u1p.add(d)), kv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(u2p.add(d)), kv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(u3p.add(d)), kv, a3);
                d += 8;
            }
            *sp0.add(j) = hsum256_ps(a0);
            *sp1.add(j) = hsum256_ps(a1);
            *sp2.add(j) = hsum256_ps(a2);
            *sp3.add(j) = hsum256_ps(a3);
        }

        // 3. Q·P^T: Load P[m] ONCE, update up to 4 query diagonals simultaneously
        let r0p = r4[0].as_ptr();
        let r1p = r4[1].as_ptr();
        let r2p = r4[2].as_ptr();
        let r3p = r4[3].as_ptr();
        let rps = [r0p, r1p, r2p, r3p];

        let m_min = (seq_len - 1) - (i + 3);
        let m_full_start = (seq_len - 1) - i;
        let m_full_end = if valid_j >= 4 {
            m_full_start + valid_j - 3
        } else {
            m_full_start
        };
        let m_max = m_full_start + (valid_j - 1);

        // Leading border (<= 3 positions)
        for m in m_min..m_full_start {
            let p_row = pp.add(m * HEAD_DIM);
            for r in 0..4 {
                let j_isize = m as isize - (seq_len - 1) as isize + (i + r) as isize;
                if j_isize >= 0 && (j_isize as usize) < valid_j {
                    *sps[r].add(j_isize as usize) += dot128_avx2(rps[r], p_row);
                }
            }
        }

        // Interior: all 4 queries hit valid keys [j0, j0+1, j0+2, j0+3]
        for m in m_full_start..m_full_end {
            let j0 = m - m_full_start;
            let p_row = pp.add(m * HEAD_DIM);
            let mut b0 = _mm256_setzero_ps();
            let mut b1 = _mm256_setzero_ps();
            let mut b2 = _mm256_setzero_ps();
            let mut b3 = _mm256_setzero_ps();
            let mut d = 0usize;
            while d < HEAD_DIM {
                let pv = _mm256_loadu_ps(p_row.add(d));
                b0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0p.add(d)), pv, b0);
                b1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1p.add(d)), pv, b1);
                b2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2p.add(d)), pv, b2);
                b3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3p.add(d)), pv, b3);
                d += 8;
            }
            *sp0.add(j0) += hsum256_ps(b0);
            *sp1.add(j0 + 1) += hsum256_ps(b1);
            *sp2.add(j0 + 2) += hsum256_ps(b2);
            *sp3.add(j0 + 3) += hsum256_ps(b3);
        }

        // Trailing border (<= 3 positions)
        for m in m_full_end..=m_max {
            let p_row = pp.add(m * HEAD_DIM);
            for r in 0..4 {
                let j_isize = m as isize - (seq_len - 1) as isize + (i + r) as isize;
                if j_isize >= 0 && (j_isize as usize) < valid_j {
                    *sps[r].add(j_isize as usize) += dot128_avx2(rps[r], p_row);
                }
            }
        }

        // 4. Scale + AVX2 Softmax on all 4 score rows
        for &sp in &sps {
            scale_softmax_inplace_avx2(sp, valid_j, scale);
        }

        // 5. Attn·V: 16-dim register-tiled accumulation across 4 queries -> direct write to concat_buf
        let out0 = concat_ptr.add(i * d_model + h_off);
        let out1 = concat_ptr.add((i + 1) * d_model + h_off);
        let out2 = concat_ptr.add((i + 2) * d_model + h_off);
        let out3 = concat_ptr.add((i + 3) * d_model + h_off);

        let mut d = 0usize;
        while d < HEAD_DIM {
            let mut o0_0 = _mm256_setzero_ps();
            let mut o0_1 = _mm256_setzero_ps();
            let mut o1_0 = _mm256_setzero_ps();
            let mut o1_1 = _mm256_setzero_ps();
            let mut o2_0 = _mm256_setzero_ps();
            let mut o2_1 = _mm256_setzero_ps();
            let mut o3_0 = _mm256_setzero_ps();
            let mut o3_1 = _mm256_setzero_ps();

            for j in 0..valid_j {
                let v_row = vp.add(j * HEAD_DIM + d);
                let v0 = _mm256_loadu_ps(v_row);
                let v1 = _mm256_loadu_ps(v_row.add(8));

                let w0 = _mm256_set1_ps(*sp0.add(j));
                o0_0 = _mm256_fmadd_ps(w0, v0, o0_0);
                o0_1 = _mm256_fmadd_ps(w0, v1, o0_1);

                let w1 = _mm256_set1_ps(*sp1.add(j));
                o1_0 = _mm256_fmadd_ps(w1, v0, o1_0);
                o1_1 = _mm256_fmadd_ps(w1, v1, o1_1);

                let w2 = _mm256_set1_ps(*sp2.add(j));
                o2_0 = _mm256_fmadd_ps(w2, v0, o2_0);
                o2_1 = _mm256_fmadd_ps(w2, v1, o2_1);

                let w3 = _mm256_set1_ps(*sp3.add(j));
                o3_0 = _mm256_fmadd_ps(w3, v0, o3_0);
                o3_1 = _mm256_fmadd_ps(w3, v1, o3_1);
            }

            _mm256_storeu_ps(out0.add(d), o0_0);
            _mm256_storeu_ps(out0.add(d + 8), o0_1);
            _mm256_storeu_ps(out1.add(d), o1_0);
            _mm256_storeu_ps(out1.add(d + 8), o1_1);
            _mm256_storeu_ps(out2.add(d), o2_0);
            _mm256_storeu_ps(out2.add(d + 8), o2_1);
            _mm256_storeu_ps(out3.add(d), o3_0);
            _mm256_storeu_ps(out3.add(d + 8), o3_1);
            d += 16;
        }

        i += 4;
    }

    // Remainder tail (0..3 queries)
    while i < seq_len {
        let q_row = qp.add(i * d_model + h_off);
        let up = u4[0].as_mut_ptr();
        let rp = r4[0].as_mut_ptr();
        let mut d = 0usize;
        while d < HEAD_DIM {
            let qv = _mm256_loadu_ps(q_row.add(d));
            _mm256_storeu_ps(up.add(d), _mm256_add_ps(qv, _mm256_loadu_ps(bup.add(d))));
            _mm256_storeu_ps(rp.add(d), _mm256_add_ps(qv, _mm256_loadu_ps(bvp.add(d))));
            d += 8;
        }

        for j in 0..valid_j {
            let k_row = kp.add(j * HEAD_DIM);
            let m = (seq_len - 1) + j - i;
            let p_row = pp.add(m * HEAD_DIM);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut b0 = _mm256_setzero_ps();
            let mut b1 = _mm256_setzero_ps();
            let mut idx = 0usize;
            while idx < HEAD_DIM {
                a0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(up.add(idx)),
                    _mm256_loadu_ps(k_row.add(idx)),
                    a0,
                );
                a1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(up.add(idx + 8)),
                    _mm256_loadu_ps(k_row.add(idx + 8)),
                    a1,
                );
                b0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(rp.add(idx)),
                    _mm256_loadu_ps(p_row.add(idx)),
                    b0,
                );
                b1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(rp.add(idx + 8)),
                    _mm256_loadu_ps(p_row.add(idx + 8)),
                    b1,
                );
                idx += 16;
            }
            *sp0.add(j) = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(b0, b1)));
        }

        scale_softmax_inplace_avx2(sp0, valid_j, scale);

        let out_ptr = concat_ptr.add(i * d_model + h_off);
        let mut d = 0usize;
        while d < HEAD_DIM {
            let mut o0 = _mm256_setzero_ps();
            let mut o1 = _mm256_setzero_ps();
            let mut o2 = _mm256_setzero_ps();
            let mut o3 = _mm256_setzero_ps();
            for j in 0..valid_j {
                let w = *sp0.add(j);
                if w == 0.0 {
                    continue;
                }
                let wv = _mm256_set1_ps(w);
                let v_row = vp.add(j * HEAD_DIM + d);
                o0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(v_row), o0);
                o1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(v_row.add(8)), o1);
                o2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(v_row.add(16)), o2);
                o3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(v_row.add(24)), o3);
            }
            _mm256_storeu_ps(out_ptr.add(d), o0);
            _mm256_storeu_ps(out_ptr.add(d + 8), o1);
            _mm256_storeu_ps(out_ptr.add(d + 16), o2);
            _mm256_storeu_ps(out_ptr.add(d + 24), o3);
            d += 32;
        }

        i += 1;
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn glu_row_avx2(a: &[f32], b: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;

    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();

    let n = dst.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let av = _mm256_loadu_ps(ap.add(i));
        let bv = _mm256_loadu_ps(bp.add(i));
        let exp_nb = exp_f32x8_avx2(_mm256_sub_ps(zero, bv));
        let out = _mm256_div_ps(av, _mm256_add_ps(one, exp_nb));
        _mm256_storeu_ps(dp.add(i), out);
        i += 8;
    }
    while i < n {
        *dp.add(i) = (*ap.add(i)) * sigmoid(*bp.add(i));
        i += 1;
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn mul_add_slice_avx2(dst: &mut [f32], src: &[f32], w: &[f32]) {
    use std::arch::x86_64::*;

    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let wp = w.as_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        _mm256_storeu_ps(
            dp.add(i),
            _mm256_fmadd_ps(
                _mm256_loadu_ps(sp.add(i)),
                _mm256_loadu_ps(wp.add(i)),
                _mm256_loadu_ps(dp.add(i)),
            ),
        );
        _mm256_storeu_ps(
            dp.add(i + 8),
            _mm256_fmadd_ps(
                _mm256_loadu_ps(sp.add(i + 8)),
                _mm256_loadu_ps(wp.add(i + 8)),
                _mm256_loadu_ps(dp.add(i + 8)),
            ),
        );
        _mm256_storeu_ps(
            dp.add(i + 16),
            _mm256_fmadd_ps(
                _mm256_loadu_ps(sp.add(i + 16)),
                _mm256_loadu_ps(wp.add(i + 16)),
                _mm256_loadu_ps(dp.add(i + 16)),
            ),
        );
        _mm256_storeu_ps(
            dp.add(i + 24),
            _mm256_fmadd_ps(
                _mm256_loadu_ps(sp.add(i + 24)),
                _mm256_loadu_ps(wp.add(i + 24)),
                _mm256_loadu_ps(dp.add(i + 24)),
            ),
        );
        i += 32;
    }
    while i + 8 <= n {
        _mm256_storeu_ps(
            dp.add(i),
            _mm256_fmadd_ps(
                _mm256_loadu_ps(sp.add(i)),
                _mm256_loadu_ps(wp.add(i)),
                _mm256_loadu_ps(dp.add(i)),
            ),
        );
        i += 8;
    }
    while i < n {
        *dp.add(i) += (*sp.add(i)) * (*wp.add(i));
        i += 1;
    }
}

#[inline]
fn axpy_slice(dst: &mut [f32], src: &[f32], w: f32) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 + FMA checked above.
        unsafe { axpy_slice_avx2(dst, src, w) };
        return;
    }
    for (o, &i_val) in dst.iter_mut().zip(src.iter()) {
        *o += i_val * w;
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn axpy_slice_avx2(dst: &mut [f32], src: &[f32], w: f32) {
    use std::arch::x86_64::*;

    let n = dst.len().min(src.len());
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let wv = _mm256_set1_ps(w);
    let mut i = 0usize;
    while i + 32 <= n {
        _mm256_storeu_ps(
            dp.add(i),
            _mm256_fmadd_ps(wv, _mm256_loadu_ps(sp.add(i)), _mm256_loadu_ps(dp.add(i))),
        );
        _mm256_storeu_ps(
            dp.add(i + 8),
            _mm256_fmadd_ps(
                wv,
                _mm256_loadu_ps(sp.add(i + 8)),
                _mm256_loadu_ps(dp.add(i + 8)),
            ),
        );
        _mm256_storeu_ps(
            dp.add(i + 16),
            _mm256_fmadd_ps(
                wv,
                _mm256_loadu_ps(sp.add(i + 16)),
                _mm256_loadu_ps(dp.add(i + 16)),
            ),
        );
        _mm256_storeu_ps(
            dp.add(i + 24),
            _mm256_fmadd_ps(
                wv,
                _mm256_loadu_ps(sp.add(i + 24)),
                _mm256_loadu_ps(dp.add(i + 24)),
            ),
        );
        i += 32;
    }
    while i + 8 <= n {
        _mm256_storeu_ps(
            dp.add(i),
            _mm256_fmadd_ps(wv, _mm256_loadu_ps(sp.add(i)), _mm256_loadu_ps(dp.add(i))),
        );
        i += 8;
    }
    while i < n {
        *dp.add(i) += (*sp.add(i)) * w;
        i += 1;
    }
}

/// Parallel + AVX2 fast SiLU (`x / (1 + exp(-x))`) using shared `exp_f32x8_avx2`.
fn silu_in_place_par(data: &mut [f32]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let use_avx2 =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");

    data.par_chunks_mut(8192).for_each(|chunk| {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if use_avx2 {
            // SAFETY: AVX2 + FMA checked above.
            unsafe { silu_slice_avx2(chunk) };
            return;
        }
        for v in chunk.iter_mut() {
            *v = silu(*v);
        }
    });
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn silu_slice_avx2(data: &mut [f32]) {
    use std::arch::x86_64::*;

    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();

    let n = data.len();
    let ptr = data.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(ptr.add(i));
        let exp_nx = exp_f32x8_avx2(_mm256_sub_ps(zero, x));
        let out = _mm256_div_ps(x, _mm256_add_ps(one, exp_nx));
        _mm256_storeu_ps(ptr.add(i), out);
        i += 8;
    }
    while i < n {
        let v = *ptr.add(i);
        *ptr.add(i) = silu(v);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Literal PyTorch `F.pad(bd, (1, 0)) -> view(2T, T) -> [1:, :] -> view(T, 2T-1) -> [:, :T]`
    fn literal_rel_shift(bd_raw: &[f32], t: usize) -> Vec<f32> {
        let cols = 2 * t - 1;
        let pad_cols = 2 * t;
        let mut padded = vec![0.0_f32; t * pad_cols];
        for i in 0..t {
            for m in 0..cols {
                padded[i * pad_cols + (m + 1)] = bd_raw[i * cols + m];
            }
        }
        // Reshape to (2T, T), drop row 0 -> starts at flat offset T, then reshape to (T, 2T - 1)
        let dropped = &padded[t..];
        let mut out = vec![0.0_f32; t * t];
        for i in 0..t {
            for j in 0..t {
                out[i * t + j] = dropped[i * cols + j];
            }
        }
        out
    }

    #[test]
    fn test_rel_shift_index_matches_pad_reshape_slice() {
        for t in [1usize, 2, 3, 5, 17] {
            let cols = 2 * t - 1;
            let bd_raw: Vec<f32> = (0..t * cols).map(|v| (v as f32) * 0.25 - 3.0).collect();
            let expected = literal_rel_shift(&bd_raw, t);
            for i in 0..t {
                for j in 0..t {
                    let m = (t - 1) + j - i;
                    let actual = bd_raw[i * cols + m];
                    assert_eq!(
                        actual,
                        expected[i * t + j],
                        "mismatch at t={t}, i={i}, j={j}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_sinusoidal_positions_center_and_symmetry() {
        let n = 5;
        let d = 16;
        let pe = sinusoidal_positions(n, d);
        assert_eq!(pe.len(), (2 * n - 1) * d);

        let center = n - 1;
        for i in 0..(d / 2) {
            assert!(pe[center * d + 2 * i].abs() < 1e-6);
            assert!((pe[center * d + 2 * i + 1] - 1.0).abs() < 1e-6);
        }

        for offset in 1..n {
            let pos = center - offset;
            let neg = center + offset;
            for i in 0..(d / 2) {
                assert!((pe[pos * d + 2 * i] + pe[neg * d + 2 * i]).abs() < 1e-5);
                assert!((pe[pos * d + 2 * i + 1] - pe[neg * d + 2 * i + 1]).abs() < 1e-5);
            }
        }

        // Verify slicing a larger precomputed table matches direct generation exactly.
        let full = sinusoidal_positions(16, d);
        let start = (16 - n) * d;
        let end = (16 + n - 1) * d;
        assert_eq!(&full[start..end], &pe[..]);
    }

    #[test]
    fn test_conv2d_stride2_pad1_and_depthwise() {
        // 1x1x4x4 input with 1-channel 3x3 all-ones kernel, stride=2, pad=1
        let input = vec![1.0_f32; 16];
        let layer = Conv2dLayer {
            weight: vec![1.0_f32; 9],
            bias: Some(vec![0.5]),
            c_out: 1,
            c_in_per_group: 1,
            kh: 3,
            kw: 3,
            stride: 2,
            padding: 1,
            groups: 1,
            relu: true,
        };
        let (out, h_out, w_out) = conv2d(&input, 1, 4, 4, &layer).unwrap();
        assert_eq!((h_out, w_out), (2, 2));
        // (0,0) sees 2x2=4; (0,2) sees 2x3=6; (2,0) sees 3x2=6; (2,2) sees 3x3=9; +0.5 bias
        assert_eq!(out, vec![4.5, 6.5, 6.5, 9.5]);

        // Larger 1x1x10x40 input with c_out=4 to exercise the fused 4-oc AVX2 conv.0 path.
        let h_in = 10usize;
        let w_in = 40usize;
        let big_in: Vec<f32> = (0..h_in * w_in)
            .map(|i| ((i as f32) * 0.17).sin() * 2.0 - 0.3)
            .collect();
        let w_big: Vec<f32> = (0..36).map(|i| ((i as f32) * 0.37).cos() * 0.5).collect();
        let b_big = vec![0.25, -0.1, 0.05, 0.4];
        let layer_big = Conv2dLayer {
            weight: w_big.clone(),
            bias: Some(b_big.clone()),
            c_out: 4,
            c_in_per_group: 1,
            kh: 3,
            kw: 3,
            stride: 2,
            padding: 1,
            groups: 1,
            relu: true,
        };
        let (actual, ho, wo) = conv2d(&big_in, 1, h_in, w_in, &layer_big).unwrap();
        assert_eq!((ho, wo), (5, 20));
        for oc in 0..4 {
            for oh in 0..ho {
                for ow in 0..wo {
                    let mut sum = b_big[oc];
                    for ki in 0..3 {
                        let ih = (oh * 2) as isize - 1 + ki as isize;
                        if ih < 0 || ih >= h_in as isize {
                            continue;
                        }
                        for kj in 0..3 {
                            let iw = (ow * 2) as isize - 1 + kj as isize;
                            if iw < 0 || iw >= w_in as isize {
                                continue;
                            }
                            sum += big_in[ih as usize * w_in + iw as usize]
                                * w_big[oc * 9 + ki * 3 + kj];
                        }
                    }
                    let expected = sum.max(0.0);
                    let got = actual[oc * ho * wo + oh * wo + ow];
                    assert!(
                        (got - expected).abs() < 1e-5,
                        "conv2d mismatch at oc={oc} ({oh},{ow}): {got} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_layer_norm_matches_scalar_reference() {
        let seq_len = 5;
        let d_model = 1024;
        let x: Vec<f32> = (0..seq_len * d_model)
            .map(|i| ((i as f32) * 0.031).sin() * 3.5 + ((i as f32) * 0.007).cos())
            .collect();
        let ln = LayerNormWeights {
            weight: (0..d_model).map(|i| 0.5 + (i as f32) * 0.001).collect(),
            bias: (0..d_model).map(|i| -0.25 + (i as f32) * 0.0005).collect(),
        };

        let mut actual = vec![0.0_f32; seq_len * d_model];
        layer_norm(&x, seq_len, d_model, &ln, &mut actual);

        let mut expected = vec![0.0_f32; seq_len * d_model];
        for t in 0..seq_len {
            layer_norm_row_scalar(
                &x[t * d_model..(t + 1) * d_model],
                &ln.weight,
                &ln.bias,
                &mut expected[t * d_model..(t + 1) * d_model],
            );
        }

        let max_diff = actual
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-5, "layer_norm max diff {max_diff} >= 1e-5");
    }

    #[test]
    fn test_folded_batch_norm_matches_unfolded_depthwise_conv() {
        let seq_len = 12;
        let d_model = 64;
        let kernel_size = 9;
        let pad = kernel_size / 2;

        let glu: Vec<f32> = (0..seq_len * d_model)
            .map(|i| ((i as f32) * 0.11).sin() * 1.7)
            .collect();
        let dw_raw: Vec<f32> = (0..d_model * kernel_size)
            .map(|i| ((i as f32) * 0.23).cos() * 0.4)
            .collect();
        let dw_bias: Vec<f32> = (0..d_model).map(|i| (i as f32) * 0.01 - 0.3).collect();
        let bn_weight: Vec<f32> = (0..d_model).map(|i| 0.8 + (i as f32) * 0.005).collect();
        let bn_bias: Vec<f32> = (0..d_model).map(|i| -0.1 + (i as f32) * 0.002).collect();
        let bn_mean: Vec<f32> = (0..d_model)
            .map(|i| ((i as f32) * 0.3).sin() * 0.5)
            .collect();
        let bn_var: Vec<f32> = (0..d_model).map(|i| 0.2 + (i as f32) * 0.03).collect();

        let (dw_kd_folded, fused_bias) = fold_depthwise_bn(
            &dw_raw,
            Some(&dw_bias),
            kernel_size,
            d_model,
            &bn_weight,
            &bn_bias,
            &bn_mean,
            &bn_var,
        );

        let mut max_diff = 0.0_f32;
        for t in 0..seq_len {
            for c in 0..d_model {
                // Unfolded reference: conv -> BN -> SiLU
                let mut conv_val = dw_bias[c];
                for ki in 0..kernel_size {
                    let ti = t as isize + ki as isize - pad as isize;
                    if ti >= 0 && ti < seq_len as isize {
                        conv_val += glu[ti as usize * d_model + c] * dw_raw[c * kernel_size + ki];
                    }
                }
                let bn_scale = bn_weight[c] / (bn_var[c] + BATCH_NORM_EPS).sqrt();
                let bn_shift = bn_bias[c] - bn_mean[c] * bn_scale;
                let ref_val = silu(conv_val * bn_scale + bn_shift);

                // Folded path: fused_bias + sum(glu * dw_kd_folded) -> SiLU
                let mut folded_val = fused_bias[c];
                for ki in 0..kernel_size {
                    let ti = t as isize + ki as isize - pad as isize;
                    if ti >= 0 && ti < seq_len as isize {
                        folded_val +=
                            glu[ti as usize * d_model + c] * dw_kd_folded[ki * d_model + c];
                    }
                }
                let act_val = silu(folded_val);

                max_diff = max_diff.max((ref_val - act_val).abs());
            }
        }
        assert!(max_diff < 1e-5, "folded BN max diff {max_diff} >= 1e-5");
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[test]
    fn test_attn_head_4q_avx2_matches_scalar_reference() {
        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            return;
        }
        let d_model = D_MODEL;
        let scale = (HEAD_DIM as f32).powf(-0.5);
        for (seq_len, valid_j) in [(1, 1), (3, 2), (4, 4), (7, 5), (19, 17)] {
            let pos_len = 2 * seq_len - 1;
            let q: Vec<f32> = (0..seq_len * d_model)
                .map(|i| ((i as f32) * 0.017).sin() * 0.5)
                .collect();
            let k_h: Vec<f32> = (0..seq_len * HEAD_DIM)
                .map(|i| ((i as f32) * 0.023).cos() * 0.5)
                .collect();
            let v_h: Vec<f32> = (0..seq_len * HEAD_DIM)
                .map(|i| ((i as f32) * 0.013).sin() * 0.8)
                .collect();
            let p_h: Vec<f32> = (0..pos_len * HEAD_DIM)
                .map(|i| ((i as f32) * 0.019).cos() * 0.3)
                .collect();
            let bias_u: Vec<f32> = (0..HEAD_DIM).map(|i| (i as f32) * 0.002 - 0.1).collect();
            let bias_v: Vec<f32> = (0..HEAD_DIM).map(|i| 0.1 - (i as f32) * 0.002).collect();

            let h_off = HEAD_DIM; // test non-zero head offset
            let mut concat_avx2 = vec![0.0_f32; seq_len * d_model];
            let mut scores_4 = vec![0.0_f32; 4 * seq_len];

            // SAFETY: AVX2 + FMA checked above.
            unsafe {
                run_attn_head_avx2(
                    &q,
                    &k_h,
                    &v_h,
                    &p_h,
                    &bias_u,
                    &bias_v,
                    seq_len,
                    valid_j,
                    d_model,
                    h_off,
                    scale,
                    &mut scores_4,
                    concat_avx2.as_mut_ptr(),
                );
            }

            // Scalar reference
            let mut max_diff = 0.0_f32;
            for i in 0..seq_len {
                let mut scores = vec![0.0_f32; valid_j];
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..valid_j {
                    let m = (seq_len - 1) + j - i;
                    let mut acc = 0.0_f32;
                    for d in 0..HEAD_DIM {
                        let qv = q[i * d_model + h_off + d];
                        acc += (qv + bias_u[d]) * k_h[j * HEAD_DIM + d]
                            + (qv + bias_v[d]) * p_h[m * HEAD_DIM + d];
                    }
                    scores[j] = acc * scale;
                    max_s = max_s.max(scores[j]);
                }
                let mut exp_sum = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    exp_sum += *s;
                }
                for d in 0..HEAD_DIM {
                    let mut ref_out = 0.0_f32;
                    for j in 0..valid_j {
                        ref_out += (scores[j] / exp_sum) * v_h[j * HEAD_DIM + d];
                    }
                    let got = concat_avx2[i * d_model + h_off + d];
                    max_diff = max_diff.max((ref_out - got).abs());
                }
            }
            assert!(
                max_diff < 1e-5,
                "4q AVX2 attention mismatch for seq={seq_len}, valid_j={valid_j}: {max_diff}"
            );
        }
    }

    #[test]
    fn conv2d_1x1_tiled_and_3x3_s2_match_scalar_reference() {
        // 1) 1x1 pointwise: c_out=32 (16-oc tiled), c_in=67 (crosses IC_TILE=32 + tail),
        //    hw=15*20=300 (crosses POS_TILE=128 + 16/8/scalar tails).
        let (c_in, c_out, h, w) = (67, 32, 15, 20);
        let hw = h * w;
        let input: Vec<f32> = (0..c_in * hw)
            .map(|i| (((i * 29 + 7) % 89) as f32 - 44.0) * 0.02)
            .collect();
        let weight: Vec<f32> = (0..c_out * c_in)
            .map(|i| (((i * 41 + 3) % 73) as f32 - 36.0) * 0.02)
            .collect();
        let bias: Vec<f32> = (0..c_out).map(|i| (i as f32 - 10.0) * 0.01).collect();
        let layer_1x1 = Conv2dLayer {
            weight: weight.clone(),
            bias: Some(bias.clone()),
            c_out,
            c_in_per_group: c_in,
            kh: 1,
            kw: 1,
            stride: 1,
            padding: 0,
            groups: 1,
            relu: true,
        };
        let mut out_1x1 = Vec::new();
        let (ho, wo) = conv2d_into(&input, c_in, h, w, &layer_1x1, &mut out_1x1).unwrap();
        assert_eq!((ho, wo), (h, w));
        for oc in 0..c_out {
            for pos in 0..hw {
                let mut ref_v = bias[oc];
                for ic in 0..c_in {
                    ref_v += input[ic * hw + pos] * weight[oc * c_in + ic];
                }
                ref_v = ref_v.max(0.0);
                let got = out_1x1[oc * hw + pos];
                assert!(
                    (got - ref_v).abs() < 1e-4,
                    "1x1 tiled mismatch oc={oc} pos={pos}: got={got} ref={ref_v}"
                );
            }
        }

        // 2) 3x3 stride-2 pad-1 depthwise: c=8, h_in=17, w_in=40 (covers 8-wide, 4-wide, scalar tail, borders)
        let (c_dw, h_in, w_in) = (8, 17, 40);
        let in_dw: Vec<f32> = (0..c_dw * h_in * w_in)
            .map(|i| (((i * 17 + 11) % 61) as f32 - 30.0) * 0.03)
            .collect();
        let w_dw: Vec<f32> = (0..c_dw * 9)
            .map(|i| (((i * 23 + 5) % 47) as f32 - 23.0) * 0.04)
            .collect();
        let b_dw: Vec<f32> = (0..c_dw).map(|i| (i as f32 - 3.0) * 0.05).collect();
        let layer_dw = Conv2dLayer {
            weight: w_dw.clone(),
            bias: Some(b_dw.clone()),
            c_out: c_dw,
            c_in_per_group: 1,
            kh: 3,
            kw: 3,
            stride: 2,
            padding: 1,
            groups: c_dw,
            relu: true,
        };
        let mut out_dw = Vec::new();
        let (h_out, w_out) = conv2d_into(&in_dw, c_dw, h_in, w_in, &layer_dw, &mut out_dw).unwrap();
        for oc in 0..c_dw {
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let mut acc = b_dw[oc];
                    for ki in 0..3 {
                        let ih = (oh * 2 + ki) as isize - 1;
                        if ih < 0 || ih >= h_in as isize {
                            continue;
                        }
                        for kj in 0..3 {
                            let iw = (ow * 2 + kj) as isize - 1;
                            if iw < 0 || iw >= w_in as isize {
                                continue;
                            }
                            acc += in_dw[oc * h_in * w_in + (ih as usize) * w_in + (iw as usize)]
                                * w_dw[oc * 9 + ki * 3 + kj];
                        }
                    }
                    let ref_v = acc.max(0.0);
                    let got = out_dw[oc * h_out * w_out + oh * w_out + ow];
                    assert!(
                        (got - ref_v).abs() < 1e-4,
                        "3x3 s2 dw mismatch oc={oc} ({oh},{ow}): got={got} ref={ref_v}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_streaming_masks_offset_and_boundaries() {
        let empty = streaming_masks(0, 70, 2, 8, 0);
        assert_eq!(empty.n_frames, 0);
        assert!(empty.attn_blocked.is_empty());
        assert!(empty.visible_start.is_empty());
        assert!(empty.visible_end.is_empty());

        // offset = 0, left = 2, chunk = 2, right = 1, n_frames = 6
        let m0 = streaming_masks(6, 2, 2, 1, 0);
        assert_eq!(m0.visible_start, vec![0, 0, 0, 0, 2, 2]);
        assert_eq!(m0.visible_end, vec![2, 2, 4, 4, 6, 6]);
        for i in 0..6 {
            for j in 0..6 {
                let expected = j < m0.visible_start[i] || j > m0.visible_end[i];
                assert_eq!(m0.attn_blocked[i * 6 + j], expected, "m0 ({i},{j})");
            }
        }

        // Non-zero offset (offset = 1), left = 1, chunk = 3, right = 1, n_frames = 7
        // i=0: t=-1, div_euclid(-1, 3)=-1, cs=-3+1=-2 -> start=0, end=1
        // i=1..=3: cs=1 -> start=0, end=4
        // i=4..=6: cs=4 -> start=3, end=7
        let m1 = streaming_masks(7, 1, 3, 1, 1);
        assert_eq!(m1.visible_start, vec![0, 0, 0, 0, 3, 3, 3]);
        assert_eq!(m1.visible_end, vec![1, 4, 4, 4, 7, 7, 7]);
        for i in 0..7 {
            assert!(m1.visible_end[i] >= i);
            for j in 0..7 {
                let expected = j < m1.visible_start[i] || j > m1.visible_end[i];
                assert_eq!(m1.attn_blocked[i * 7 + j], expected, "m1 ({i},{j})");
            }
        }

        // offset wraps modulo chunk
        assert_eq!(streaming_masks(7, 1, 3, 1, 4), m1);
        assert_eq!(streaming_masks(7, 1, 3, 1, 7), m1);
    }

    #[test]
    fn test_depthwise_conv_future_leak_correction_matches_masked_conv() {
        let seq_len = 12;
        let d_model = 16;
        let kernel_size = 9;
        let pad = kernel_size / 2;

        let glu: Vec<f32> = (0..seq_len * d_model)
            .map(|i| ((i as f32) * 0.13).sin() * 1.9 + 0.1)
            .collect();
        let dw_raw: Vec<f32> = (0..d_model * kernel_size)
            .map(|i| ((i as f32) * 0.27).cos() * 0.45)
            .collect();
        let dw_bias: Vec<f32> = (0..d_model).map(|i| (i as f32) * 0.02 - 0.2).collect();
        let bn_weight: Vec<f32> = (0..d_model).map(|i| 0.7 + (i as f32) * 0.03).collect();
        let bn_bias: Vec<f32> = (0..d_model).map(|i| -0.15 + (i as f32) * 0.02).collect();
        let bn_mean: Vec<f32> = (0..d_model)
            .map(|i| ((i as f32) * 0.4).sin() * 0.3)
            .collect();
        let bn_var: Vec<f32> = (0..d_model).map(|i| 0.25 + (i as f32) * 0.05).collect();

        let (dw_kd, fused_bias) = fold_depthwise_bn(
            &dw_raw,
            Some(&dw_bias),
            kernel_size,
            d_model,
            &bn_weight,
            &bn_bias,
            &bn_mean,
            &bn_var,
        );

        let masks = streaming_masks(seq_len, 4, 2, 1, 0);
        let mut actual = vec![0.0_f32; seq_len * d_model];
        depthwise_conv_1d_folded(
            &glu,
            &dw_kd,
            &fused_bias,
            seq_len,
            d_model,
            kernel_size,
            Some(&masks.visible_end),
            &mut actual,
        );

        let mut offline = vec![0.0_f32; seq_len * d_model];
        depthwise_conv_1d_folded(
            &glu,
            &dw_kd,
            &fused_bias,
            seq_len,
            d_model,
            kernel_size,
            None,
            &mut offline,
        );

        let mut max_diff_unfolded = 0.0_f32;
        let mut max_diff_subtract = 0.0_f32;
        let mut max_diff_vs_offline = 0.0_f32;
        for t in 0..seq_len {
            let ve = masks.visible_end[t];
            for c in 0..d_model {
                // Reference 1: naive unfolded masked conv -> BN -> SiLU
                let mut conv_masked = dw_bias[c];
                for ki in 0..kernel_size {
                    let ti = t as isize + ki as isize - pad as isize;
                    if ti >= 0 && ti < seq_len as isize && ti <= ve as isize {
                        conv_masked +=
                            glu[ti as usize * d_model + c] * dw_raw[c * kernel_size + ki];
                    }
                }
                let bn_scale = bn_weight[c] / (bn_var[c] + BATCH_NORM_EPS).sqrt();
                let bn_shift = bn_bias[c] - bn_mean[c] * bn_scale;
                let ref_unfolded = silu(conv_masked * bn_scale + bn_shift);

                // Reference 2: full folded conv minus leaked future taps o in 1..=4
                let mut full_folded = fused_bias[c];
                for ki in 0..kernel_size {
                    let ti = t as isize + ki as isize - pad as isize;
                    if ti >= 0 && ti < seq_len as isize {
                        full_folded += glu[ti as usize * d_model + c] * dw_kd[ki * d_model + c];
                    }
                }
                for o in 1..=pad {
                    if t + o > ve && t + o < seq_len {
                        full_folded -= glu[(t + o) * d_model + c] * dw_kd[(pad + o) * d_model + c];
                    }
                }
                let ref_subtract = silu(full_folded);

                let got = actual[t * d_model + c];
                max_diff_unfolded = max_diff_unfolded.max((got - ref_unfolded).abs());
                max_diff_subtract = max_diff_subtract.max((got - ref_subtract).abs());
                max_diff_vs_offline =
                    max_diff_vs_offline.max((got - offline[t * d_model + c]).abs());
            }
        }
        assert!(
            max_diff_unfolded < 1e-5,
            "unfolded masked conv max diff {max_diff_unfolded}"
        );
        assert!(
            max_diff_subtract < 1e-5,
            "future-leak subtract max diff {max_diff_subtract}"
        );
        assert!(
            max_diff_vs_offline > 1e-2,
            "expected streaming mask to alter frames with blocked future taps"
        );
    }

    #[test]
    fn test_apply_film_matches_reference_formula() {
        let t = 3;
        let d_model = 4;
        let out_dim = 2 * d_model;
        let raw_vp: Vec<f32> = (0..SPEAKER_EMBED_DIM)
            .map(|i| ((i as f32) * 0.07).sin())
            .collect();
        let vp = SpeakerVoiceprint::from_slice(&raw_vp).unwrap();
        let weight: Vec<f32> = (0..out_dim * SPEAKER_EMBED_DIM)
            .map(|i| ((i as f32) * 0.11).cos() * 0.05)
            .collect();
        let bias: Vec<f32> = (0..out_dim).map(|r| (r as f32) * 0.1 - 0.3).collect();

        let orig_x: Vec<f32> = (0..t * d_model)
            .map(|i| ((i as f32) * 0.31).sin() * 2.0)
            .collect();
        let mut x = orig_x.clone();
        apply_film_with_params(&mut x, t, d_model, &weight, &bias, &vp).unwrap();

        let emb = vp.as_slice();
        let mut gb = vec![0.0_f32; out_dim];
        for (r, dst) in gb.iter_mut().enumerate() {
            let row = &weight[r * SPEAKER_EMBED_DIM..(r + 1) * SPEAKER_EMBED_DIM];
            let mut acc = bias[r];
            for (&w, &e) in row.iter().zip(emb.iter()) {
                acc += w * e;
            }
            *dst = acc;
        }
        for frame in 0..t {
            for d in 0..d_model {
                let v = orig_x[frame * d_model + d];
                let expected = v + v * gb[d] + gb[d_model + d];
                let got = x[frame * d_model + d];
                assert!(
                    (got - expected).abs() < 1e-5,
                    "FiLM mismatch at ({frame},{d}): got={got} expected={expected}"
                );
            }
        }
    }
}
