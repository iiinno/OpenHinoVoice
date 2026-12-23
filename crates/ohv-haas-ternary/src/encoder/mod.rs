//! Pure-Rust 8x Conv2d Pre-Encoder and 24-layer FastConformer Encoder
//! matching `StudioYebisu-ship-it/Haas-ja-v1.0-Ternary` and `Haas-ja-v1.5-Ternary-4bit` (`haas.py`).

mod conditioning;
mod conformer;
mod conv2d;
mod simd_kernels;
#[cfg(test)]
mod tests;

pub use conditioning::{
    streaming_masks, SpeakerVoiceprint, StreamConfig, StreamingMasks, SPEAKER_EMBED_DIM,
};

use rayon::prelude::*;

use crate::weights::{HaasWeights, LinearWeight, TernaryLutPanel};
use crate::{HaasError, D_MODEL, ENCODER_LAYERS, HEAD_DIM, NUM_HEADS};
use conditioning::apply_film_with_params;
use conformer::{layer_norm, run_conv_module, run_ffn, run_rel_pos_attn};
use conv2d::conv2d_into;

const LAYER_NORM_EPS: f32 = 1e-5;
const BATCH_NORM_EPS: f32 = 1e-5;
const PRE_ENCODE_CONV_INDICES: [usize; 5] = [0, 2, 3, 5, 6];
/// Precomputed relative sinusoidal positional embedding capacity (covers up to ~41s @ 80ms/frame).
const MAX_POS_SEQ: usize = 512;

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
