//! Pure-Rust 8x Conv2d Pre-Encoder and 24-layer FastConformer Encoder
//! matching `StudioYebisu-ship-it/Haas-ja-v1.0-Ternary/haas.py`.

use rayon::prelude::*;

use crate::weights::{HaasWeights, LinearWeight, TernaryLutPanel};
use crate::{HaasError, D_MODEL, ENCODER_LAYERS, HEAD_DIM, NUM_HEADS};

const LAYER_NORM_EPS: f32 = 1e-5;
const BATCH_NORM_EPS: f32 = 1e-5;
const MASK_NEG_INF: f32 = -1e9;
const PRE_ENCODE_CONV_INDICES: [usize; 5] = [0, 2, 3, 5, 6];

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
    depthwise_weight_kd: Vec<f32>, // transposed [kernel_size, d_model] for contiguous SIMD
    depthwise_bias: Option<Vec<f32>>,
    kernel_size: usize,
    bn_scale: Vec<f32>, // bn_weight / sqrt(running_var + eps)
    bn_shift: Vec<f32>, // bn_bias - bn_mean * bn_scale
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
    layers: Vec<FastConformerLayer>,
    joint_enc: LinearWeight,
    joint_enc_bias: Option<Vec<f32>>,
    d_model: usize,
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
            let mut depthwise_weight_kd = vec![0.0_f32; kernel_size * d_model];
            for c in 0..d_model {
                for ki in 0..kernel_size {
                    depthwise_weight_kd[ki * d_model + c] =
                        depthwise_weight_raw[c * kernel_size + ki];
                }
            }
            let depthwise_bias = weights.get_f32_opt(&format!("{cm}.depthwise_conv.bias"));

            let bn_weight = weights.get_f32(&format!("{cm}.batch_norm.weight"))?;
            let bn_bias = weights.get_f32(&format!("{cm}.batch_norm.bias"))?;
            let bn_mean = weights.get_f32(&format!("{cm}.batch_norm.running_mean"))?;
            let bn_var = weights.get_f32(&format!("{cm}.batch_norm.running_var"))?;
            let mut bn_scale = Vec::with_capacity(d_model);
            let mut bn_shift = Vec::with_capacity(d_model);
            for c in 0..d_model {
                let s = bn_weight[c] / (bn_var[c] + BATCH_NORM_EPS).sqrt();
                bn_scale.push(s);
                bn_shift.push(bn_bias[c] - bn_mean[c] * s);
            }

            let conv = ConvModule {
                norm: conv_norm,
                pointwise_conv1: load_pointwise_linear(
                    weights,
                    &format!("{cm}.pointwise_conv1.weight"),
                )?,
                pw1_bias: weights.get_f32_opt(&format!("{cm}.pointwise_conv1.bias")),
                depthwise_weight_kd,
                depthwise_bias,
                kernel_size,
                bn_scale,
                bn_shift,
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

        let joint_enc = weights.get_linear("joint.enc.weight")?;
        let joint_enc_bias = weights.get_f32_opt("joint.enc.bias");

        Ok(Self {
            pre_encode,
            layers,
            joint_enc,
            joint_enc_bias,
            d_model,
        })
    }

    pub fn joint_dim(&self) -> usize {
        self.joint_enc.rows()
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
        let (mut x, seq_len) = self.run_pre_encode(mel, n_mels, t_padded)?;
        let pre_ms = t0.elapsed().as_secs_f64() * 1e3;
        if seq_len == 0 {
            return Ok((Vec::new(), 0));
        }

        let out_len = valid_len.div_ceil(8).min(seq_len);
        if out_len == 0 {
            return Ok((Vec::new(), 0));
        }

        // 2. Sinusoidal relative positional encoding: [2 * seq_len - 1, d_model]
        let pos_emb = sinusoidal_positions(seq_len, self.d_model);
        let pos_len = 2 * seq_len - 1;
        let pos_panel = if pos_len >= 2
            && self.d_model % 32 == 0
            && self.layers.first().is_some_and(|l| l.attn.linear_pos.supports_lut_panel())
        {
            Some(TernaryLutPanel::from_f32(&pos_emb, pos_len, self.d_model))
        } else {
            None
        };

        // Reusable scratch buffers across all 24 layers to eliminate inner-loop mmap/munmap overhead
        let ffn_dim = self
            .layers
            .first()
            .map_or(self.d_model * 4, |l| l.ff1.linear1.rows());
        let mut norm_buf = vec![0.0_f32; seq_len * self.d_model];
        let mut ffn_hidden_buf = vec![0.0_f32; seq_len * ffn_dim];
        let mut proj_out_buf = vec![0.0_f32; seq_len * self.d_model];
        let mut q_buf = vec![0.0_f32; seq_len * self.d_model];
        let mut k_buf = vec![0.0_f32; seq_len * self.d_model];
        let mut v_buf = vec![0.0_f32; seq_len * self.d_model];
        let mut p_buf = vec![0.0_f32; pos_len * self.d_model];
        let mut attn_heads_buf = vec![0.0_f32; NUM_HEADS * seq_len * HEAD_DIM];
        let mut attn_concat_buf = vec![0.0_f32; seq_len * self.d_model];
        let mut conv_pw1_buf = vec![0.0_f32; seq_len * 2 * self.d_model];
        let mut conv_glu_buf = vec![0.0_f32; seq_len * self.d_model];
        let mut conv_dw_buf = vec![0.0_f32; seq_len * self.d_model];

        let (mut ff_ms, mut attn_ms, mut conv_ms, mut ln_ms) = (0.0, 0.0, 0.0, 0.0);

        // 3. 24 FastConformer layers
        for layer in &self.layers {
            let s = std::time::Instant::now();
            run_ffn(
                &layer.ff1,
                &mut x,
                seq_len,
                self.d_model,
                &mut norm_buf,
                &mut ffn_hidden_buf,
                &mut proj_out_buf,
            );
            if prof { ff_ms += s.elapsed().as_secs_f64() * 1e3; }

            let s = std::time::Instant::now();
            run_rel_pos_attn(
                &layer.attn,
                &mut x,
                &pos_emb,
                pos_panel.as_ref(),
                seq_len,
                out_len,
                self.d_model,
                &mut norm_buf,
                &mut q_buf,
                &mut k_buf,
                &mut v_buf,
                &mut p_buf,
                &mut attn_heads_buf,
                &mut attn_concat_buf,
                &mut proj_out_buf,
            );
            if prof { attn_ms += s.elapsed().as_secs_f64() * 1e3; }

            let s = std::time::Instant::now();
            run_conv_module(
                &layer.conv,
                &mut x,
                seq_len,
                out_len,
                self.d_model,
                &mut norm_buf,
                &mut conv_pw1_buf,
                &mut conv_glu_buf,
                &mut conv_dw_buf,
                &mut proj_out_buf,
            );
            if prof { conv_ms += s.elapsed().as_secs_f64() * 1e3; }

            let s = std::time::Instant::now();
            run_ffn(
                &layer.ff2,
                &mut x,
                seq_len,
                self.d_model,
                &mut norm_buf,
                &mut ffn_hidden_buf,
                &mut proj_out_buf,
            );
            if prof { ff_ms += s.elapsed().as_secs_f64() * 1e3; }

            let s = std::time::Instant::now();
            layer_norm(&x, seq_len, self.d_model, &layer.norm_out, &mut norm_buf);
            std::mem::swap(&mut x, &mut norm_buf);
            if prof { ln_ms += s.elapsed().as_secs_f64() * 1e3; }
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
                "PROF seq={seq_len} pre={pre_ms:.1}ms ff={ff_ms:.1}ms attn={attn_ms:.1}ms conv={conv_ms:.1}ms ln={ln_ms:.1}ms joint_enc={je_ms:.1}ms"
            );
        }

        Ok((enc_proj, out_len))
    }

    /// Convenience wrapper accepting `crate::frontend::MelFeatures` directly.
    pub fn encode_mel_features(
        &self,
        mel: &crate::frontend::MelFeatures,
    ) -> Result<(Vec<f32>, usize), HaasError> {
        self.encode(&mel.data, mel.n_mels, mel.padded_frames, mel.valid_frames)
    }

    fn run_pre_encode(
        &self,
        mel: &[f32],
        n_mels: usize,
        t_padded: usize,
    ) -> Result<(Vec<f32>, usize), HaasError> {
        // `mel` is [t_padded, n_mels] == [C=1, H=t_padded, W=n_mels]
        let mut feat: Vec<f32> = Vec::new();
        let mut c = 1usize;
        let mut h = t_padded;
        let mut w = n_mels;

        for (idx, conv) in self.pre_encode.convs.iter().enumerate() {
            let input_slice: &[f32] = if idx == 0 { mel } else { &feat };
            let (next_feat, next_h, next_w) = conv2d(input_slice, c, h, w, conv)?;
            feat = next_feat;
            c = conv.c_out;
            h = next_h;
            w = next_w;
            if h == 0 || w == 0 {
                return Ok((Vec::new(), 0));
            }
        }

        // Transpose [C, H, W] -> [H, C * W]
        let flat_dim = c * w;
        let mut flat = vec![0.0_f32; h * flat_dim];
        for ch in 0..c {
            let ch_offset = ch * h * w;
            let dst_ch_offset = ch * w;
            for t in 0..h {
                let src_row = &feat[ch_offset + t * w..ch_offset + (t + 1) * w];
                let dst_row =
                    &mut flat[t * flat_dim + dst_ch_offset..t * flat_dim + dst_ch_offset + w];
                dst_row.copy_from_slice(src_row);
            }
        }

        let mut out = self
            .pre_encode
            .out
            .linear_batch(&flat, self.pre_encode.out_bias.as_deref(), h);

        let scale = self.pre_encode.scale;
        for v in &mut out {
            *v *= scale;
        }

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

fn conv2d(
    input: &[f32],
    c_in: usize,
    h_in: usize,
    w_in: usize,
    layer: &Conv2dLayer,
) -> Result<(Vec<f32>, usize, usize), HaasError> {
    if c_in != layer.c_in_per_group * layer.groups {
        return Err(HaasError::InvalidFormat(format!(
            "conv2d channel mismatch: c_in={c_in}, c_in_per_group={}, groups={}",
            layer.c_in_per_group, layer.groups
        )));
    }
    let pad = layer.padding;
    let stride = layer.stride;
    if h_in + 2 * pad < layer.kh || w_in + 2 * pad < layer.kw {
        return Ok((Vec::new(), 0, 0));
    }
    let h_out = (h_in + 2 * pad - layer.kh) / stride + 1;
    let w_out = (w_in + 2 * pad - layer.kw) / stride + 1;
    let out_hw = h_out * w_out;
    let in_hw = h_in * w_in;

    let mut output = vec![0.0_f32; layer.c_out * out_hw];
    let c_out_per_group = layer.c_out / layer.groups;
    let c_in_per_group = layer.c_in_per_group;
    let kh = layer.kh;
    let kw = layer.kw;
    let bias = layer.bias.as_deref();
    let relu = layer.relu;

    // Fast path for 1x1 pointwise convolutions (j = 3, 6): 4-output-channel x 16-pixel AVX2 FMA
    if kh == 1 && kw == 1 && stride == 1 && pad == 0 && layer.groups == 1 {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");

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
            return Ok((output, h_out, w_out));
        }
    }

    // Fast path for 3x3 stride-2 pad-1 depthwise or single-input-channel convolutions (j = 0, 2, 5)
    if kh == 3 && kw == 3 && stride == 2 && pad == 1 && c_in_per_group == 1 {
        output
            .par_chunks_mut(out_hw)
            .enumerate()
            .for_each(|(oc, out_plane)| {
                let ic = oc / c_out_per_group;
                let in_plane = &input[ic * in_hw..(ic + 1) * in_hw];
                let w = &layer.weight[oc * 9..(oc + 1) * 9];
                let b = bias.map_or(0.0, |v| v[oc]);
                let (w0, w1, w2, w3, w4, w5, w6, w7, w8) =
                    (w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8]);

                for oh in 0..h_out {
                    let ih = (oh * 2) as isize - 1;
                    let interior_h = ih >= 0 && (ih as usize + 2) < h_in;
                    let out_row = &mut out_plane[oh * w_out..(oh + 1) * w_out];

                    if interior_h && w_out >= 2 {
                        let r0 = &in_plane[(ih as usize) * w_in..];
                        let r1 = &in_plane[(ih as usize + 1) * w_in..];
                        let r2 = &in_plane[(ih as usize + 2) * w_in..];

                        // Left border (ow = 0, iw_base = -1)
                        {
                            let mut s = b + r0[0] * w1 + r1[0] * w4 + r2[0] * w7;
                            if w_in > 1 {
                                s += r0[1] * w2 + r1[1] * w5 + r2[1] * w8;
                            }
                            out_row[0] = if relu && s < 0.0 { 0.0 } else { s };
                        }

                        // Interior (branchless)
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
                                    sum += in_plane[row_off + iw_k as usize] * w[ki * 3 + kj];
                                }
                            }
                            out_row[ow] = if relu && sum < 0.0 { 0.0 } else { sum };
                        }
                    }
                }
            });
        return Ok((output, h_out, w_out));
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

    Ok((output, h_out, w_out))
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

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn layer_norm(
    x: &[f32],
    seq_len: usize,
    d_model: usize,
    ln: &LayerNormWeights,
    out: &mut [f32],
) {
    let inv_d = 1.0_f64 / (d_model as f64);
    out.par_chunks_mut(d_model)
        .enumerate()
        .take(seq_len)
        .for_each(|(t, dst)| {
            let src = &x[t * d_model..(t + 1) * d_model];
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
                dst[i] = (src[i] - mean_f32) * inv_std * ln.weight[i] + ln.bias[i];
            }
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
    norm_buf: &mut [f32],
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    p: &mut [f32],
    heads_buf: &mut [f32],
    concat_buf: &mut [f32],
    attn_out: &mut [f32],
) {
    layer_norm(x, seq_len, d_model, &attn.norm, norm_buf);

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

    // Parallelize across the 8 attention heads.
    //
    // Exact relative shift equivalence:
    // Given `bd_raw[i, m] = dot(q[i] + pos_bias_v, p[m])` of shape `[T, 2T - 1]`:
    //   1. `F.pad(bd_raw, (1, 0))` -> `[T, 2T]` where `padded[i, 0] = 0`, `padded[i, c] = bd_raw[i, c - 1]`
    //   2. `view(2T, T)` -> drop row 0 (`[1:, :]`, shifting flat index by +T)
    //   3. `view(T, 2T - 1)` -> slice `[..., :T]`
    // Flat index in `padded` for output `(i, j)` is:
    //   `i * (2T - 1) + j + T = i * 2T + (T + j - i)`
    // Since `j in 0..T` and `i in 0..T`, `c = T + j - i` is always in `1..=2T - 1`,
    // which maps to `bd_raw[i, c - 1] = bd_raw[i, (T - 1) + j - i]`.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let use_avx2 =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");

    heads_buf
        .par_chunks_mut(head_stride)
        .enumerate()
        .for_each(|(h, head_out)| {
            let h_off = h * HEAD_DIM;
            let bias_u = &attn.pos_bias_u[h_off..h_off + HEAD_DIM];
            let bias_v = &attn.pos_bias_v[h_off..h_off + HEAD_DIM];

            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if use_avx2 {
                // SAFETY: AVX2 + FMA checked once outside parallel loop.
                unsafe {
                    run_attn_head_avx2(
                        q,
                        k,
                        v,
                        p,
                        bias_u,
                        bias_v,
                        seq_len,
                        valid_out_len,
                        d_model,
                        h_off,
                        scale,
                        head_out,
                    );
                }
                return;
            }

            let mut u_vec = [0.0_f32; HEAD_DIM];
            let mut r_vec = [0.0_f32; HEAD_DIM];
            let mut scores = vec![0.0_f32; seq_len];

            for i in 0..seq_len {
                let q_slice = &q[i * d_model + h_off..i * d_model + h_off + HEAD_DIM];
                for d in 0..HEAD_DIM {
                    u_vec[d] = q_slice[d] + bias_u[d];
                    r_vec[d] = q_slice[d] + bias_v[d];
                }

                let mut max_score = f32::NEG_INFINITY;
                for j in 0..seq_len {
                    if j >= valid_out_len {
                        scores[j] = MASK_NEG_INF;
                    } else {
                        let k_slice = &k[j * d_model + h_off..j * d_model + h_off + HEAD_DIM];
                        let m = (seq_len - 1) + j - i;
                        let p_slice = &p[m * d_model + h_off..m * d_model + h_off + HEAD_DIM];

                        let mut ac = 0.0_f32;
                        let mut bd = 0.0_f32;
                        for d in 0..HEAD_DIM {
                            ac += u_vec[d] * k_slice[d];
                            bd += r_vec[d] * p_slice[d];
                        }
                        scores[j] = (ac + bd) * scale;
                    }
                    if scores[j] > max_score {
                        max_score = scores[j];
                    }
                }

                let mut exp_sum = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - max_score).exp();
                    exp_sum += *s;
                }
                let inv_sum = 1.0 / exp_sum;
                for s in &mut scores {
                    *s *= inv_sum;
                }

                let out_slice = &mut head_out[i * HEAD_DIM..(i + 1) * HEAD_DIM];
                out_slice.fill(0.0);
                for (j, &w) in scores.iter().enumerate() {
                    if w == 0.0 {
                        continue;
                    }
                    let v_slice = &v[j * d_model + h_off..j * d_model + h_off + HEAD_DIM];
                    for d in 0..HEAD_DIM {
                        out_slice[d] += w * v_slice[d];
                    }
                }
            }
        });

    // Interleave [NUM_HEADS, T, HEAD_DIM] -> [T, d_model]
    for t in 0..seq_len {
        let dst_row = &mut concat_buf[t * d_model..(t + 1) * d_model];
        for h in 0..NUM_HEADS {
            let src = &heads_buf
                [h * head_stride + t * HEAD_DIM..h * head_stride + (t + 1) * HEAD_DIM];
            dst_row[h * HEAD_DIM..(h + 1) * HEAD_DIM].copy_from_slice(src);
        }
    }

    attn.linear_out
        .linear_batch_into(concat_buf, None, attn.bias_out.as_deref(), seq_len, attn_out);
    axpy_slice(x, attn_out, 1.0);
}

#[allow(clippy::too_many_arguments)]
fn run_conv_module(
    conv: &ConvModule,
    x: &mut [f32],
    seq_len: usize,
    valid_out_len: usize,
    d_model: usize,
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

    // Depthwise Conv1d (k=9, pad=4, groups=d_model) + fused BatchNorm1d + AVX2 SiLU
    // Contiguous over `d_model` (outer `ki`, inner `c`) for full vectorization.
    let k = conv.kernel_size;
    let pad = k / 2;
    let dw_bias = conv.depthwise_bias.as_deref();
    let dw_kd = &conv.depthwise_weight_kd;
    let bn_scale = &conv.bn_scale;
    let bn_shift = &conv.bn_shift;

    dw_buf
        .par_chunks_mut(d_model)
        .enumerate()
        .take(seq_len)
        .for_each(|(t, dst)| {
            if let Some(b) = dw_bias {
                dst.copy_from_slice(b);
            } else {
                dst.fill(0.0);
            }
            for ki in 0..k {
                let ti = t as isize + ki as isize - pad as isize;
                if ti >= 0 && ti < seq_len as isize {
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
                // SAFETY: AVX2 + FMA checked above; all slices have length d_model.
                unsafe {
                    affine_inplace_avx2(dst, bn_scale, bn_shift);
                    silu_slice_avx2(dst);
                }
                return;
            }
            for c in 0..d_model {
                dst[c] = silu(dst[c] * bn_scale[c] + bn_shift[c]);
            }
        });

    // Pointwise conv2: [T, d_model] -> [T, d_model]
    conv.pointwise_conv2
        .linear_batch_into(dw_buf, None, conv.pw2_bias.as_deref(), seq_len, pw2_out);
    axpy_slice(x, pw2_out, 1.0);
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn run_attn_head_avx2(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    p: &[f32],
    bias_u: &[f32],
    bias_v: &[f32],
    seq_len: usize,
    valid_out_len: usize,
    d_model: usize,
    h_off: usize,
    scale: f32,
    head_out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let mut u_vec = [0.0_f32; HEAD_DIM];
    let mut r_vec = [0.0_f32; HEAD_DIM];
    let mut scores = vec![0.0_f32; seq_len];

    let qp = q.as_ptr();
    let kp = k.as_ptr();
    let vp = v.as_ptr();
    let pp = p.as_ptr();
    let bup = bias_u.as_ptr();
    let bvp = bias_v.as_ptr();

    for i in 0..seq_len {
        let q_row = qp.add(i * d_model + h_off);
        let mut d = 0usize;
        while d < HEAD_DIM {
            let qv = _mm256_loadu_ps(q_row.add(d));
            _mm256_storeu_ps(u_vec.as_mut_ptr().add(d), _mm256_add_ps(qv, _mm256_loadu_ps(bup.add(d))));
            _mm256_storeu_ps(r_vec.as_mut_ptr().add(d), _mm256_add_ps(qv, _mm256_loadu_ps(bvp.add(d))));
            d += 8;
        }

        let mut max_score = f32::NEG_INFINITY;
        let valid_j = valid_out_len.min(seq_len);
        for j in 0..valid_j {
            let k_row = kp.add(j * d_model + h_off);
            let m = (seq_len - 1) + j - i;
            let p_row = pp.add(m * d_model + h_off);

            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut b0 = _mm256_setzero_ps();
            let mut b1 = _mm256_setzero_ps();
            let up = u_vec.as_ptr();
            let rp = r_vec.as_ptr();
            let mut idx = 0usize;
            while idx < HEAD_DIM {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(idx)), _mm256_loadu_ps(k_row.add(idx)), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(up.add(idx + 8)), _mm256_loadu_ps(k_row.add(idx + 8)), a1);
                b0 = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(idx)), _mm256_loadu_ps(p_row.add(idx)), b0);
                b1 = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(idx + 8)), _mm256_loadu_ps(p_row.add(idx + 8)), b1);
                idx += 16;
            }
            let sum_v = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(b0, b1));
            let hi = _mm256_extractf128_ps(sum_v, 1);
            let lo = _mm256_castps256_ps128(sum_v);
            let s4 = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(s4);
            let s2 = _mm_add_ps(s4, shuf);
            let shuf2 = _mm_movehl_ps(shuf, s2);
            let sc = _mm_cvtss_f32(_mm_add_ss(s2, shuf2)) * scale;
            *scores.get_unchecked_mut(j) = sc;
            if sc > max_score {
                max_score = sc;
            }
        }
        for j in valid_j..seq_len {
            *scores.get_unchecked_mut(j) = MASK_NEG_INF;
            if MASK_NEG_INF > max_score {
                max_score = MASK_NEG_INF;
            }
        }

        let mut exp_sum = 0.0_f32;
        for s in &mut scores {
            *s = (*s - max_score).exp();
            exp_sum += *s;
        }
        let inv_sum = 1.0 / exp_sum;

        let out_ptr = head_out.as_mut_ptr().add(i * HEAD_DIM);
        let z = _mm256_setzero_ps();
        let mut idx = 0usize;
        while idx < HEAD_DIM {
            _mm256_storeu_ps(out_ptr.add(idx), z);
            idx += 8;
        }
        for j in 0..seq_len {
            let w = (*scores.get_unchecked(j)) * inv_sum;
            if w == 0.0 {
                continue;
            }
            let wv = _mm256_set1_ps(w);
            let v_row = vp.add(j * d_model + h_off);
            let mut idx = 0usize;
            while idx < HEAD_DIM {
                let d0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(v_row.add(idx)), _mm256_loadu_ps(out_ptr.add(idx)));
                let d1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(v_row.add(idx + 8)), _mm256_loadu_ps(out_ptr.add(idx + 8)));
                _mm256_storeu_ps(out_ptr.add(idx), d0);
                _mm256_storeu_ps(out_ptr.add(idx + 8), d1);
                idx += 16;
            }
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn glu_row_avx2(a: &[f32], b: &[f32], dst: &mut [f32]) {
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

    let n = dst.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let av = _mm256_loadu_ps(ap.add(i));
        let bv = _mm256_loadu_ps(bp.add(i));
        let nb = _mm256_max_ps(lo_clamp, _mm256_min_ps(hi_clamp, _mm256_sub_ps(_mm256_setzero_ps(), bv)));
        let kf = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(nb, log2e));
        let r = _mm256_fnmadd_ps(kf, ln2, nb);
        let poly = _mm256_fmadd_ps(r, _mm256_fmadd_ps(r, _mm256_fmadd_ps(r, _mm256_fmadd_ps(r, c5, c4), c3), c2), one);
        let poly = _mm256_fmadd_ps(r, poly, one);
        let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(kf), bias127), 23));
        let exp_nb = _mm256_mul_ps(poly, pow2k);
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
        _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(i)), _mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(dp.add(i))));
        _mm256_storeu_ps(dp.add(i + 8), _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(i + 8)), _mm256_loadu_ps(wp.add(i + 8)), _mm256_loadu_ps(dp.add(i + 8))));
        _mm256_storeu_ps(dp.add(i + 16), _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(i + 16)), _mm256_loadu_ps(wp.add(i + 16)), _mm256_loadu_ps(dp.add(i + 16))));
        _mm256_storeu_ps(dp.add(i + 24), _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(i + 24)), _mm256_loadu_ps(wp.add(i + 24)), _mm256_loadu_ps(dp.add(i + 24))));
        i += 32;
    }
    while i + 8 <= n {
        _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(i)), _mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(dp.add(i))));
        i += 8;
    }
    while i < n {
        *dp.add(i) += (*sp.add(i)) * (*wp.add(i));
        i += 1;
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn affine_inplace_avx2(dst: &mut [f32], scale: &[f32], shift: &[f32]) {
    use std::arch::x86_64::*;

    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = scale.as_ptr();
    let bp = shift.as_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_fmadd_ps(_mm256_loadu_ps(dp.add(i)), _mm256_loadu_ps(sp.add(i)), _mm256_loadu_ps(bp.add(i)));
        _mm256_storeu_ps(dp.add(i), v);
        i += 8;
    }
    while i < n {
        *dp.add(i) = (*dp.add(i)) * (*sp.add(i)) + (*bp.add(i));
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
        _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(wv, _mm256_loadu_ps(sp.add(i)), _mm256_loadu_ps(dp.add(i))));
        _mm256_storeu_ps(dp.add(i + 8), _mm256_fmadd_ps(wv, _mm256_loadu_ps(sp.add(i + 8)), _mm256_loadu_ps(dp.add(i + 8))));
        _mm256_storeu_ps(dp.add(i + 16), _mm256_fmadd_ps(wv, _mm256_loadu_ps(sp.add(i + 16)), _mm256_loadu_ps(dp.add(i + 16))));
        _mm256_storeu_ps(dp.add(i + 24), _mm256_fmadd_ps(wv, _mm256_loadu_ps(sp.add(i + 24)), _mm256_loadu_ps(dp.add(i + 24))));
        i += 32;
    }
    while i + 8 <= n {
        _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(wv, _mm256_loadu_ps(sp.add(i)), _mm256_loadu_ps(dp.add(i))));
        i += 8;
    }
    while i < n {
        *dp.add(i) += (*sp.add(i)) * w;
        i += 1;
    }
}

/// Parallel + AVX2 fast SiLU (`x / (1 + exp(-x))`) using a degree-5 minimax polynomial for `exp2`.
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

    // Fast accurate exp(x) for x in [-88, 88] via range reduction x = k*ln(2) + r, |r| <= ln(2)/2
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

    let n = data.len();
    let ptr = data.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(ptr.add(i));
        let nx = _mm256_max_ps(lo_clamp, _mm256_min_ps(hi_clamp, _mm256_sub_ps(_mm256_setzero_ps(), x)));
        let kf = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(nx, log2e),
        );
        let r = _mm256_fnmadd_ps(kf, ln2, nx);
        let poly = _mm256_fmadd_ps(
            r,
            _mm256_fmadd_ps(
                r,
                _mm256_fmadd_ps(r, _mm256_fmadd_ps(r, c5, c4), c3),
                c2,
            ),
            one,
        );
        let poly = _mm256_fmadd_ps(r, poly, one);
        let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_add_epi32(_mm256_cvtps_epi32(kf), bias127),
            23,
        ));
        let exp_nx = _mm256_mul_ps(poly, pow2k);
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
    }
}
