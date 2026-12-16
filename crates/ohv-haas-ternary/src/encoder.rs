//! Pure-Rust 8x Conv2d Pre-Encoder and 24-layer FastConformer Encoder
//! matching `StudioYebisu-ship-it/Haas-ja-v1.0-Ternary/haas.py`.

use rayon::prelude::*;

use crate::weights::{HaasWeights, LinearWeight};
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
    depthwise_weight: Vec<f32>, // [d_model, kernel_size]
    depthwise_bias: Option<Vec<f32>>,
    kernel_size: usize,
    bn_weight: Vec<f32>,
    bn_bias: Vec<f32>,
    bn_mean: Vec<f32>,
    bn_inv_std: Vec<f32>, // 1 / sqrt(running_var + 1e-5)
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
            let depthwise_weight = weights.get_f32(&dw_key)?;
            let depthwise_bias = weights.get_f32_opt(&format!("{cm}.depthwise_conv.bias"));

            let bn_weight = weights.get_f32(&format!("{cm}.batch_norm.weight"))?;
            let bn_bias = weights.get_f32(&format!("{cm}.batch_norm.bias"))?;
            let bn_mean = weights.get_f32(&format!("{cm}.batch_norm.running_mean"))?;
            let bn_var = weights.get_f32(&format!("{cm}.batch_norm.running_var"))?;
            let bn_inv_std: Vec<f32> = bn_var
                .iter()
                .map(|&v| 1.0 / (v + BATCH_NORM_EPS).sqrt())
                .collect();

            let conv = ConvModule {
                norm: conv_norm,
                pointwise_conv1: load_pointwise_linear(
                    weights,
                    &format!("{cm}.pointwise_conv1.weight"),
                )?,
                pw1_bias: weights.get_f32_opt(&format!("{cm}.pointwise_conv1.bias")),
                depthwise_weight,
                depthwise_bias,
                kernel_size,
                bn_weight,
                bn_bias,
                bn_mean,
                bn_inv_std,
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

        // 1. Pre-encode: `mel` is already [C=1, H=t_padded, W=n_mels] from `frontend.rs`
        let (mut x, seq_len) = self.run_pre_encode(mel, n_mels, t_padded)?;
        if seq_len == 0 {
            return Ok((Vec::new(), 0));
        }

        let out_len = valid_len.div_ceil(8).min(seq_len);
        if out_len == 0 {
            return Ok((Vec::new(), 0));
        }

        // 2. Sinusoidal relative positional encoding: [2 * seq_len - 1, d_model]
        let pos_emb = sinusoidal_positions(seq_len, self.d_model);

        // Reusable scratch buffers across all 24 layers to avoid inner-loop heap thrashing
        let mut norm_buf = vec![0.0_f32; seq_len * self.d_model];
        let mut attn_heads_buf = vec![0.0_f32; NUM_HEADS * seq_len * HEAD_DIM];
        let mut attn_concat_buf = vec![0.0_f32; seq_len * self.d_model];
        let mut conv_glu_buf = vec![0.0_f32; seq_len * self.d_model];
        let mut conv_dw_buf = vec![0.0_f32; seq_len * self.d_model];

        // 3. 24 FastConformer layers
        for layer in &self.layers {
            // Macaron FFN 1: x += 0.5 * ff1(norm_ff1(x))
            run_ffn(&layer.ff1, &mut x, seq_len, self.d_model, &mut norm_buf);

            // RelPos MHSA: x += attn(norm_sa(x), pos_emb)
            run_rel_pos_attn(
                &layer.attn,
                &mut x,
                &pos_emb,
                seq_len,
                out_len,
                self.d_model,
                &mut norm_buf,
                &mut attn_heads_buf,
                &mut attn_concat_buf,
            );

            // Conv module: x += conv(norm_conv(x))
            run_conv_module(
                &layer.conv,
                &mut x,
                seq_len,
                out_len,
                self.d_model,
                &mut norm_buf,
                &mut conv_glu_buf,
                &mut conv_dw_buf,
            );

            // Macaron FFN 2: x += 0.5 * ff2(norm_ff2(x))
            run_ffn(&layer.ff2, &mut x, seq_len, self.d_model, &mut norm_buf);

            // Final LayerNorm
            layer_norm(&x, seq_len, self.d_model, &layer.norm_out, &mut norm_buf);
            std::mem::swap(&mut x, &mut norm_buf);
        }

        // 4. Joint encoder projection over valid frames [0..out_len]
        let enc_proj = self.joint_enc.linear_batch(
            &x[..out_len * self.d_model],
            self.joint_enc_bias.as_deref(),
            out_len,
        );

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

/// Loads a Conv1d k=1 pointwise weight as a `LinearWeight`.
/// Handles both 2D `[out, in]` (delegating to `get_linear` to preserve ternary/int8 compression)
/// and 3D `[out, in, 1]` (squeezing the trailing kernel dimension into `LinearWeight::F32`).
fn load_pointwise_linear(weights: &HaasWeights, name: &str) -> Result<LinearWeight, HaasError> {
    let shape = weights.get_shape(name)?;
    match shape.as_slice() {
        [_, _] => weights.get_linear(name),
        [rows, cols, 1] => {
            let data = weights.get_f32(name)?;
            Ok(LinearWeight::F32 {
                data,
                rows: *rows,
                cols: *cols,
            })
        }
        _ => Err(HaasError::InvalidFormat(format!(
            "pointwise conv `{name}` expected shape [out, in] or [out, in, 1], got {shape:?}"
        ))),
    }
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

    // Fast path for 1x1 pointwise convolutions (j = 3, 6)
    if kh == 1 && kw == 1 && stride == 1 && pad == 0 && layer.groups == 1 {
        output
            .par_chunks_mut(out_hw)
            .enumerate()
            .for_each(|(oc, out_plane)| {
                let b = bias.map_or(0.0, |v| v[oc]);
                out_plane.fill(b);
                let w_row = &layer.weight[oc * c_in..(oc + 1) * c_in];
                for ic in 0..c_in {
                    let w_val = w_row[ic];
                    let in_plane = &input[ic * in_hw..(ic + 1) * in_hw];
                    for (o, &i_val) in out_plane.iter_mut().zip(in_plane.iter()) {
                        *o += i_val * w_val;
                    }
                }
                if relu {
                    for o in out_plane.iter_mut() {
                        if *o < 0.0 {
                            *o = 0.0;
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

fn run_ffn(
    ffn: &FeedForward,
    x: &mut [f32],
    seq_len: usize,
    d_model: usize,
    norm_buf: &mut [f32],
) {
    layer_norm(x, seq_len, d_model, &ffn.norm, norm_buf);
    let mut hidden = ffn
        .linear1
        .linear_batch(norm_buf, ffn.bias1.as_deref(), seq_len);
    for v in &mut hidden {
        *v = silu(*v);
    }
    let out = ffn
        .linear2
        .linear_batch(&hidden, ffn.bias2.as_deref(), seq_len);
    for (xi, &oi) in x.iter_mut().zip(out.iter()) {
        *xi += 0.5 * oi;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_rel_pos_attn(
    attn: &RelPosAttention,
    x: &mut [f32],
    pos_emb: &[f32],
    seq_len: usize,
    valid_out_len: usize,
    d_model: usize,
    norm_buf: &mut [f32],
    heads_buf: &mut [f32],
    concat_buf: &mut [f32],
) {
    layer_norm(x, seq_len, d_model, &attn.norm, norm_buf);

    let q = attn
        .linear_q
        .linear_batch(norm_buf, attn.bias_q.as_deref(), seq_len);
    let k = attn
        .linear_k
        .linear_batch(norm_buf, attn.bias_k.as_deref(), seq_len);
    let v = attn
        .linear_v
        .linear_batch(norm_buf, attn.bias_v.as_deref(), seq_len);
    let pos_len = 2 * seq_len - 1;
    let p = attn.linear_pos.linear_batch(pos_emb, None, pos_len);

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
    heads_buf
        .par_chunks_mut(head_stride)
        .enumerate()
        .for_each(|(h, head_out)| {
            let h_off = h * HEAD_DIM;
            let bias_u = &attn.pos_bias_u[h_off..h_off + HEAD_DIM];
            let bias_v = &attn.pos_bias_v[h_off..h_off + HEAD_DIM];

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

    let attn_out = attn
        .linear_out
        .linear_batch(concat_buf, attn.bias_out.as_deref(), seq_len);
    for (xi, &ai) in x.iter_mut().zip(attn_out.iter()) {
        *xi += ai;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_conv_module(
    conv: &ConvModule,
    x: &mut [f32],
    seq_len: usize,
    valid_out_len: usize,
    d_model: usize,
    norm_buf: &mut [f32],
    glu_buf: &mut [f32],
    dw_buf: &mut [f32],
) {
    layer_norm(x, seq_len, d_model, &conv.norm, norm_buf);

    // Pointwise conv1: [T, d_model] -> [T, 2 * d_model]
    let pw1 = conv
        .pointwise_conv1
        .linear_batch(norm_buf, conv.pw1_bias.as_deref(), seq_len);

    // GLU + zero out padded frames (t >= valid_out_len) BEFORE depthwise conv
    let double_d = 2 * d_model;
    for t in 0..seq_len {
        let dst = &mut glu_buf[t * d_model..(t + 1) * d_model];
        if t >= valid_out_len {
            dst.fill(0.0);
        } else {
            let src = &pw1[t * double_d..(t + 1) * double_d];
            for c in 0..d_model {
                dst[c] = src[c] * sigmoid(src[d_model + c]);
            }
        }
    }

    // Depthwise Conv1d (k=9, pad=4, groups=d_model) + inference BatchNorm1d + SiLU
    let k = conv.kernel_size;
    let pad = k / 2;
    let dw_bias = conv.depthwise_bias.as_deref();

    dw_buf
        .par_chunks_mut(d_model)
        .enumerate()
        .take(seq_len)
        .for_each(|(t, dst)| {
            for c in 0..d_model {
                let mut acc = dw_bias.map_or(0.0, |b| b[c]);
                let w_row = &conv.depthwise_weight[c * k..(c + 1) * k];
                for ki in 0..k {
                    let ti = t as isize + ki as isize - pad as isize;
                    if ti >= 0 && ti < seq_len as isize {
                        acc += glu_buf[(ti as usize) * d_model + c] * w_row[ki];
                    }
                }
                let bn = (acc - conv.bn_mean[c]) * conv.bn_inv_std[c] * conv.bn_weight[c]
                    + conv.bn_bias[c];
                dst[c] = silu(bn);
            }
        });

    // Pointwise conv2: [T, d_model] -> [T, d_model]
    let pw2 = conv
        .pointwise_conv2
        .linear_batch(dw_buf, conv.pw2_bias.as_deref(), seq_len);
    for (xi, &ci) in x.iter_mut().zip(pw2.iter()) {
        *xi += ci;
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
