//! 2-layer Kimi Delta Attention (KDA) linear-RNN Predictor + TDT Joint + Greedy
//! Duration-Skip Decoder matching `StudioYebisu-ship-it/Haas-ja-v1.0-Ternary/haas.py`.

use crate::tokenizer::{BLANK_ID, VOCAB_SIZE};
use crate::weights::{HaasWeights, LinearWeight};
use crate::HaasError;

/// Number of KDA recurrent predictor layers in `Haas-ja-v1.0-Ternary`.
pub const KDA_NUM_LAYERS: usize = 2;
/// Number of attention heads per KDA layer.
pub const KDA_NUM_HEADS: usize = 5;
/// Dimension per KDA attention head.
pub const KDA_HEAD_DIM: usize = 64;
/// Total Q / K / V projection dimension (`5 * 64 = 320`).
pub const KDA_PROJ_DIM: usize = KDA_NUM_HEADS * KDA_HEAD_DIM;
/// Concatenated `[Q, K, V]` channel count (`3 * 320 = 960`).
pub const KDA_QKV_DIM: usize = KDA_PROJ_DIM * 3;
/// Causal depthwise Conv1d kernel width.
pub const KDA_CONV_WIDTH: usize = 4;
/// Number of past Conv1d history steps retained per channel (`width - 1 = 3`).
pub const KDA_HIST_LEN: usize = KDA_CONV_WIDTH - 1;
/// Query scaling factor (`1 / sqrt(64) = 0.125`).
pub const KDA_Q_SCALE: f32 = 0.125;
/// Number of TDT duration classes (`0..=4`).
pub const TDT_NUM_DURATIONS: usize = 5;
/// Maximum non-blank symbols emitted per single encoder frame before forcing advance.
pub const MAX_SYMBOLS_PER_FRAME: usize = 10;

pub const LAYER_NORM_EPS: f32 = 1e-5;
pub const RMS_NORM_EPS: f32 = 1e-5;
pub const L2_NORM_EPS: f32 = 1e-6;

/// Per-layer recurrent state for one KDA block.
#[derive(Debug, Clone)]
pub struct KdaLayerState {
    /// Causal depthwise Conv1d history `[qkv_dim, 3]` (oldest -> newest).
    pub hist: Vec<f32>,
    /// Linear-RNN associative memory `[num_heads, head_dim, head_dim]` indexed `[head, k_dim, v_dim]`.
    pub memory: Vec<f32>,
}

impl KdaLayerState {
    pub fn new() -> Self {
        Self::with_dims(KDA_QKV_DIM, KDA_NUM_HEADS, KDA_HEAD_DIM)
    }

    pub fn with_dims(qkv_dim: usize, num_heads: usize, head_dim: usize) -> Self {
        Self {
            hist: vec![0.0f32; qkv_dim * KDA_HIST_LEN],
            memory: vec![0.0f32; num_heads * head_dim * head_dim],
        }
    }

    pub fn reset(&mut self) {
        self.hist.fill(0.0);
        self.memory.fill(0.0);
    }
}

impl Default for KdaLayerState {
    fn default() -> Self {
        Self::new()
    }
}

/// Full recurrent state across all KDA predictor layers.
#[derive(Debug, Clone)]
pub struct KdaState {
    pub layers: Vec<KdaLayerState>,
}

impl KdaState {
    pub fn new() -> Self {
        Self::with_layers(KDA_NUM_LAYERS, KDA_QKV_DIM, KDA_NUM_HEADS, KDA_HEAD_DIM)
    }

    pub fn with_layers(
        num_layers: usize,
        qkv_dim: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self {
            layers: (0..num_layers)
                .map(|_| KdaLayerState::with_dims(qkv_dim, num_heads, head_dim))
                .collect(),
        }
    }

    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.reset();
        }
    }
}

impl Default for KdaState {
    fn default() -> Self {
        Self::new()
    }
}

/// Numerically stable `softplus(z) = ln(1 + exp(z))` that never overflows to `inf`
/// for any finite `f32` input.
#[inline]
pub fn softplus(z: f32) -> f32 {
    if z > 0.0 {
        z + (-z).exp().ln_1p()
    } else {
        z.exp().ln_1p()
    }
}

/// Numerically stable logistic sigmoid `1 / (1 + exp(-z))`.
#[inline]
pub fn sigmoid(z: f32) -> f32 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

/// SiLU / Swish activation `z * sigmoid(z)`.
#[inline]
pub fn silu(z: f32) -> f32 {
    z * sigmoid(z)
}

/// Standard LayerNorm over a 1D feature vector with optional affine bias.
pub fn layer_norm(x: &[f32], weight: &[f32], bias: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let mean = x.iter().copied().sum::<f32>() / (n as f32);
    let var = x
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        / (n as f32);
    let inv_std = 1.0 / (var + eps).sqrt();

    let mut out = vec![0.0f32; n];
    if let Some(b) = bias {
        for i in 0..n {
            out[i] = (x[i] - mean) * inv_std * weight[i] + b[i];
        }
    } else {
        for i in 0..n {
            out[i] = (x[i] - mean) * inv_std * weight[i];
        }
    }
    out
}

/// In-place RMSNorm: `x[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]`.
pub fn rms_norm_in_place(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len();
    if n == 0 {
        return;
    }
    debug_assert_eq!(weight.len(), n);
    let ms = x.iter().map(|&v| v * v).sum::<f32>() / (n as f32);
    let inv_rms = 1.0 / (ms + eps).sqrt();
    for i in 0..n {
        x[i] = x[i] * inv_rms * weight[i];
    }
}

/// In-place L2 normalization matching `a * torch.rsqrt(a.square().sum(-1, keepdim=True) + eps)`.
pub fn l2_normalize_in_place(x: &mut [f32], eps: f32) {
    let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (sum_sq + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Pure mathematical core of one Kimi Delta Attention (KDA) recurrent step across all heads.
///
/// - `q`, `k`, `v`: `[num_heads * head_dim]` (flattened `[head, dim]`). `q` and `k` are
///   L2-normalized per head with `eps = 1e-6`.
/// - `f`: `[num_heads * head_dim]` decay gate pre-activation (`f_proj.1(f_proj.0(h))`).
/// - `a_log`: `[num_heads]` log decay multiplier (`A_log`).
/// - `dt_bias`: `[num_heads * head_dim]` (or `[num_heads]` / `[head_dim]` broadcast).
/// - `beta`: `[num_heads]` step-size gate already passed through `sigmoid(b_proj(h))`.
/// - `memory`: `[num_heads * head_dim * head_dim]` indexed `[head, k_dim, v_dim]`, updated in place.
///
/// Returns `y` of length `[num_heads * head_dim]` (prior to `o_norm` and sigmoid output gating).
#[allow(clippy::too_many_arguments)]
pub fn kda_step_math(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    f: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    beta: &[f32],
    memory: &mut [f32],
    num_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let proj_dim = num_heads * head_dim;
    assert_eq!(q.len(), proj_dim, "kda_step_math q length mismatch");
    assert_eq!(k.len(), proj_dim, "kda_step_math k length mismatch");
    assert_eq!(v.len(), proj_dim, "kda_step_math v length mismatch");
    assert_eq!(f.len(), proj_dim, "kda_step_math f length mismatch");
    assert_eq!(a_log.len(), num_heads, "kda_step_math a_log length mismatch");
    assert_eq!(beta.len(), num_heads, "kda_step_math beta length mismatch");
    assert_eq!(
        memory.len(),
        num_heads * head_dim * head_dim,
        "kda_step_math memory length mismatch"
    );

    let q_scale = if head_dim == KDA_HEAD_DIM {
        KDA_Q_SCALE
    } else {
        1.0 / (head_dim as f32).sqrt()
    };

    let mut y = vec![0.0f32; proj_dim];
    let mut q_norm = vec![0.0f32; head_dim];
    let mut k_norm = vec![0.0f32; head_dim];
    let mut pred_v = vec![0.0f32; head_dim];
    let mut err = vec![0.0f32; head_dim];

    for h in 0..num_heads {
        let base = h * head_dim;
        q_norm.copy_from_slice(&q[base..base + head_dim]);
        k_norm.copy_from_slice(&k[base..base + head_dim]);
        l2_normalize_in_place(&mut q_norm, L2_NORM_EPS);
        l2_normalize_in_place(&mut k_norm, L2_NORM_EPS);

        let v_h = &v[base..base + head_dim];
        let f_h = &f[base..base + head_dim];
        let a_exp = a_log[h].exp();
        let beta_h = beta[h];
        let mem_h = &mut memory[h * head_dim * head_dim..(h + 1) * head_dim * head_dim];

        // 1. Apply per-(head, k_dim) exponential decay:
        //    decay = -exp(A_log)[:, None] * softplus(f + dt_bias)
        //    memory[h, ki, vi] *= exp(decay[h, ki])
        for ki in 0..head_dim {
            let dt_b = if dt_bias.len() == proj_dim {
                dt_bias[base + ki]
            } else if dt_bias.len() == num_heads {
                dt_bias[h]
            } else if dt_bias.len() == head_dim {
                dt_bias[ki]
            } else {
                0.0
            };
            let decay_factor = (-a_exp * softplus(f_h[ki] + dt_b)).exp();
            let row = &mut mem_h[ki * head_dim..(ki + 1) * head_dim];
            for m in row.iter_mut() {
                *m *= decay_factor;
            }
        }

        // 2. Predict value from decayed memory: pred_v[vi] = sum_ki(memory[h, ki, vi] * k[h, ki])
        pred_v.fill(0.0);
        for ki in 0..head_dim {
            let kk = k_norm[ki];
            let row = &mem_h[ki * head_dim..(ki + 1) * head_dim];
            for vi in 0..head_dim {
                pred_v[vi] += row[vi] * kk;
            }
        }

        // 3. Delta-rule residual error: err[vi] = v[h, vi] - pred_v[vi]
        for vi in 0..head_dim {
            err[vi] = v_h[vi] - pred_v[vi];
        }

        // 4. Rank-1 memory update: memory[h, ki, vi] += (beta[h] * k[h, ki]) * err[vi]
        for ki in 0..head_dim {
            let bk = beta_h * k_norm[ki];
            let row = &mut mem_h[ki * head_dim..(ki + 1) * head_dim];
            for vi in 0..head_dim {
                row[vi] += bk * err[vi];
            }
        }

        // 5. Query readout: y[h, vi] = sum_ki(memory[h, ki, vi] * (q[h, ki] * 0.125))
        let y_h = &mut y[base..base + head_dim];
        for ki in 0..head_dim {
            let qk = q_norm[ki] * q_scale;
            let row = &mem_h[ki * head_dim..(ki + 1) * head_dim];
            for vi in 0..head_dim {
                y_h[vi] += row[vi] * qk;
            }
        }
    }

    y
}

#[inline]
fn linear_matvec(w: &LinearWeight, bias: Option<&[f32]>, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; w.rows()];
    w.matvec(x, &mut out);
    if let Some(b) = bias {
        for (o, &bi) in out.iter_mut().zip(b.iter()) {
            *o += bi;
        }
    }
    out
}

fn get_f32_any(weights: &HaasWeights, candidates: &[&str]) -> Result<Vec<f32>, HaasError> {
    for &key in candidates {
        if weights.has_tensor(key) {
            return weights.get_f32(key);
        }
    }
    Err(HaasError::MissingTensor(candidates.join(" | ")))
}

fn get_f32_opt_any(weights: &HaasWeights, candidates: &[&str]) -> Option<Vec<f32>> {
    for &key in candidates {
        if let Some(v) = weights.get_f32_opt(key) {
            return Some(v);
        }
    }
    None
}

struct KdaLayer {
    num_heads: usize,
    head_dim: usize,
    norm_weight: Vec<f32>,
    norm_bias: Option<Vec<f32>>,
    q_proj: LinearWeight,
    q_bias: Option<Vec<f32>>,
    k_proj: LinearWeight,
    k_bias: Option<Vec<f32>>,
    v_proj: LinearWeight,
    v_bias: Option<Vec<f32>>,
    conv_weight: Vec<f32>,
    conv_bias: Option<Vec<f32>>,
    f_proj_0: LinearWeight,
    f_proj_0_bias: Option<Vec<f32>>,
    f_proj_1: LinearWeight,
    f_proj_1_bias: Option<Vec<f32>>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    b_proj: LinearWeight,
    b_bias: Option<Vec<f32>>,
    o_norm_weight: Vec<f32>,
    g_proj_0: LinearWeight,
    g_proj_0_bias: Option<Vec<f32>>,
    g_proj_1: LinearWeight,
    g_proj_1_bias: Option<Vec<f32>>,
    o_proj: LinearWeight,
    o_bias: Option<Vec<f32>>,
}

impl KdaLayer {
    fn load(weights: &HaasWeights, layer_idx: usize) -> Result<Self, HaasError> {
        // Real `haas-ja-ternary.safetensors` uses `decoder.prediction.dec_rnn.layers.{i}`
        // while synthetic unit tests may use `decoder.prediction.layers.{i}`.
        let p = if weights.has_tensor(&format!(
            "decoder.prediction.dec_rnn.layers.{layer_idx}.q_proj.weight"
        )) {
            format!("decoder.prediction.dec_rnn.layers.{layer_idx}")
        } else {
            format!("decoder.prediction.layers.{layer_idx}")
        };
        let norm_w_a = format!("decoder.prediction.dec_rnn.norms.{layer_idx}.weight");
        let norm_w_b = format!("decoder.prediction.norms.{layer_idx}.weight");
        let norm_w_c = format!("{p}.norm.weight");
        let norm_b_a = format!("decoder.prediction.dec_rnn.norms.{layer_idx}.bias");
        let norm_b_b = format!("decoder.prediction.norms.{layer_idx}.bias");
        let norm_b_c = format!("{p}.norm.bias");

        let norm_weight = get_f32_any(weights, &[&norm_w_a, &norm_w_b, &norm_w_c])?;
        let norm_bias = get_f32_opt_any(weights, &[&norm_b_a, &norm_b_b, &norm_b_c]);

        let q_proj = weights.get_linear(&format!("{p}.q_proj.weight"))?;
        let q_bias = weights.get_f32_opt(&format!("{p}.q_proj.bias"));
        let k_proj = weights.get_linear(&format!("{p}.k_proj.weight"))?;
        let k_bias = weights.get_f32_opt(&format!("{p}.k_proj.bias"));
        let v_proj = weights.get_linear(&format!("{p}.v_proj.weight"))?;
        let v_bias = weights.get_f32_opt(&format!("{p}.v_proj.bias"));

        // Support both split `q_conv1d/k_conv1d/v_conv1d` (real Haas safetensors) and fused `conv.weight`.
        let (conv_weight, conv_bias) = if weights.has_tensor(&format!("{p}.q_conv1d.weight")) {
            let mut w = weights.get_f32(&format!("{p}.q_conv1d.weight"))?;
            w.extend(weights.get_f32(&format!("{p}.k_conv1d.weight"))?);
            w.extend(weights.get_f32(&format!("{p}.v_conv1d.weight"))?);
            let b = match (
                weights.get_f32_opt(&format!("{p}.q_conv1d.bias")),
                weights.get_f32_opt(&format!("{p}.k_conv1d.bias")),
                weights.get_f32_opt(&format!("{p}.v_conv1d.bias")),
            ) {
                (Some(mut qb), Some(kb), Some(vb)) => {
                    qb.extend(kb);
                    qb.extend(vb);
                    Some(qb)
                }
                _ => None,
            };
            (w, b)
        } else {
            (
                weights.get_f32(&format!("{p}.conv.weight"))?,
                weights.get_f32_opt(&format!("{p}.conv.bias")),
            )
        };

        let f_proj_0 = weights.get_linear(&format!("{p}.f_proj.0.weight"))?;
        let f_proj_0_bias = weights.get_f32_opt(&format!("{p}.f_proj.0.bias"));
        let f_proj_1 = weights.get_linear(&format!("{p}.f_proj.1.weight"))?;
        let f_proj_1_bias = weights.get_f32_opt(&format!("{p}.f_proj.1.bias"));

        let a_log = weights.get_f32(&format!("{p}.A_log"))?;
        let dt_bias = weights.get_f32(&format!("{p}.dt_bias"))?;

        let b_proj = weights.get_linear(&format!("{p}.b_proj.weight"))?;
        let b_bias = weights.get_f32_opt(&format!("{p}.b_proj.bias"));

        let o_norm_weight = weights.get_f32(&format!("{p}.o_norm.weight"))?;

        let g_proj_0 = weights.get_linear(&format!("{p}.g_proj.0.weight"))?;
        let g_proj_0_bias = weights.get_f32_opt(&format!("{p}.g_proj.0.bias"));
        let g_proj_1 = weights.get_linear(&format!("{p}.g_proj.1.weight"))?;
        let g_proj_1_bias = weights.get_f32_opt(&format!("{p}.g_proj.1.bias"));

        let o_proj = weights.get_linear(&format!("{p}.o_proj.weight"))?;
        let o_bias = weights.get_f32_opt(&format!("{p}.o_proj.bias"));

        let num_heads = a_log.len();
        if num_heads == 0 || q_proj.rows() % num_heads != 0 {
            return Err(HaasError::ShapeMismatch(format!(
                "KDA layer {layer_idx}: q_proj rows {} not divisible by A_log len {num_heads}",
                q_proj.rows()
            )));
        }
        let head_dim = q_proj.rows() / num_heads;
        let qkv_dim = q_proj.rows() + k_proj.rows() + v_proj.rows();
        if conv_weight.len() != qkv_dim * KDA_CONV_WIDTH {
            return Err(HaasError::ShapeMismatch(format!(
                "KDA layer {layer_idx}: conv.weight len {}, expected {}",
                conv_weight.len(),
                qkv_dim * KDA_CONV_WIDTH
            )));
        }

        Ok(Self {
            num_heads,
            head_dim,
            norm_weight,
            norm_bias,
            q_proj,
            q_bias,
            k_proj,
            k_bias,
            v_proj,
            v_bias,
            conv_weight,
            conv_bias,
            f_proj_0,
            f_proj_0_bias,
            f_proj_1,
            f_proj_1_bias,
            a_log,
            dt_bias,
            b_proj,
            b_bias,
            o_norm_weight,
            g_proj_0,
            g_proj_0_bias,
            g_proj_1,
            g_proj_1_bias,
            o_proj,
            o_bias,
        })
    }

    fn step(&self, x: &mut [f32], state: &mut KdaLayerState) {
        let proj_dim = self.num_heads * self.head_dim;
        let qkv_dim = proj_dim * 3;

        // 1. Pre-norm (LayerNorm, eps=1e-5)
        let h = layer_norm(x, &self.norm_weight, self.norm_bias.as_deref(), LAYER_NORM_EPS);

        // 2. Q, K, V projections concatenated -> [960]
        let q_raw = linear_matvec(&self.q_proj, self.q_bias.as_deref(), &h);
        let k_raw = linear_matvec(&self.k_proj, self.k_bias.as_deref(), &h);
        let v_raw = linear_matvec(&self.v_proj, self.v_bias.as_deref(), &h);

        let mut qkv = Vec::with_capacity(qkv_dim);
        qkv.extend_from_slice(&q_raw);
        qkv.extend_from_slice(&k_raw);
        qkv.extend_from_slice(&v_raw);

        // 3. Causal depthwise Conv1d (width 4) with per-layer hist [960, 3] -> SiLU
        let mut qkv_conv = vec![0.0f32; qkv_dim];
        for c in 0..qkv_dim {
            let hb = c * KDA_HIST_LEN;
            let h0 = state.hist[hb];
            let h1 = state.hist[hb + 1];
            let h2 = state.hist[hb + 2];
            let h3 = qkv[c];

            state.hist[hb] = h1;
            state.hist[hb + 1] = h2;
            state.hist[hb + 2] = h3;

            let wb = c * KDA_CONV_WIDTH;
            let mut acc = h0 * self.conv_weight[wb]
                + h1 * self.conv_weight[wb + 1]
                + h2 * self.conv_weight[wb + 2]
                + h3 * self.conv_weight[wb + 3];
            if let Some(ref b) = self.conv_bias {
                acc += b[c];
            }
            qkv_conv[c] = silu(acc);
        }

        let q = &qkv_conv[0..proj_dim];
        let k = &qkv_conv[proj_dim..2 * proj_dim];
        let v = &qkv_conv[2 * proj_dim..3 * proj_dim];

        // 4. Decay gate f = f_proj.1(f_proj.0(h)) and beta = sigmoid(b_proj(h))
        let f_mid = linear_matvec(&self.f_proj_0, self.f_proj_0_bias.as_deref(), &h);
        let f = linear_matvec(&self.f_proj_1, self.f_proj_1_bias.as_deref(), &f_mid);

        let b_raw = linear_matvec(&self.b_proj, self.b_bias.as_deref(), &h);
        let beta: Vec<f32> = b_raw.into_iter().map(sigmoid).collect();

        // 5. KDA recurrent memory update & readout
        let mut y = kda_step_math(
            q,
            k,
            v,
            &f,
            &self.a_log,
            &self.dt_bias,
            &beta,
            &mut state.memory,
            self.num_heads,
            self.head_dim,
        );

        // 6. Per-head RMSNorm (eps=1e-5)
        for head in 0..self.num_heads {
            let slice = &mut y[head * self.head_dim..(head + 1) * self.head_dim];
            let w_slice = if self.o_norm_weight.len() == self.head_dim {
                &self.o_norm_weight[..]
            } else {
                &self.o_norm_weight[head * self.head_dim..(head + 1) * self.head_dim]
            };
            rms_norm_in_place(slice, w_slice, RMS_NORM_EPS);
        }

        // 7. Output gate: y = y * sigmoid(g_proj.1(g_proj.0(h)))
        let g_mid = linear_matvec(&self.g_proj_0, self.g_proj_0_bias.as_deref(), &h);
        let gate = linear_matvec(&self.g_proj_1, self.g_proj_1_bias.as_deref(), &g_mid);
        for (yi, gi) in y.iter_mut().zip(gate.iter()) {
            *yi *= sigmoid(*gi);
        }

        // 8. Output projection + residual connection: x += o_proj(y)
        let out = linear_matvec(&self.o_proj, self.o_bias.as_deref(), &y);
        for (xi, oi) in x.iter_mut().zip(out.iter()) {
            *xi += *oi;
        }
    }
}

/// Complete 2-layer KDA linear-RNN Predictor + TDT Joint + Greedy Decoder.
pub struct HaasDecoder {
    embed: Vec<f32>,
    embed_vocab: usize,
    d_pred: usize,
    layers: Vec<KdaLayer>,
    final_norm_weight: Vec<f32>,
    final_norm_bias: Option<Vec<f32>>,
    joint_pred: LinearWeight,
    joint_pred_bias: Option<Vec<f32>>,
    joint_out: LinearWeight,
    joint_out_bias: Option<Vec<f32>>,
    joint_dim: usize,
}

impl HaasDecoder {
    /// Loads the 2-layer KDA predictor and TDT joint network from `HaasWeights`.
    pub fn load(weights: &HaasWeights) -> Result<Self, HaasError> {
        let embed_shape = weights.get_shape("decoder.prediction.embed.weight")?;
        if embed_shape.len() != 2 {
            return Err(HaasError::ShapeMismatch(format!(
                "decoder.prediction.embed.weight must be 2D, got {embed_shape:?}"
            )));
        }
        let embed_vocab = embed_shape[0];
        let d_pred = embed_shape[1];
        if embed_vocab <= BLANK_ID {
            return Err(HaasError::ShapeMismatch(format!(
                "embed vocab size {embed_vocab} must be > BLANK_ID ({BLANK_ID})"
            )));
        }
        let embed = weights.get_f32("decoder.prediction.embed.weight")?;
        if embed.len() != embed_vocab * d_pred {
            return Err(HaasError::ShapeMismatch(format!(
                "decoder.prediction.embed.weight len {}, expected {}",
                embed.len(),
                embed_vocab * d_pred
            )));
        }

        let mut layers = Vec::with_capacity(KDA_NUM_LAYERS);
        for i in 0..KDA_NUM_LAYERS {
            layers.push(KdaLayer::load(weights, i)?);
        }

        let final_norm_weight = get_f32_any(
            weights,
            &[
                "decoder.prediction.dec_rnn.final_norm.weight",
                "decoder.prediction.final_norm.weight",
                "decoder.prediction.norm.weight",
            ],
        )?;
        let final_norm_bias = get_f32_opt_any(
            weights,
            &[
                "decoder.prediction.dec_rnn.final_norm.bias",
                "decoder.prediction.final_norm.bias",
                "decoder.prediction.norm.bias",
            ],
        );

        let joint_pred = weights.get_linear("joint.pred.weight")?;
        let joint_pred_bias = weights.get_f32_opt("joint.pred.bias");
        let joint_dim = joint_pred.rows();

        let joint_out = weights.get_linear("joint.joint_net.2.weight")?;
        let joint_out_bias = weights.get_f32_opt("joint.joint_net.2.bias");

        let min_joint_out = (VOCAB_SIZE + 1) + TDT_NUM_DURATIONS;
        if joint_out.rows() < min_joint_out {
            return Err(HaasError::ShapeMismatch(format!(
                "joint.joint_net.2.weight rows {}, expected at least {min_joint_out}",
                joint_out.rows()
            )));
        }

        Ok(Self {
            embed,
            embed_vocab,
            d_pred,
            layers,
            final_norm_weight,
            final_norm_bias,
            joint_pred,
            joint_pred_bias,
            joint_out,
            joint_out_bias,
            joint_dim,
        })
    }

    pub fn d_pred(&self) -> usize {
        self.d_pred
    }

    pub fn joint_dim(&self) -> usize {
        self.joint_dim
    }

    /// Creates a fresh zero-initialized `KdaState` matching this decoder's layer geometry.
    pub fn new_state(&self) -> KdaState {
        let layers = self
            .layers
            .iter()
            .map(|l| KdaLayerState::with_dims(l.num_heads * l.head_dim * 3, l.num_heads, l.head_dim))
            .collect();
        KdaState { layers }
    }

    /// Advances the 2-layer KDA predictor by one token and projects into the joint space.
    pub fn step_predictor(&self, token_id: usize, state: &mut KdaState) -> Vec<f32> {
        let clamped_id = token_id.min(self.embed_vocab - 1);
        let mut x =
            self.embed[clamped_id * self.d_pred..(clamped_id + 1) * self.d_pred].to_vec();

        for (layer, layer_state) in self.layers.iter().zip(state.layers.iter_mut()) {
            layer.step(&mut x, layer_state);
        }

        let normed = layer_norm(
            &x,
            &self.final_norm_weight,
            self.final_norm_bias.as_deref(),
            LAYER_NORM_EPS,
        );
        linear_matvec(&self.joint_pred, self.joint_pred_bias.as_deref(), &normed)
    }

    /// Runs TDT greedy duration-skip decoding over projected encoder frames `enc_proj`
    /// (`[out_len, joint_dim]`) and returns emitted non-blank SentencePiece token IDs.
    pub fn decode_greedy(&self, enc_proj: &[f32], out_len: usize) -> Vec<usize> {
        if out_len == 0 || enc_proj.is_empty() {
            return Vec::new();
        }
        assert!(
            enc_proj.len() >= out_len * self.joint_dim,
            "decode_greedy enc_proj len {} < out_len ({out_len}) * joint_dim ({})",
            enc_proj.len(),
            self.joint_dim
        );

        let token_vocab_plus_blank = VOCAB_SIZE + 1;
        let mut state = self.new_state();
        let mut pred = self.step_predictor(BLANK_ID, &mut state);
        let mut hidden = vec![0.0f32; self.joint_dim];
        let mut tokens: Vec<usize> = Vec::new();

        let mut t = 0usize;
        while t < out_len {
            let enc_t = &enc_proj[t * self.joint_dim..(t + 1) * self.joint_dim];
            let mut emitted_this_frame = 0usize;

            loop {
                for i in 0..self.joint_dim {
                    hidden[i] = (enc_t[i] + pred[i]).max(0.0);
                }
                let logits = linear_matvec(&self.joint_out, self.joint_out_bias.as_deref(), &hidden);
                let token = argmax(&logits[..token_vocab_plus_blank]);
                let dur = argmax(&logits[token_vocab_plus_blank..]);

                if token != BLANK_ID {
                    tokens.push(token);
                    pred = self.step_predictor(token, &mut state);
                    emitted_this_frame += 1;
                    if dur > 0 || emitted_this_frame >= MAX_SYMBOLS_PER_FRAME {
                        t += dur.max(1);
                        break;
                    }
                } else {
                    t += dur.max(1);
                    break;
                }
            }
        }

        tokens
    }
}

#[inline]
fn argmax(xs: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activations_and_norms_are_finite_on_extremes() {
        for &z in &[-1.0e4_f32, -50.0, -1.0, 0.0, 1.0, 50.0, 1.0e4] {
            let sp = softplus(z);
            let sg = sigmoid(z);
            let sl = silu(z);
            assert!(sp.is_finite() && sp >= 0.0, "softplus({z}) = {sp}");
            assert!(sg.is_finite() && (0.0..=1.0).contains(&sg), "sigmoid({z}) = {sg}");
            assert!(sl.is_finite(), "silu({z}) = {sl}");
        }

        let mut v = vec![3.0, -4.0, 0.0, 5.0];
        let w = vec![1.0, 2.0, 0.5, 1.5];
        rms_norm_in_place(&mut v, &w, RMS_NORM_EPS);
        assert!(v.iter().all(|x| x.is_finite()));

        let mut zeros = vec![0.0f32; 8];
        l2_normalize_in_place(&mut zeros, L2_NORM_EPS);
        assert!(zeros.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn kda_step_math_is_finite_and_updates_memory() {
        let mut state = KdaState::new();
        let proj = KDA_PROJ_DIM;
        let q: Vec<f32> = (0..proj).map(|i| ((i as f32) * 0.13).sin()).collect();
        let k: Vec<f32> = (0..proj).map(|i| ((i as f32) * 0.29).cos()).collect();
        let v: Vec<f32> = (0..proj).map(|i| ((i as f32) * 0.07).sin() * 2.0).collect();
        let f: Vec<f32> = (0..proj).map(|i| (i as f32) * 0.02 - 3.0).collect();
        let a_log = vec![-0.5, 0.0, 0.2, -1.0, 0.5];
        let dt_bias = vec![0.1f32; proj];
        let beta = vec![0.5, 0.8, 0.2, 0.9, 0.4];

        for _ in 0..8 {
            let y = kda_step_math(
                &q,
                &k,
                &v,
                &f,
                &a_log,
                &dt_bias,
                &beta,
                &mut state.layers[0].memory,
                KDA_NUM_HEADS,
                KDA_HEAD_DIM,
            );
            assert_eq!(y.len(), proj);
            assert!(y.iter().all(|x| x.is_finite()));
            assert!(state.layers[0].memory.iter().all(|x| x.is_finite()));
        }
        assert!(state.layers[0].memory.iter().any(|&x| x.abs() > 1e-6));
        state.reset();
        assert!(state.layers[0].memory.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn kda_step_math_matches_exact_small_delta_rule() {
        // 1 head, head_dim = 2, orthogonal unit key k = [1, 0], q = [1, 0], v = [2, 3]
        // a_log = 0 => exp(a_log) = 1; f + dt_bias = 0 => softplus(0) = ln(2) => decay = 0.5
        // Starting from zero memory, beta = 0.5:
        // memory = 0 + (0.5 * [1, 0]^T) * [2, 3] = [[1.0, 1.5], [0, 0]]
        // readout = [1 * 1/sqrt(2), 0] @ memory = [1/sqrt(2), 1.5/sqrt(2)]
        let mut memory = vec![0.0f32; 4];
        let y = kda_step_math(
            &[1.0, 0.0],
            &[1.0, 0.0],
            &[2.0, 3.0],
            &[0.0, 0.0],
            &[0.0],
            &[0.0, 0.0],
            &[0.5],
            &mut memory,
            1,
            2,
        );
        let s = 1.0 / 2.0_f32.sqrt();
        assert!((memory[0] - 1.0).abs() < 1e-5);
        assert!((memory[1] - 1.5).abs() < 1e-5);
        assert!((y[0] - 1.0 * s).abs() < 1e-5);
        assert!((y[1] - 1.5 * s).abs() < 1e-5);
    }

    #[test]
    fn greedy_decoder_handles_duration_skip_and_symbol_cap() {
        // Minimal 0-layer synthetic decoder to test TDT loop invariants directly.
        let joint_dim = 2;
        let out_rows = (VOCAB_SIZE + 1) + TDT_NUM_DURATIONS;
        let mut joint_out_bias = vec![-10.0f32; out_rows];
        // Always prefer token 42 with duration 0 => must cap at MAX_SYMBOLS_PER_FRAME per frame.
        joint_out_bias[42] = 5.0;
        joint_out_bias[VOCAB_SIZE + 1] = 5.0; // dur = 0

        let decoder = HaasDecoder {
            embed: vec![0.0f32; (VOCAB_SIZE + 1) * 2],
            embed_vocab: VOCAB_SIZE + 1,
            d_pred: 2,
            layers: Vec::new(),
            final_norm_weight: vec![1.0, 1.0],
            final_norm_bias: None,
            joint_pred: LinearWeight::F32 {
                data: vec![0.0f32; joint_dim * 2],
                rows: joint_dim,
                cols: 2,
            },
            joint_pred_bias: None,
            joint_out: LinearWeight::F32 {
                data: vec![0.0f32; out_rows * joint_dim],
                rows: out_rows,
                cols: joint_dim,
            },
            joint_out_bias: Some(joint_out_bias),
            joint_dim,
        };

        let enc_proj = vec![0.0f32; 2 * joint_dim]; // 2 frames
        let tokens = decoder.decode_greedy(&enc_proj, 2);
        assert_eq!(tokens.len(), 2 * MAX_SYMBOLS_PER_FRAME);
        assert!(tokens.iter().all(|&t| t == 42));
    }
}
