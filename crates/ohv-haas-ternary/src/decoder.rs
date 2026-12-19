//! 2-layer Kimi Delta Attention (KDA) linear-RNN Predictor + TDT Joint + Greedy
//! Duration-Skip Decoder matching `StudioYebisu-ship-it/Haas-ja-v1.0-Ternary` and
//! `Haas-ja-v1.5-Ternary-4bit` (`haas.py`).

use crate::tokenizer::{BLANK_ID, VOCAB_SIZE};
use crate::weights::{HaasWeights, LinearWeight};
use crate::HaasError;

/// Transcription style selector for Haas-ja-v1.5 models carrying `mode_tags.prednet_term`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TranscriptMode {
    /// Faithful verbatim transcript (default; supported by both v1.0 and v1.5).
    #[default]
    Verbatim,
    /// Intended / disfluency-cleaned transcript (requires v1.5 `mode_tags.prednet_term`).
    Intended,
}

impl TranscriptMode {
    /// Returns the canonical lowercase mode identifier (`"verbatim"` or `"intended"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Verbatim => "verbatim",
            Self::Intended => "intended",
        }
    }

    /// Parses a mode name case-insensitively after trimming surrounding ASCII/Unicode whitespace.
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "verbatim" => Some(Self::Verbatim),
            "intended" => Some(Self::Intended),
            _ => None,
        }
    }
}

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

/// Pre-allocated scratch buffers for zero-allocation KDA predictor + TDT greedy decoding.
#[derive(Debug, Clone)]
pub struct DecoderScratch {
    state: KdaState,
    x: Vec<f32>,
    h: Vec<f32>,
    qkv: Vec<f32>,
    qkv_conv: Vec<f32>,
    f_mid: Vec<f32>,
    f: Vec<f32>,
    beta: Vec<f32>,
    y: Vec<f32>,
    g_mid: Vec<f32>,
    gate: Vec<f32>,
    layer_out: Vec<f32>,
    normed: Vec<f32>,
    pred: Vec<f32>,
    hidden: Vec<f32>,
    logits: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    pred_v: Vec<f32>,
    err: Vec<f32>,
}

impl DecoderScratch {
    pub fn for_decoder(decoder: &HaasDecoder) -> Self {
        let max_proj = decoder
            .layers
            .iter()
            .map(|l| l.num_heads * l.head_dim)
            .max()
            .unwrap_or(KDA_PROJ_DIM);
        let max_qkv = max_proj * 3;
        let max_heads = decoder
            .layers
            .iter()
            .map(|l| l.num_heads)
            .max()
            .unwrap_or(KDA_NUM_HEADS);
        let max_head_dim = decoder
            .layers
            .iter()
            .map(|l| l.head_dim)
            .max()
            .unwrap_or(KDA_HEAD_DIM);
        let max_f_mid = decoder
            .layers
            .iter()
            .map(|l| l.f_proj_0.rows())
            .max()
            .unwrap_or(0);
        let max_g_mid = decoder
            .layers
            .iter()
            .map(|l| l.g_proj_0.rows())
            .max()
            .unwrap_or(0);

        Self {
            state: decoder.new_state(),
            x: vec![0.0f32; decoder.d_pred],
            h: vec![0.0f32; decoder.d_pred],
            qkv: vec![0.0f32; max_qkv],
            qkv_conv: vec![0.0f32; max_qkv],
            f_mid: vec![0.0f32; max_f_mid],
            f: vec![0.0f32; max_proj],
            beta: vec![0.0f32; max_heads],
            y: vec![0.0f32; max_proj],
            g_mid: vec![0.0f32; max_g_mid],
            gate: vec![0.0f32; max_proj],
            layer_out: vec![0.0f32; decoder.d_pred],
            normed: vec![0.0f32; decoder.d_pred],
            pred: vec![0.0f32; decoder.joint_dim],
            hidden: vec![0.0f32; decoder.joint_dim],
            logits: vec![0.0f32; decoder.joint_out.rows()],
            q_norm: vec![0.0f32; max_head_dim],
            k_norm: vec![0.0f32; max_head_dim],
            pred_v: vec![0.0f32; max_head_dim],
            err: vec![0.0f32; max_head_dim],
        }
    }

    pub fn reset(&mut self) {
        self.state.reset();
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

/// Zero-allocation LayerNorm over a 1D feature vector with optional affine bias.
pub fn layer_norm_into(x: &[f32], weight: &[f32], bias: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(out.len(), n);
    debug_assert_eq!(weight.len(), n);
    if n == 0 {
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if n >= 8
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: AVX2 + FMA checked above; x, weight, out all have length n.
        unsafe { layer_norm_into_avx2(x, weight, bias, eps, out) };
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if n >= 4 {
        // SAFETY: NEON is mandatory on aarch64; x, weight, out all have length n.
        unsafe { layer_norm_into_neon(x, weight, bias, eps, out) };
        return;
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

    if let Some(b) = bias {
        for i in 0..n {
            out[i] = (x[i] - mean) * inv_std * weight[i] + b[i];
        }
    } else {
        for i in 0..n {
            out[i] = (x[i] - mean) * inv_std * weight[i];
        }
    }
}

/// Standard LayerNorm over a 1D feature vector with optional affine bias.
pub fn layer_norm(x: &[f32], weight: &[f32], bias: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    layer_norm_into(x, weight, bias, eps, &mut out);
    out
}

/// In-place RMSNorm: `x[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]`.
pub fn rms_norm_in_place(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len();
    if n == 0 {
        return;
    }
    debug_assert_eq!(weight.len(), n);
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if n >= 8
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: AVX2 + FMA checked above; x and weight have equal length n.
        unsafe { rms_norm_in_place_avx2(x, weight, eps) };
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if n >= 4 {
        // SAFETY: NEON is mandatory on aarch64; x and weight have equal length n.
        unsafe { rms_norm_in_place_neon(x, weight, eps) };
        return;
    }
    let ms = x.iter().map(|&v| v * v).sum::<f32>() / (n as f32);
    let inv_rms = 1.0 / (ms + eps).sqrt();
    for i in 0..n {
        x[i] = x[i] * inv_rms * weight[i];
    }
}

/// In-place L2 normalization matching `a * torch.rsqrt(a.square().sum(-1, keepdim=True) + eps)`.
pub fn l2_normalize_in_place(x: &mut [f32], eps: f32) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if x.len() >= 8
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: AVX2 + FMA checked above.
        unsafe { l2_normalize_in_place_avx2(x, eps) };
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if x.len() >= 4 {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { l2_normalize_in_place_neon(x, eps) };
        return;
    }
    let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (sum_sq + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// In-place gated sigmoid multiply: `y[i] *= sigmoid(gate[i])`.
#[inline]
fn sigmoid_mul_in_place(y: &mut [f32], gate: &[f32]) {
    debug_assert_eq!(y.len(), gate.len());
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if y.len() >= 8
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: AVX2 + FMA checked above; y and gate have equal length.
        unsafe { sigmoid_mul_in_place_avx2(y, gate) };
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if y.len() >= 4 {
        // SAFETY: NEON is mandatory on aarch64; y and gate have equal length.
        unsafe { sigmoid_mul_in_place_neon(y, gate) };
        return;
    }
    for (yi, &gi) in y.iter_mut().zip(gate.iter()) {
        *yi *= sigmoid(gi);
    }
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

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn rms_norm_in_place_avx2(x: &mut [f32], weight: &[f32], eps: f32) {
    use std::arch::x86_64::*;
    let n = x.len();
    let xp = x.as_mut_ptr();
    let wp = weight.as_ptr();
    let mut sum_v = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(xp.add(i));
        sum_v = _mm256_fmadd_ps(v, v, sum_v);
        i += 8;
    }
    let mut sum_sq = hsum256_ps(sum_v);
    while i < n {
        let v = *xp.add(i);
        sum_sq += v * v;
        i += 1;
    }
    let inv_rms = 1.0 / (sum_sq / (n as f32) + eps).sqrt();
    let inv_v = _mm256_set1_ps(inv_rms);
    let mut j = 0usize;
    while j + 8 <= n {
        let v = _mm256_loadu_ps(xp.add(j));
        let w = _mm256_loadu_ps(wp.add(j));
        _mm256_storeu_ps(xp.add(j), _mm256_mul_ps(_mm256_mul_ps(v, inv_v), w));
        j += 8;
    }
    while j < n {
        *xp.add(j) = (*xp.add(j)) * inv_rms * (*wp.add(j));
        j += 1;
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn l2_normalize_in_place_avx2(x: &mut [f32], eps: f32) {
    use std::arch::x86_64::*;
    let n = x.len();
    let xp = x.as_mut_ptr();
    let mut sum_v = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(xp.add(i));
        sum_v = _mm256_fmadd_ps(v, v, sum_v);
        i += 8;
    }
    let mut sum_sq = hsum256_ps(sum_v);
    while i < n {
        let v = *xp.add(i);
        sum_sq += v * v;
        i += 1;
    }
    let inv = 1.0 / (sum_sq + eps).sqrt();
    let inv_v = _mm256_set1_ps(inv);
    let mut j = 0usize;
    while j + 8 <= n {
        let v = _mm256_loadu_ps(xp.add(j));
        _mm256_storeu_ps(xp.add(j), _mm256_mul_ps(v, inv_v));
        j += 8;
    }
    while j < n {
        *xp.add(j) *= inv;
        j += 1;
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn silu_in_place_avx2(data: &mut [f32]) {
    use std::arch::x86_64::*;
    let lo_clamp = _mm256_set1_ps(-88.0);
    let hi_clamp = _mm256_set1_ps(88.0);
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2 = _mm256_set1_ps(std::f32::consts::LN_2);
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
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
        let nx = _mm256_max_ps(lo_clamp, _mm256_min_ps(hi_clamp, _mm256_sub_ps(zero, x)));
        let kf = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(nx, log2e),
        );
        let r = _mm256_fnmadd_ps(kf, ln2, nx);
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

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn layer_norm_into_avx2(
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let n = x.len();
    let xp = x.as_ptr();
    let wp = weight.as_ptr();
    let op = out.as_mut_ptr();

    let mut sum_v = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        sum_v = _mm256_add_ps(sum_v, _mm256_loadu_ps(xp.add(i)));
        i += 8;
    }
    let mut sum = hsum256_ps(sum_v);
    while i < n {
        sum += *xp.add(i);
        i += 1;
    }
    let mean = sum / (n as f32);
    let mean_v = _mm256_set1_ps(mean);

    let mut var_v = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 8 <= n {
        let d = _mm256_sub_ps(_mm256_loadu_ps(xp.add(j)), mean_v);
        var_v = _mm256_fmadd_ps(d, d, var_v);
        j += 8;
    }
    let mut var_sum = hsum256_ps(var_v);
    while j < n {
        let d = *xp.add(j) - mean;
        var_sum += d * d;
        j += 1;
    }
    let inv_std = 1.0 / (var_sum / (n as f32) + eps).sqrt();
    let inv_v = _mm256_set1_ps(inv_std);

    let mut k = 0usize;
    if let Some(b) = bias {
        let bp = b.as_ptr();
        while k + 8 <= n {
            let norm = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xp.add(k)), mean_v), inv_v);
            let y = _mm256_fmadd_ps(norm, _mm256_loadu_ps(wp.add(k)), _mm256_loadu_ps(bp.add(k)));
            _mm256_storeu_ps(op.add(k), y);
            k += 8;
        }
        while k < n {
            *op.add(k) = (*xp.add(k) - mean) * inv_std * (*wp.add(k)) + (*bp.add(k));
            k += 1;
        }
    } else {
        while k + 8 <= n {
            let norm = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xp.add(k)), mean_v), inv_v);
            let y = _mm256_mul_ps(norm, _mm256_loadu_ps(wp.add(k)));
            _mm256_storeu_ps(op.add(k), y);
            k += 8;
        }
        while k < n {
            *op.add(k) = (*xp.add(k) - mean) * inv_std * (*wp.add(k));
            k += 1;
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn sigmoid_mul_in_place_avx2(y: &mut [f32], gate: &[f32]) {
    use std::arch::x86_64::*;
    let lo_clamp = _mm256_set1_ps(-88.0);
    let hi_clamp = _mm256_set1_ps(88.0);
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2 = _mm256_set1_ps(std::f32::consts::LN_2);
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let c2 = _mm256_set1_ps(0.5);
    let c3 = _mm256_set1_ps(0.16666667);
    let c4 = _mm256_set1_ps(0.041666668);
    let c5 = _mm256_set1_ps(0.008333334);
    let bias127 = _mm256_set1_epi32(127);

    let n = y.len();
    let yp = y.as_mut_ptr();
    let gp = gate.as_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let g = _mm256_loadu_ps(gp.add(i));
        let ng = _mm256_max_ps(lo_clamp, _mm256_min_ps(hi_clamp, _mm256_sub_ps(zero, g)));
        let kf = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(ng, log2e),
        );
        let r = _mm256_fnmadd_ps(kf, ln2, ng);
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
        let exp_ng = _mm256_mul_ps(poly, pow2k);
        let yv = _mm256_loadu_ps(yp.add(i));
        let out = _mm256_div_ps(yv, _mm256_add_ps(one, exp_ng));
        _mm256_storeu_ps(yp.add(i), out);
        i += 8;
    }
    while i < n {
        *yp.add(i) *= sigmoid(*gp.add(i));
        i += 1;
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
unsafe fn layer_norm_into_neon(
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    let n = x.len();
    let xp = x.as_ptr();
    let wp = weight.as_ptr();
    let op = out.as_mut_ptr();

    let mut sum_v = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        sum_v = vaddq_f32(sum_v, vld1q_f32(xp.add(i)));
        i += 4;
    }
    let mut sum = vaddvq_f32(sum_v);
    while i < n {
        sum += *xp.add(i);
        i += 1;
    }
    let mean = sum / (n as f32);
    let mean_v = vdupq_n_f32(mean);

    let mut var_v = vdupq_n_f32(0.0);
    let mut j = 0usize;
    while j + 4 <= n {
        let d = vsubq_f32(vld1q_f32(xp.add(j)), mean_v);
        var_v = vfmaq_f32(var_v, d, d);
        j += 4;
    }
    let mut var_sum = vaddvq_f32(var_v);
    while j < n {
        let d = *xp.add(j) - mean;
        var_sum += d * d;
        j += 1;
    }
    let inv_std = 1.0 / (var_sum / (n as f32) + eps).sqrt();
    let inv_v = vdupq_n_f32(inv_std);

    let mut k = 0usize;
    if let Some(b) = bias {
        let bp = b.as_ptr();
        while k + 4 <= n {
            let norm = vmulq_f32(vsubq_f32(vld1q_f32(xp.add(k)), mean_v), inv_v);
            let y = vfmaq_f32(vld1q_f32(bp.add(k)), norm, vld1q_f32(wp.add(k)));
            vst1q_f32(op.add(k), y);
            k += 4;
        }
        while k < n {
            *op.add(k) = (*xp.add(k) - mean) * inv_std * (*wp.add(k)) + (*bp.add(k));
            k += 1;
        }
    } else {
        while k + 4 <= n {
            let norm = vmulq_f32(vsubq_f32(vld1q_f32(xp.add(k)), mean_v), inv_v);
            let y = vmulq_f32(norm, vld1q_f32(wp.add(k)));
            vst1q_f32(op.add(k), y);
            k += 4;
        }
        while k < n {
            *op.add(k) = (*xp.add(k) - mean) * inv_std * (*wp.add(k));
            k += 1;
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
unsafe fn rms_norm_in_place_neon(x: &mut [f32], weight: &[f32], eps: f32) {
    use std::arch::aarch64::*;
    let n = x.len();
    let xp = x.as_mut_ptr();
    let wp = weight.as_ptr();
    let mut sum_v = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let v = vld1q_f32(xp.add(i));
        sum_v = vfmaq_f32(sum_v, v, v);
        i += 4;
    }
    let mut sum_sq = vaddvq_f32(sum_v);
    while i < n {
        let v = *xp.add(i);
        sum_sq += v * v;
        i += 1;
    }
    let inv_rms = 1.0 / (sum_sq / (n as f32) + eps).sqrt();
    let inv_v = vdupq_n_f32(inv_rms);
    let mut j = 0usize;
    while j + 4 <= n {
        let v = vld1q_f32(xp.add(j));
        let w = vld1q_f32(wp.add(j));
        vst1q_f32(xp.add(j), vmulq_f32(vmulq_f32(v, inv_v), w));
        j += 4;
    }
    while j < n {
        *xp.add(j) = (*xp.add(j)) * inv_rms * (*wp.add(j));
        j += 1;
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
unsafe fn l2_normalize_in_place_neon(x: &mut [f32], eps: f32) {
    use std::arch::aarch64::*;
    let n = x.len();
    let xp = x.as_mut_ptr();
    let mut sum_v = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let v = vld1q_f32(xp.add(i));
        sum_v = vfmaq_f32(sum_v, v, v);
        i += 4;
    }
    let mut sum_sq = vaddvq_f32(sum_v);
    while i < n {
        let v = *xp.add(i);
        sum_sq += v * v;
        i += 1;
    }
    let inv = 1.0 / (sum_sq + eps).sqrt();
    let inv_v = vdupq_n_f32(inv);
    let mut j = 0usize;
    while j + 4 <= n {
        let v = vld1q_f32(xp.add(j));
        vst1q_f32(xp.add(j), vmulq_f32(v, inv_v));
        j += 4;
    }
    while j < n {
        *xp.add(j) *= inv;
        j += 1;
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[inline]
unsafe fn fast_exp_neon(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let lo_clamp = vdupq_n_f32(-88.0);
    let hi_clamp = vdupq_n_f32(88.0);
    let log2e = vdupq_n_f32(std::f32::consts::LOG2_E);
    let ln2 = vdupq_n_f32(std::f32::consts::LN_2);
    let one = vdupq_n_f32(1.0);
    let c2 = vdupq_n_f32(0.5);
    let c3 = vdupq_n_f32(0.16666667);
    let c4 = vdupq_n_f32(0.041666668);
    let c5 = vdupq_n_f32(0.008333334);
    let bias127 = vdupq_n_s32(127);

    let xc = vmaxq_f32(lo_clamp, vminq_f32(hi_clamp, x));
    let kf = vrndnq_f32(vmulq_f32(xc, log2e));
    let r = vfmsq_f32(xc, kf, ln2);
    let poly = vfmaq_f32(
        one,
        r,
        vfmaq_f32(c2, r, vfmaq_f32(c3, r, vfmaq_f32(c4, r, c5))),
    );
    let poly = vfmaq_f32(one, r, poly);
    let pow2k = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtnq_s32_f32(kf), bias127)));
    vmulq_f32(poly, pow2k)
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
unsafe fn silu_in_place_neon(data: &mut [f32]) {
    use std::arch::aarch64::*;
    let one = vdupq_n_f32(1.0);
    let n = data.len();
    let ptr = data.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        let x = vld1q_f32(ptr.add(i));
        let exp_nx = fast_exp_neon(vnegq_f32(x));
        let out = vdivq_f32(x, vaddq_f32(one, exp_nx));
        vst1q_f32(ptr.add(i), out);
        i += 4;
    }
    while i < n {
        let v = *ptr.add(i);
        *ptr.add(i) = silu(v);
        i += 1;
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
unsafe fn sigmoid_mul_in_place_neon(y: &mut [f32], gate: &[f32]) {
    use std::arch::aarch64::*;
    let one = vdupq_n_f32(1.0);
    let n = y.len();
    let yp = y.as_mut_ptr();
    let gp = gate.as_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        let g = vld1q_f32(gp.add(i));
        let exp_ng = fast_exp_neon(vnegq_f32(g));
        let yv = vld1q_f32(yp.add(i));
        let out = vdivq_f32(yv, vaddq_f32(one, exp_ng));
        vst1q_f32(yp.add(i), out);
        i += 4;
    }
    while i < n {
        *yp.add(i) *= sigmoid(*gp.add(i));
        i += 1;
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
unsafe fn kda_head_fused_neon(
    q_norm: &[f32],
    k_norm: &[f32],
    v_h: &[f32],
    f_h: &[f32],
    dt_bias: &[f32],
    dt_base: usize,
    dt_mode: u8,
    a_exp: f32,
    beta_h: f32,
    q_scale: f32,
    mem_h: &mut [f32],
    pred_v: &mut [f32],
    err: &mut [f32],
    y_h: &mut [f32],
    head_dim: usize,
) {
    use std::arch::aarch64::*;

    pred_v.fill(0.0);
    y_h.fill(0.0);

    let mp = mem_h.as_mut_ptr();
    let pvp = pred_v.as_mut_ptr();
    let ep = err.as_mut_ptr();
    let vp = v_h.as_ptr();
    let yp = y_h.as_mut_ptr();

    for ki in 0..head_dim {
        let dt_b = match dt_mode {
            1 => *dt_bias.get_unchecked(dt_base + ki),
            2 => *dt_bias.get_unchecked(dt_base),
            3 => *dt_bias.get_unchecked(ki),
            _ => 0.0,
        };
        let decay_factor = (-a_exp * softplus(*f_h.get_unchecked(ki) + dt_b)).exp();
        let kk = *k_norm.get_unchecked(ki);

        let dec_v = vdupq_n_f32(decay_factor);
        let kk_v = vdupq_n_f32(kk);
        let row = mp.add(ki * head_dim);

        let mut vi = 0usize;
        while vi + 4 <= head_dim {
            let m = vmulq_f32(vld1q_f32(row.add(vi)), dec_v);
            vst1q_f32(row.add(vi), m);
            let pv = vfmaq_f32(vld1q_f32(pvp.add(vi)), m, kk_v);
            vst1q_f32(pvp.add(vi), pv);
            vi += 4;
        }
        while vi < head_dim {
            let m = (*row.add(vi)) * decay_factor;
            *row.add(vi) = m;
            *pvp.add(vi) += m * kk;
            vi += 1;
        }
    }

    {
        let mut vi = 0usize;
        while vi + 4 <= head_dim {
            let e = vsubq_f32(vld1q_f32(vp.add(vi)), vld1q_f32(pvp.add(vi)));
            vst1q_f32(ep.add(vi), e);
            vi += 4;
        }
        while vi < head_dim {
            *ep.add(vi) = (*vp.add(vi)) - (*pvp.add(vi));
            vi += 1;
        }
    }

    for ki in 0..head_dim {
        let bk = beta_h * (*k_norm.get_unchecked(ki));
        let qk = (*q_norm.get_unchecked(ki)) * q_scale;

        let bk_v = vdupq_n_f32(bk);
        let qk_v = vdupq_n_f32(qk);
        let row = mp.add(ki * head_dim);

        let mut vi = 0usize;
        while vi + 4 <= head_dim {
            let m = vfmaq_f32(vld1q_f32(row.add(vi)), bk_v, vld1q_f32(ep.add(vi)));
            vst1q_f32(row.add(vi), m);
            let yv = vfmaq_f32(vld1q_f32(yp.add(vi)), m, qk_v);
            vst1q_f32(yp.add(vi), yv);
            vi += 4;
        }
        while vi < head_dim {
            let m = (*row.add(vi)) + bk * (*ep.add(vi));
            *row.add(vi) = m;
            *yp.add(vi) += m * qk;
            vi += 1;
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn kda_head_fused_avx2(
    q_norm: &[f32],
    k_norm: &[f32],
    v_h: &[f32],
    f_h: &[f32],
    dt_bias: &[f32],
    dt_base: usize,
    dt_mode: u8,
    a_exp: f32,
    beta_h: f32,
    q_scale: f32,
    mem_h: &mut [f32],
    pred_v: &mut [f32],
    err: &mut [f32],
    y_h: &mut [f32],
    head_dim: usize,
) {
    use std::arch::x86_64::*;

    pred_v.fill(0.0);
    y_h.fill(0.0);

    let mp = mem_h.as_mut_ptr();
    let pvp = pred_v.as_mut_ptr();
    let ep = err.as_mut_ptr();
    let vp = v_h.as_ptr();
    let yp = y_h.as_mut_ptr();

    // Fused Pass 1: decay memory row in-place AND accumulate pred_v = sum_ki(mem[ki] * k_norm[ki])
    for ki in 0..head_dim {
        let dt_b = match dt_mode {
            1 => *dt_bias.get_unchecked(dt_base + ki),
            2 => *dt_bias.get_unchecked(dt_base),
            3 => *dt_bias.get_unchecked(ki),
            _ => 0.0,
        };
        let decay_factor = (-a_exp * softplus(*f_h.get_unchecked(ki) + dt_b)).exp();
        let kk = *k_norm.get_unchecked(ki);

        let dec_v = _mm256_set1_ps(decay_factor);
        let kk_v = _mm256_set1_ps(kk);
        let row = mp.add(ki * head_dim);

        let mut vi = 0usize;
        while vi + 8 <= head_dim {
            let m = _mm256_mul_ps(_mm256_loadu_ps(row.add(vi)), dec_v);
            _mm256_storeu_ps(row.add(vi), m);
            let pv = _mm256_fmadd_ps(m, kk_v, _mm256_loadu_ps(pvp.add(vi)));
            _mm256_storeu_ps(pvp.add(vi), pv);
            vi += 8;
        }
        while vi < head_dim {
            let m = (*row.add(vi)) * decay_factor;
            *row.add(vi) = m;
            *pvp.add(vi) += m * kk;
            vi += 1;
        }
    }

    // Delta-rule residual error: err = v_h - pred_v
    {
        let mut vi = 0usize;
        while vi + 8 <= head_dim {
            let e = _mm256_sub_ps(_mm256_loadu_ps(vp.add(vi)), _mm256_loadu_ps(pvp.add(vi)));
            _mm256_storeu_ps(ep.add(vi), e);
            vi += 8;
        }
        while vi < head_dim {
            *ep.add(vi) = (*vp.add(vi)) - (*pvp.add(vi));
            vi += 1;
        }
    }

    // Fused Pass 2: rank-1 memory update AND query readout y_h = sum_ki(mem[ki] * q_norm[ki] * q_scale)
    for ki in 0..head_dim {
        let bk = beta_h * (*k_norm.get_unchecked(ki));
        let qk = (*q_norm.get_unchecked(ki)) * q_scale;

        let bk_v = _mm256_set1_ps(bk);
        let qk_v = _mm256_set1_ps(qk);
        let row = mp.add(ki * head_dim);

        let mut vi = 0usize;
        while vi + 8 <= head_dim {
            let m = _mm256_fmadd_ps(
                bk_v,
                _mm256_loadu_ps(ep.add(vi)),
                _mm256_loadu_ps(row.add(vi)),
            );
            _mm256_storeu_ps(row.add(vi), m);
            let yv = _mm256_fmadd_ps(m, qk_v, _mm256_loadu_ps(yp.add(vi)));
            _mm256_storeu_ps(yp.add(vi), yv);
            vi += 8;
        }
        while vi < head_dim {
            let m = (*row.add(vi)) + bk * (*ep.add(vi));
            *row.add(vi) = m;
            *yp.add(vi) += m * qk;
            vi += 1;
        }
    }
}

/// Zero-allocation fused 2-pass KDA step writing output into `y`.
#[allow(clippy::too_many_arguments)]
pub fn kda_step_math_into(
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
    q_norm: &mut [f32],
    k_norm: &mut [f32],
    pred_v: &mut [f32],
    err: &mut [f32],
    y: &mut [f32],
) {
    let proj_dim = num_heads * head_dim;
    assert_eq!(q.len(), proj_dim, "kda_step_math q length mismatch");
    assert_eq!(k.len(), proj_dim, "kda_step_math k length mismatch");
    assert_eq!(v.len(), proj_dim, "kda_step_math v length mismatch");
    assert_eq!(f.len(), proj_dim, "kda_step_math f length mismatch");
    assert_eq!(
        a_log.len(),
        num_heads,
        "kda_step_math a_log length mismatch"
    );
    assert_eq!(beta.len(), num_heads, "kda_step_math beta length mismatch");
    assert_eq!(
        memory.len(),
        num_heads * head_dim * head_dim,
        "kda_step_math memory length mismatch"
    );
    assert_eq!(y.len(), proj_dim, "kda_step_math y length mismatch");

    let q_scale = if head_dim == KDA_HEAD_DIM {
        KDA_Q_SCALE
    } else {
        1.0 / (head_dim as f32).sqrt()
    };

    let dt_mode: u8 = if dt_bias.len() == proj_dim {
        1
    } else if dt_bias.len() == num_heads {
        2
    } else if dt_bias.len() == head_dim {
        3
    } else {
        0
    };

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let use_avx2 = head_dim >= 8
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma");

    let qn = &mut q_norm[..head_dim];
    let kn = &mut k_norm[..head_dim];
    let pv = &mut pred_v[..head_dim];
    let er = &mut err[..head_dim];

    for h in 0..num_heads {
        let base = h * head_dim;
        qn.copy_from_slice(&q[base..base + head_dim]);
        kn.copy_from_slice(&k[base..base + head_dim]);
        l2_normalize_in_place(qn, L2_NORM_EPS);
        l2_normalize_in_place(kn, L2_NORM_EPS);

        let v_h = &v[base..base + head_dim];
        let f_h = &f[base..base + head_dim];
        let a_exp = a_log[h].exp();
        let beta_h = beta[h];
        let mem_h = &mut memory[h * head_dim * head_dim..(h + 1) * head_dim * head_dim];
        let y_h = &mut y[base..base + head_dim];

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if use_avx2 {
            let dt_base = if dt_mode == 1 { base } else { h };
            // SAFETY: AVX2 + FMA checked above; all slices have verified lengths.
            unsafe {
                kda_head_fused_avx2(
                    qn, kn, v_h, f_h, dt_bias, dt_base, dt_mode, a_exp, beta_h, q_scale, mem_h, pv,
                    er, y_h, head_dim,
                );
            }
            continue;
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if head_dim >= 4 {
            let dt_base = if dt_mode == 1 { base } else { h };
            // SAFETY: NEON is mandatory on aarch64; all slices have verified lengths.
            unsafe {
                kda_head_fused_neon(
                    qn, kn, v_h, f_h, dt_bias, dt_base, dt_mode, a_exp, beta_h, q_scale, mem_h, pv,
                    er, y_h, head_dim,
                );
            }
            continue;
        }

        // Scalar fused 2-pass fallback.
        pv.fill(0.0);
        y_h.fill(0.0);
        for ki in 0..head_dim {
            let dt_b = match dt_mode {
                1 => dt_bias[base + ki],
                2 => dt_bias[h],
                3 => dt_bias[ki],
                _ => 0.0,
            };
            let decay_factor = (-a_exp * softplus(f_h[ki] + dt_b)).exp();
            let kk = kn[ki];
            let row = &mut mem_h[ki * head_dim..(ki + 1) * head_dim];
            for vi in 0..head_dim {
                let m = row[vi] * decay_factor;
                row[vi] = m;
                pv[vi] += m * kk;
            }
        }
        for vi in 0..head_dim {
            er[vi] = v_h[vi] - pv[vi];
        }
        for ki in 0..head_dim {
            let bk = beta_h * kn[ki];
            let qk = qn[ki] * q_scale;
            let row = &mut mem_h[ki * head_dim..(ki + 1) * head_dim];
            for vi in 0..head_dim {
                let m = row[vi] + bk * er[vi];
                row[vi] = m;
                y_h[vi] += m * qk;
            }
        }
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
    let mut y = vec![0.0f32; num_heads * head_dim];
    let mut q_norm = vec![0.0f32; head_dim];
    let mut k_norm = vec![0.0f32; head_dim];
    let mut pred_v = vec![0.0f32; head_dim];
    let mut err = vec![0.0f32; head_dim];
    kda_step_math_into(
        q,
        k,
        v,
        f,
        a_log,
        dt_bias,
        beta,
        memory,
        num_heads,
        head_dim,
        &mut q_norm,
        &mut k_norm,
        &mut pred_v,
        &mut err,
        &mut y,
    );
    y
}

/// Fast single-threaded 4-row-blocked SIMD `f32` matrix-vector product with fused bias:
/// `out[r] = dot(data[r*cols..(r+1)*cols], x) + bias[r]`.
///
/// Reuses `x` loads in registers across 4 output rows and saturates FMA pipelines with
/// 8 independent accumulators (4 rows x 2 vectors/row) without any Rayon synchronization.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn f32_matvec_4row_avx2(
    data: &[f32],
    rows: usize,
    cols: usize,
    bias: Option<&[f32]>,
    x: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let dp = data.as_ptr();
    let xp = x.as_ptr();
    let op = out.as_mut_ptr();
    let bp = bias.map(|b| b.as_ptr());

    let mut r = 0usize;
    while r + 4 <= rows {
        let rp0 = dp.add(r * cols);
        let rp1 = rp0.add(cols);
        let rp2 = rp0.add(2 * cols);
        let rp3 = rp0.add(3 * cols);

        let mut a00 = _mm256_setzero_ps();
        let mut a01 = _mm256_setzero_ps();
        let mut a10 = _mm256_setzero_ps();
        let mut a11 = _mm256_setzero_ps();
        let mut a20 = _mm256_setzero_ps();
        let mut a21 = _mm256_setzero_ps();
        let mut a30 = _mm256_setzero_ps();
        let mut a31 = _mm256_setzero_ps();

        let mut c = 0usize;
        while c + 16 <= cols {
            let x0 = _mm256_loadu_ps(xp.add(c));
            let x1 = _mm256_loadu_ps(xp.add(c + 8));

            a00 = _mm256_fmadd_ps(_mm256_loadu_ps(rp0.add(c)), x0, a00);
            a01 = _mm256_fmadd_ps(_mm256_loadu_ps(rp0.add(c + 8)), x1, a01);
            a10 = _mm256_fmadd_ps(_mm256_loadu_ps(rp1.add(c)), x0, a10);
            a11 = _mm256_fmadd_ps(_mm256_loadu_ps(rp1.add(c + 8)), x1, a11);
            a20 = _mm256_fmadd_ps(_mm256_loadu_ps(rp2.add(c)), x0, a20);
            a21 = _mm256_fmadd_ps(_mm256_loadu_ps(rp2.add(c + 8)), x1, a21);
            a30 = _mm256_fmadd_ps(_mm256_loadu_ps(rp3.add(c)), x0, a30);
            a31 = _mm256_fmadd_ps(_mm256_loadu_ps(rp3.add(c + 8)), x1, a31);

            c += 16;
        }
        while c + 8 <= cols {
            let x0 = _mm256_loadu_ps(xp.add(c));
            a00 = _mm256_fmadd_ps(_mm256_loadu_ps(rp0.add(c)), x0, a00);
            a10 = _mm256_fmadd_ps(_mm256_loadu_ps(rp1.add(c)), x0, a10);
            a20 = _mm256_fmadd_ps(_mm256_loadu_ps(rp2.add(c)), x0, a20);
            a30 = _mm256_fmadd_ps(_mm256_loadu_ps(rp3.add(c)), x0, a30);
            c += 8;
        }

        let mut s0 = hsum256_ps(_mm256_add_ps(a00, a01));
        let mut s1 = hsum256_ps(_mm256_add_ps(a10, a11));
        let mut s2 = hsum256_ps(_mm256_add_ps(a20, a21));
        let mut s3 = hsum256_ps(_mm256_add_ps(a30, a31));

        while c < cols {
            let xv = *xp.add(c);
            s0 += (*rp0.add(c)) * xv;
            s1 += (*rp1.add(c)) * xv;
            s2 += (*rp2.add(c)) * xv;
            s3 += (*rp3.add(c)) * xv;
            c += 1;
        }

        if let Some(b) = bp {
            s0 += *b.add(r);
            s1 += *b.add(r + 1);
            s2 += *b.add(r + 2);
            s3 += *b.add(r + 3);
        }

        *op.add(r) = s0;
        *op.add(r + 1) = s1;
        *op.add(r + 2) = s2;
        *op.add(r + 3) = s3;
        r += 4;
    }

    while r < rows {
        let rp = dp.add(r * cols);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut c = 0usize;
        while c + 16 <= cols {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(c)), _mm256_loadu_ps(xp.add(c)), a0);
            a1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(rp.add(c + 8)),
                _mm256_loadu_ps(xp.add(c + 8)),
                a1,
            );
            c += 16;
        }
        while c + 8 <= cols {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(c)), _mm256_loadu_ps(xp.add(c)), a0);
            c += 8;
        }
        let mut s = hsum256_ps(_mm256_add_ps(a0, a1));
        while c < cols {
            s += (*rp.add(c)) * (*xp.add(c));
            c += 1;
        }
        if let Some(b) = bp {
            s += *b.add(r);
        }
        *op.add(r) = s;
        r += 1;
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
unsafe fn f32_matvec_4row_neon(
    data: &[f32],
    rows: usize,
    cols: usize,
    bias: Option<&[f32]>,
    x: &[f32],
    out: &mut [f32],
) {
    use std::arch::aarch64::*;

    let dp = data.as_ptr();
    let xp = x.as_ptr();
    let op = out.as_mut_ptr();
    let bp = bias.map(|b| b.as_ptr());

    let mut r = 0usize;
    while r + 4 <= rows {
        let rp0 = dp.add(r * cols);
        let rp1 = rp0.add(cols);
        let rp2 = rp0.add(2 * cols);
        let rp3 = rp0.add(3 * cols);

        let mut a00 = vdupq_n_f32(0.0);
        let mut a01 = vdupq_n_f32(0.0);
        let mut a10 = vdupq_n_f32(0.0);
        let mut a11 = vdupq_n_f32(0.0);
        let mut a20 = vdupq_n_f32(0.0);
        let mut a21 = vdupq_n_f32(0.0);
        let mut a30 = vdupq_n_f32(0.0);
        let mut a31 = vdupq_n_f32(0.0);

        let mut c = 0usize;
        while c + 8 <= cols {
            let x0 = vld1q_f32(xp.add(c));
            let x1 = vld1q_f32(xp.add(c + 4));

            a00 = vfmaq_f32(a00, vld1q_f32(rp0.add(c)), x0);
            a01 = vfmaq_f32(a01, vld1q_f32(rp0.add(c + 4)), x1);
            a10 = vfmaq_f32(a10, vld1q_f32(rp1.add(c)), x0);
            a11 = vfmaq_f32(a11, vld1q_f32(rp1.add(c + 4)), x1);
            a20 = vfmaq_f32(a20, vld1q_f32(rp2.add(c)), x0);
            a21 = vfmaq_f32(a21, vld1q_f32(rp2.add(c + 4)), x1);
            a30 = vfmaq_f32(a30, vld1q_f32(rp3.add(c)), x0);
            a31 = vfmaq_f32(a31, vld1q_f32(rp3.add(c + 4)), x1);

            c += 8;
        }
        while c + 4 <= cols {
            let x0 = vld1q_f32(xp.add(c));
            a00 = vfmaq_f32(a00, vld1q_f32(rp0.add(c)), x0);
            a10 = vfmaq_f32(a10, vld1q_f32(rp1.add(c)), x0);
            a20 = vfmaq_f32(a20, vld1q_f32(rp2.add(c)), x0);
            a30 = vfmaq_f32(a30, vld1q_f32(rp3.add(c)), x0);
            c += 4;
        }

        let mut s0 = vaddvq_f32(vaddq_f32(a00, a01));
        let mut s1 = vaddvq_f32(vaddq_f32(a10, a11));
        let mut s2 = vaddvq_f32(vaddq_f32(a20, a21));
        let mut s3 = vaddvq_f32(vaddq_f32(a30, a31));

        while c < cols {
            let xv = *xp.add(c);
            s0 += (*rp0.add(c)) * xv;
            s1 += (*rp1.add(c)) * xv;
            s2 += (*rp2.add(c)) * xv;
            s3 += (*rp3.add(c)) * xv;
            c += 1;
        }

        if let Some(b) = bp {
            s0 += *b.add(r);
            s1 += *b.add(r + 1);
            s2 += *b.add(r + 2);
            s3 += *b.add(r + 3);
        }

        *op.add(r) = s0;
        *op.add(r + 1) = s1;
        *op.add(r + 2) = s2;
        *op.add(r + 3) = s3;
        r += 4;
    }

    while r < rows {
        let rp = dp.add(r * cols);
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c + 8 <= cols {
            a0 = vfmaq_f32(a0, vld1q_f32(rp.add(c)), vld1q_f32(xp.add(c)));
            a1 = vfmaq_f32(a1, vld1q_f32(rp.add(c + 4)), vld1q_f32(xp.add(c + 4)));
            c += 8;
        }
        while c + 4 <= cols {
            a0 = vfmaq_f32(a0, vld1q_f32(rp.add(c)), vld1q_f32(xp.add(c)));
            c += 4;
        }
        let mut s = vaddvq_f32(vaddq_f32(a0, a1));
        while c < cols {
            s += (*rp.add(c)) * (*xp.add(c));
            c += 1;
        }
        if let Some(b) = bp {
            s += *b.add(r);
        }
        *op.add(r) = s;
        r += 1;
    }
}

#[inline]
fn f32_matvec_into(
    data: &[f32],
    rows: usize,
    cols: usize,
    bias: Option<&[f32]>,
    x: &[f32],
    out: &mut [f32],
) {
    assert_eq!(x.len(), cols, "f32_matvec_into input length mismatch");
    assert_eq!(out.len(), rows, "f32_matvec_into output length mismatch");
    assert!(
        data.len() >= rows * cols,
        "f32_matvec_into weight length mismatch"
    );
    if let Some(b) = bias {
        assert!(b.len() >= rows, "f32_matvec_into bias length mismatch");
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if cols >= 8
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: AVX2 + FMA checked above; slice lengths asserted above.
        unsafe { f32_matvec_4row_avx2(data, rows, cols, bias, x, out) };
        return;
    }

    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if cols >= 4 {
        // SAFETY: NEON is mandatory on aarch64; slice lengths asserted above.
        unsafe { f32_matvec_4row_neon(data, rows, cols, bias, x, out) };
        return;
    }

    let mut r = 0usize;
    while r + 4 <= rows {
        let r0 = &data[r * cols..(r + 1) * cols];
        let r1 = &data[(r + 1) * cols..(r + 2) * cols];
        let r2 = &data[(r + 2) * cols..(r + 3) * cols];
        let r3 = &data[(r + 3) * cols..(r + 4) * cols];
        let (mut s0, mut s1, mut s2, mut s3) = match bias {
            Some(b) => (b[r], b[r + 1], b[r + 2], b[r + 3]),
            None => (0.0, 0.0, 0.0, 0.0),
        };
        for c in 0..cols {
            let xv = x[c];
            s0 += r0[c] * xv;
            s1 += r1[c] * xv;
            s2 += r2[c] * xv;
            s3 += r3[c] * xv;
        }
        out[r] = s0;
        out[r + 1] = s1;
        out[r + 2] = s2;
        out[r + 3] = s3;
        r += 4;
    }
    while r < rows {
        let row = &data[r * cols..(r + 1) * cols];
        let mut s = bias.map_or(0.0, |b| b[r]);
        for c in 0..cols {
            s += row[c] * x[c];
        }
        out[r] = s;
        r += 1;
    }
}

#[inline]
fn linear_matvec_into(w: &LinearWeight, bias: Option<&[f32]>, x: &[f32], out: &mut [f32]) {
    if let LinearWeight::F32 { data, rows, cols } = w {
        f32_matvec_into(data, *rows, *cols, bias, x, out);
        return;
    }
    w.matvec(x, out);
    if let Some(b) = bias {
        for (o, &bi) in out.iter_mut().zip(b.iter()) {
            *o += bi;
        }
    }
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

    #[allow(clippy::too_many_arguments)]
    fn step_with_scratch(
        &self,
        x: &mut [f32],
        state: &mut KdaLayerState,
        h: &mut [f32],
        qkv: &mut [f32],
        qkv_conv: &mut [f32],
        f_mid: &mut [f32],
        f: &mut [f32],
        beta: &mut [f32],
        y: &mut [f32],
        g_mid: &mut [f32],
        gate: &mut [f32],
        layer_out: &mut [f32],
        q_norm: &mut [f32],
        k_norm: &mut [f32],
        pred_v: &mut [f32],
        err: &mut [f32],
    ) {
        let proj_dim = self.num_heads * self.head_dim;
        let qkv_dim = proj_dim * 3;

        // 1. Pre-norm (LayerNorm, eps=1e-5)
        layer_norm_into(
            x,
            &self.norm_weight,
            self.norm_bias.as_deref(),
            LAYER_NORM_EPS,
            h,
        );

        // 2. Q, K, V projections written directly into contiguous `qkv[0..3*proj_dim]`
        linear_matvec_into(
            &self.q_proj,
            self.q_bias.as_deref(),
            h,
            &mut qkv[0..proj_dim],
        );
        linear_matvec_into(
            &self.k_proj,
            self.k_bias.as_deref(),
            h,
            &mut qkv[proj_dim..2 * proj_dim],
        );
        linear_matvec_into(
            &self.v_proj,
            self.v_bias.as_deref(),
            h,
            &mut qkv[2 * proj_dim..qkv_dim],
        );

        // 3. Causal depthwise Conv1d (width 4) with per-layer hist [960, 3] -> SiLU
        let qkv_c = &mut qkv_conv[..qkv_dim];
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
            qkv_c[c] = acc;
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 + FMA checked above.
            unsafe { silu_in_place_avx2(qkv_c) };
        } else {
            for v in qkv_c.iter_mut() {
                *v = silu(*v);
            }
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        // SAFETY: NEON is mandatory on aarch64.
        unsafe {
            silu_in_place_neon(qkv_c);
        }
        #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
        for v in qkv_c.iter_mut() {
            *v = silu(*v);
        }

        let q = &qkv_conv[0..proj_dim];
        let k = &qkv_conv[proj_dim..2 * proj_dim];
        let v = &qkv_conv[2 * proj_dim..qkv_dim];

        // 4. Decay gate f = f_proj.1(f_proj.0(h)) and beta = sigmoid(b_proj(h))
        let f_mid_slice = &mut f_mid[..self.f_proj_0.rows()];
        let f_slice = &mut f[..proj_dim];
        linear_matvec_into(
            &self.f_proj_0,
            self.f_proj_0_bias.as_deref(),
            h,
            f_mid_slice,
        );
        linear_matvec_into(
            &self.f_proj_1,
            self.f_proj_1_bias.as_deref(),
            f_mid_slice,
            f_slice,
        );

        let beta_slice = &mut beta[..self.num_heads];
        linear_matvec_into(&self.b_proj, self.b_bias.as_deref(), h, beta_slice);
        for b in beta_slice.iter_mut() {
            *b = sigmoid(*b);
        }

        // 5. Fused 2-pass KDA recurrent memory update & readout
        let y_slice = &mut y[..proj_dim];
        kda_step_math_into(
            q,
            k,
            v,
            f_slice,
            &self.a_log,
            &self.dt_bias,
            beta_slice,
            &mut state.memory,
            self.num_heads,
            self.head_dim,
            q_norm,
            k_norm,
            pred_v,
            err,
            y_slice,
        );

        // 6. Per-head RMSNorm (eps=1e-5)
        for head in 0..self.num_heads {
            let slice = &mut y_slice[head * self.head_dim..(head + 1) * self.head_dim];
            let w_slice = if self.o_norm_weight.len() == self.head_dim {
                &self.o_norm_weight[..]
            } else {
                &self.o_norm_weight[head * self.head_dim..(head + 1) * self.head_dim]
            };
            rms_norm_in_place(slice, w_slice, RMS_NORM_EPS);
        }

        // 7. Output gate: y = y * sigmoid(g_proj.1(g_proj.0(h)))
        let g_mid_slice = &mut g_mid[..self.g_proj_0.rows()];
        let gate_slice = &mut gate[..proj_dim];
        linear_matvec_into(
            &self.g_proj_0,
            self.g_proj_0_bias.as_deref(),
            h,
            g_mid_slice,
        );
        linear_matvec_into(
            &self.g_proj_1,
            self.g_proj_1_bias.as_deref(),
            g_mid_slice,
            gate_slice,
        );
        sigmoid_mul_in_place(y_slice, gate_slice);

        // 8. Output projection + residual connection: x += o_proj(y)
        linear_matvec_into(&self.o_proj, self.o_bias.as_deref(), y_slice, layer_out);
        for (xi, oi) in x.iter_mut().zip(layer_out.iter()) {
            *xi += *oi;
        }
    }
}

/// Complete 2-layer KDA linear-RNN Predictor + TDT Joint + Greedy Decoder.
pub struct HaasDecoder {
    embed: Vec<f32>,
    embed_vocab: usize,
    d_pred: usize,
    mode_tag_intended: Option<Vec<f32>>,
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

        let mode_tag_intended = weights.mode_tag_intended()?;
        if let Some(ref tag) = mode_tag_intended {
            if tag.len() != d_pred {
                return Err(HaasError::ShapeMismatch(format!(
                    "mode_tags.prednet_term len {}, expected d_pred ({d_pred})",
                    tag.len()
                )));
            }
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
            mode_tag_intended,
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

    /// Returns `true` when the loaded archive carries `mode_tags.prednet_term` for
    /// [`TranscriptMode::Intended`].
    pub fn supports_intended_mode(&self) -> bool {
        self.mode_tag_intended.is_some()
    }

    fn resolve_mode_tag(&self, mode: TranscriptMode) -> Result<Option<&[f32]>, HaasError> {
        match mode {
            TranscriptMode::Verbatim => Ok(None),
            TranscriptMode::Intended => match self.mode_tag_intended.as_deref() {
                Some(tag) => Ok(Some(tag)),
                None => Err(HaasError::InferenceError(
                    "model archive does not carry mode_tags.prednet_term".into(),
                )),
            },
        }
    }

    /// Creates a fresh zero-initialized `KdaState` matching this decoder's layer geometry.
    pub fn new_state(&self) -> KdaState {
        let layers = self
            .layers
            .iter()
            .map(|l| {
                KdaLayerState::with_dims(l.num_heads * l.head_dim * 3, l.num_heads, l.head_dim)
            })
            .collect();
        KdaState { layers }
    }

    /// Creates a reusable zero-allocation scratchpad for `decode_greedy_with_scratch`.
    pub fn new_scratch(&self) -> DecoderScratch {
        DecoderScratch::for_decoder(self)
    }

    /// Resets `scratch` and runs the initial `BLANK_ID` predictor step for chunked streaming.
    pub fn init_stream_scratch(
        &self,
        mode: TranscriptMode,
        scratch: &mut DecoderScratch,
    ) -> Result<(), HaasError> {
        let mode_tag = self.resolve_mode_tag(mode)?;
        scratch.reset();
        self.step_predictor_into(BLANK_ID, mode_tag, scratch);
        Ok(())
    }

    fn step_predictor_into(
        &self,
        token_id: usize,
        mode_tag: Option<&[f32]>,
        scratch: &mut DecoderScratch,
    ) {
        let clamped_id = token_id.min(self.embed_vocab - 1);
        scratch
            .x
            .copy_from_slice(&self.embed[clamped_id * self.d_pred..(clamped_id + 1) * self.d_pred]);
        if let Some(tag) = mode_tag {
            for (xi, &ti) in scratch.x.iter_mut().zip(tag.iter()) {
                *xi += ti;
            }
        }

        for (layer, layer_state) in self.layers.iter().zip(scratch.state.layers.iter_mut()) {
            layer.step_with_scratch(
                &mut scratch.x,
                layer_state,
                &mut scratch.h,
                &mut scratch.qkv,
                &mut scratch.qkv_conv,
                &mut scratch.f_mid,
                &mut scratch.f,
                &mut scratch.beta,
                &mut scratch.y,
                &mut scratch.g_mid,
                &mut scratch.gate,
                &mut scratch.layer_out,
                &mut scratch.q_norm,
                &mut scratch.k_norm,
                &mut scratch.pred_v,
                &mut scratch.err,
            );
        }

        layer_norm_into(
            &scratch.x,
            &self.final_norm_weight,
            self.final_norm_bias.as_deref(),
            LAYER_NORM_EPS,
            &mut scratch.normed,
        );
        linear_matvec_into(
            &self.joint_pred,
            self.joint_pred_bias.as_deref(),
            &scratch.normed,
            &mut scratch.pred,
        );
    }

    /// Advances the 2-layer KDA predictor by one token (in [`TranscriptMode::Verbatim`])
    /// and projects into the joint space.
    pub fn step_predictor(&self, token_id: usize, state: &mut KdaState) -> Vec<f32> {
        let mut scratch = self.new_scratch();
        std::mem::swap(&mut scratch.state, state);
        self.step_predictor_into(token_id, None, &mut scratch);
        std::mem::swap(&mut scratch.state, state);
        scratch.pred
    }

    /// Advances the 2-layer KDA predictor by one token with an explicit [`TranscriptMode`].
    pub fn step_predictor_with_mode(
        &self,
        token_id: usize,
        mode: TranscriptMode,
        state: &mut KdaState,
    ) -> Result<Vec<f32>, HaasError> {
        let mode_tag = self.resolve_mode_tag(mode)?;
        let mut scratch = self.new_scratch();
        std::mem::swap(&mut scratch.state, state);
        self.step_predictor_into(token_id, mode_tag, &mut scratch);
        std::mem::swap(&mut scratch.state, state);
        Ok(scratch.pred)
    }

    fn decode_frames_inner(
        &self,
        enc_proj: &[f32],
        frame_count: usize,
        start_t: usize,
        mode_tag: Option<&[f32]>,
        scratch: &mut DecoderScratch,
    ) -> (Vec<usize>, usize) {
        assert!(
            enc_proj.len() >= frame_count * self.joint_dim,
            "decode_greedy enc_proj len {} < frame_count ({frame_count}) * joint_dim ({})",
            enc_proj.len(),
            self.joint_dim
        );

        let prof = std::env::var_os("OHV_PROFILE").is_some();
        let mut pred_kda_ms = 0.0_f64;
        let mut joint_net_ms = 0.0_f64;
        let mut steps = 0usize;

        let token_vocab_plus_blank = VOCAB_SIZE + 1;
        let mut tokens: Vec<usize> = Vec::with_capacity(frame_count / 2 + 8);

        let mut t = start_t;
        while t < frame_count {
            let enc_t = &enc_proj[t * self.joint_dim..(t + 1) * self.joint_dim];
            let mut emitted_this_frame = 0usize;

            loop {
                steps += 1;
                let (token, dur) = if prof {
                    let s = std::time::Instant::now();
                    for i in 0..self.joint_dim {
                        scratch.hidden[i] = (enc_t[i] + scratch.pred[i]).max(0.0);
                    }
                    linear_matvec_into(
                        &self.joint_out,
                        self.joint_out_bias.as_deref(),
                        &scratch.hidden,
                        &mut scratch.logits,
                    );
                    let token = argmax(&scratch.logits[..token_vocab_plus_blank]);
                    let dur = argmax(&scratch.logits[token_vocab_plus_blank..]);
                    joint_net_ms += s.elapsed().as_secs_f64() * 1e3;
                    (token, dur)
                } else {
                    for i in 0..self.joint_dim {
                        scratch.hidden[i] = (enc_t[i] + scratch.pred[i]).max(0.0);
                    }
                    linear_matvec_into(
                        &self.joint_out,
                        self.joint_out_bias.as_deref(),
                        &scratch.hidden,
                        &mut scratch.logits,
                    );
                    let token = argmax(&scratch.logits[..token_vocab_plus_blank]);
                    let dur = argmax(&scratch.logits[token_vocab_plus_blank..]);
                    (token, dur)
                };

                if token != BLANK_ID {
                    tokens.push(token);
                    if prof {
                        let s = std::time::Instant::now();
                        self.step_predictor_into(token, mode_tag, scratch);
                        pred_kda_ms += s.elapsed().as_secs_f64() * 1e3;
                    } else {
                        self.step_predictor_into(token, mode_tag, scratch);
                    }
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

        if prof {
            eprintln!(
                "PROF_DEC steps={steps} emits={} pred_kda={pred_kda_ms:.1}ms joint={joint_net_ms:.1}ms",
                tokens.len()
            );
        }

        (tokens, t)
    }

    /// Runs TDT greedy duration-skip decoding (in [`TranscriptMode::Verbatim`]) using a
    /// caller-supplied reusable `DecoderScratch` with zero per-step heap allocations.
    pub fn decode_greedy_with_scratch(
        &self,
        enc_proj: &[f32],
        out_len: usize,
        scratch: &mut DecoderScratch,
    ) -> Vec<usize> {
        if out_len == 0 || enc_proj.is_empty() {
            return Vec::new();
        }
        scratch.reset();
        self.step_predictor_into(BLANK_ID, None, scratch);
        self.decode_frames_inner(enc_proj, out_len, 0, None, scratch)
            .0
    }

    /// Runs TDT greedy duration-skip decoding with an explicit [`TranscriptMode`] and reusable
    /// `DecoderScratch`.
    pub fn decode_greedy_with_mode_and_scratch(
        &self,
        enc_proj: &[f32],
        out_len: usize,
        mode: TranscriptMode,
        scratch: &mut DecoderScratch,
    ) -> Result<Vec<usize>, HaasError> {
        let mode_tag = self.resolve_mode_tag(mode)?;
        if out_len == 0 || enc_proj.is_empty() {
            return Ok(Vec::new());
        }
        scratch.reset();
        self.step_predictor_into(BLANK_ID, mode_tag, scratch);
        Ok(self
            .decode_frames_inner(enc_proj, out_len, 0, mode_tag, scratch)
            .0)
    }

    /// Decodes one streaming chunk of TDT frames `[chunk_len, joint_dim]` starting at
    /// relative frame index `start_t` while preserving recurrent KDA state inside `scratch`.
    ///
    /// Call [`Self::init_stream_scratch`] once before the first chunk of an utterance.
    /// Returns `(emitted_tokens, carry_t)` where `carry_t = t.saturating_sub(chunk_len)`.
    pub fn decode_chunk_with_mode_and_scratch(
        &self,
        enc_proj: &[f32],
        chunk_len: usize,
        start_t: usize,
        mode: TranscriptMode,
        scratch: &mut DecoderScratch,
    ) -> Result<(Vec<usize>, usize), HaasError> {
        let mode_tag = self.resolve_mode_tag(mode)?;
        if chunk_len == 0 || enc_proj.is_empty() {
            return Ok((Vec::new(), start_t));
        }
        let (tokens, t) = self.decode_frames_inner(enc_proj, chunk_len, start_t, mode_tag, scratch);
        Ok((tokens, t.saturating_sub(chunk_len)))
    }

    /// Runs TDT greedy duration-skip decoding over projected encoder frames `enc_proj`
    /// (`[out_len, joint_dim]`) in [`TranscriptMode::Verbatim`].
    pub fn decode_greedy(&self, enc_proj: &[f32], out_len: usize) -> Vec<usize> {
        if out_len == 0 || enc_proj.is_empty() {
            return Vec::new();
        }
        let mut scratch = self.new_scratch();
        self.decode_greedy_with_scratch(enc_proj, out_len, &mut scratch)
    }

    /// Runs TDT greedy duration-skip decoding over projected encoder frames `enc_proj`
    /// (`[out_len, joint_dim]`) with an explicit [`TranscriptMode`].
    pub fn decode_greedy_with_mode(
        &self,
        enc_proj: &[f32],
        out_len: usize,
        mode: TranscriptMode,
    ) -> Result<Vec<usize>, HaasError> {
        let mut scratch = self.new_scratch();
        self.decode_greedy_with_mode_and_scratch(enc_proj, out_len, mode, &mut scratch)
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

    #[allow(clippy::too_many_arguments)]
    fn kda_step_math_scalar_ref(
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
        let q_scale = 1.0 / (head_dim as f32).sqrt();
        let mut y = vec![0.0f32; proj_dim];
        for h in 0..num_heads {
            let base = h * head_dim;
            let mut qn = q[base..base + head_dim].to_vec();
            let mut kn = k[base..base + head_dim].to_vec();
            let q_inv = 1.0 / (qn.iter().map(|&x| x * x).sum::<f32>() + L2_NORM_EPS).sqrt();
            let k_inv = 1.0 / (kn.iter().map(|&x| x * x).sum::<f32>() + L2_NORM_EPS).sqrt();
            for x in &mut qn {
                *x *= q_inv;
            }
            for x in &mut kn {
                *x *= k_inv;
            }
            let v_h = &v[base..base + head_dim];
            let f_h = &f[base..base + head_dim];
            let a_exp = a_log[h].exp();
            let beta_h = beta[h];
            let mem_h = &mut memory[h * head_dim * head_dim..(h + 1) * head_dim * head_dim];

            for ki in 0..head_dim {
                let decay = (-a_exp * softplus(f_h[ki] + dt_bias[base + ki])).exp();
                for vi in 0..head_dim {
                    mem_h[ki * head_dim + vi] *= decay;
                }
            }
            let mut pv = vec![0.0f32; head_dim];
            for ki in 0..head_dim {
                for vi in 0..head_dim {
                    pv[vi] += mem_h[ki * head_dim + vi] * kn[ki];
                }
            }
            let mut er = vec![0.0f32; head_dim];
            for vi in 0..head_dim {
                er[vi] = v_h[vi] - pv[vi];
            }
            for ki in 0..head_dim {
                for vi in 0..head_dim {
                    mem_h[ki * head_dim + vi] += (beta_h * kn[ki]) * er[vi];
                }
            }
            for ki in 0..head_dim {
                for vi in 0..head_dim {
                    y[base + vi] += mem_h[ki * head_dim + vi] * (qn[ki] * q_scale);
                }
            }
        }
        y
    }

    #[test]
    fn activations_and_norms_are_finite_on_extremes() {
        for &z in &[-1.0e4_f32, -50.0, -1.0, 0.0, 1.0, 50.0, 1.0e4] {
            let sp = softplus(z);
            let sg = sigmoid(z);
            let sl = silu(z);
            assert!(sp.is_finite() && sp >= 0.0, "softplus({z}) = {sp}");
            assert!(
                sg.is_finite() && (0.0..=1.0).contains(&sg),
                "sigmoid({z}) = {sg}"
            );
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
    fn fused_kda_step_math_matches_scalar_reference() {
        let mut state_fast = KdaState::new();
        let mut state_ref = KdaState::new();
        let proj = KDA_PROJ_DIM;
        let q: Vec<f32> = (0..proj).map(|i| ((i as f32) * 0.13).sin()).collect();
        let k: Vec<f32> = (0..proj).map(|i| ((i as f32) * 0.29).cos()).collect();
        let v: Vec<f32> = (0..proj).map(|i| ((i as f32) * 0.07).sin() * 2.0).collect();
        let f: Vec<f32> = (0..proj).map(|i| (i as f32) * 0.02 - 3.0).collect();
        let a_log = vec![-0.5, 0.0, 0.2, -1.0, 0.5];
        let dt_bias = vec![0.1f32; proj];
        let beta = vec![0.5, 0.8, 0.2, 0.9, 0.4];

        for _ in 0..8 {
            let y_fast = kda_step_math(
                &q,
                &k,
                &v,
                &f,
                &a_log,
                &dt_bias,
                &beta,
                &mut state_fast.layers[0].memory,
                KDA_NUM_HEADS,
                KDA_HEAD_DIM,
            );
            let y_ref = kda_step_math_scalar_ref(
                &q,
                &k,
                &v,
                &f,
                &a_log,
                &dt_bias,
                &beta,
                &mut state_ref.layers[0].memory,
                KDA_NUM_HEADS,
                KDA_HEAD_DIM,
            );
            let max_y_diff = y_fast
                .iter()
                .zip(y_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_y_diff < 1e-5, "KDA y diff {max_y_diff}");

            let max_m_diff = state_fast.layers[0]
                .memory
                .iter()
                .zip(state_ref.layers[0].memory.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_m_diff < 1e-5, "KDA memory diff {max_m_diff}");
        }
        assert!(state_fast.layers[0].memory.iter().any(|&x| x.abs() > 1e-6));
        state_fast.reset();
        assert!(state_fast.layers[0].memory.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn kda_step_math_matches_exact_small_delta_rule() {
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
        let joint_dim = 2;
        let out_rows = (VOCAB_SIZE + 1) + TDT_NUM_DURATIONS;
        let mut joint_out_bias = vec![-10.0f32; out_rows];
        joint_out_bias[42] = 5.0;
        joint_out_bias[VOCAB_SIZE + 1] = 5.0; // dur = 0

        let decoder = HaasDecoder {
            embed: vec![0.0f32; (VOCAB_SIZE + 1) * 2],
            embed_vocab: VOCAB_SIZE + 1,
            d_pred: 2,
            mode_tag_intended: None,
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
        let mut scratch = decoder.new_scratch();
        let tokens1 = decoder.decode_greedy_with_scratch(&enc_proj, 2, &mut scratch);
        let tokens2 = decoder.decode_greedy_with_scratch(&enc_proj, 2, &mut scratch);
        assert_eq!(tokens1.len(), 2 * MAX_SYMBOLS_PER_FRAME);
        assert_eq!(tokens1, tokens2);
        assert!(tokens1.iter().all(|&t| t == 42));
    }

    #[test]
    fn f32_matvec_into_matches_scalar_across_shapes() {
        for &(rows, cols) in &[
            (1, 1),
            (3, 7),
            (4, 8),
            (5, 15),
            (7, 16),
            (13, 25),
            (64, 320),
            (320, 64),
        ] {
            let data: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.02)
                .collect();
            let x: Vec<f32> = (0..cols)
                .map(|i| (((i * 19 + 5) % 53) as f32 - 26.0) * 0.03)
                .collect();
            let bias: Vec<f32> = (0..rows).map(|r| (r as f32 - 3.5) * 0.05).collect();

            for with_bias in [false, true] {
                let mut got = vec![0.0f32; rows];
                f32_matvec_into(
                    &data,
                    rows,
                    cols,
                    if with_bias { Some(&bias) } else { None },
                    &x,
                    &mut got,
                );
                for r in 0..rows {
                    let mut exp = if with_bias { bias[r] } else { 0.0 };
                    for c in 0..cols {
                        exp += data[r * cols + c] * x[c];
                    }
                    assert!(
                        (got[r] - exp).abs() < 1e-4,
                        "f32_matvec_into mismatch rows={rows} cols={cols} with_bias={with_bias} r={r}: got={} exp={}",
                        got[r],
                        exp
                    );
                }
            }
        }
    }

    #[test]
    fn simd_layer_norm_and_sigmoid_mul_match_scalar() {
        let n = 325;
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).sin() * 2.5).collect();
        let w: Vec<f32> = (0..n)
            .map(|i| 0.5 + ((i as f32) * 0.07).cos() * 0.3)
            .collect();
        let b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.11).sin() * 0.2).collect();

        let mut got = vec![0.0f32; n];
        layer_norm_into(&x, &w, Some(&b), LAYER_NORM_EPS, &mut got);

        let mean = x.iter().copied().sum::<f32>() / (n as f32);
        let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (n as f32);
        let inv_std = 1.0 / (var + LAYER_NORM_EPS).sqrt();
        for i in 0..n {
            let exp = (x[i] - mean) * inv_std * w[i] + b[i];
            assert!(
                (got[i] - exp).abs() < 1e-5,
                "layer_norm mismatch at {i}: got={} exp={exp}",
                got[i]
            );
        }

        let mut y_simd = x.clone();
        let gate: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.23).cos() * 6.0).collect();
        sigmoid_mul_in_place(&mut y_simd, &gate);
        for i in 0..n {
            let exp = x[i] * sigmoid(gate[i]);
            assert!(
                (y_simd[i] - exp).abs() < 1e-4,
                "sigmoid_mul mismatch at {i}: got={} exp={exp}",
                y_simd[i]
            );
        }
    }

    #[test]
    fn intended_mode_adds_mode_tag_and_errors_when_missing() {
        let d_pred = 4;
        let joint_dim = 4;
        let out_rows = (VOCAB_SIZE + 1) + TDT_NUM_DURATIONS;
        let mut eye = vec![0.0_f32; joint_dim * d_pred];
        for i in 0..joint_dim {
            eye[i * d_pred + i] = 1.0;
        }
        let mut embed = vec![0.0_f32; (VOCAB_SIZE + 1) * d_pred];
        embed[0] = 1.0;
        embed[1] = 2.0;
        embed[2] = 3.0;
        embed[3] = 4.0;
        let mode_tag = vec![4.0, 1.0, -2.0, 1.0];

        let mut joint_out_bias = vec![-10.0_f32; out_rows];
        joint_out_bias[BLANK_ID] = 5.0;
        joint_out_bias[VOCAB_SIZE + 1 + 2] = 5.0; // dur = 2

        let mut decoder = HaasDecoder {
            embed: embed.clone(),
            embed_vocab: VOCAB_SIZE + 1,
            d_pred,
            mode_tag_intended: Some(mode_tag.clone()),
            layers: Vec::new(),
            final_norm_weight: vec![1.0_f32; d_pred],
            final_norm_bias: None,
            joint_pred: LinearWeight::F32 {
                data: eye,
                rows: joint_dim,
                cols: d_pred,
            },
            joint_pred_bias: None,
            joint_out: LinearWeight::F32 {
                data: vec![0.0_f32; out_rows * joint_dim],
                rows: out_rows,
                cols: joint_dim,
            },
            joint_out_bias: Some(joint_out_bias),
            joint_dim,
        };

        assert!(decoder.supports_intended_mode());
        let mut st_v = decoder.new_state();
        let mut st_i = decoder.new_state();
        let pred_v = decoder
            .step_predictor_with_mode(0, TranscriptMode::Verbatim, &mut st_v)
            .unwrap();
        let pred_i = decoder
            .step_predictor_with_mode(0, TranscriptMode::Intended, &mut st_i)
            .unwrap();

        let expected_v = layer_norm(&embed[..d_pred], &[1.0; 4], None, LAYER_NORM_EPS);
        let shifted: Vec<f32> = embed[..d_pred]
            .iter()
            .zip(mode_tag.iter())
            .map(|(a, b)| a + b)
            .collect();
        let expected_i = layer_norm(&shifted, &[1.0; 4], None, LAYER_NORM_EPS);

        for d in 0..d_pred {
            assert!((pred_v[d] - expected_v[d]).abs() < 1e-5);
            assert!((pred_i[d] - expected_i[d]).abs() < 1e-5);
        }
        let diff_vi = pred_v
            .iter()
            .zip(pred_i.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(diff_vi > 1e-2);

        // Missing mode_tag must error cleanly on Intended mode.
        decoder.mode_tag_intended = None;
        assert!(!decoder.supports_intended_mode());
        let zero_enc = [0.0_f32; 8];
        let err = decoder
            .decode_greedy_with_mode(&zero_enc, 2, TranscriptMode::Intended)
            .unwrap_err();
        assert!(
            matches!(err, HaasError::InferenceError(ref msg) if msg.contains("mode_tags.prednet_term")),
            "unexpected error: {err:?}"
        );

        // Chunked decode with carry_t across chunk boundaries matches offline duration skips.
        let mut scratch = decoder.new_scratch();
        decoder
            .init_stream_scratch(TranscriptMode::Verbatim, &mut scratch)
            .unwrap();
        let full_enc = [0.0_f32; 20];
        let (toks_a, carry_a) = decoder
            .decode_chunk_with_mode_and_scratch(
                &full_enc[..2 * joint_dim],
                2,
                0,
                TranscriptMode::Verbatim,
                &mut scratch,
            )
            .unwrap();
        assert_eq!(carry_a, 0);
        let (toks_b, carry_b) = decoder
            .decode_chunk_with_mode_and_scratch(
                &full_enc[2 * joint_dim..3 * joint_dim],
                1,
                carry_a,
                TranscriptMode::Verbatim,
                &mut scratch,
            )
            .unwrap();
        assert_eq!(carry_b, 1);
        let (toks_c, carry_c) = decoder
            .decode_chunk_with_mode_and_scratch(
                &full_enc[3 * joint_dim..4 * joint_dim],
                1,
                carry_b,
                TranscriptMode::Verbatim,
                &mut scratch,
            )
            .unwrap();
        assert_eq!(carry_c, 0);
        assert!(toks_a.is_empty() && toks_b.is_empty() && toks_c.is_empty());
    }
}
