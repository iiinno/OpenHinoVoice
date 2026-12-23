//! Kimi Delta Attention (KDA) linear-RNN step math and recurrent layer execution.

use crate::weights::{HaasWeights, LinearWeight};
use crate::HaasError;

use super::matvec::linear_matvec_into;
#[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
use super::ops::silu;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use super::ops::silu_in_place_avx2;
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
use super::ops::silu_in_place_neon;
use super::ops::{
    l2_normalize_in_place, layer_norm_into, rms_norm_in_place, sigmoid, sigmoid_mul_in_place,
    softplus,
};
use super::{
    get_f32_any, get_f32_opt_any, KdaLayerState, KDA_CONV_WIDTH, KDA_HEAD_DIM, KDA_HIST_LEN,
    KDA_Q_SCALE, L2_NORM_EPS, LAYER_NORM_EPS, RMS_NORM_EPS,
};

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

pub(super) struct KdaLayer {
    pub(super) num_heads: usize,
    pub(super) head_dim: usize,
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
    pub(super) f_proj_0: LinearWeight,
    f_proj_0_bias: Option<Vec<f32>>,
    f_proj_1: LinearWeight,
    f_proj_1_bias: Option<Vec<f32>>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    b_proj: LinearWeight,
    b_bias: Option<Vec<f32>>,
    o_norm_weight: Vec<f32>,
    pub(super) g_proj_0: LinearWeight,
    g_proj_0_bias: Option<Vec<f32>>,
    g_proj_1: LinearWeight,
    g_proj_1_bias: Option<Vec<f32>>,
    o_proj: LinearWeight,
    o_bias: Option<Vec<f32>>,
}

impl KdaLayer {
    pub(super) fn load(weights: &HaasWeights, layer_idx: usize) -> Result<Self, HaasError> {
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
    pub(super) fn step_with_scratch(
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
