//! FastConformer layer primitives: LayerNorm, FeedForward, Relative-Position Attention, and ConvModule.

use rayon::prelude::*;

use super::simd_kernels::{axpy_slice, sigmoid, silu, silu_in_place_par};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use super::simd_kernels::{
    glu_row_avx2, hsum256_ps, mul_add_slice_avx2, run_attn_head_avx2, silu_slice_avx2,
};
use super::{ConvModule, FeedForward, LayerNormWeights, RelPosAttention, LAYER_NORM_EPS};
use crate::weights::TernaryLutPanel;
use crate::{HEAD_DIM, NUM_HEADS};

#[inline]
pub(super) fn layer_norm_row_scalar(src: &[f32], weight: &[f32], bias: &[f32], dst: &mut [f32]) {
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

pub(super) fn layer_norm(
    x: &[f32],
    seq_len: usize,
    d_model: usize,
    ln: &LayerNormWeights,
    out: &mut [f32],
) {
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
pub(super) fn run_ffn(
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
pub(super) fn run_rel_pos_attn(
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
pub(super) fn depthwise_conv_1d_folded(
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
pub(super) fn run_conv_module(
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
