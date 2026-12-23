//! Scalar and SIMD activation and normalization operations for the Haas KDA decoder.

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
pub(super) fn sigmoid_mul_in_place(y: &mut [f32], gate: &[f32]) {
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
pub(super) unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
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
pub(super) unsafe fn silu_in_place_avx2(data: &mut [f32]) {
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
pub(super) unsafe fn silu_in_place_neon(data: &mut [f32]) {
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
