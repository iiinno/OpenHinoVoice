//! T-MAC group-32 LUT construction and SIMD (AVX2 / NEON / scalar) ternary GEMV/GEMM kernels.

use rayon::prelude::*;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use super::cpu_caps;

/// Builds group-major `[groups, t, 256]` 16-entry biased `u8` LUTs for T-MAC ternary GEMM.
/// - 6-bit mode (`is_5bit == false`): `x` quantized to `[-31, 31]`, `+64` bias (`[2, 126]`).
/// - 5-bit mode (`is_5bit == true`): `x` quantized to `[-15, 15]`, `+30` bias (`[0, 60]`),
///   enabling 4-pair `vpaddb` accumulation (`[0, 240] <= 255`) without `u8` overflow.
/// Parallelizes over groups with Rayon when `groups * t >= 256`.
pub(super) fn build_lut_panel_gw32(
    x: &[f32],
    t: usize,
    cols: usize,
    luts: &mut [u8],
    scales: &mut [f32],
    is_5bit: bool,
) {
    let groups = cols / 32;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let use_avx2 = cpu_caps().avx2;

    let build_group = |g: usize, g_luts: &mut [u8], g_scales: &mut [f32]| {
        let c0 = g * 32;
        for f in 0..t {
            let src = &x[f * cols + c0..f * cols + c0 + 32];
            let dst = &mut g_luts[f * 256..(f + 1) * 256];
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if use_avx2 {
                // SAFETY: AVX2 verified via `cpu_caps()`; `src` is 32 f32, `dst` is 256 u8.
                g_scales[f] = unsafe {
                    if is_5bit {
                        quantize_and_build_lut_256_avx2::<true>(src.as_ptr(), dst.as_mut_ptr())
                    } else {
                        quantize_and_build_lut_256_avx2::<false>(src.as_ptr(), dst.as_mut_ptr())
                    }
                };
                continue;
            }
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            {
                // SAFETY: NEON mandatory on aarch64; `src` is 32 f32, `dst` is 256 u8.
                g_scales[f] = unsafe {
                    if is_5bit {
                        quantize_and_build_lut_256_neon::<true>(src.as_ptr(), dst.as_mut_ptr())
                    } else {
                        quantize_and_build_lut_256_neon::<false>(src.as_ptr(), dst.as_mut_ptr())
                    }
                };
                continue;
            }
            #[allow(unreachable_code)]
            {
                g_scales[f] = if is_5bit {
                    quantize_and_build_lut_256_scalar::<true>(src, dst)
                } else {
                    quantize_and_build_lut_256_scalar::<false>(src, dst)
                };
            }
        }
    };

    if groups * t >= 256 {
        luts.par_chunks_exact_mut(t * 256)
            .zip(scales.par_chunks_exact_mut(t))
            .enumerate()
            .for_each(|(g, (g_luts, g_scales))| build_group(g, g_luts, g_scales));
    } else {
        for (g, (g_luts, g_scales)) in luts
            .chunks_exact_mut(t * 256)
            .zip(scales.chunks_exact_mut(t))
            .enumerate()
        {
            build_group(g, g_luts, g_scales);
        }
    }
}

/// Builds a 1-frame `[groups, 256]` LUT buffer and `[groups]` scale vector for `matvec` (`t == 1`).
pub(super) fn build_lut_frame_gw32(
    x: &[f32],
    groups: usize,
    luts: &mut [u8],
    scales: &mut [f32],
    is_5bit: bool,
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let use_avx2 = cpu_caps().avx2;

    for g in 0..groups {
        let src = &x[g * 32..(g + 1) * 32];
        let dst = &mut luts[g * 256..(g + 1) * 256];
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if use_avx2 {
            // SAFETY: AVX2 verified via `cpu_caps()`; `src` is 32 f32, `dst` is 256 u8.
            scales[g] = unsafe {
                if is_5bit {
                    quantize_and_build_lut_256_avx2::<true>(src.as_ptr(), dst.as_mut_ptr())
                } else {
                    quantize_and_build_lut_256_avx2::<false>(src.as_ptr(), dst.as_mut_ptr())
                }
            };
            continue;
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        {
            // SAFETY: NEON mandatory on aarch64; `src` is 32 f32, `dst` is 256 u8.
            scales[g] = unsafe {
                if is_5bit {
                    quantize_and_build_lut_256_neon::<true>(src.as_ptr(), dst.as_mut_ptr())
                } else {
                    quantize_and_build_lut_256_neon::<false>(src.as_ptr(), dst.as_mut_ptr())
                }
            };
            continue;
        }
        #[allow(unreachable_code)]
        {
            scales[g] = if is_5bit {
                quantize_and_build_lut_256_scalar::<true>(src, dst)
            } else {
                quantize_and_build_lut_256_scalar::<false>(src, dst)
            };
        }
    }
}

#[inline]
#[allow(dead_code)]
fn quantize_and_build_lut_256_scalar<const IS_5BIT: bool>(src: &[f32], dst: &mut [u8]) -> f32 {
    let max_q = if IS_5BIT { 15.0f32 } else { 31.0f32 };
    let bias: i32 = if IS_5BIT { 0 } else { 64 };
    let bias_u8: u8 = bias as u8;

    let mut absmax = 0.0f32;
    for &v in src {
        let av = v.abs();
        if av > absmax {
            absmax = av;
        }
    }
    if absmax <= 1e-12 {
        dst.fill(bias_u8);
        return 0.0;
    }
    let inv = max_q / absmax;
    let mut q = [0i8; 32];
    for k in 0..32 {
        q[k] = (src[k] * inv).round().clamp(-max_q, max_q) as i8;
    }
    for p in 0..16 {
        let a = q[2 * p] as i32;
        let b = q[2 * p + 1] as i32;
        let l = &mut dst[p * 16..(p + 1) * 16];
        l[0] = ((-a - b + bias) as i8) as u8;
        l[1] = ((-a + bias) as i8) as u8;
        l[2] = ((-a + b + bias) as i8) as u8;
        l[3] = bias_u8;
        l[4] = ((-b + bias) as i8) as u8;
        l[5] = bias_u8;
        l[6] = ((b + bias) as i8) as u8;
        l[7] = bias_u8;
        l[8] = ((a - b + bias) as i8) as u8;
        l[9] = ((a + bias) as i8) as u8;
        l[10] = ((a + b + bias) as i8) as u8;
        l[11] = bias_u8;
        l[12] = bias_u8;
        l[13] = bias_u8;
        l[14] = bias_u8;
        l[15] = bias_u8;
    }
    absmax / max_q
}

/// Quantizes 32 f32 activations to `[-31, 31]` (6-bit, `+64` unsigned bias) or `[-15, 15]`
/// (5-bit, signed `i8` zero-bias `[-30, 30]`) and constructs all 16×16-byte T-MAC LUTs directly
/// in AVX2 registers.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn quantize_and_build_lut_256_avx2<const IS_5BIT: bool>(
    src: *const f32,
    dst: *mut u8,
) -> f32 {
    use std::arch::x86_64::*;

    let max_q = if IS_5BIT { 15.0f32 } else { 31.0f32 };
    let bias_i8 = if IS_5BIT { 0i8 } else { 64i8 };

    let sign_mask = _mm256_set1_ps(-0.0);
    let v0 = _mm256_loadu_ps(src);
    let v1 = _mm256_loadu_ps(src.add(8));
    let v2 = _mm256_loadu_ps(src.add(16));
    let v3 = _mm256_loadu_ps(src.add(24));

    let m0 = _mm256_max_ps(
        _mm256_andnot_ps(sign_mask, v0),
        _mm256_andnot_ps(sign_mask, v1),
    );
    let m1 = _mm256_max_ps(
        _mm256_andnot_ps(sign_mask, v2),
        _mm256_andnot_ps(sign_mask, v3),
    );
    let m = _mm256_max_ps(m0, m1);
    let hi = _mm256_extractf128_ps(m, 1);
    let lo = _mm256_castps256_ps128(m);
    let m4 = _mm_max_ps(lo, hi);
    let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    let m1s = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
    let absmax = _mm_cvtss_f32(m1s);

    let c_bias = _mm256_set1_epi8(bias_i8);
    if absmax <= 1e-12 {
        for i in 0..8 {
            _mm256_storeu_si256(dst.add(i * 32) as *mut __m256i, c_bias);
        }
        return 0.0;
    }

    let inv = _mm256_set1_ps(max_q / absmax);
    let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, inv));
    let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, inv));
    let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, inv));
    let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, inv));

    let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
    let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
    // `qv` holds q[0..16] in the low 128-bit lane and q[16..32] in the high 128-bit lane.
    let qv = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);

    // Coefficient signs for the 16-entry nibble LUT:
    // idx = (t0 + 1)*4 + (t1 + 1) => coeff_a at 0..2 = -1, 8..10 = +1; coeff_b at 0,4,8 = -1, 2,6,10 = +1.
    let coeff_a = _mm256_setr_epi8(
        -1, -1, -1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, -1, -1, -1, 0, 0, 0, 0, 0, 1, 1, 1, 0,
        0, 0, 0, 0,
    );
    let coeff_b = _mm256_setr_epi8(
        -1, 0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0, 0, 0, 0, 0, -1, 0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0,
        0, 0, 0, 0,
    );

    // Build pairs `p` (low lane) and `p + 8` (high lane) simultaneously.
    for p in 0..8usize {
        let va = _mm256_shuffle_epi8(qv, _mm256_set1_epi8((2 * p) as i8));
        let vb = _mm256_shuffle_epi8(qv, _mm256_set1_epi8((2 * p + 1) as i8));
        let ta = _mm256_sign_epi8(va, coeff_a);
        let tb = _mm256_sign_epi8(vb, coeff_b);
        let lut = if IS_5BIT {
            _mm256_add_epi8(ta, tb)
        } else {
            _mm256_add_epi8(c_bias, _mm256_add_epi8(ta, tb))
        };
        _mm_storeu_si128(dst.add(p * 16) as *mut __m128i, _mm256_castsi256_si128(lut));
        _mm_storeu_si128(
            dst.add((p + 8) * 16) as *mut __m128i,
            _mm256_extracti128_si256(lut, 1),
        );
    }

    absmax / max_q
}

/// ARM64 NEON activation quantization (`[-31, 31]` with `+64` bias or `[-15, 15]` signed `i8`
/// zero-bias) + vectorized 256-byte LUT builder.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn quantize_and_build_lut_256_neon<const IS_5BIT: bool>(
    src: *const f32,
    dst: *mut u8,
) -> f32 {
    use std::arch::aarch64::*;

    let max_q = if IS_5BIT { 15.0f32 } else { 31.0f32 };
    let bias_i8 = if IS_5BIT { 0i8 } else { 64i8 };
    let bias_u8 = bias_i8 as u8;

    let v0 = vld1q_f32(src);
    let v1 = vld1q_f32(src.add(4));
    let v2 = vld1q_f32(src.add(8));
    let v3 = vld1q_f32(src.add(12));
    let v4 = vld1q_f32(src.add(16));
    let v5 = vld1q_f32(src.add(20));
    let v6 = vld1q_f32(src.add(24));
    let v7 = vld1q_f32(src.add(28));

    let m0 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
    let m1 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
    let m2 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
    let m3 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
    let absmax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));

    let c_bias = vdupq_n_s8(bias_i8);
    if absmax <= 1e-12 {
        let c_bias_u = vdupq_n_u8(bias_u8);
        for i in 0..16 {
            vst1q_u8(dst.add(i * 16), c_bias_u);
        }
        return 0.0;
    }

    let inv = vdupq_n_f32(max_q / absmax);
    let i0 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v0, inv)));
    let i1 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v1, inv)));
    let i2 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v2, inv)));
    let i3 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v3, inv)));
    let i4 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v4, inv)));
    let i5 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v5, inv)));
    let i6 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v6, inv)));
    let i7 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v7, inv)));

    let q_lo = vcombine_s8(
        vqmovn_s16(vcombine_s16(i0, i1)),
        vqmovn_s16(vcombine_s16(i2, i3)),
    );
    let q_hi = vcombine_s8(
        vqmovn_s16(vcombine_s16(i4, i5)),
        vqmovn_s16(vcombine_s16(i6, i7)),
    );
    let mut q = [0i8; 32];
    vst1q_s8(q.as_mut_ptr(), q_lo);
    vst1q_s8(q.as_mut_ptr().add(16), q_hi);

    const COEFF_A: [i8; 16] = [-1, -1, -1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0];
    const COEFF_B: [i8; 16] = [-1, 0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0, 0, 0, 0, 0];
    let ca = vld1q_s8(COEFF_A.as_ptr());
    let cb = vld1q_s8(COEFF_B.as_ptr());

    for p in 0..16 {
        let va = vdupq_n_s8(*q.get_unchecked(2 * p));
        let vb = vdupq_n_s8(*q.get_unchecked(2 * p + 1));
        let lut = if IS_5BIT {
            vmlaq_s8(vmulq_s8(va, ca), vb, cb)
        } else {
            vmlaq_s8(vmlaq_s8(c_bias, va, ca), vb, cb)
        };
        vst1q_u8(dst.add(p * 16), vreinterpretq_u8_s8(lut));
    }

    absmax / max_q
}

#[allow(dead_code)]
pub(super) fn gemv_32rows_scalar_lut(
    w_blk: &[u8],
    s_blk: &[f32],
    groups: usize,
    luts: &[u8],
    x_scales: &[f32],
    is_5bit: bool,
    dst: &mut [f32],
) {
    let bias: i32 = if is_5bit { 0 } else { 1024 };
    let mut y = [0.0f32; 32];
    for g in 0..groups {
        let xs = x_scales[g];
        if xs == 0.0 {
            continue;
        }
        let wg = &w_blk[g * 256..(g + 1) * 256];
        let sg = &s_blk[g * 32..(g + 1) * 32];
        let lg = &luts[g * 256..(g + 1) * 256];
        let mut acc = [0i32; 32];
        for k in 0..8 {
            let l0 = &lg[k * 32..k * 32 + 16];
            let l1 = &lg[k * 32 + 16..k * 32 + 32];
            let wk = &wg[k * 32..(k + 1) * 32];
            if is_5bit {
                for ri in 0..32 {
                    let byte = wk[ri];
                    acc[ri] += (l0[(byte & 0x0F) as usize] as i8 as i32)
                        + (l1[(byte >> 4) as usize] as i8 as i32);
                }
            } else {
                for ri in 0..32 {
                    let byte = wk[ri];
                    acc[ri] +=
                        (l0[(byte & 0x0F) as usize] as i32) + (l1[(byte >> 4) as usize] as i32);
                }
            }
        }
        for ri in 0..32 {
            y[ri] += ((acc[ri] - bias) as f32) * (sg[ri] * xs);
        }
    }
    dst.copy_from_slice(&y);
}

#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub(super) unsafe fn gemm_32rows_scalar_lut(
    w_blk: &[u8],
    s_blk: &[f32],
    bias_rb: Option<&[f32]>,
    groups: usize,
    luts: &[u8],
    x_scales: &[f32],
    t: usize,
    rows: usize,
    r0: usize,
    is_5bit: bool,
    out_ptr: *mut f32,
) {
    let bias: i32 = if is_5bit { 0 } else { 1024 };
    let mut y = [0.0f32; 32];
    for f in 0..t {
        if let Some(b) = bias_rb {
            y.copy_from_slice(b);
        } else {
            y.fill(0.0);
        }
        for g in 0..groups {
            let xs = x_scales[g * t + f];
            if xs == 0.0 {
                continue;
            }
            let wg = &w_blk[g * 256..(g + 1) * 256];
            let sg = &s_blk[g * 32..(g + 1) * 32];
            let lg = &luts[(g * t + f) * 256..(g * t + f + 1) * 256];
            let mut acc = [0i32; 32];
            for k in 0..8 {
                let l0 = &lg[k * 32..k * 32 + 16];
                let l1 = &lg[k * 32 + 16..k * 32 + 32];
                let wk = &wg[k * 32..(k + 1) * 32];
                if is_5bit {
                    for ri in 0..32 {
                        let byte = wk[ri];
                        acc[ri] += (l0[(byte & 0x0F) as usize] as i8 as i32)
                            + (l1[(byte >> 4) as usize] as i8 as i32);
                    }
                } else {
                    for ri in 0..32 {
                        let byte = wk[ri];
                        acc[ri] +=
                            (l0[(byte & 0x0F) as usize] as i32) + (l1[(byte >> 4) as usize] as i32);
                    }
                }
            }
            for ri in 0..32 {
                y[ri] += ((acc[ri] - bias) as f32) * (sg[ri] * xs);
            }
        }
        let dst = std::slice::from_raw_parts_mut(out_ptr.add(f * rows + r0), 32);
        dst.copy_from_slice(&y);
    }
}

/// Zero-spill T-MAC AVX2 (`vpshufb` + `vpaddb` + `vpmaddubsw`) micro-kernel:
/// - Streams each 32-row weight block across `TF = 48` frames (`y_tile` = 6 KB + active group
///   LUTs = 12 KB = 18 KB < 32 KB L1d on Zen 2/3, preventing L1d thrashing).
/// - Unpacks only 2 weight vectors (`lo0, hi0, lo1, hi1`) per `m in 0..4` step so peak live
///   registers stay <= 15 YMMs (6 acc + 2 const + 4 weight + 3 temp = 15 YMMs, ZERO stack spills).
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn gemm_32rows_avx2_lut(
    w_blk: &[u8],
    s_blk: &[f32],
    bias_rb: Option<&[f32]>,
    groups: usize,
    luts: &[u8],
    x_scales: &[f32],
    t: usize,
    rows: usize,
    r0: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_i8 = _mm256_set1_epi8(1);

    let w_base = w_blk.as_ptr();
    let s_base = s_blk.as_ptr();
    let luts_base = luts.as_ptr();
    let xs_base = x_scales.as_ptr();
    let g_lut_stride = t * 256;

    const TF: usize = 48;
    let mut y_tile = [[0.0f32; 32]; TF];

    macro_rules! accum_f32_32 {
        ($yp:expr, $acc_lo:expr, $acc_hi:expr, $ws0:expr, $ws1:expr, $ws2:expr, $ws3:expr, $xs:expr, $bias_1024:expr) => {{
            let acc_lo = _mm256_sub_epi16($acc_lo, $bias_1024);
            let acc_hi = _mm256_sub_epi16($acc_hi, $bias_1024);
            _mm256_storeu_ps(
                $yp,
                _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_lo))),
                    _mm256_mul_ps($ws0, $xs),
                    _mm256_loadu_ps($yp),
                ),
            );
            _mm256_storeu_ps(
                $yp.add(8),
                _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_hi))),
                    _mm256_mul_ps($ws1, $xs),
                    _mm256_loadu_ps($yp.add(8)),
                ),
            );
            _mm256_storeu_ps(
                $yp.add(16),
                _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_lo, 1))),
                    _mm256_mul_ps($ws2, $xs),
                    _mm256_loadu_ps($yp.add(16)),
                ),
            );
            _mm256_storeu_ps(
                $yp.add(24),
                _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_hi, 1))),
                    _mm256_mul_ps($ws3, $xs),
                    _mm256_loadu_ps($yp.add(24)),
                ),
            );
        }};
    }

    macro_rules! lut_pair_step {
        ($lp:expr, $off:expr, $lo0:expr, $hi0:expr, $lo1:expr, $hi1:expr, $acc_lo:expr, $acc_hi:expr) => {{
            let l0a = _mm256_broadcastsi128_si256(_mm_loadu_si128($lp.add($off) as *const __m128i));
            let s0 = _mm256_shuffle_epi8(l0a, $lo0);
            let l0b =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($lp.add($off + 16) as *const __m128i));
            let s0 = _mm256_add_epi8(s0, _mm256_shuffle_epi8(l0b, $hi0));
            let l1a =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($lp.add($off + 32) as *const __m128i));
            let s1 = _mm256_shuffle_epi8(l1a, $lo1);
            let l1b =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($lp.add($off + 48) as *const __m128i));
            let s1 = _mm256_add_epi8(s1, _mm256_shuffle_epi8(l1b, $hi1));
            $acc_lo = _mm256_add_epi16(
                $acc_lo,
                _mm256_maddubs_epi16(_mm256_unpacklo_epi8(s0, s1), ones_i8),
            );
            $acc_hi = _mm256_add_epi16(
                $acc_hi,
                _mm256_maddubs_epi16(_mm256_unpackhi_epi8(s0, s1), ones_i8),
            );
        }};
    }

    let mut f_tile = 0usize;
    while f_tile < t {
        let tf = (t - f_tile).min(TF);
        if let Some(b) = bias_rb {
            for y in &mut y_tile[..tf] {
                y.copy_from_slice(b);
            }
        } else {
            for y in &mut y_tile[..tf] {
                *y = [0.0f32; 32];
            }
        }

        // `g`-outer, `f`-inner: each 32×32 weight block (256 B) and its 32 f32 scales (128 B)
        // stay L1d-resident across all `tf` frames (up to 96 frames = single pass on 7.44s audio).
        for g in 0..groups {
            let wp = w_base.add(g * 256);
            let sp = s_base.add(g * 32);
            let g_luts = luts_base.add(g * g_lut_stride + f_tile * 256);
            let g_xs = xs_base.add(g * t + f_tile);

            let mut lf = 0usize;
            while lf + 3 <= tf {
                let l0p = g_luts.add(lf * 256);
                let l1p = l0p.add(256);
                let l2p = l0p.add(512);

                let mut acc0_lo = _mm256_setzero_si256();
                let mut acc0_hi = _mm256_setzero_si256();
                let mut acc1_lo = _mm256_setzero_si256();
                let mut acc1_hi = _mm256_setzero_si256();
                let mut acc2_lo = _mm256_setzero_si256();
                let mut acc2_hi = _mm256_setzero_si256();

                // Unpack only 2 weight vectors (4 YMMs) per `m` step so total live YMMs <= 15.
                for m in 0..4usize {
                    let off = m * 64;
                    let w0 = _mm256_loadu_si256(wp.add(off) as *const __m256i);
                    let lo0 = _mm256_and_si256(w0, mask_0f);
                    let hi0 = _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f);
                    let w1 = _mm256_loadu_si256(wp.add(off + 32) as *const __m256i);
                    let lo1 = _mm256_and_si256(w1, mask_0f);
                    let hi1 = _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f);

                    lut_pair_step!(l0p, off, lo0, hi0, lo1, hi1, acc0_lo, acc0_hi);
                    lut_pair_step!(l1p, off, lo0, hi0, lo1, hi1, acc1_lo, acc1_hi);
                    lut_pair_step!(l2p, off, lo0, hi0, lo1, hi1, acc2_lo, acc2_hi);
                }

                // Weight vectors are dead here; load scales & bias_1024 for spill-free epilogue.
                let bias_1024 = _mm256_set1_epi16(1024);
                let ws0 = _mm256_loadu_ps(sp);
                let ws1 = _mm256_loadu_ps(sp.add(8));
                let ws2 = _mm256_loadu_ps(sp.add(16));
                let ws3 = _mm256_loadu_ps(sp.add(24));

                let xs0 = _mm256_set1_ps(*g_xs.add(lf));
                let xs1 = _mm256_set1_ps(*g_xs.add(lf + 1));
                let xs2 = _mm256_set1_ps(*g_xs.add(lf + 2));

                let y0p = y_tile[lf].as_mut_ptr();
                let y1p = y_tile[lf + 1].as_mut_ptr();
                let y2p = y_tile[lf + 2].as_mut_ptr();
                accum_f32_32!(y0p, acc0_lo, acc0_hi, ws0, ws1, ws2, ws3, xs0, bias_1024);
                accum_f32_32!(y1p, acc1_lo, acc1_hi, ws0, ws1, ws2, ws3, xs1, bias_1024);
                accum_f32_32!(y2p, acc2_lo, acc2_hi, ws0, ws1, ws2, ws3, xs2, bias_1024);
                lf += 3;
            }

            if lf < tf {
                let bias_1024 = _mm256_set1_epi16(1024);
                let ws0 = _mm256_loadu_ps(sp);
                let ws1 = _mm256_loadu_ps(sp.add(8));
                let ws2 = _mm256_loadu_ps(sp.add(16));
                let ws3 = _mm256_loadu_ps(sp.add(24));
                while lf < tf {
                    let l0p = g_luts.add(lf * 256);
                    let mut acc0_lo = _mm256_setzero_si256();
                    let mut acc0_hi = _mm256_setzero_si256();
                    for m in 0..4usize {
                        let off = m * 64;
                        let w0 = _mm256_loadu_si256(wp.add(off) as *const __m256i);
                        let lo0 = _mm256_and_si256(w0, mask_0f);
                        let hi0 = _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f);
                        let w1 = _mm256_loadu_si256(wp.add(off + 32) as *const __m256i);
                        let lo1 = _mm256_and_si256(w1, mask_0f);
                        let hi1 = _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f);
                        lut_pair_step!(l0p, off, lo0, hi0, lo1, hi1, acc0_lo, acc0_hi);
                    }
                    let xs0 = _mm256_set1_ps(*g_xs.add(lf));
                    let y0p = y_tile[lf].as_mut_ptr();
                    accum_f32_32!(y0p, acc0_lo, acc0_hi, ws0, ws1, ws2, ws3, xs0, bias_1024);
                    lf += 1;
                }
            }
        }

        for lf in 0..tf {
            std::slice::from_raw_parts_mut(out_ptr.add((f_tile + lf) * rows + r0), 32)
                .copy_from_slice(&y_tile[lf]);
        }
        f_tile += tf;
    }
}

/// Dedicated 32-row × 1-frame AVX2 T-MAC GEMV micro-kernel (`t == 1`):
/// keeps all 32 f32 accumulators (`y0..y3`) in 4 YMM registers across all `groups` with zero
/// intermediate memory round-trips.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) unsafe fn gemv_32rows_avx2_lut(
    w_blk: &[u8],
    s_blk: &[f32],
    groups: usize,
    luts: &[u8],
    x_scales: &[f32],
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;

    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_i8 = _mm256_set1_epi8(1);
    let bias_1024 = _mm256_set1_epi16(1024);

    let w_base = w_blk.as_ptr();
    let s_base = s_blk.as_ptr();
    let luts_base = luts.as_ptr();
    let xs_base = x_scales.as_ptr();

    let mut y0 = _mm256_setzero_ps();
    let mut y1 = _mm256_setzero_ps();
    let mut y2 = _mm256_setzero_ps();
    let mut y3 = _mm256_setzero_ps();

    for g in 0..groups {
        let xs_scalar = *xs_base.add(g);
        if xs_scalar == 0.0 {
            continue;
        }
        let wp = w_base.add(g * 256);
        let lp = luts_base.add(g * 256);
        let mut acc_lo = _mm256_setzero_si256();
        let mut acc_hi = _mm256_setzero_si256();

        for m in 0..4usize {
            let off = m * 64;
            let w0 = _mm256_loadu_si256(wp.add(off) as *const __m256i);
            let lo0 = _mm256_and_si256(w0, mask_0f);
            let hi0 = _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f);
            let l0a = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(off) as *const __m128i));
            let l0b =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(off + 16) as *const __m128i));
            let s0 = _mm256_add_epi8(_mm256_shuffle_epi8(l0a, lo0), _mm256_shuffle_epi8(l0b, hi0));

            let w1 = _mm256_loadu_si256(wp.add(off + 32) as *const __m256i);
            let lo1 = _mm256_and_si256(w1, mask_0f);
            let hi1 = _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f);
            let l1a =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(off + 32) as *const __m128i));
            let l1b =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(off + 48) as *const __m128i));
            let s1 = _mm256_add_epi8(_mm256_shuffle_epi8(l1a, lo1), _mm256_shuffle_epi8(l1b, hi1));

            acc_lo = _mm256_add_epi16(
                acc_lo,
                _mm256_maddubs_epi16(_mm256_unpacklo_epi8(s0, s1), ones_i8),
            );
            acc_hi = _mm256_add_epi16(
                acc_hi,
                _mm256_maddubs_epi16(_mm256_unpackhi_epi8(s0, s1), ones_i8),
            );
        }

        let acc_lo = _mm256_sub_epi16(acc_lo, bias_1024);
        let acc_hi = _mm256_sub_epi16(acc_hi, bias_1024);
        let xs = _mm256_set1_ps(xs_scalar);
        let sp = s_base.add(g * 32);
        y0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_lo))),
            _mm256_mul_ps(_mm256_loadu_ps(sp), xs),
            y0,
        );
        y1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_hi))),
            _mm256_mul_ps(_mm256_loadu_ps(sp.add(8)), xs),
            y1,
        );
        y2 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_lo, 1))),
            _mm256_mul_ps(_mm256_loadu_ps(sp.add(16)), xs),
            y2,
        );
        y3 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_hi, 1))),
            _mm256_mul_ps(_mm256_loadu_ps(sp.add(24)), xs),
            y3,
        );
    }

    let dp = dst.as_mut_ptr();
    _mm256_storeu_ps(dp, y0);
    _mm256_storeu_ps(dp.add(8), y1);
    _mm256_storeu_ps(dp.add(16), y2);
    _mm256_storeu_ps(dp.add(24), y3);
}

/// Experimental 5-bit AVX2 T-MAC 32×3 LUT micro-kernel (`OHV_TMAC_BITS=5`):
/// - Each 2-trit LUT entry is signed `i8` in `[-30, 30]` (zero bias), so summing 4 pairs
///   (`2` weight bytes) in signed `i8` via `vpaddb` stays in `[-120, 120] ⊂ [-128, 127]` with
///   zero overflow.
/// - Widens directly to signed `i16` via `_mm256_maddubs_epi16(ones_u8, unpack(a, b))` (halving
///   widening ops from 4 → 2 per group and eliminating `bias_480` + `vpsubw` completely).
/// - Uses `TF = 48` (`y_tile` = 6 KB + active group LUTs = 12 KB = 18 KB < 32 KB L1d).
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn gemm_32rows_avx2_lut_5bit(
    w_blk: &[u8],
    s_blk: &[f32],
    bias_rb: Option<&[f32]>,
    groups: usize,
    luts: &[u8],
    x_scales: &[f32],
    t: usize,
    rows: usize,
    r0: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_u8 = _mm256_set1_epi8(1);

    let w_base = w_blk.as_ptr();
    let s_base = s_blk.as_ptr();
    let luts_base = luts.as_ptr();
    let xs_base = x_scales.as_ptr();
    let g_lut_stride = t * 256;

    const TF: usize = 48;
    let mut y_tile = [[0.0f32; 32]; TF];

    macro_rules! accum_f32_32_5bit {
        ($yp:expr, $acc_lo:expr, $acc_hi:expr, $ws0:expr, $ws1:expr, $ws2:expr, $ws3:expr, $xs:expr) => {{
            _mm256_storeu_ps(
                $yp,
                _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128($acc_lo))),
                    _mm256_mul_ps($ws0, $xs),
                    _mm256_loadu_ps($yp),
                ),
            );
            _mm256_storeu_ps(
                $yp.add(8),
                _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128($acc_hi))),
                    _mm256_mul_ps($ws1, $xs),
                    _mm256_loadu_ps($yp.add(8)),
                ),
            );
            _mm256_storeu_ps(
                $yp.add(16),
                _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256($acc_lo, 1))),
                    _mm256_mul_ps($ws2, $xs),
                    _mm256_loadu_ps($yp.add(16)),
                ),
            );
            _mm256_storeu_ps(
                $yp.add(24),
                _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256($acc_hi, 1))),
                    _mm256_mul_ps($ws3, $xs),
                    _mm256_loadu_ps($yp.add(24)),
                ),
            );
        }};
    }

    // Sum 2 consecutive 2-trit signed LUT steps (4 pairs = 8 weights) into `[-120, 120]` i8 for 3 frames.
    macro_rules! lut_4pair_3f {
        ($wp:expr, $l0p:expr, $l1p:expr, $l2p:expr, $off:expr) => {{
            let w0 = _mm256_loadu_si256($wp.add($off) as *const __m256i);
            let lo0 = _mm256_and_si256(w0, mask_0f);
            let hi0 = _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f);

            let l0a =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($l0p.add($off) as *const __m128i));
            let l0b =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($l0p.add($off + 16) as *const __m128i));
            let s0 = _mm256_add_epi8(_mm256_shuffle_epi8(l0a, lo0), _mm256_shuffle_epi8(l0b, hi0));

            let l1a =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($l1p.add($off) as *const __m128i));
            let l1b =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($l1p.add($off + 16) as *const __m128i));
            let s1 = _mm256_add_epi8(_mm256_shuffle_epi8(l1a, lo0), _mm256_shuffle_epi8(l1b, hi0));

            let l2a =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($l2p.add($off) as *const __m128i));
            let l2b =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($l2p.add($off + 16) as *const __m128i));
            let s2 = _mm256_add_epi8(_mm256_shuffle_epi8(l2a, lo0), _mm256_shuffle_epi8(l2b, hi0));

            let w1 = _mm256_loadu_si256($wp.add($off + 32) as *const __m256i);
            let lo1 = _mm256_and_si256(w1, mask_0f);
            let hi1 = _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f);

            let l0c =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($l0p.add($off + 32) as *const __m128i));
            let l0d =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($l0p.add($off + 48) as *const __m128i));
            let s0 = _mm256_add_epi8(
                s0,
                _mm256_add_epi8(_mm256_shuffle_epi8(l0c, lo1), _mm256_shuffle_epi8(l0d, hi1)),
            );

            let l1c =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($l1p.add($off + 32) as *const __m128i));
            let l1d =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($l1p.add($off + 48) as *const __m128i));
            let s1 = _mm256_add_epi8(
                s1,
                _mm256_add_epi8(_mm256_shuffle_epi8(l1c, lo1), _mm256_shuffle_epi8(l1d, hi1)),
            );

            let l2c =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($l2p.add($off + 32) as *const __m128i));
            let l2d =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($l2p.add($off + 48) as *const __m128i));
            let s2 = _mm256_add_epi8(
                s2,
                _mm256_add_epi8(_mm256_shuffle_epi8(l2c, lo1), _mm256_shuffle_epi8(l2d, hi1)),
            );
            (s0, s1, s2)
        }};
    }

    macro_rules! lut_4pair_1f {
        ($wp:expr, $lp:expr, $off:expr) => {{
            let w0 = _mm256_loadu_si256($wp.add($off) as *const __m256i);
            let lo0 = _mm256_and_si256(w0, mask_0f);
            let hi0 = _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f);
            let la = _mm256_broadcastsi128_si256(_mm_loadu_si128($lp.add($off) as *const __m128i));
            let lb =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($lp.add($off + 16) as *const __m128i));
            let s = _mm256_add_epi8(_mm256_shuffle_epi8(la, lo0), _mm256_shuffle_epi8(lb, hi0));

            let w1 = _mm256_loadu_si256($wp.add($off + 32) as *const __m256i);
            let lo1 = _mm256_and_si256(w1, mask_0f);
            let hi1 = _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f);
            let lc =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($lp.add($off + 32) as *const __m128i));
            let ld =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($lp.add($off + 48) as *const __m128i));
            _mm256_add_epi8(
                s,
                _mm256_add_epi8(_mm256_shuffle_epi8(lc, lo1), _mm256_shuffle_epi8(ld, hi1)),
            )
        }};
    }

    let mut f_tile = 0usize;
    while f_tile < t {
        let tf = (t - f_tile).min(TF);
        if let Some(b) = bias_rb {
            for y in &mut y_tile[..tf] {
                y.copy_from_slice(b);
            }
        } else {
            for y in &mut y_tile[..tf] {
                *y = [0.0f32; 32];
            }
        }

        for g in 0..groups {
            let wp = w_base.add(g * 256);
            let sp = s_base.add(g * 32);
            let g_luts = luts_base.add(g * g_lut_stride + f_tile * 256);
            let g_xs = xs_base.add(g * t + f_tile);

            let mut lf = 0usize;
            while lf + 3 <= tf {
                let l0p = g_luts.add(lf * 256);
                let l1p = l0p.add(256);
                let l2p = l0p.add(512);

                // First half (cols 0..16): acc regs not live yet, so s4a + s4b fit in 12 YMMs.
                let (a0, a1, a2) = lut_4pair_3f!(wp, l0p, l1p, l2p, 0);
                let (b0, b1, b2) = lut_4pair_3f!(wp, l0p, l1p, l2p, 64);

                // `vpmaddubsw(unsigned_ones, signed_i8_pair)` widens directly to signed `i16`.
                let acc0_lo = _mm256_maddubs_epi16(ones_u8, _mm256_unpacklo_epi8(a0, b0));
                let acc0_hi = _mm256_maddubs_epi16(ones_u8, _mm256_unpackhi_epi8(a0, b0));
                let acc1_lo = _mm256_maddubs_epi16(ones_u8, _mm256_unpacklo_epi8(a1, b1));
                let acc1_hi = _mm256_maddubs_epi16(ones_u8, _mm256_unpackhi_epi8(a1, b1));
                let acc2_lo = _mm256_maddubs_epi16(ones_u8, _mm256_unpacklo_epi8(a2, b2));
                let acc2_hi = _mm256_maddubs_epi16(ones_u8, _mm256_unpackhi_epi8(a2, b2));

                // Second half (cols 16..32): park `c0..c2` in a 96-byte L1 stack buffer so peak
                // live YMMs stay <= 15 while computing `d0..d2`.
                let (c0, c1, c2) = lut_4pair_3f!(wp, l0p, l1p, l2p, 128);
                let c_buf = [c0, c1, c2];
                let (d0, d1, d2) = lut_4pair_3f!(wp, l0p, l1p, l2p, 192);

                let acc0_lo = _mm256_add_epi16(
                    acc0_lo,
                    _mm256_maddubs_epi16(ones_u8, _mm256_unpacklo_epi8(c_buf[0], d0)),
                );
                let acc0_hi = _mm256_add_epi16(
                    acc0_hi,
                    _mm256_maddubs_epi16(ones_u8, _mm256_unpackhi_epi8(c_buf[0], d0)),
                );
                let acc1_lo = _mm256_add_epi16(
                    acc1_lo,
                    _mm256_maddubs_epi16(ones_u8, _mm256_unpacklo_epi8(c_buf[1], d1)),
                );
                let acc1_hi = _mm256_add_epi16(
                    acc1_hi,
                    _mm256_maddubs_epi16(ones_u8, _mm256_unpackhi_epi8(c_buf[1], d1)),
                );
                let acc2_lo = _mm256_add_epi16(
                    acc2_lo,
                    _mm256_maddubs_epi16(ones_u8, _mm256_unpacklo_epi8(c_buf[2], d2)),
                );
                let acc2_hi = _mm256_add_epi16(
                    acc2_hi,
                    _mm256_maddubs_epi16(ones_u8, _mm256_unpackhi_epi8(c_buf[2], d2)),
                );

                let ws0 = _mm256_loadu_ps(sp);
                let ws1 = _mm256_loadu_ps(sp.add(8));
                let ws2 = _mm256_loadu_ps(sp.add(16));
                let ws3 = _mm256_loadu_ps(sp.add(24));

                let xs0 = _mm256_set1_ps(*g_xs.add(lf));
                let xs1 = _mm256_set1_ps(*g_xs.add(lf + 1));
                let xs2 = _mm256_set1_ps(*g_xs.add(lf + 2));

                let y0p = y_tile[lf].as_mut_ptr();
                let y1p = y_tile[lf + 1].as_mut_ptr();
                let y2p = y_tile[lf + 2].as_mut_ptr();
                accum_f32_32_5bit!(y0p, acc0_lo, acc0_hi, ws0, ws1, ws2, ws3, xs0);
                accum_f32_32_5bit!(y1p, acc1_lo, acc1_hi, ws0, ws1, ws2, ws3, xs1);
                accum_f32_32_5bit!(y2p, acc2_lo, acc2_hi, ws0, ws1, ws2, ws3, xs2);
                lf += 3;
            }

            if lf < tf {
                let ws0 = _mm256_loadu_ps(sp);
                let ws1 = _mm256_loadu_ps(sp.add(8));
                let ws2 = _mm256_loadu_ps(sp.add(16));
                let ws3 = _mm256_loadu_ps(sp.add(24));
                while lf < tf {
                    let l0p = g_luts.add(lf * 256);
                    let a0 = lut_4pair_1f!(wp, l0p, 0);
                    let b0 = lut_4pair_1f!(wp, l0p, 64);
                    let mut acc_lo = _mm256_maddubs_epi16(ones_u8, _mm256_unpacklo_epi8(a0, b0));
                    let mut acc_hi = _mm256_maddubs_epi16(ones_u8, _mm256_unpackhi_epi8(a0, b0));
                    let c0 = lut_4pair_1f!(wp, l0p, 128);
                    let d0 = lut_4pair_1f!(wp, l0p, 192);
                    acc_lo = _mm256_add_epi16(
                        acc_lo,
                        _mm256_maddubs_epi16(ones_u8, _mm256_unpacklo_epi8(c0, d0)),
                    );
                    acc_hi = _mm256_add_epi16(
                        acc_hi,
                        _mm256_maddubs_epi16(ones_u8, _mm256_unpackhi_epi8(c0, d0)),
                    );
                    let xs0 = _mm256_set1_ps(*g_xs.add(lf));
                    let y0p = y_tile[lf].as_mut_ptr();
                    accum_f32_32_5bit!(y0p, acc_lo, acc_hi, ws0, ws1, ws2, ws3, xs0);
                    lf += 1;
                }
            }
        }

        for lf in 0..tf {
            std::slice::from_raw_parts_mut(out_ptr.add((f_tile + lf) * rows + r0), 32)
                .copy_from_slice(&y_tile[lf]);
        }
        f_tile += tf;
    }
}

/// Experimental 5-bit AVX2 T-MAC 32-row × 1-frame GEMV micro-kernel (`OHV_TMAC_BITS=5`, signed `i8` zero-bias).
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) unsafe fn gemv_32rows_avx2_lut_5bit(
    w_blk: &[u8],
    s_blk: &[f32],
    groups: usize,
    luts: &[u8],
    x_scales: &[f32],
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;

    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_u8 = _mm256_set1_epi8(1);

    let w_base = w_blk.as_ptr();
    let s_base = s_blk.as_ptr();
    let luts_base = luts.as_ptr();
    let xs_base = x_scales.as_ptr();

    let mut y0 = _mm256_setzero_ps();
    let mut y1 = _mm256_setzero_ps();
    let mut y2 = _mm256_setzero_ps();
    let mut y3 = _mm256_setzero_ps();

    macro_rules! lut_4pair_gemv {
        ($wp:expr, $lp:expr, $off:expr) => {{
            let w0 = _mm256_loadu_si256($wp.add($off) as *const __m256i);
            let lo0 = _mm256_and_si256(w0, mask_0f);
            let hi0 = _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f);
            let la = _mm256_broadcastsi128_si256(_mm_loadu_si128($lp.add($off) as *const __m128i));
            let lb =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($lp.add($off + 16) as *const __m128i));
            let s = _mm256_add_epi8(_mm256_shuffle_epi8(la, lo0), _mm256_shuffle_epi8(lb, hi0));

            let w1 = _mm256_loadu_si256($wp.add($off + 32) as *const __m256i);
            let lo1 = _mm256_and_si256(w1, mask_0f);
            let hi1 = _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f);
            let lc =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($lp.add($off + 32) as *const __m128i));
            let ld =
                _mm256_broadcastsi128_si256(_mm_loadu_si128($lp.add($off + 48) as *const __m128i));
            _mm256_add_epi8(
                s,
                _mm256_add_epi8(_mm256_shuffle_epi8(lc, lo1), _mm256_shuffle_epi8(ld, hi1)),
            )
        }};
    }

    for g in 0..groups {
        let xs_scalar = *xs_base.add(g);
        if xs_scalar == 0.0 {
            continue;
        }
        let wp = w_base.add(g * 256);
        let lp = luts_base.add(g * 256);

        let a = lut_4pair_gemv!(wp, lp, 0);
        let b = lut_4pair_gemv!(wp, lp, 64);
        let acc_lo = _mm256_maddubs_epi16(ones_u8, _mm256_unpacklo_epi8(a, b));
        let acc_hi = _mm256_maddubs_epi16(ones_u8, _mm256_unpackhi_epi8(a, b));

        let c = lut_4pair_gemv!(wp, lp, 128);
        let d = lut_4pair_gemv!(wp, lp, 192);
        let acc_lo = _mm256_add_epi16(
            acc_lo,
            _mm256_maddubs_epi16(ones_u8, _mm256_unpacklo_epi8(c, d)),
        );
        let acc_hi = _mm256_add_epi16(
            acc_hi,
            _mm256_maddubs_epi16(ones_u8, _mm256_unpackhi_epi8(c, d)),
        );

        let xs = _mm256_set1_ps(xs_scalar);
        let sp = s_base.add(g * 32);
        y0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_lo))),
            _mm256_mul_ps(_mm256_loadu_ps(sp), xs),
            y0,
        );
        y1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_hi))),
            _mm256_mul_ps(_mm256_loadu_ps(sp.add(8)), xs),
            y1,
        );
        y2 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_lo, 1))),
            _mm256_mul_ps(_mm256_loadu_ps(sp.add(16)), xs),
            y2,
        );
        y3 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_hi, 1))),
            _mm256_mul_ps(_mm256_loadu_ps(sp.add(24)), xs),
            y3,
        );
    }

    let dp = dst.as_mut_ptr();
    _mm256_storeu_ps(dp, y0);
    _mm256_storeu_ps(dp.add(8), y1);
    _mm256_storeu_ps(dp.add(16), y2);
    _mm256_storeu_ps(dp.add(24), y3);
}

/// ARM64 NEON (`vqtbl1q_u8`) T-MAC 32×4 LUT micro-kernel (`g`-outer, `f`-inner, `TF = 48`):
/// streams each weight block across 48 frames (`y_tile` = 6 KB + active group LUTs = 12 KB < 32 KB L1d)
/// and reuses unpacked weight nibbles across 4 frames simultaneously (25/32 NEON registers live, zero spills).
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn gemm_32rows_neon_lut(
    w_blk: &[u8],
    s_blk: &[f32],
    bias_rb: Option<&[f32]>,
    groups: usize,
    luts: &[u8],
    x_scales: &[f32],
    t: usize,
    rows: usize,
    r0: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;

    let mask_0f = vdupq_n_u8(0x0F);
    let bias_1024 = vdupq_n_s16(1024);
    let w_base = w_blk.as_ptr();
    let s_base = s_blk.as_ptr();
    let luts_base = luts.as_ptr();
    let xs_base = x_scales.as_ptr();
    let g_lut_stride = t * 256;

    const TF: usize = 48;
    let mut y_tile = [[0.0f32; 32]; TF];

    macro_rules! neon_frame_step {
        ($lp:expr, $k_off:expr, $lo0:expr, $hi0:expr, $lo1:expr, $hi1:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr) => {{
            let la = vld1q_u8($lp.add($k_off));
            let lb = vld1q_u8($lp.add($k_off + 16));
            let s_lo = vaddq_u8(vqtbl1q_u8(la, $lo0), vqtbl1q_u8(lb, $hi0));
            $a0 = vaddw_u8($a0, vget_low_u8(s_lo));
            $a1 = vaddw_u8($a1, vget_high_u8(s_lo));
            let s_hi = vaddq_u8(vqtbl1q_u8(la, $lo1), vqtbl1q_u8(lb, $hi1));
            $a2 = vaddw_u8($a2, vget_low_u8(s_hi));
            $a3 = vaddw_u8($a3, vget_high_u8(s_hi));
        }};
    }

    macro_rules! neon_accum_f32_32 {
        ($yp:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr, $ws:expr, $xs:expr) => {{
            let accs = [
                vsubq_s16(vreinterpretq_s16_u16($a0), bias_1024),
                vsubq_s16(vreinterpretq_s16_u16($a1), bias_1024),
                vsubq_s16(vreinterpretq_s16_u16($a2), bias_1024),
                vsubq_s16(vreinterpretq_s16_u16($a3), bias_1024),
            ];
            for (idx, sv) in accs.iter().enumerate() {
                let off = idx * 8;
                let lo_f = vcvtq_f32_s32(vmovl_s16(vget_low_s16(*sv)));
                let hi_f = vcvtq_f32_s32(vmovl_s16(vget_high_s16(*sv)));
                let w_lo = vmulq_f32($ws[idx * 2], $xs);
                let w_hi = vmulq_f32($ws[idx * 2 + 1], $xs);
                vst1q_f32($yp.add(off), vfmaq_f32(vld1q_f32($yp.add(off)), lo_f, w_lo));
                vst1q_f32(
                    $yp.add(off + 4),
                    vfmaq_f32(vld1q_f32($yp.add(off + 4)), hi_f, w_hi),
                );
            }
        }};
    }

    let mut f_tile = 0usize;
    while f_tile < t {
        let tf = (t - f_tile).min(TF);
        if let Some(b) = bias_rb {
            for y in &mut y_tile[..tf] {
                y.copy_from_slice(b);
            }
        } else {
            for y in &mut y_tile[..tf] {
                *y = [0.0f32; 32];
            }
        }

        // `g`-outer, `f`-inner: stream each 256-byte weight group ONCE across all `tf` frames.
        for g in 0..groups {
            let wp = w_base.add(g * 256);
            let sp = s_base.add(g * 32);
            let ws = [
                vld1q_f32(sp),
                vld1q_f32(sp.add(4)),
                vld1q_f32(sp.add(8)),
                vld1q_f32(sp.add(12)),
                vld1q_f32(sp.add(16)),
                vld1q_f32(sp.add(20)),
                vld1q_f32(sp.add(24)),
                vld1q_f32(sp.add(28)),
            ];
            let g_luts = luts_base.add(g * g_lut_stride + f_tile * 256);
            let g_xs = xs_base.add(g * t + f_tile);

            let mut lf = 0usize;
            while lf + 4 <= tf {
                let l0p = g_luts.add(lf * 256);
                let l1p = l0p.add(256);
                let l2p = l0p.add(512);
                let l3p = l0p.add(768);

                let (mut a00, mut a01, mut a02, mut a03) = (
                    vdupq_n_u16(0),
                    vdupq_n_u16(0),
                    vdupq_n_u16(0),
                    vdupq_n_u16(0),
                );
                let (mut a10, mut a11, mut a12, mut a13) = (
                    vdupq_n_u16(0),
                    vdupq_n_u16(0),
                    vdupq_n_u16(0),
                    vdupq_n_u16(0),
                );
                let (mut a20, mut a21, mut a22, mut a23) = (
                    vdupq_n_u16(0),
                    vdupq_n_u16(0),
                    vdupq_n_u16(0),
                    vdupq_n_u16(0),
                );
                let (mut a30, mut a31, mut a32, mut a33) = (
                    vdupq_n_u16(0),
                    vdupq_n_u16(0),
                    vdupq_n_u16(0),
                    vdupq_n_u16(0),
                );

                for k in 0..8usize {
                    let k_off = k * 32;
                    let w_lo = vld1q_u8(wp.add(k_off));
                    let w_hi = vld1q_u8(wp.add(k_off + 16));
                    let lo0 = vandq_u8(w_lo, mask_0f);
                    let hi0 = vshrq_n_u8::<4>(w_lo);
                    let lo1 = vandq_u8(w_hi, mask_0f);
                    let hi1 = vshrq_n_u8::<4>(w_hi);

                    neon_frame_step!(l0p, k_off, lo0, hi0, lo1, hi1, a00, a01, a02, a03);
                    neon_frame_step!(l1p, k_off, lo0, hi0, lo1, hi1, a10, a11, a12, a13);
                    neon_frame_step!(l2p, k_off, lo0, hi0, lo1, hi1, a20, a21, a22, a23);
                    neon_frame_step!(l3p, k_off, lo0, hi0, lo1, hi1, a30, a31, a32, a33);
                }

                let xs0 = vdupq_n_f32(*g_xs.add(lf));
                let xs1 = vdupq_n_f32(*g_xs.add(lf + 1));
                let xs2 = vdupq_n_f32(*g_xs.add(lf + 2));
                let xs3 = vdupq_n_f32(*g_xs.add(lf + 3));

                neon_accum_f32_32!(y_tile[lf].as_mut_ptr(), a00, a01, a02, a03, ws, xs0);
                neon_accum_f32_32!(y_tile[lf + 1].as_mut_ptr(), a10, a11, a12, a13, ws, xs1);
                neon_accum_f32_32!(y_tile[lf + 2].as_mut_ptr(), a20, a21, a22, a23, ws, xs2);
                neon_accum_f32_32!(y_tile[lf + 3].as_mut_ptr(), a30, a31, a32, a33, ws, xs3);
                lf += 4;
            }

            while lf < tf {
                let l0p = g_luts.add(lf * 256);
                let (mut a0, mut a1, mut a2, mut a3) = (
                    vdupq_n_u16(0),
                    vdupq_n_u16(0),
                    vdupq_n_u16(0),
                    vdupq_n_u16(0),
                );
                for k in 0..8usize {
                    let k_off = k * 32;
                    let w_lo = vld1q_u8(wp.add(k_off));
                    let w_hi = vld1q_u8(wp.add(k_off + 16));
                    let lo0 = vandq_u8(w_lo, mask_0f);
                    let hi0 = vshrq_n_u8::<4>(w_lo);
                    let lo1 = vandq_u8(w_hi, mask_0f);
                    let hi1 = vshrq_n_u8::<4>(w_hi);
                    neon_frame_step!(l0p, k_off, lo0, hi0, lo1, hi1, a0, a1, a2, a3);
                }
                let xs0 = vdupq_n_f32(*g_xs.add(lf));
                neon_accum_f32_32!(y_tile[lf].as_mut_ptr(), a0, a1, a2, a3, ws, xs0);
                lf += 1;
            }
        }

        for lf in 0..tf {
            std::slice::from_raw_parts_mut(out_ptr.add((f_tile + lf) * rows + r0), 32)
                .copy_from_slice(&y_tile[lf]);
        }
        f_tile += tf;
    }
}

/// Dedicated 32-row × 1-frame ARM64 NEON T-MAC GEMV micro-kernel (`t == 1`).
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
pub(super) unsafe fn gemv_32rows_neon_lut(
    w_blk: &[u8],
    s_blk: &[f32],
    groups: usize,
    luts: &[u8],
    x_scales: &[f32],
    dst: &mut [f32],
) {
    use std::arch::aarch64::*;

    let mask_0f = vdupq_n_u8(0x0F);
    let bias_1024 = vdupq_n_s16(1024);
    let w_base = w_blk.as_ptr();
    let s_base = s_blk.as_ptr();
    let luts_base = luts.as_ptr();
    let xs_base = x_scales.as_ptr();

    let mut y0 = vdupq_n_f32(0.0);
    let mut y1 = vdupq_n_f32(0.0);
    let mut y2 = vdupq_n_f32(0.0);
    let mut y3 = vdupq_n_f32(0.0);
    let mut y4 = vdupq_n_f32(0.0);
    let mut y5 = vdupq_n_f32(0.0);
    let mut y6 = vdupq_n_f32(0.0);
    let mut y7 = vdupq_n_f32(0.0);

    for g in 0..groups {
        let xs_scalar = *xs_base.add(g);
        if xs_scalar == 0.0 {
            continue;
        }
        let wp = w_base.add(g * 256);
        let lp = luts_base.add(g * 256);
        let mut a0 = vdupq_n_u16(0);
        let mut a1 = vdupq_n_u16(0);
        let mut a2 = vdupq_n_u16(0);
        let mut a3 = vdupq_n_u16(0);

        for k in 0..8usize {
            let k_off = k * 32;
            let w_lo = vld1q_u8(wp.add(k_off));
            let w_hi = vld1q_u8(wp.add(k_off + 16));
            let la = vld1q_u8(lp.add(k_off));
            let lb = vld1q_u8(lp.add(k_off + 16));

            let s_lo = vaddq_u8(
                vqtbl1q_u8(la, vandq_u8(w_lo, mask_0f)),
                vqtbl1q_u8(lb, vshrq_n_u8::<4>(w_lo)),
            );
            a0 = vaddw_u8(a0, vget_low_u8(s_lo));
            a1 = vaddw_u8(a1, vget_high_u8(s_lo));

            let s_hi = vaddq_u8(
                vqtbl1q_u8(la, vandq_u8(w_hi, mask_0f)),
                vqtbl1q_u8(lb, vshrq_n_u8::<4>(w_hi)),
            );
            a2 = vaddw_u8(a2, vget_low_u8(s_hi));
            a3 = vaddw_u8(a3, vget_high_u8(s_hi));
        }

        let s0 = vsubq_s16(vreinterpretq_s16_u16(a0), bias_1024);
        let s1 = vsubq_s16(vreinterpretq_s16_u16(a1), bias_1024);
        let s2 = vsubq_s16(vreinterpretq_s16_u16(a2), bias_1024);
        let s3 = vsubq_s16(vreinterpretq_s16_u16(a3), bias_1024);

        let sp = s_base.add(g * 32);
        let xs = vdupq_n_f32(xs_scalar);
        y0 = vfmaq_f32(
            y0,
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),
            vmulq_f32(vld1q_f32(sp), xs),
        );
        y1 = vfmaq_f32(
            y1,
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))),
            vmulq_f32(vld1q_f32(sp.add(4)), xs),
        );
        y2 = vfmaq_f32(
            y2,
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),
            vmulq_f32(vld1q_f32(sp.add(8)), xs),
        );
        y3 = vfmaq_f32(
            y3,
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))),
            vmulq_f32(vld1q_f32(sp.add(12)), xs),
        );
        y4 = vfmaq_f32(
            y4,
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),
            vmulq_f32(vld1q_f32(sp.add(16)), xs),
        );
        y5 = vfmaq_f32(
            y5,
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))),
            vmulq_f32(vld1q_f32(sp.add(20)), xs),
        );
        y6 = vfmaq_f32(
            y6,
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),
            vmulq_f32(vld1q_f32(sp.add(24)), xs),
        );
        y7 = vfmaq_f32(
            y7,
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))),
            vmulq_f32(vld1q_f32(sp.add(28)), xs),
        );
    }

    let dp = dst.as_mut_ptr();
    vst1q_f32(dp, y0);
    vst1q_f32(dp.add(4), y1);
    vst1q_f32(dp.add(8), y2);
    vst1q_f32(dp.add(12), y3);
    vst1q_f32(dp.add(16), y4);
    vst1q_f32(dp.add(20), y5);
    vst1q_f32(dp.add(24), y6);
    vst1q_f32(dp.add(28), y7);
}

/// Experimental 5-bit ARM64 NEON (`vqtbl1q_s8`) T-MAC 32×4 LUT micro-kernel (`OHV_TMAC_BITS=5`):
/// sums 2 consecutive `k` steps (`4` pairs = `8` weights) in signed `i8` (`[-120, 120]`)
/// before widening directly via `vaddw_s8`, halving widening ops from 32 → 16 per frame and
/// eliminating `bias_480` + `vsubq_s16` completely. Uses `TF = 48` for L1d residency.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn gemm_32rows_neon_lut_5bit(
    w_blk: &[u8],
    s_blk: &[f32],
    bias_rb: Option<&[f32]>,
    groups: usize,
    luts: &[u8],
    x_scales: &[f32],
    t: usize,
    rows: usize,
    r0: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;

    let mask_0f = vdupq_n_u8(0x0F);
    let w_base = w_blk.as_ptr();
    let s_base = s_blk.as_ptr();
    let luts_base = luts.as_ptr() as *const i8;
    let xs_base = x_scales.as_ptr();
    let g_lut_stride = t * 256;

    const TF: usize = 48;
    let mut y_tile = [[0.0f32; 32]; TF];

    macro_rules! neon_frame_step_5bit {
        ($lp:expr, $off:expr, $w0_lo:expr, $w0_hi:expr, $w1_lo:expr, $w1_hi:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr) => {{
            let la0 = vld1q_s8($lp.add($off));
            let lb0 = vld1q_s8($lp.add($off + 16));
            let s_lo = vaddq_s8(
                vqtbl1q_s8(la0, vandq_u8($w0_lo, mask_0f)),
                vqtbl1q_s8(lb0, vshrq_n_u8::<4>($w0_lo)),
            );
            let s_hi = vaddq_s8(
                vqtbl1q_s8(la0, vandq_u8($w0_hi, mask_0f)),
                vqtbl1q_s8(lb0, vshrq_n_u8::<4>($w0_hi)),
            );

            let la1 = vld1q_s8($lp.add($off + 32));
            let lb1 = vld1q_s8($lp.add($off + 48));
            let s_lo = vaddq_s8(
                s_lo,
                vaddq_s8(
                    vqtbl1q_s8(la1, vandq_u8($w1_lo, mask_0f)),
                    vqtbl1q_s8(lb1, vshrq_n_u8::<4>($w1_lo)),
                ),
            );
            let s_hi = vaddq_s8(
                s_hi,
                vaddq_s8(
                    vqtbl1q_s8(la1, vandq_u8($w1_hi, mask_0f)),
                    vqtbl1q_s8(lb1, vshrq_n_u8::<4>($w1_hi)),
                ),
            );

            $a0 = vaddw_s8($a0, vget_low_s8(s_lo));
            $a1 = vaddw_s8($a1, vget_high_s8(s_lo));
            $a2 = vaddw_s8($a2, vget_low_s8(s_hi));
            $a3 = vaddw_s8($a3, vget_high_s8(s_hi));
        }};
    }

    macro_rules! neon_accum_f32_32_5bit {
        ($yp:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr, $ws:expr, $xs:expr) => {{
            let accs = [$a0, $a1, $a2, $a3];
            for (idx, sv) in accs.iter().enumerate() {
                let off = idx * 8;
                let lo_f = vcvtq_f32_s32(vmovl_s16(vget_low_s16(*sv)));
                let hi_f = vcvtq_f32_s32(vmovl_s16(vget_high_s16(*sv)));
                let w_lo = vmulq_f32($ws[idx * 2], $xs);
                let w_hi = vmulq_f32($ws[idx * 2 + 1], $xs);
                vst1q_f32($yp.add(off), vfmaq_f32(vld1q_f32($yp.add(off)), lo_f, w_lo));
                vst1q_f32(
                    $yp.add(off + 4),
                    vfmaq_f32(vld1q_f32($yp.add(off + 4)), hi_f, w_hi),
                );
            }
        }};
    }

    let mut f_tile = 0usize;
    while f_tile < t {
        let tf = (t - f_tile).min(TF);
        if let Some(b) = bias_rb {
            for y in &mut y_tile[..tf] {
                y.copy_from_slice(b);
            }
        } else {
            for y in &mut y_tile[..tf] {
                *y = [0.0f32; 32];
            }
        }

        for g in 0..groups {
            let wp = w_base.add(g * 256);
            let sp = s_base.add(g * 32);
            let ws = [
                vld1q_f32(sp),
                vld1q_f32(sp.add(4)),
                vld1q_f32(sp.add(8)),
                vld1q_f32(sp.add(12)),
                vld1q_f32(sp.add(16)),
                vld1q_f32(sp.add(20)),
                vld1q_f32(sp.add(24)),
                vld1q_f32(sp.add(28)),
            ];
            let g_luts = luts_base.add(g * g_lut_stride + f_tile * 256);
            let g_xs = xs_base.add(g * t + f_tile);

            let mut lf = 0usize;
            while lf + 4 <= tf {
                let l0p = g_luts.add(lf * 256);
                let l1p = l0p.add(256);
                let l2p = l0p.add(512);
                let l3p = l0p.add(768);

                let (mut a00, mut a01, mut a02, mut a03) = (
                    vdupq_n_s16(0),
                    vdupq_n_s16(0),
                    vdupq_n_s16(0),
                    vdupq_n_s16(0),
                );
                let (mut a10, mut a11, mut a12, mut a13) = (
                    vdupq_n_s16(0),
                    vdupq_n_s16(0),
                    vdupq_n_s16(0),
                    vdupq_n_s16(0),
                );
                let (mut a20, mut a21, mut a22, mut a23) = (
                    vdupq_n_s16(0),
                    vdupq_n_s16(0),
                    vdupq_n_s16(0),
                    vdupq_n_s16(0),
                );
                let (mut a30, mut a31, mut a32, mut a33) = (
                    vdupq_n_s16(0),
                    vdupq_n_s16(0),
                    vdupq_n_s16(0),
                    vdupq_n_s16(0),
                );

                for m in 0..4usize {
                    let off = m * 64;
                    let w0_lo = vld1q_u8(wp.add(off));
                    let w0_hi = vld1q_u8(wp.add(off + 16));
                    let w1_lo = vld1q_u8(wp.add(off + 32));
                    let w1_hi = vld1q_u8(wp.add(off + 48));

                    neon_frame_step_5bit!(l0p, off, w0_lo, w0_hi, w1_lo, w1_hi, a00, a01, a02, a03);
                    neon_frame_step_5bit!(l1p, off, w0_lo, w0_hi, w1_lo, w1_hi, a10, a11, a12, a13);
                    neon_frame_step_5bit!(l2p, off, w0_lo, w0_hi, w1_lo, w1_hi, a20, a21, a22, a23);
                    neon_frame_step_5bit!(l3p, off, w0_lo, w0_hi, w1_lo, w1_hi, a30, a31, a32, a33);
                }

                let xs0 = vdupq_n_f32(*g_xs.add(lf));
                let xs1 = vdupq_n_f32(*g_xs.add(lf + 1));
                let xs2 = vdupq_n_f32(*g_xs.add(lf + 2));
                let xs3 = vdupq_n_f32(*g_xs.add(lf + 3));

                neon_accum_f32_32_5bit!(y_tile[lf].as_mut_ptr(), a00, a01, a02, a03, ws, xs0);
                neon_accum_f32_32_5bit!(y_tile[lf + 1].as_mut_ptr(), a10, a11, a12, a13, ws, xs1);
                neon_accum_f32_32_5bit!(y_tile[lf + 2].as_mut_ptr(), a20, a21, a22, a23, ws, xs2);
                neon_accum_f32_32_5bit!(y_tile[lf + 3].as_mut_ptr(), a30, a31, a32, a33, ws, xs3);
                lf += 4;
            }

            while lf < tf {
                let l0p = g_luts.add(lf * 256);
                let (mut a0, mut a1, mut a2, mut a3) = (
                    vdupq_n_s16(0),
                    vdupq_n_s16(0),
                    vdupq_n_s16(0),
                    vdupq_n_s16(0),
                );
                for m in 0..4usize {
                    let off = m * 64;
                    let w0_lo = vld1q_u8(wp.add(off));
                    let w0_hi = vld1q_u8(wp.add(off + 16));
                    let w1_lo = vld1q_u8(wp.add(off + 32));
                    let w1_hi = vld1q_u8(wp.add(off + 48));
                    neon_frame_step_5bit!(l0p, off, w0_lo, w0_hi, w1_lo, w1_hi, a0, a1, a2, a3);
                }
                let xs0 = vdupq_n_f32(*g_xs.add(lf));
                neon_accum_f32_32_5bit!(y_tile[lf].as_mut_ptr(), a0, a1, a2, a3, ws, xs0);
                lf += 1;
            }
        }

        for lf in 0..tf {
            std::slice::from_raw_parts_mut(out_ptr.add((f_tile + lf) * rows + r0), 32)
                .copy_from_slice(&y_tile[lf]);
        }
        f_tile += tf;
    }
}

/// Experimental 5-bit ARM64 NEON 32-row × 1-frame GEMV micro-kernel (`OHV_TMAC_BITS=5`, signed `i8` zero-bias).
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
pub(super) unsafe fn gemv_32rows_neon_lut_5bit(
    w_blk: &[u8],
    s_blk: &[f32],
    groups: usize,
    luts: &[u8],
    x_scales: &[f32],
    dst: &mut [f32],
) {
    use std::arch::aarch64::*;

    let mask_0f = vdupq_n_u8(0x0F);
    let w_base = w_blk.as_ptr();
    let s_base = s_blk.as_ptr();
    let luts_base = luts.as_ptr() as *const i8;
    let xs_base = x_scales.as_ptr();

    let mut y0 = vdupq_n_f32(0.0);
    let mut y1 = vdupq_n_f32(0.0);
    let mut y2 = vdupq_n_f32(0.0);
    let mut y3 = vdupq_n_f32(0.0);
    let mut y4 = vdupq_n_f32(0.0);
    let mut y5 = vdupq_n_f32(0.0);
    let mut y6 = vdupq_n_f32(0.0);
    let mut y7 = vdupq_n_f32(0.0);

    for g in 0..groups {
        let xs_scalar = *xs_base.add(g);
        if xs_scalar == 0.0 {
            continue;
        }
        let wp = w_base.add(g * 256);
        let lp = luts_base.add(g * 256);
        let mut a0 = vdupq_n_s16(0);
        let mut a1 = vdupq_n_s16(0);
        let mut a2 = vdupq_n_s16(0);
        let mut a3 = vdupq_n_s16(0);

        for m in 0..4usize {
            let off = m * 64;
            let w0_lo = vld1q_u8(wp.add(off));
            let w0_hi = vld1q_u8(wp.add(off + 16));
            let la0 = vld1q_s8(lp.add(off));
            let lb0 = vld1q_s8(lp.add(off + 16));
            let s_lo = vaddq_s8(
                vqtbl1q_s8(la0, vandq_u8(w0_lo, mask_0f)),
                vqtbl1q_s8(lb0, vshrq_n_u8::<4>(w0_lo)),
            );
            let s_hi = vaddq_s8(
                vqtbl1q_s8(la0, vandq_u8(w0_hi, mask_0f)),
                vqtbl1q_s8(lb0, vshrq_n_u8::<4>(w0_hi)),
            );

            let w1_lo = vld1q_u8(wp.add(off + 32));
            let w1_hi = vld1q_u8(wp.add(off + 48));
            let la1 = vld1q_s8(lp.add(off + 32));
            let lb1 = vld1q_s8(lp.add(off + 48));
            let s_lo = vaddq_s8(
                s_lo,
                vaddq_s8(
                    vqtbl1q_s8(la1, vandq_u8(w1_lo, mask_0f)),
                    vqtbl1q_s8(lb1, vshrq_n_u8::<4>(w1_lo)),
                ),
            );
            let s_hi = vaddq_s8(
                s_hi,
                vaddq_s8(
                    vqtbl1q_s8(la1, vandq_u8(w1_hi, mask_0f)),
                    vqtbl1q_s8(lb1, vshrq_n_u8::<4>(w1_hi)),
                ),
            );

            a0 = vaddw_s8(a0, vget_low_s8(s_lo));
            a1 = vaddw_s8(a1, vget_high_s8(s_lo));
            a2 = vaddw_s8(a2, vget_low_s8(s_hi));
            a3 = vaddw_s8(a3, vget_high_s8(s_hi));
        }

        let sp = s_base.add(g * 32);
        let xs = vdupq_n_f32(xs_scalar);
        y0 = vfmaq_f32(
            y0,
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(a0))),
            vmulq_f32(vld1q_f32(sp), xs),
        );
        y1 = vfmaq_f32(
            y1,
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(a0))),
            vmulq_f32(vld1q_f32(sp.add(4)), xs),
        );
        y2 = vfmaq_f32(
            y2,
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(a1))),
            vmulq_f32(vld1q_f32(sp.add(8)), xs),
        );
        y3 = vfmaq_f32(
            y3,
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(a1))),
            vmulq_f32(vld1q_f32(sp.add(12)), xs),
        );
        y4 = vfmaq_f32(
            y4,
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(a2))),
            vmulq_f32(vld1q_f32(sp.add(16)), xs),
        );
        y5 = vfmaq_f32(
            y5,
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(a2))),
            vmulq_f32(vld1q_f32(sp.add(20)), xs),
        );
        y6 = vfmaq_f32(
            y6,
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(a3))),
            vmulq_f32(vld1q_f32(sp.add(24)), xs),
        );
        y7 = vfmaq_f32(
            y7,
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(a3))),
            vmulq_f32(vld1q_f32(sp.add(28)), xs),
        );
    }

    let dp = dst.as_mut_ptr();
    vst1q_f32(dp, y0);
    vst1q_f32(dp.add(4), y1);
    vst1q_f32(dp.add(8), y2);
    vst1q_f32(dp.add(12), y3);
    vst1q_f32(dp.add(16), y4);
    vst1q_f32(dp.add(20), y5);
    vst1q_f32(dp.add(24), y6);
    vst1q_f32(dp.add(28), y7);
}
