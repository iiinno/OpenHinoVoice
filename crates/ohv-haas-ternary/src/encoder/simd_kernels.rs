//! Scalar and AVX2/FMA SIMD kernels for encoder activations, attention heads, GLU, and vector axpy.

use rayon::prelude::*;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use crate::HEAD_DIM;

#[inline]
pub(super) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub(super) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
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
pub(super) unsafe fn run_attn_head_avx2(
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
pub(super) unsafe fn glu_row_avx2(a: &[f32], b: &[f32], dst: &mut [f32]) {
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
pub(super) unsafe fn mul_add_slice_avx2(dst: &mut [f32], src: &[f32], w: &[f32]) {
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
pub(super) fn axpy_slice(dst: &mut [f32], src: &[f32], w: f32) {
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
pub(super) fn silu_in_place_par(data: &mut [f32]) {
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
pub(super) unsafe fn silu_slice_avx2(data: &mut [f32]) {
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
