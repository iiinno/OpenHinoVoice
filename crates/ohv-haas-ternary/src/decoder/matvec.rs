//! Single-threaded SIMD f32 and quantized linear matrix-vector product kernels.

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use super::ops::hsum256_ps;
use crate::weights::LinearWeight;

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
pub(super) fn f32_matvec_into(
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
pub(super) fn linear_matvec_into(
    w: &LinearWeight,
    bias: Option<&[f32]>,
    x: &[f32],
    out: &mut [f32],
) {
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
