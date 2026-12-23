//! Group-quantized `i8` weight matrix and AVX2 / NEON `i8` GEMV/GEMM kernels.

#[cfg(any(
    all(feature = "simd", target_arch = "x86_64"),
    all(feature = "simd", target_arch = "aarch64")
))]
use std::cell::RefCell;

use rayon::prelude::*;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use super::cpu_caps;
#[cfg(any(
    all(feature = "simd", target_arch = "x86_64"),
    all(feature = "simd", target_arch = "aarch64")
))]
use super::SendMutPtr;

#[cfg(any(
    all(feature = "simd", target_arch = "x86_64"),
    all(feature = "simd", target_arch = "aarch64")
))]
thread_local! {
    /// Reusable quantized `i8` activation scratchpad for `Int8Matrix::matvec`.
    static MATVEC_I8_BUF: RefCell<Vec<i8>> = RefCell::new(Vec::new());
}

/// Group-quantized `i8` tensor with per-group f32 scales.
#[derive(Debug, Clone)]
pub struct Int8Matrix {
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
    pub group_width: usize,
    pub shape: Vec<usize>,
}

impl Int8Matrix {
    /// Dequantizes all elements to `Vec<f32>` in row-major order.
    pub fn dequantize_f32(&self) -> Vec<f32> {
        assert!(
            self.group_width > 0,
            "Int8Matrix group_width must be non-zero"
        );
        let mut out = vec![0.0f32; self.data.len()];
        for (g, &scale) in self.scales.iter().enumerate() {
            let start = g * self.group_width;
            if start >= self.data.len() {
                break;
            }
            let end = (start + self.group_width).min(self.data.len());
            for i in start..end {
                out[i] = (self.data[i] as f32) * scale;
            }
        }
        out
    }

    /// Computes `out = W * x` for a 2D `[rows, cols]` int8 matrix with AVX2/NEON SIMD.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(
            self.shape.len(),
            2,
            "Int8Matrix::matvec requires a 2D matrix"
        );
        let rows = self.shape[0];
        let cols = self.shape[1];
        assert_eq!(x.len(), cols, "Int8Matrix::matvec input length mismatch");
        assert_eq!(out.len(), rows, "Int8Matrix::matvec output length mismatch");
        assert!(
            self.group_width > 0,
            "Int8Matrix group_width must be non-zero"
        );

        if rows == 0 || cols == 0 {
            out.fill(0.0);
            return;
        }

        // Fast per-row quantized i8 x i8 path (e.g. `joint.joint_net.2` [3078, 640]
        // and `encoder.pre_encode.out` [1024, 4096]): quantizes `x` once and runs
        // 64-row chunked 4-row-blocked SIMD dot products.
        if self.group_width == cols && cols % 32 == 0 && rows >= 64 {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            let use_avx2 = cpu_caps().avx2_fma;

            #[cfg(any(
                all(feature = "simd", target_arch = "x86_64"),
                all(feature = "simd", target_arch = "aarch64")
            ))]
            {
                let has_i8_simd = {
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    {
                        use_avx2
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    {
                        true
                    }
                };
                if has_i8_simd {
                    self.matvec_i8_quantized(x, out, rows, cols);
                    return;
                }
            }
        }

        // Fallback per-row f32 path (`group_width == cols`).
        if self.group_width == cols {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            let use_avx2 = cpu_caps().avx2_fma;

            let data = &self.data;
            let scales = &self.scales;

            let compute_row = |r: usize| -> f32 {
                let row = &data[r * cols..(r + 1) * cols];
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if use_avx2 {
                    // SAFETY: AVX2 + FMA checked via `cpu_caps()`; `row` and `x` have length `cols`.
                    return unsafe { dot_i8_f32_avx2(row, x) } * scales[r];
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                {
                    // SAFETY: NEON is mandatory on aarch64.
                    return unsafe { dot_i8_f32_neon(row, x) } * scales[r];
                }
                #[allow(unreachable_code)]
                {
                    let mut sum = 0.0f32;
                    for k in 0..cols {
                        sum += (row[k] as f32) * x[k];
                    }
                    sum * scales[r]
                }
            };

            if rows.saturating_mul(cols) >= 512_000 {
                out.par_chunks_mut(128).enumerate().for_each(|(ci, chunk)| {
                    let r0 = ci * 128;
                    for (j, dst) in chunk.iter_mut().enumerate() {
                        *dst = compute_row(r0 + j);
                    }
                });
            } else {
                for (r, dst) in out.iter_mut().enumerate() {
                    *dst = compute_row(r);
                }
            }
            return;
        }

        let gw = self.group_width;
        for (r, out_val) in out.iter_mut().enumerate() {
            let row_start = r * cols;
            let mut acc = 0.0f32;
            let mut c = 0usize;
            while c < cols {
                let flat = row_start + c;
                let scale = self.scales[flat / gw];
                let step = (gw - (flat % gw)).min(cols - c);
                let d_slice = &self.data[flat..flat + step];
                let x_slice = &x[c..c + step];
                let mut group_dot = 0.0f32;
                for k in 0..step {
                    group_dot += (d_slice[k] as f32) * x_slice[k];
                }
                acc += group_dot * scale;
                c += step;
            }
            *out_val = acc;
        }
    }

    #[cfg(any(
        all(feature = "simd", target_arch = "x86_64"),
        all(feature = "simd", target_arch = "aarch64")
    ))]
    fn matvec_i8_quantized(&self, x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
        let data = &self.data;
        let scales = &self.scales;

        MATVEC_I8_BUF.with(|cell| {
            let mut x_q_buf = cell.borrow_mut();
            if x_q_buf.len() < cols {
                x_q_buf.resize(cols, 0);
            }
            let x_q = &mut x_q_buf[..cols];
            let x_sc = {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                {
                    // SAFETY: Caller verified AVX2+FMA and `cols % 32 == 0`.
                    unsafe { quantize_row_i8_avx2(x, x_q) }
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                {
                    // SAFETY: NEON is mandatory on aarch64 and `cols % 32 == 0`.
                    unsafe { quantize_row_i8_neon(x, x_q) }
                }
            };
            if x_sc == 0.0 {
                out.fill(0.0);
                return;
            }
            let x_q_ref: &[i8] = &*x_q;

            let process_chunk = |r0: usize, dst: &mut [f32]| {
                let len = dst.len();
                let mut j = 0usize;
                while j + 4 <= len {
                    let r = r0 + j;
                    let w0 = &data[r * cols..(r + 1) * cols];
                    let w1 = &data[(r + 1) * cols..(r + 2) * cols];
                    let w2 = &data[(r + 2) * cols..(r + 3) * cols];
                    let w3 = &data[(r + 3) * cols..(r + 4) * cols];
                    let sums = {
                        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                        {
                            // SAFETY: Caller verified AVX2+FMA; all slices have length `cols` (`% 32 == 0`).
                            unsafe { dot4_i8_i8_avx2(w0, w1, w2, w3, x_q_ref) }
                        }
                        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                        {
                            // SAFETY: NEON is mandatory on aarch64; all slices have length `cols` (`% 32 == 0`).
                            unsafe { dot4_i8_i8_neon(w0, w1, w2, w3, x_q_ref) }
                        }
                    };
                    dst[j] = (sums[0] as f32) * (scales[r] * x_sc);
                    dst[j + 1] = (sums[1] as f32) * (scales[r + 1] * x_sc);
                    dst[j + 2] = (sums[2] as f32) * (scales[r + 2] * x_sc);
                    dst[j + 3] = (sums[3] as f32) * (scales[r + 3] * x_sc);
                    j += 4;
                }
                while j < len {
                    let r = r0 + j;
                    let w0 = &data[r * cols..(r + 1) * cols];
                    let sum = {
                        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                        {
                            // SAFETY: Caller verified AVX2+FMA; slices have length `cols` (`% 32 == 0`).
                            unsafe { dot1_i8_i8_avx2(w0, x_q_ref) }
                        }
                        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                        {
                            // SAFETY: NEON is mandatory on aarch64; slices have length `cols` (`% 32 == 0`).
                            unsafe { dot1_i8_i8_neon(w0, x_q_ref) }
                        }
                    };
                    dst[j] = (sum as f32) * (scales[r] * x_sc);
                    j += 1;
                }
            };

            if rows.saturating_mul(cols) >= 512_000 {
                out.par_chunks_mut(128)
                    .enumerate()
                    .for_each(|(ci, chunk)| process_chunk(ci * 128, chunk));
            } else {
                for (ci, chunk) in out.chunks_mut(128).enumerate() {
                    process_chunk(ci * 128, chunk);
                }
            }
        });
    }

    /// Computes batched matrix multiplication where `x` is `[t, cols]` and `out` is `[t, rows]`.
    pub fn matmul_batch(&self, x: &[f32], t: usize, out: &mut [f32]) {
        assert_eq!(
            self.shape.len(),
            2,
            "Int8Matrix::matmul_batch requires a 2D matrix"
        );
        let rows = self.shape[0];
        let cols = self.shape[1];
        assert_eq!(
            x.len(),
            t * cols,
            "Int8Matrix::matmul_batch input length mismatch"
        );
        assert_eq!(
            out.len(),
            t * rows,
            "Int8Matrix::matmul_batch output length mismatch"
        );

        if t == 0 || rows == 0 {
            return;
        }
        if cols == 0 {
            out.fill(0.0);
            return;
        }

        if t >= 4 && self.group_width == cols && cols % 32 == 0 {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if cpu_caps().avx2_fma {
                self.matmul_batch_i8_simd(x, t, out, rows, cols);
                return;
            }
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            {
                self.matmul_batch_i8_simd(x, t, out, rows, cols);
                return;
            }
        }

        if t >= 4 {
            out.par_chunks_exact_mut(rows)
                .zip(x.par_chunks_exact(cols))
                .for_each(|(out_row, x_row)| {
                    self.matvec_single_thread(x_row, out_row);
                });
        } else {
            for frame in 0..t {
                let x_row = &x[frame * cols..(frame + 1) * cols];
                let out_row = &mut out[frame * rows..(frame + 1) * rows];
                self.matvec(x_row, out_row);
            }
        }
    }

    #[cfg(any(
        all(feature = "simd", target_arch = "x86_64"),
        all(feature = "simd", target_arch = "aarch64")
    ))]
    fn matmul_batch_i8_simd(&self, x: &[f32], t: usize, out: &mut [f32], rows: usize, cols: usize) {
        let mut x_q = vec![0i8; t * cols];
        let mut x_sc = vec![0.0f32; t];
        x_q.par_chunks_exact_mut(cols)
            .zip(x_sc.par_iter_mut())
            .enumerate()
            .for_each(|(f, (dst_q, dst_s))| {
                let src = &x[f * cols..(f + 1) * cols];
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                {
                    // SAFETY: Caller verified AVX2+FMA and `cols % 32 == 0`.
                    *dst_s = unsafe { quantize_row_i8_avx2(src, dst_q) };
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                {
                    // SAFETY: NEON is mandatory on aarch64 and `cols % 32 == 0`.
                    *dst_s = unsafe { quantize_row_i8_neon(src, dst_q) };
                }
            });

        let data = &self.data;
        let scales = &self.scales;
        let out_ptr = SendMutPtr(out.as_mut_ptr());
        let num_rb = rows.div_ceil(8);

        // Zero `out_t` allocation and zero transpose: each 8-row block writes directly to
        // disjoint output columns `out[f * rows + r0 .. f * rows + r_end]` across all `f in 0..t`.
        (0..num_rb).into_par_iter().for_each(|rb| {
            let r0 = rb * 8;
            let r_end = (r0 + 8).min(rows);
            let dst_base = out_ptr;
            let mut r = r0;
            while r + 2 <= r_end {
                let w0 = &data[r * cols..(r + 1) * cols];
                let w1 = &data[(r + 1) * cols..(r + 2) * cols];
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                // SAFETY: AVX2+FMA verified; `cols % 32 == 0`; disjoint rows `[r, r+1]` per task.
                unsafe {
                    gemm_2rows_i8_avx2(
                        w0,
                        w1,
                        scales[r],
                        scales[r + 1],
                        &x_q,
                        &x_sc,
                        cols,
                        t,
                        rows,
                        r,
                        dst_base.0,
                    );
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                // SAFETY: NEON mandatory on aarch64; `cols % 32 == 0`; disjoint rows `[r, r+1]`.
                unsafe {
                    gemm_2rows_i8_neon(
                        w0,
                        w1,
                        scales[r],
                        scales[r + 1],
                        &x_q,
                        &x_sc,
                        cols,
                        t,
                        rows,
                        r,
                        dst_base.0,
                    );
                }
                r += 2;
            }
            if r < r_end {
                let w0 = &data[r * cols..(r + 1) * cols];
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                // SAFETY: AVX2+FMA verified; `cols % 32 == 0`; disjoint row `r`.
                unsafe {
                    gemm_1row_i8_avx2(w0, scales[r], &x_q, &x_sc, cols, t, rows, r, dst_base.0);
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                // SAFETY: NEON mandatory on aarch64; `cols % 32 == 0`; disjoint row `r`.
                unsafe {
                    gemm_1row_i8_neon(w0, scales[r], &x_q, &x_sc, cols, t, rows, r, dst_base.0);
                }
            }
        });
    }

    fn matvec_single_thread(&self, x: &[f32], out: &mut [f32]) {
        let cols = self.shape[1];
        if self.group_width == cols {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            let use_avx2 = cpu_caps().avx2_fma;
            for (r, dst) in out.iter_mut().enumerate() {
                let row = &self.data[r * cols..(r + 1) * cols];
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if use_avx2 {
                    // SAFETY: AVX2 + FMA verified via `cpu_caps()`.
                    *dst = unsafe { dot_i8_f32_avx2(row, x) } * self.scales[r];
                    continue;
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                {
                    // SAFETY: NEON is mandatory on aarch64.
                    *dst = unsafe { dot_i8_f32_neon(row, x) } * self.scales[r];
                    continue;
                }
                #[allow(unreachable_code)]
                {
                    let mut sum = 0.0f32;
                    for k in 0..cols {
                        sum += (row[k] as f32) * x[k];
                    }
                    *dst = sum * self.scales[r];
                }
            }
            return;
        }
        self.matvec(x, out);
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_i8_f32_avx2(w: &[i8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n = w.len();
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            wp.add(i) as *const __m128i
        )));
        let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            wp.add(i + 8) as *const __m128i
        )));
        let w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            wp.add(i + 16) as *const __m128i
        )));
        let w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            wp.add(i + 24) as *const __m128i
        )));
        a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(i)), a0);
        a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(i + 8)), a1);
        a2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp.add(i + 16)), a2);
        a3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp.add(i + 24)), a3);
        i += 32;
    }
    let sum = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    let hi = _mm256_extractf128_ps(sum, 1);
    let lo = _mm256_castps256_ps128(sum);
    let s4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s4);
    let s2 = _mm_add_ps(s4, shuf);
    let shuf2 = _mm_movehl_ps(shuf, s2);
    let mut total = _mm_cvtss_f32(_mm_add_ss(s2, shuf2));
    while i < n {
        total += (*wp.add(i) as f32) * (*xp.add(i));
        i += 1;
    }
    total
}

/// Quantizes a full row (`cols % 32 == 0`) to `i8` in `[-127, 127]` using AVX2.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn quantize_row_i8_avx2(src: &[f32], dst: &mut [i8]) -> f32 {
    use std::arch::x86_64::*;

    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let sign_mask = _mm256_set1_ps(-0.0);
    let mut m0 = _mm256_setzero_ps();
    let mut m1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        m0 = _mm256_max_ps(m0, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(sp.add(i))));
        m1 = _mm256_max_ps(
            m1,
            _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(sp.add(i + 8))),
        );
        i += 16;
    }
    let m = _mm256_max_ps(m0, m1);
    let hi = _mm256_extractf128_ps(m, 1);
    let lo = _mm256_castps256_ps128(m);
    let m4 = _mm_max_ps(lo, hi);
    let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    let absmax = _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1)));
    if absmax <= 1e-12 {
        dst.fill(0);
        return 0.0;
    }
    let inv = _mm256_set1_ps(127.0 / absmax);
    let mut i = 0usize;
    while i + 32 <= n {
        let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sp.add(i)), inv));
        let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sp.add(i + 8)), inv));
        let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sp.add(i + 16)), inv));
        let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sp.add(i + 24)), inv));
        let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        let b = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_storeu_si256(dp.add(i) as *mut __m256i, b);
        i += 32;
    }
    absmax / 127.0
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_i32_avx2(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let s4 = _mm_add_epi32(lo, hi);
    let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
    let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xB1));
    _mm_cvtsi128_si32(s1)
}

/// 4-row blocked INT8 AVX2 GEMV micro-kernel (`vpmaddubsw` + `vpmaddwd`):
/// reuses each 32-byte `x_q` load across 4 weight rows (peak 9 YMMs, zero spills).
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot4_i8_i8_avx2(w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8], x_q: &[i8]) -> [i32; 4] {
    use std::arch::x86_64::*;

    let cols = x_q.len();
    let ones_i16 = _mm256_set1_epi16(1);
    let (p0, p1, p2, p3) = (w0.as_ptr(), w1.as_ptr(), w2.as_ptr(), w3.as_ptr());
    let xp = x_q.as_ptr();
    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 32 <= cols {
        let xv = _mm256_loadu_si256(xp.add(i) as *const __m256i);

        let wv = _mm256_loadu_si256(p0.add(i) as *const __m256i);
        a0 = _mm256_add_epi32(
            a0,
            _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv)),
                ones_i16,
            ),
        );
        let wv = _mm256_loadu_si256(p1.add(i) as *const __m256i);
        a1 = _mm256_add_epi32(
            a1,
            _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv)),
                ones_i16,
            ),
        );
        let wv = _mm256_loadu_si256(p2.add(i) as *const __m256i);
        a2 = _mm256_add_epi32(
            a2,
            _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv)),
                ones_i16,
            ),
        );
        let wv = _mm256_loadu_si256(p3.add(i) as *const __m256i);
        a3 = _mm256_add_epi32(
            a3,
            _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv)),
                ones_i16,
            ),
        );
        i += 32;
    }
    [
        hsum_i32_avx2(a0),
        hsum_i32_avx2(a1),
        hsum_i32_avx2(a2),
        hsum_i32_avx2(a3),
    ]
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot1_i8_i8_avx2(w0: &[i8], x_q: &[i8]) -> i32 {
    use std::arch::x86_64::*;

    let cols = x_q.len();
    let ones_i16 = _mm256_set1_epi16(1);
    let p0 = w0.as_ptr();
    let xp = x_q.as_ptr();
    let mut a0 = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 32 <= cols {
        let xv = _mm256_loadu_si256(xp.add(i) as *const __m256i);
        let wv = _mm256_loadu_si256(p0.add(i) as *const __m256i);
        a0 = _mm256_add_epi32(
            a0,
            _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv)),
                ones_i16,
            ),
        );
        i += 32;
    }
    hsum_i32_avx2(a0)
}

/// Zero-spill 2-row × 4-frame blocked INT8 AVX2 GEMM micro-kernel (`vpmaddubsw` + `vpmaddwd`):
/// reuses each weight row across 4 frames AND each activation vector across 2 rows (peak 15 YMMs),
/// writing directly to `out[f * rows + r0..r0+2]` without `out_t` allocation or transpose.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_2rows_i8_avx2(
    w0: &[i8],
    w1: &[i8],
    s0: f32,
    s1: f32,
    x_q: &[i8],
    x_sc: &[f32],
    cols: usize,
    t: usize,
    rows: usize,
    r0: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let w0p = w0.as_ptr();
    let w1p = w1.as_ptr();
    let xp = x_q.as_ptr();
    let ones_i16 = _mm256_set1_epi16(1);

    let mut f = 0usize;
    while f + 4 <= t {
        let x0 = xp.add(f * cols);
        let x1 = xp.add((f + 1) * cols);
        let x2 = xp.add((f + 2) * cols);
        let x3 = xp.add((f + 3) * cols);

        let mut a00 = _mm256_setzero_si256();
        let mut a01 = _mm256_setzero_si256();
        let mut a02 = _mm256_setzero_si256();
        let mut a03 = _mm256_setzero_si256();
        let mut a10 = _mm256_setzero_si256();
        let mut a11 = _mm256_setzero_si256();
        let mut a12 = _mm256_setzero_si256();
        let mut a13 = _mm256_setzero_si256();

        let mut i = 0usize;
        while i + 32 <= cols {
            let wv0 = _mm256_loadu_si256(w0p.add(i) as *const __m256i);
            let wa0 = _mm256_abs_epi8(wv0);
            let wv1 = _mm256_loadu_si256(w1p.add(i) as *const __m256i);
            let wa1 = _mm256_abs_epi8(wv1);

            let xv = _mm256_loadu_si256(x0.add(i) as *const __m256i);
            a00 = _mm256_add_epi32(
                a00,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(wa0, _mm256_sign_epi8(xv, wv0)),
                    ones_i16,
                ),
            );
            a10 = _mm256_add_epi32(
                a10,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(wa1, _mm256_sign_epi8(xv, wv1)),
                    ones_i16,
                ),
            );

            let xv = _mm256_loadu_si256(x1.add(i) as *const __m256i);
            a01 = _mm256_add_epi32(
                a01,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(wa0, _mm256_sign_epi8(xv, wv0)),
                    ones_i16,
                ),
            );
            a11 = _mm256_add_epi32(
                a11,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(wa1, _mm256_sign_epi8(xv, wv1)),
                    ones_i16,
                ),
            );

            let xv = _mm256_loadu_si256(x2.add(i) as *const __m256i);
            a02 = _mm256_add_epi32(
                a02,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(wa0, _mm256_sign_epi8(xv, wv0)),
                    ones_i16,
                ),
            );
            a12 = _mm256_add_epi32(
                a12,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(wa1, _mm256_sign_epi8(xv, wv1)),
                    ones_i16,
                ),
            );

            let xv = _mm256_loadu_si256(x3.add(i) as *const __m256i);
            a03 = _mm256_add_epi32(
                a03,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(wa0, _mm256_sign_epi8(xv, wv0)),
                    ones_i16,
                ),
            );
            a13 = _mm256_add_epi32(
                a13,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(wa1, _mm256_sign_epi8(xv, wv1)),
                    ones_i16,
                ),
            );

            i += 32;
        }

        let sc0 = x_sc[f];
        let sc1 = x_sc[f + 1];
        let sc2 = x_sc[f + 2];
        let sc3 = x_sc[f + 3];
        *out_ptr.add(f * rows + r0) = (hsum_i32_avx2(a00) as f32) * (s0 * sc0);
        *out_ptr.add(f * rows + r0 + 1) = (hsum_i32_avx2(a10) as f32) * (s1 * sc0);
        *out_ptr.add((f + 1) * rows + r0) = (hsum_i32_avx2(a01) as f32) * (s0 * sc1);
        *out_ptr.add((f + 1) * rows + r0 + 1) = (hsum_i32_avx2(a11) as f32) * (s1 * sc1);
        *out_ptr.add((f + 2) * rows + r0) = (hsum_i32_avx2(a02) as f32) * (s0 * sc2);
        *out_ptr.add((f + 2) * rows + r0 + 1) = (hsum_i32_avx2(a12) as f32) * (s1 * sc2);
        *out_ptr.add((f + 3) * rows + r0) = (hsum_i32_avx2(a03) as f32) * (s0 * sc3);
        *out_ptr.add((f + 3) * rows + r0 + 1) = (hsum_i32_avx2(a13) as f32) * (s1 * sc3);
        f += 4;
    }

    while f < t {
        let x0 = xp.add(f * cols);
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut i = 0usize;
        while i + 32 <= cols {
            let xv = _mm256_loadu_si256(x0.add(i) as *const __m256i);
            let wv0 = _mm256_loadu_si256(w0p.add(i) as *const __m256i);
            a0 = _mm256_add_epi32(
                a0,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_abs_epi8(wv0), _mm256_sign_epi8(xv, wv0)),
                    ones_i16,
                ),
            );
            let wv1 = _mm256_loadu_si256(w1p.add(i) as *const __m256i);
            a1 = _mm256_add_epi32(
                a1,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_abs_epi8(wv1), _mm256_sign_epi8(xv, wv1)),
                    ones_i16,
                ),
            );
            i += 32;
        }
        let sc = x_sc[f];
        *out_ptr.add(f * rows + r0) = (hsum_i32_avx2(a0) as f32) * (s0 * sc);
        *out_ptr.add(f * rows + r0 + 1) = (hsum_i32_avx2(a1) as f32) * (s1 * sc);
        f += 1;
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_1row_i8_avx2(
    w: &[i8],
    scale: f32,
    x_q: &[i8],
    x_sc: &[f32],
    cols: usize,
    t: usize,
    rows: usize,
    r0: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let wp = w.as_ptr();
    let xp = x_q.as_ptr();
    let ones_i16 = _mm256_set1_epi16(1);

    let mut f = 0usize;
    while f + 4 <= t {
        let x0 = xp.add(f * cols);
        let x1 = xp.add((f + 1) * cols);
        let x2 = xp.add((f + 2) * cols);
        let x3 = xp.add((f + 3) * cols);
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut a2 = _mm256_setzero_si256();
        let mut a3 = _mm256_setzero_si256();
        let mut i = 0usize;
        while i + 32 <= cols {
            let wv = _mm256_loadu_si256(wp.add(i) as *const __m256i);
            let wa = _mm256_abs_epi8(wv);
            let s0 = _mm256_sign_epi8(_mm256_loadu_si256(x0.add(i) as *const __m256i), wv);
            let s1 = _mm256_sign_epi8(_mm256_loadu_si256(x1.add(i) as *const __m256i), wv);
            let s2 = _mm256_sign_epi8(_mm256_loadu_si256(x2.add(i) as *const __m256i), wv);
            let s3 = _mm256_sign_epi8(_mm256_loadu_si256(x3.add(i) as *const __m256i), wv);
            a0 = _mm256_add_epi32(
                a0,
                _mm256_madd_epi16(_mm256_maddubs_epi16(wa, s0), ones_i16),
            );
            a1 = _mm256_add_epi32(
                a1,
                _mm256_madd_epi16(_mm256_maddubs_epi16(wa, s1), ones_i16),
            );
            a2 = _mm256_add_epi32(
                a2,
                _mm256_madd_epi16(_mm256_maddubs_epi16(wa, s2), ones_i16),
            );
            a3 = _mm256_add_epi32(
                a3,
                _mm256_madd_epi16(_mm256_maddubs_epi16(wa, s3), ones_i16),
            );
            i += 32;
        }
        *out_ptr.add(f * rows + r0) = (hsum_i32_avx2(a0) as f32) * (scale * x_sc[f]);
        *out_ptr.add((f + 1) * rows + r0) = (hsum_i32_avx2(a1) as f32) * (scale * x_sc[f + 1]);
        *out_ptr.add((f + 2) * rows + r0) = (hsum_i32_avx2(a2) as f32) * (scale * x_sc[f + 2]);
        *out_ptr.add((f + 3) * rows + r0) = (hsum_i32_avx2(a3) as f32) * (scale * x_sc[f + 3]);
        f += 4;
    }
    while f < t {
        let x0 = xp.add(f * cols);
        let mut a0 = _mm256_setzero_si256();
        let mut i = 0usize;
        while i + 32 <= cols {
            let wv = _mm256_loadu_si256(wp.add(i) as *const __m256i);
            let wa = _mm256_abs_epi8(wv);
            let s0 = _mm256_sign_epi8(_mm256_loadu_si256(x0.add(i) as *const __m256i), wv);
            a0 = _mm256_add_epi32(
                a0,
                _mm256_madd_epi16(_mm256_maddubs_epi16(wa, s0), ones_i16),
            );
            i += 32;
        }
        *out_ptr.add(f * rows + r0) = (hsum_i32_avx2(a0) as f32) * (scale * x_sc[f]);
        f += 1;
    }
}

/// Quantizes a full row (`cols % 32 == 0`) to `i8` in `[-127, 127]` using ARM64 NEON.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn quantize_row_i8_neon(src: &[f32], dst: &mut [i8]) -> f32 {
    use std::arch::aarch64::*;

    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut m0 = vdupq_n_f32(0.0);
    let mut m1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(sp.add(i))));
        m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(sp.add(i + 4))));
        i += 8;
    }
    let absmax = vmaxvq_f32(vmaxq_f32(m0, m1));
    if absmax <= 1e-12 {
        dst.fill(0);
        return 0.0;
    }
    let inv = vdupq_n_f32(127.0 / absmax);
    let mut i = 0usize;
    while i + 16 <= n {
        let i0 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp.add(i)), inv)));
        let i1 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp.add(i + 4)), inv)));
        let i2 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp.add(i + 8)), inv)));
        let i3 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp.add(i + 12)), inv)));
        let q = vcombine_s8(
            vqmovn_s16(vcombine_s16(i0, i1)),
            vqmovn_s16(vcombine_s16(i2, i3)),
        );
        vst1q_s8(dp.add(i), q);
        i += 16;
    }
    absmax / 127.0
}

/// 4-row blocked INT8 ARM64 NEON GEMV micro-kernel (`vmull_s8` + `vpadalq_s16`).
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn dot4_i8_i8_neon(w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8], x_q: &[i8]) -> [i32; 4] {
    use std::arch::aarch64::*;

    let cols = x_q.len();
    let (p0, p1, p2, p3) = (w0.as_ptr(), w1.as_ptr(), w2.as_ptr(), w3.as_ptr());
    let xp = x_q.as_ptr();
    let mut a0 = vdupq_n_s32(0);
    let mut a1 = vdupq_n_s32(0);
    let mut a2 = vdupq_n_s32(0);
    let mut a3 = vdupq_n_s32(0);
    let mut i = 0usize;
    while i + 16 <= cols {
        let xv = vld1q_s8(xp.add(i));
        let x_lo = vget_low_s8(xv);
        let x_hi = vget_high_s8(xv);

        let wv = vld1q_s8(p0.add(i));
        a0 = vpadalq_s16(
            vpadalq_s16(a0, vmull_s8(vget_low_s8(wv), x_lo)),
            vmull_s8(vget_high_s8(wv), x_hi),
        );
        let wv = vld1q_s8(p1.add(i));
        a1 = vpadalq_s16(
            vpadalq_s16(a1, vmull_s8(vget_low_s8(wv), x_lo)),
            vmull_s8(vget_high_s8(wv), x_hi),
        );
        let wv = vld1q_s8(p2.add(i));
        a2 = vpadalq_s16(
            vpadalq_s16(a2, vmull_s8(vget_low_s8(wv), x_lo)),
            vmull_s8(vget_high_s8(wv), x_hi),
        );
        let wv = vld1q_s8(p3.add(i));
        a3 = vpadalq_s16(
            vpadalq_s16(a3, vmull_s8(vget_low_s8(wv), x_lo)),
            vmull_s8(vget_high_s8(wv), x_hi),
        );
        i += 16;
    }
    [
        vaddvq_s32(a0),
        vaddvq_s32(a1),
        vaddvq_s32(a2),
        vaddvq_s32(a3),
    ]
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn dot1_i8_i8_neon(w0: &[i8], x_q: &[i8]) -> i32 {
    use std::arch::aarch64::*;

    let cols = x_q.len();
    let p0 = w0.as_ptr();
    let xp = x_q.as_ptr();
    let mut a0 = vdupq_n_s32(0);
    let mut i = 0usize;
    while i + 16 <= cols {
        let xv = vld1q_s8(xp.add(i));
        let wv = vld1q_s8(p0.add(i));
        a0 = vpadalq_s16(
            vpadalq_s16(a0, vmull_s8(vget_low_s8(wv), vget_low_s8(xv))),
            vmull_s8(vget_high_s8(wv), vget_high_s8(xv)),
        );
        i += 16;
    }
    vaddvq_s32(a0)
}

/// 2-row × 4-frame blocked INT8 ARM64 NEON GEMM micro-kernel writing directly to `out_ptr`.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_2rows_i8_neon(
    w0: &[i8],
    w1: &[i8],
    s0: f32,
    s1: f32,
    x_q: &[i8],
    x_sc: &[f32],
    cols: usize,
    t: usize,
    rows: usize,
    r0: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;

    let w0p = w0.as_ptr();
    let w1p = w1.as_ptr();
    let xp = x_q.as_ptr();

    let mut f = 0usize;
    while f + 4 <= t {
        let x0 = xp.add(f * cols);
        let x1 = xp.add((f + 1) * cols);
        let x2 = xp.add((f + 2) * cols);
        let x3 = xp.add((f + 3) * cols);

        let (mut a00, mut a01, mut a02, mut a03) = (
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
        );
        let (mut a10, mut a11, mut a12, mut a13) = (
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
            vdupq_n_s32(0),
        );

        let mut i = 0usize;
        while i + 16 <= cols {
            let wv0 = vld1q_s8(w0p.add(i));
            let w0_lo = vget_low_s8(wv0);
            let w0_hi = vget_high_s8(wv0);
            let wv1 = vld1q_s8(w1p.add(i));
            let w1_lo = vget_low_s8(wv1);
            let w1_hi = vget_high_s8(wv1);

            let xv = vld1q_s8(x0.add(i));
            let (xl, xh) = (vget_low_s8(xv), vget_high_s8(xv));
            a00 = vpadalq_s16(vpadalq_s16(a00, vmull_s8(w0_lo, xl)), vmull_s8(w0_hi, xh));
            a10 = vpadalq_s16(vpadalq_s16(a10, vmull_s8(w1_lo, xl)), vmull_s8(w1_hi, xh));

            let xv = vld1q_s8(x1.add(i));
            let (xl, xh) = (vget_low_s8(xv), vget_high_s8(xv));
            a01 = vpadalq_s16(vpadalq_s16(a01, vmull_s8(w0_lo, xl)), vmull_s8(w0_hi, xh));
            a11 = vpadalq_s16(vpadalq_s16(a11, vmull_s8(w1_lo, xl)), vmull_s8(w1_hi, xh));

            let xv = vld1q_s8(x2.add(i));
            let (xl, xh) = (vget_low_s8(xv), vget_high_s8(xv));
            a02 = vpadalq_s16(vpadalq_s16(a02, vmull_s8(w0_lo, xl)), vmull_s8(w0_hi, xh));
            a12 = vpadalq_s16(vpadalq_s16(a12, vmull_s8(w1_lo, xl)), vmull_s8(w1_hi, xh));

            let xv = vld1q_s8(x3.add(i));
            let (xl, xh) = (vget_low_s8(xv), vget_high_s8(xv));
            a03 = vpadalq_s16(vpadalq_s16(a03, vmull_s8(w0_lo, xl)), vmull_s8(w0_hi, xh));
            a13 = vpadalq_s16(vpadalq_s16(a13, vmull_s8(w1_lo, xl)), vmull_s8(w1_hi, xh));

            i += 16;
        }

        let (sc0, sc1, sc2, sc3) = (x_sc[f], x_sc[f + 1], x_sc[f + 2], x_sc[f + 3]);
        *out_ptr.add(f * rows + r0) = (vaddvq_s32(a00) as f32) * (s0 * sc0);
        *out_ptr.add(f * rows + r0 + 1) = (vaddvq_s32(a10) as f32) * (s1 * sc0);
        *out_ptr.add((f + 1) * rows + r0) = (vaddvq_s32(a01) as f32) * (s0 * sc1);
        *out_ptr.add((f + 1) * rows + r0 + 1) = (vaddvq_s32(a11) as f32) * (s1 * sc1);
        *out_ptr.add((f + 2) * rows + r0) = (vaddvq_s32(a02) as f32) * (s0 * sc2);
        *out_ptr.add((f + 2) * rows + r0 + 1) = (vaddvq_s32(a12) as f32) * (s1 * sc2);
        *out_ptr.add((f + 3) * rows + r0) = (vaddvq_s32(a03) as f32) * (s0 * sc3);
        *out_ptr.add((f + 3) * rows + r0 + 1) = (vaddvq_s32(a13) as f32) * (s1 * sc3);
        f += 4;
    }

    while f < t {
        let x0 = xp.add(f * cols);
        let mut a0 = vdupq_n_s32(0);
        let mut a1 = vdupq_n_s32(0);
        let mut i = 0usize;
        while i + 16 <= cols {
            let xv = vld1q_s8(x0.add(i));
            let (xl, xh) = (vget_low_s8(xv), vget_high_s8(xv));
            let wv0 = vld1q_s8(w0p.add(i));
            a0 = vpadalq_s16(
                vpadalq_s16(a0, vmull_s8(vget_low_s8(wv0), xl)),
                vmull_s8(vget_high_s8(wv0), xh),
            );
            let wv1 = vld1q_s8(w1p.add(i));
            a1 = vpadalq_s16(
                vpadalq_s16(a1, vmull_s8(vget_low_s8(wv1), xl)),
                vmull_s8(vget_high_s8(wv1), xh),
            );
            i += 16;
        }
        let sc = x_sc[f];
        *out_ptr.add(f * rows + r0) = (vaddvq_s32(a0) as f32) * (s0 * sc);
        *out_ptr.add(f * rows + r0 + 1) = (vaddvq_s32(a1) as f32) * (s1 * sc);
        f += 1;
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_1row_i8_neon(
    w: &[i8],
    scale: f32,
    x_q: &[i8],
    x_sc: &[f32],
    cols: usize,
    t: usize,
    rows: usize,
    r0: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;

    let wp = w.as_ptr();
    let xp = x_q.as_ptr();
    for f in 0..t {
        let x0 = xp.add(f * cols);
        let mut a0 = vdupq_n_s32(0);
        let mut i = 0usize;
        while i + 16 <= cols {
            let wv = vld1q_s8(wp.add(i));
            let xv = vld1q_s8(x0.add(i));
            a0 = vpadalq_s16(
                vpadalq_s16(a0, vmull_s8(vget_low_s8(wv), vget_low_s8(xv))),
                vmull_s8(vget_high_s8(wv), vget_high_s8(xv)),
            );
            i += 16;
        }
        *out_ptr.add(f * rows + r0) = (vaddvq_s32(a0) as f32) * (scale * x_sc[f]);
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn dot_i8_f32_neon(w: &[i8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;

    let n = w.len();
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 16 <= n {
        let raw = vld1q_s8(wp.add(i));
        let lo16 = vmovl_s8(vget_low_s8(raw));
        let hi16 = vmovl_s8(vget_high_s8(raw));
        a0 = vfmaq_f32(
            a0,
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),
            vld1q_f32(xp.add(i)),
        );
        a1 = vfmaq_f32(
            a1,
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))),
            vld1q_f32(xp.add(i + 4)),
        );
        a2 = vfmaq_f32(
            a2,
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),
            vld1q_f32(xp.add(i + 8)),
        );
        a3 = vfmaq_f32(
            a3,
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))),
            vld1q_f32(xp.add(i + 12)),
        );
        i += 16;
    }
    let mut total = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    while i < n {
        total += (*wp.add(i) as f32) * (*xp.add(i));
        i += 1;
    }
    total
}
