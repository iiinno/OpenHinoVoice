//! Group-quantized signed 4-bit weight matrix and scalar / AVX2 / NEON Q4 GEMM kernels.

use rayon::prelude::*;

use crate::packing::{dequantize_q4_to_f32, q4_gemv_f32};

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use super::cpu_caps;
use super::SendMutPtr;

/// Group-quantized signed 4-bit 2D weight matrix (`((c[::2] + 8) | ((c[1::2] + 8) << 4))`).
#[derive(Debug, Clone)]
pub struct Q4Matrix {
    pub packed: Vec<u8>,
    pub scales: Vec<f32>,
    pub group_width: usize,
    pub rows: usize,
    pub cols: usize,
}

impl Q4Matrix {
    /// Dequantizes the full matrix to row-major `[rows, cols]` `Vec<f32>`.
    pub fn dequantize_f32(&self) -> Vec<f32> {
        let total = self
            .rows
            .checked_mul(self.cols)
            .expect("Q4Matrix dimensions overflow");
        if total == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0f32; total];
        dequantize_q4_to_f32(&self.packed, &self.scales, self.group_width, &mut out);
        out
    }

    /// Computes `out = W * x` for a 2D `[rows, cols]` Q4 matrix using Rayon + SIMD when aligned.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols, "Q4Matrix::matvec input length mismatch");
        assert_eq!(
            out.len(),
            self.rows,
            "Q4Matrix::matvec output length mismatch"
        );
        assert!(
            self.group_width > 0,
            "Q4Matrix group_width must be non-zero"
        );

        if self.rows == 0 || self.cols == 0 {
            out.fill(0.0);
            return;
        }

        let numel = self
            .rows
            .checked_mul(self.cols)
            .expect("Q4Matrix dimensions overflow");
        assert!(
            self.packed.len() >= numel.div_ceil(2),
            "Q4Matrix packed length {} too small for {numel} elements",
            self.packed.len()
        );
        assert!(
            self.scales.len() >= numel.div_ceil(self.group_width),
            "Q4Matrix scales length {} too small for {numel} elements with group_width {}",
            self.scales.len(),
            self.group_width
        );

        let aligned = self.cols % self.group_width == 0 && self.group_width % 2 == 0;
        if aligned && self.rows.saturating_mul(self.cols) >= 262_144 {
            let bytes_per_row = self.cols / 2;
            let groups_per_row = self.cols / self.group_width;
            let packed = &self.packed;
            let scales = &self.scales;
            let gw = self.group_width;
            let cols = self.cols;
            out.par_chunks_mut(64).enumerate().for_each(|(ci, dst)| {
                let r0 = ci * 64;
                let chunk_rows = dst.len();
                let p_slice = &packed[r0 * bytes_per_row..(r0 + chunk_rows) * bytes_per_row];
                let s_slice = &scales[r0 * groups_per_row..(r0 + chunk_rows) * groups_per_row];
                q4_gemv_f32(p_slice, s_slice, gw, chunk_rows, cols, x, dst);
            });
            return;
        }

        q4_gemv_f32(
            &self.packed,
            &self.scales,
            self.group_width,
            self.rows,
            self.cols,
            x,
            out,
        );
    }

    /// Computes batched matrix multiplication where `x` is `[t, cols]` and `out` is `[t, rows]`.
    pub fn matmul_batch(&self, x: &[f32], t: usize, out: &mut [f32]) {
        assert_eq!(
            x.len(),
            t * self.cols,
            "Q4Matrix::matmul_batch input length mismatch"
        );
        assert_eq!(
            out.len(),
            t * self.rows,
            "Q4Matrix::matmul_batch output length mismatch"
        );
        assert!(
            self.group_width > 0,
            "Q4Matrix group_width must be non-zero"
        );

        if t == 0 || self.rows == 0 {
            return;
        }
        if self.cols == 0 {
            out.fill(0.0);
            return;
        }

        let numel = self
            .rows
            .checked_mul(self.cols)
            .expect("Q4Matrix dimensions overflow");
        assert!(
            self.packed.len() >= numel.div_ceil(2),
            "Q4Matrix packed length {} too small for {numel} elements",
            self.packed.len()
        );
        assert!(
            self.scales.len() >= numel.div_ceil(self.group_width),
            "Q4Matrix scales length {} too small for {numel} elements with group_width {}",
            self.scales.len(),
            self.group_width
        );

        if t == 1 {
            self.matvec(x, out);
            return;
        }

        if self.cols % self.group_width == 0 && self.group_width % 2 == 0 {
            self.matmul_batch_aligned(x, t, out);
            return;
        }

        if t >= 4 {
            out.par_chunks_exact_mut(self.rows)
                .zip(x.par_chunks_exact(self.cols))
                .for_each(|(out_row, x_row)| {
                    q4_gemv_f32(
                        &self.packed,
                        &self.scales,
                        self.group_width,
                        self.rows,
                        self.cols,
                        x_row,
                        out_row,
                    );
                });
        } else {
            for frame in 0..t {
                let x_row = &x[frame * self.cols..(frame + 1) * self.cols];
                let out_row = &mut out[frame * self.rows..(frame + 1) * self.rows];
                q4_gemv_f32(
                    &self.packed,
                    &self.scales,
                    self.group_width,
                    self.rows,
                    self.cols,
                    x_row,
                    out_row,
                );
            }
        }
    }

    fn matmul_batch_aligned(&self, x: &[f32], t: usize, out: &mut [f32]) {
        let rows = self.rows;
        let cols = self.cols;
        let gw = self.group_width;
        let bytes_per_row = cols / 2;
        let groups_per_row = cols / gw;
        let bytes_per_group = gw / 2;
        let packed = &self.packed;
        let scales = &self.scales;

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let use_avx2 = cpu_caps().avx2_fma && gw % 8 == 0;
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        let use_neon = gw % 16 == 0;

        let out_ptr = SendMutPtr(out.as_mut_ptr());
        let num_rb = rows.div_ceil(8);

        let run_rb = |rb: usize| {
            let r0 = rb * 8;
            let r_end = (r0 + 8).min(rows);
            let dst_base = out_ptr;
            for r in r0..r_end {
                let w_row = &packed[r * bytes_per_row..(r + 1) * bytes_per_row];
                let s_row = &scales[r * groups_per_row..(r + 1) * groups_per_row];

                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if use_avx2 {
                    // SAFETY: AVX2+FMA checked above; gw % 8 == 0; disjoint row `r` per task.
                    unsafe {
                        q4_gemm_1row_avx2(
                            w_row,
                            s_row,
                            x,
                            t,
                            rows,
                            cols,
                            r,
                            groups_per_row,
                            bytes_per_group,
                            dst_base.0,
                        );
                    }
                    continue;
                }

                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                if use_neon {
                    // SAFETY: NEON mandatory on aarch64; gw % 16 == 0; disjoint row `r` per task.
                    unsafe {
                        q4_gemm_1row_neon(
                            w_row,
                            s_row,
                            x,
                            t,
                            rows,
                            cols,
                            r,
                            groups_per_row,
                            bytes_per_group,
                            dst_base.0,
                        );
                    }
                    continue;
                }

                // SAFETY: `dst_base.0` points to `t * rows` elements; each task owns disjoint rows `r`.
                unsafe {
                    q4_gemm_1row_scalar(
                        w_row,
                        s_row,
                        x,
                        t,
                        rows,
                        cols,
                        r,
                        groups_per_row,
                        bytes_per_group,
                        dst_base.0,
                    );
                }
            }
        };

        if t >= 4 || rows.saturating_mul(cols) >= 262_144 {
            (0..num_rb).into_par_iter().for_each(run_rb);
        } else {
            for rb in 0..num_rb {
                run_rb(rb);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
unsafe fn q4_gemm_1row_scalar(
    w_row: &[u8],
    s_row: &[f32],
    x: &[f32],
    t: usize,
    rows: usize,
    cols: usize,
    r: usize,
    groups_per_row: usize,
    bytes_per_group: usize,
    out_ptr: *mut f32,
) {
    let width = bytes_per_group * 2;
    let mut f = 0usize;
    while f + 4 <= t {
        let x0 = &x[f * cols..(f + 1) * cols];
        let x1 = &x[(f + 1) * cols..(f + 2) * cols];
        let x2 = &x[(f + 2) * cols..(f + 3) * cols];
        let x3 = &x[(f + 3) * cols..(f + 4) * cols];
        let (mut y0, mut y1, mut y2, mut y3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for g in 0..groups_per_row {
            let b0 = g * bytes_per_group;
            let c0 = g * width;
            let (mut g0, mut g1, mut g2, mut g3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for k in 0..bytes_per_group {
                let b = w_row[b0 + k];
                let w0 = (((b & 15) as i8) - 8) as f32;
                let w1 = (((b >> 4) as i8) - 8) as f32;
                let idx0 = c0 + 2 * k;
                let idx1 = idx0 + 1;
                g0 += w0 * x0[idx0] + w1 * x0[idx1];
                g1 += w0 * x1[idx0] + w1 * x1[idx1];
                g2 += w0 * x2[idx0] + w1 * x2[idx1];
                g3 += w0 * x3[idx0] + w1 * x3[idx1];
            }
            let scale = s_row[g];
            y0 += g0 * scale;
            y1 += g1 * scale;
            y2 += g2 * scale;
            y3 += g3 * scale;
        }
        *out_ptr.add(f * rows + r) = y0;
        *out_ptr.add((f + 1) * rows + r) = y1;
        *out_ptr.add((f + 2) * rows + r) = y2;
        *out_ptr.add((f + 3) * rows + r) = y3;
        f += 4;
    }
    while f < t {
        let x0 = &x[f * cols..(f + 1) * cols];
        let mut y0 = 0.0f32;
        for g in 0..groups_per_row {
            let b0 = g * bytes_per_group;
            let c0 = g * width;
            let mut g0 = 0.0f32;
            for k in 0..bytes_per_group {
                let b = w_row[b0 + k];
                let w0 = (((b & 15) as i8) - 8) as f32;
                let w1 = (((b >> 4) as i8) - 8) as f32;
                let idx0 = c0 + 2 * k;
                g0 += w0 * x0[idx0] + w1 * x0[idx0 + 1];
            }
            y0 += g0 * s_row[g];
        }
        *out_ptr.add(f * rows + r) = y0;
        f += 1;
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q4_hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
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
#[allow(clippy::too_many_arguments)]
unsafe fn q4_gemm_1row_avx2(
    w_row: &[u8],
    s_row: &[f32],
    x: &[f32],
    t: usize,
    rows: usize,
    cols: usize,
    r: usize,
    groups_per_row: usize,
    bytes_per_group: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let mask_0f = _mm_set1_epi8(0x0F);
    let eight_i32 = _mm256_set1_epi32(8);
    let width = bytes_per_group * 2;
    let wp_base = w_row.as_ptr();
    let sp_base = s_row.as_ptr();
    let xp_base = x.as_ptr();

    let mut f = 0usize;
    while f + 4 <= t {
        let x0 = xp_base.add(f * cols);
        let x1 = xp_base.add((f + 1) * cols);
        let x2 = xp_base.add((f + 2) * cols);
        let x3 = xp_base.add((f + 3) * cols);
        let (mut y0, mut y1, mut y2, mut y3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for g in 0..groups_per_row {
            let wp = wp_base.add(g * bytes_per_group);
            let c0 = g * width;
            let mut g0 = _mm256_setzero_ps();
            let mut g1 = _mm256_setzero_ps();
            let mut g2 = _mm256_setzero_ps();
            let mut g3 = _mm256_setzero_ps();
            let mut k = 0usize;
            while k + 4 <= bytes_per_group {
                let raw4 = std::ptr::read_unaligned(wp.add(k) as *const i32);
                let raw = _mm_cvtsi32_si128(raw4);
                let lo = _mm_and_si128(raw, mask_0f);
                let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
                let inter = _mm_unpacklo_epi8(lo, hi);
                let wf =
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(inter), eight_i32));
                let off = c0 + 2 * k;
                g0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x0.add(off)), g0);
                g1 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x1.add(off)), g1);
                g2 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x2.add(off)), g2);
                g3 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x3.add(off)), g3);
                k += 4;
            }
            let scale = *sp_base.add(g);
            y0 += q4_hsum256_ps(g0) * scale;
            y1 += q4_hsum256_ps(g1) * scale;
            y2 += q4_hsum256_ps(g2) * scale;
            y3 += q4_hsum256_ps(g3) * scale;
        }
        *out_ptr.add(f * rows + r) = y0;
        *out_ptr.add((f + 1) * rows + r) = y1;
        *out_ptr.add((f + 2) * rows + r) = y2;
        *out_ptr.add((f + 3) * rows + r) = y3;
        f += 4;
    }
    while f < t {
        let x0 = xp_base.add(f * cols);
        let mut y0 = 0.0f32;
        for g in 0..groups_per_row {
            let wp = wp_base.add(g * bytes_per_group);
            let c0 = g * width;
            let mut g0 = _mm256_setzero_ps();
            let mut k = 0usize;
            while k + 4 <= bytes_per_group {
                let raw4 = std::ptr::read_unaligned(wp.add(k) as *const i32);
                let raw = _mm_cvtsi32_si128(raw4);
                let lo = _mm_and_si128(raw, mask_0f);
                let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
                let inter = _mm_unpacklo_epi8(lo, hi);
                let wf =
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(inter), eight_i32));
                g0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x0.add(c0 + 2 * k)), g0);
                k += 4;
            }
            y0 += q4_hsum256_ps(g0) * *sp_base.add(g);
        }
        *out_ptr.add(f * rows + r) = y0;
        f += 1;
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn q4_gemm_1row_neon(
    w_row: &[u8],
    s_row: &[f32],
    x: &[f32],
    t: usize,
    rows: usize,
    cols: usize,
    r: usize,
    groups_per_row: usize,
    bytes_per_group: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;

    let mask_0f = vdup_n_u8(0x0F);
    let eight_s8 = vdup_n_s8(8);
    let width = bytes_per_group * 2;
    let wp_base = w_row.as_ptr();
    let sp_base = s_row.as_ptr();
    let xp_base = x.as_ptr();

    let mut f = 0usize;
    while f + 4 <= t {
        let x0 = xp_base.add(f * cols);
        let x1 = xp_base.add((f + 1) * cols);
        let x2 = xp_base.add((f + 2) * cols);
        let x3 = xp_base.add((f + 3) * cols);
        let (mut y0, mut y1, mut y2, mut y3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for g in 0..groups_per_row {
            let wp = wp_base.add(g * bytes_per_group);
            let c0 = g * width;
            let mut g0 = vdupq_n_f32(0.0);
            let mut g1 = vdupq_n_f32(0.0);
            let mut g2 = vdupq_n_f32(0.0);
            let mut g3 = vdupq_n_f32(0.0);
            let mut k = 0usize;
            while k + 8 <= bytes_per_group {
                let raw = vld1_u8(wp.add(k));
                let lo = vand_u8(raw, mask_0f);
                let hi = vshr_n_u8::<4>(raw);
                let zipped = vzip_u8(lo, hi);
                let q0 = vmovl_s8(vsub_s8(vreinterpret_s8_u8(zipped.0), eight_s8));
                let q1 = vmovl_s8(vsub_s8(vreinterpret_s8_u8(zipped.1), eight_s8));
                let wf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0)));
                let wf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0)));
                let wf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1)));
                let wf3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1)));
                let off = c0 + 2 * k;

                let p0 = x0.add(off);
                g0 = vfmaq_f32(g0, wf0, vld1q_f32(p0));
                g0 = vfmaq_f32(g0, wf1, vld1q_f32(p0.add(4)));
                g0 = vfmaq_f32(g0, wf2, vld1q_f32(p0.add(8)));
                g0 = vfmaq_f32(g0, wf3, vld1q_f32(p0.add(12)));

                let p1 = x1.add(off);
                g1 = vfmaq_f32(g1, wf0, vld1q_f32(p1));
                g1 = vfmaq_f32(g1, wf1, vld1q_f32(p1.add(4)));
                g1 = vfmaq_f32(g1, wf2, vld1q_f32(p1.add(8)));
                g1 = vfmaq_f32(g1, wf3, vld1q_f32(p1.add(12)));

                let p2 = x2.add(off);
                g2 = vfmaq_f32(g2, wf0, vld1q_f32(p2));
                g2 = vfmaq_f32(g2, wf1, vld1q_f32(p2.add(4)));
                g2 = vfmaq_f32(g2, wf2, vld1q_f32(p2.add(8)));
                g2 = vfmaq_f32(g2, wf3, vld1q_f32(p2.add(12)));

                let p3 = x3.add(off);
                g3 = vfmaq_f32(g3, wf0, vld1q_f32(p3));
                g3 = vfmaq_f32(g3, wf1, vld1q_f32(p3.add(4)));
                g3 = vfmaq_f32(g3, wf2, vld1q_f32(p3.add(8)));
                g3 = vfmaq_f32(g3, wf3, vld1q_f32(p3.add(12)));

                k += 8;
            }
            let scale = *sp_base.add(g);
            y0 += vaddvq_f32(g0) * scale;
            y1 += vaddvq_f32(g1) * scale;
            y2 += vaddvq_f32(g2) * scale;
            y3 += vaddvq_f32(g3) * scale;
        }
        *out_ptr.add(f * rows + r) = y0;
        *out_ptr.add((f + 1) * rows + r) = y1;
        *out_ptr.add((f + 2) * rows + r) = y2;
        *out_ptr.add((f + 3) * rows + r) = y3;
        f += 4;
    }
    while f < t {
        let x0 = xp_base.add(f * cols);
        let mut y0 = 0.0f32;
        for g in 0..groups_per_row {
            let wp = wp_base.add(g * bytes_per_group);
            let c0 = g * width;
            let mut g0 = vdupq_n_f32(0.0);
            let mut k = 0usize;
            while k + 8 <= bytes_per_group {
                let raw = vld1_u8(wp.add(k));
                let lo = vand_u8(raw, mask_0f);
                let hi = vshr_n_u8::<4>(raw);
                let zipped = vzip_u8(lo, hi);
                let q0 = vmovl_s8(vsub_s8(vreinterpret_s8_u8(zipped.0), eight_s8));
                let q1 = vmovl_s8(vsub_s8(vreinterpret_s8_u8(zipped.1), eight_s8));
                let p0 = x0.add(c0 + 2 * k);
                g0 = vfmaq_f32(
                    g0,
                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0))),
                    vld1q_f32(p0),
                );
                g0 = vfmaq_f32(
                    g0,
                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0))),
                    vld1q_f32(p0.add(4)),
                );
                g0 = vfmaq_f32(
                    g0,
                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1))),
                    vld1q_f32(p0.add(8)),
                );
                g0 = vfmaq_f32(
                    g0,
                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1))),
                    vld1q_f32(p0.add(12)),
                );
                k += 8;
            }
            y0 += vaddvq_f32(g0) * *sp_base.add(g);
        }
        *out_ptr.add(f * rows + r) = y0;
        f += 1;
    }
}
