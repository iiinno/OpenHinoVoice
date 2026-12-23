//! Compressed ternary 2D weight matrix, T-MAC LUT panel pool, and unpack helpers.

use std::cell::RefCell;
use std::sync::{Mutex, OnceLock};

use rayon::prelude::*;

use crate::packing::{
    dequantize_ternary_to_f32, ternary_gemv_tl1_f32, TERNARY_LUT, TRITS_PER_BYTE,
};

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use super::cpu_caps;
use super::ternary_kernels::{
    build_lut_frame_gw32, build_lut_panel_gw32, gemm_32rows_scalar_lut, gemv_32rows_scalar_lut,
};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use super::ternary_kernels::{
    gemm_32rows_avx2_lut, gemm_32rows_avx2_lut_5bit, gemv_32rows_avx2_lut,
    gemv_32rows_avx2_lut_5bit,
};
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
use super::ternary_kernels::{
    gemm_32rows_neon_lut, gemm_32rows_neon_lut_5bit, gemv_32rows_neon_lut,
    gemv_32rows_neon_lut_5bit,
};
use super::{use_tmac_5bit, SendMutPtr};

/// Compressed ternary 2D weight matrix with an optional pre-repacked T-MAC nibble-LUT
/// group-32 buffer (`[rows/32, cols/32, 8, 32]`, 2 bits/weight) for zero-spill AVX2 (`vpshufb`)
/// / NEON (`vqtbl1q_u8`) ternary GEMM and GEMV.
///
/// When `packed_lut` is populated via [`super::HaasWeights::get_linear`], the redundant base-3 `packed`
/// and `scales` vectors are freed to save ~226 MB RAM across the 24-layer encoder.
#[derive(Debug, Clone)]
pub struct TernaryMatrix {
    pub packed: Vec<u8>,
    /// Pre-repacked nibble-LUT weights (`[rows/32, cols/32, 8, 32]` bytes) when
    /// `group_width == 32 && cols % 32 == 0 && rows % 32 == 0`. Empty otherwise.
    pub packed_lut: Vec<u8>,
    /// Per-group f32 scales reordered to `[rows/32, cols/32, 32]` matching `packed_lut`.
    pub scales_blocked: Vec<f32>,
    pub scales: Vec<f32>,
    pub group_width: usize,
    pub rows: usize,
    pub cols: usize,
}

static LUT_BUF_POOL: OnceLock<Mutex<Vec<(Vec<u8>, Vec<f32>)>>> = OnceLock::new();

const LUT_POOL_MAX_ENTRIES: usize = 8;

thread_local! {
    /// Reusable 1-frame LUT + scale scratchpad for `TernaryMatrix::matvec` (`t == 1`).
    static MATVEC_LUT_BUF: RefCell<(Vec<u8>, Vec<f32>)> = RefCell::new((Vec::new(), Vec::new()));
}

fn acquire_lut_bufs(lut_len: usize, scale_len: usize) -> (Vec<u8>, Vec<f32>) {
    let pool = LUT_BUF_POOL.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(mut guard) = pool.lock() {
        // Prefer an exact-length match so alternating cols=1024 <-> 4096 never triggers
        // multi-megabyte `resize(..., 0)` zero-fills.
        if let Some(idx) = guard
            .iter()
            .position(|(l, s)| l.len() == lut_len && s.len() == scale_len)
        {
            return guard.swap_remove(idx);
        }
        // Only recycle a different-sized buffer once the pool is full.
        if guard.len() >= LUT_POOL_MAX_ENTRIES {
            if let Some(idx) = guard
                .iter()
                .position(|(l, s)| l.capacity() >= lut_len && s.capacity() >= scale_len)
            {
                let (mut l, mut s) = guard.swap_remove(idx);
                l.resize(lut_len, 0);
                s.resize(scale_len, 0.0);
                return (l, s);
            }
            if let Some((mut l, mut s)) = guard.pop() {
                l.resize(lut_len, 0);
                s.resize(scale_len, 0.0);
                return (l, s);
            }
        }
    }
    (vec![0u8; lut_len], vec![0.0f32; scale_len])
}

/// Precomputed group-major 16-entry `u8` LUT panel for T-MAC ternary GEMM.
/// Reusable across multiple projections sharing the same input (e.g. Q, K, V in self-attention),
/// and automatically recycles its backing buffers into a size-bucketed pool on drop to avoid
/// glibc `mmap`/`munmap` page-faults and redundant zero-fills.
pub struct TernaryLutPanel {
    /// `[groups, t, 256]` bytes: 16 pairs × 16-byte biased (`+64` in 6-bit, `+30` in 5-bit) `u8` LUTs.
    pub luts: Vec<u8>,
    /// `[groups, t]` dequantization scales (`absmax / 31.0` in 6-bit, `absmax / 15.0` in 5-bit).
    pub scales: Vec<f32>,
    pub t: usize,
    pub cols: usize,
    pub(super) is_5bit: bool,
}

impl Drop for TernaryLutPanel {
    fn drop(&mut self) {
        let luts = std::mem::take(&mut self.luts);
        let scales = std::mem::take(&mut self.scales);
        if luts.capacity() == 0 {
            return;
        }
        let pool = LUT_BUF_POOL.get_or_init(|| Mutex::new(Vec::new()));
        if let Ok(mut guard) = pool.lock() {
            if guard.len() < LUT_POOL_MAX_ENTRIES {
                guard.push((luts, scales));
            }
        }
    }
}

impl TernaryLutPanel {
    /// Quantizes `x` (`[t, cols]`, `cols % 32 == 0`) to signed 6-bit `[-31, 31]` (or 5-bit
    /// `[-15, 15]` when `OHV_TMAC_BITS=5`) and builds the 16-entry biased `u8` LUTs for every
    /// consecutive pair `(x[2k], x[2k+1])`.
    pub fn from_f32(x: &[f32], t: usize, cols: usize) -> Self {
        Self::from_f32_with_mode(x, t, cols, use_tmac_5bit())
    }

    /// Explicit-bitwidth constructor (`is_5bit = true` selects 5-bit `[-15, 15]` + `+30` bias).
    pub fn from_f32_with_mode(x: &[f32], t: usize, cols: usize, is_5bit: bool) -> Self {
        assert_eq!(cols % 32, 0, "TernaryLutPanel requires cols % 32 == 0");
        assert_eq!(x.len(), t * cols, "TernaryLutPanel input length mismatch");
        let groups = cols / 32;
        let (mut luts, mut scales) = acquire_lut_bufs(t * groups * 256, t * groups);
        build_lut_panel_gw32(x, t, cols, &mut luts, &mut scales, is_5bit);
        Self {
            luts,
            scales,
            t,
            cols,
            is_5bit,
        }
    }
}

impl TernaryMatrix {
    /// Computes `out = W * x` using the fast SIMD `packed_lut` path when available,
    /// falling back to base-3 TL1 / scalar decoding with zero full-matrix f32 allocation.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(
            x.len(),
            self.cols,
            "TernaryMatrix::matvec input length mismatch"
        );
        assert_eq!(
            out.len(),
            self.rows,
            "TernaryMatrix::matvec output length mismatch"
        );
        assert!(
            self.group_width > 0,
            "TernaryMatrix group_width must be non-zero"
        );

        if self.rows == 0 || self.cols == 0 {
            out.fill(0.0);
            return;
        }

        if !self.packed_lut.is_empty() {
            self.matvec_packed_lut(x, out);
            return;
        }

        let total = self.rows * self.cols;
        if self.cols % TRITS_PER_BYTE == 0
            && self.cols % self.group_width == 0
            && self.group_width % TRITS_PER_BYTE == 0
            && self.scales.len() * self.group_width == total
        {
            ternary_gemv_tl1_f32(
                &self.packed,
                &self.scales,
                self.group_width,
                self.rows,
                self.cols,
                x,
                out,
            );
            return;
        }

        let packed = &self.packed;
        let scales = &self.scales;
        let gw = self.group_width;
        let cols = self.cols;

        for (r, out_val) in out.iter_mut().enumerate() {
            let row_start = r * cols;
            let mut acc = 0.0f32;
            let mut c = 0usize;
            while c < cols {
                let mut flat = row_start + c;
                let scale = scales[flat / gw];
                let step = (gw - (flat % gw)).min(cols - c);
                let end_c = c + step;
                let mut group_dot = 0.0f32;

                // Align to 5-trit byte boundary when needed.
                while c < end_c && (flat % TRITS_PER_BYTE) != 0 {
                    let trit =
                        TERNARY_LUT[packed[flat / TRITS_PER_BYTE] as usize][flat % TRITS_PER_BYTE];
                    group_dot += (trit as f32) * x[c];
                    flat += 1;
                    c += 1;
                }

                // Fast unrolled 5-trit byte loop using the precomputed 256x5 LUT.
                while c + TRITS_PER_BYTE <= end_c {
                    let trits = &TERNARY_LUT[packed[flat / TRITS_PER_BYTE] as usize];
                    group_dot += (trits[0] as f32) * x[c]
                        + (trits[1] as f32) * x[c + 1]
                        + (trits[2] as f32) * x[c + 2]
                        + (trits[3] as f32) * x[c + 3]
                        + (trits[4] as f32) * x[c + 4];
                    flat += TRITS_PER_BYTE;
                    c += TRITS_PER_BYTE;
                }

                // Remaining tail trits in this group/row.
                while c < end_c {
                    let trit =
                        TERNARY_LUT[packed[flat / TRITS_PER_BYTE] as usize][flat % TRITS_PER_BYTE];
                    group_dot += (trit as f32) * x[c];
                    flat += 1;
                    c += 1;
                }

                acc += group_dot * scale;
            }
            *out_val = acc;
        }
    }

    /// Fast `t == 1` SIMD T-MAC GEMV using `packed_lut` and a thread-local scratchpad.
    pub(super) fn matvec_packed_lut(&self, x: &[f32], out: &mut [f32]) {
        self.matvec_packed_lut_with_mode(x, out, use_tmac_5bit());
    }

    pub(super) fn matvec_packed_lut_with_mode(&self, x: &[f32], out: &mut [f32], is_5bit: bool) {
        let groups = self.cols / 32;
        let p_lut = &self.packed_lut;
        let s_blk = &self.scales_blocked;

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let use_avx2 = cpu_caps().avx2_fma;

        MATVEC_LUT_BUF.with(|cell| {
            let mut guard = cell.borrow_mut();
            let (ref mut luts_vec, ref mut scales_vec) = *guard;
            let lut_len = groups * 256;
            if luts_vec.len() < lut_len {
                luts_vec.resize(lut_len, 0);
            }
            if scales_vec.len() < groups {
                scales_vec.resize(groups, 0.0);
            }
            let luts = &mut luts_vec[..lut_len];
            let x_scales = &mut scales_vec[..groups];
            build_lut_frame_gw32(x, groups, luts, x_scales, is_5bit);

            let luts: &[u8] = &*luts;
            let x_scales: &[f32] = &*x_scales;

            let run_rb = |rb: usize, dst: &mut [f32]| {
                let w_blk = &p_lut[rb * groups * 256..(rb + 1) * groups * 256];
                let s_blk_rb = &s_blk[rb * groups * 32..(rb + 1) * groups * 32];

                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if use_avx2 {
                    // SAFETY: AVX2 + FMA checked via `cpu_caps()`; slices match `groups` and 32 rows.
                    unsafe {
                        if is_5bit {
                            gemv_32rows_avx2_lut_5bit(w_blk, s_blk_rb, groups, luts, x_scales, dst);
                        } else {
                            gemv_32rows_avx2_lut(w_blk, s_blk_rb, groups, luts, x_scales, dst);
                        }
                    }
                    return;
                }

                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                {
                    // SAFETY: NEON is mandatory on aarch64; slices match `groups` and 32 rows.
                    unsafe {
                        if is_5bit {
                            gemv_32rows_neon_lut_5bit(w_blk, s_blk_rb, groups, luts, x_scales, dst);
                        } else {
                            gemv_32rows_neon_lut(w_blk, s_blk_rb, groups, luts, x_scales, dst);
                        }
                    }
                    return;
                }

                #[allow(unreachable_code)]
                gemv_32rows_scalar_lut(w_blk, s_blk_rb, groups, luts, x_scales, is_5bit, dst);
            };

            if self.rows.saturating_mul(self.cols) >= 512_000 {
                out.par_chunks_exact_mut(32)
                    .enumerate()
                    .for_each(|(rb, dst)| run_rb(rb, dst));
            } else {
                for (rb, dst) in out.chunks_exact_mut(32).enumerate() {
                    run_rb(rb, dst);
                }
            }
        });
    }

    /// Computes batched matrix multiplication where `x` is `[t, cols]` and `out` is `[t, rows]`.
    pub fn matmul_batch(&self, x: &[f32], t: usize, out: &mut [f32]) {
        assert_eq!(
            x.len(),
            t * self.cols,
            "TernaryMatrix::matmul_batch input length mismatch"
        );
        assert_eq!(
            out.len(),
            t * self.rows,
            "TernaryMatrix::matmul_batch output length mismatch"
        );

        if t == 0 || self.rows == 0 {
            return;
        }
        if self.cols == 0 {
            out.fill(0.0);
            return;
        }

        if !self.packed_lut.is_empty() {
            if t == 1 {
                self.matvec(x, out);
            } else {
                let panel = TernaryLutPanel::from_f32(x, t, self.cols);
                self.matmul_with_lut_panel(&panel, None, out);
            }
            return;
        }

        if self.group_width == 32 && self.cols % 32 == 0 && t >= 2 {
            self.matmul_batch_gw32_f32(x, t, out);
            return;
        }

        if t >= 4 {
            out.par_chunks_exact_mut(self.rows)
                .zip(x.par_chunks_exact(self.cols))
                .for_each(|(out_row, x_row)| {
                    self.matvec(x_row, out_row);
                });
        } else {
            for frame in 0..t {
                let x_row = &x[frame * self.cols..(frame + 1) * self.cols];
                let out_row = &mut out[frame * self.rows..(frame + 1) * self.rows];
                self.matvec(x_row, out_row);
            }
        }
    }

    /// Public alias for [`Self::matmul_with_lut_panel`], allowing shared-input callers (e.g. Q/K/V)
    /// to reuse a single prebuilt [`TernaryLutPanel`].
    pub fn matmul_batch_with_panel(
        &self,
        panel: &TernaryLutPanel,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) {
        self.matmul_with_lut_panel(panel, bias, out);
    }

    /// Computes `out = x @ W^T (+ bias)` using a prebuilt [`TernaryLutPanel`], avoiding
    /// redundant activation quantization and LUT construction across shared-input layers (e.g. Q/K/V).
    pub fn matmul_with_lut_panel(
        &self,
        panel: &TernaryLutPanel,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) {
        let t = panel.t;
        let rows = self.rows;
        let cols = self.cols;
        assert_eq!(panel.cols, cols, "TernaryLutPanel cols mismatch");
        assert_eq!(
            out.len(),
            t * rows,
            "matmul_with_lut_panel output length mismatch"
        );
        assert!(!self.packed_lut.is_empty(), "packed_lut must be populated");

        let groups = cols / 32;
        let num_rb = rows / 32;
        let p_lut = &self.packed_lut;
        let s_blk = &self.scales_blocked;
        let luts = &panel.luts;
        let x_scales = &panel.scales;
        let is_5bit = panel.is_5bit;

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let use_avx2 = cpu_caps().avx2_fma;

        let out_ptr = SendMutPtr(out.as_mut_ptr());

        let run_rb = |rb: usize| {
            let r0 = rb * 32;
            let w_blk = &p_lut[rb * groups * 256..(rb + 1) * groups * 256];
            let s_blk_rb = &s_blk[rb * groups * 32..(rb + 1) * groups * 32];
            let bias_rb = bias.map(|b| &b[r0..r0 + 32]);
            let dst_base = out_ptr;

            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if use_avx2 {
                // SAFETY: AVX2 + FMA checked via `cpu_caps()`; all slices sized for `groups`, `t`,
                // and 32-row disjoint output blocks.
                unsafe {
                    if is_5bit {
                        gemm_32rows_avx2_lut_5bit(
                            w_blk, s_blk_rb, bias_rb, groups, luts, x_scales, t, rows, r0,
                            dst_base.0,
                        );
                    } else {
                        gemm_32rows_avx2_lut(
                            w_blk, s_blk_rb, bias_rb, groups, luts, x_scales, t, rows, r0,
                            dst_base.0,
                        );
                    }
                }
                return;
            }

            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            {
                // SAFETY: NEON is mandatory on aarch64; all slices sized for `groups`, `t`,
                // and 32-row disjoint output blocks.
                unsafe {
                    if is_5bit {
                        gemm_32rows_neon_lut_5bit(
                            w_blk, s_blk_rb, bias_rb, groups, luts, x_scales, t, rows, r0,
                            dst_base.0,
                        );
                    } else {
                        gemm_32rows_neon_lut(
                            w_blk, s_blk_rb, bias_rb, groups, luts, x_scales, t, rows, r0,
                            dst_base.0,
                        );
                    }
                }
                return;
            }

            #[allow(unreachable_code)]
            // SAFETY: `dst_base.0` points to `t * rows` elements; each `rb` writes disjoint `[r0..r0+32]`.
            unsafe {
                gemm_32rows_scalar_lut(
                    w_blk, s_blk_rb, bias_rb, groups, luts, x_scales, t, rows, r0, is_5bit,
                    dst_base.0,
                );
            }
        };

        if t >= 4 || rows.saturating_mul(cols) >= 512_000 {
            (0..num_rb).into_par_iter().for_each(run_rb);
        } else {
            for rb in 0..num_rb {
                run_rb(rb);
            }
        }
    }

    /// Builds the T-MAC nibble-LUT packed weights (`[rows/32, cols/32, 8, 32]`) and
    /// block-transposed scales (`[rows/32, cols/32, 32]`) from base-3 `packed`.
    pub fn build_packed_lut(
        packed: &[u8],
        scales: &[f32],
        rows: usize,
        cols: usize,
        group_width: usize,
    ) -> (Vec<u8>, Vec<f32>) {
        if group_width != 32 || cols == 0 || cols % 32 != 0 || rows == 0 || rows % 32 != 0 {
            return (Vec::new(), Vec::new());
        }
        let groups = cols / 32;
        let num_rb = rows / 32;
        let mut p_lut = vec![0u8; num_rb * groups * 256];
        let mut s_blk = vec![0.0f32; num_rb * groups * 32];

        p_lut
            .par_chunks_exact_mut(groups * 256)
            .zip(s_blk.par_chunks_exact_mut(groups * 32))
            .enumerate()
            .for_each(|(rb, (w_dst, s_dst))| {
                let r0 = rb * 32;
                let mut trits = [0i8; 32];
                for ri in 0..32 {
                    let r = r0 + ri;
                    let row_flat = r * cols;
                    let row_sc = &scales[r * groups..(r + 1) * groups];
                    for g in 0..groups {
                        s_dst[g * 32 + ri] = row_sc[g];
                        unpack_32_trits_i8(packed, row_flat + g * 32, &mut trits);
                        let g_off = g * 256;
                        for k in 0..8 {
                            let c = k * 4;
                            let lo = ((trits[c] + 1) * 4 + (trits[c + 1] + 1)) as u8;
                            let hi = ((trits[c + 2] + 1) * 4 + (trits[c + 3] + 1)) as u8;
                            w_dst[g_off + k * 32 + ri] = lo | (hi << 4);
                        }
                    }
                }
            });

        (p_lut, s_blk)
    }

    fn matmul_batch_gw32_f32(&self, x: &[f32], t: usize, out: &mut [f32]) {
        let rows = self.rows;
        let cols = self.cols;
        let groups_per_row = cols / 32;
        let scales = &self.scales;
        let packed = &self.packed;

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let use_avx2 = cpu_caps().avx2_fma;

        let mut out_t = vec![0.0f32; rows * t];
        out_t
            .par_chunks_exact_mut(t)
            .enumerate()
            .for_each(|(r, acc)| {
                let row_flat_start = r * cols;
                let row_scale_base = r * groups_per_row;
                let mut w_buf = [0.0f32; 32];

                for g in 0..groups_per_row {
                    let scale = scales[row_scale_base + g];
                    let flat0 = row_flat_start + g * 32;
                    unpack_32_scaled(packed, flat0, scale, &mut w_buf);

                    let c0 = g * 32;
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    if use_avx2 {
                        // SAFETY: AVX2 + FMA checked via `cpu_caps()`; slices are >= 32 elements.
                        unsafe {
                            dot32_frames_avx2(&w_buf, x, cols, c0, acc);
                        }
                        continue;
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    {
                        // SAFETY: NEON is mandatory on aarch64.
                        unsafe {
                            dot32_frames_neon(&w_buf, x, cols, c0, acc);
                        }
                        continue;
                    }
                    #[allow(unreachable_code)]
                    dot32_frames_scalar(&w_buf, x, cols, c0, acc);
                }
            });

        for f in 0..t {
            let dst = &mut out[f * rows..(f + 1) * rows];
            for r in 0..rows {
                dst[r] = out_t[r * t + f];
            }
        }
    }

    /// Dequantizes the entire ternary matrix to a dense row-major `[rows, cols]` `Vec<f32>`.
    /// Supports both base-3 `packed` and repacked `packed_lut` (when `packed` has been freed).
    pub fn dequantize_f32(&self) -> Vec<f32> {
        let total = self.rows * self.cols;
        if total == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0f32; total];
        if self.packed.is_empty() && !self.packed_lut.is_empty() {
            dequantize_packed_lut_f32(
                &self.packed_lut,
                &self.scales_blocked,
                self.rows,
                self.cols,
                &mut out,
            );
            return out;
        }
        if self.scales.len() * self.group_width == total {
            dequantize_ternary_to_f32(&self.packed, &self.scales, self.group_width, &mut out);
        } else {
            dequantize_ternary_arbitrary(&self.packed, &self.scales, self.group_width, &mut out);
        }
        out
    }
}

pub(super) fn dequantize_ternary_arbitrary(
    packed: &[u8],
    scales: &[f32],
    width: usize,
    out: &mut [f32],
) {
    for (idx, dst) in out.iter_mut().enumerate() {
        let trit = TERNARY_LUT[packed[idx / TRITS_PER_BYTE] as usize][idx % TRITS_PER_BYTE];
        *dst = (trit as f32) * scales[idx / width];
    }
}

/// Inverse of [`TernaryMatrix::build_packed_lut`]: unpacks `[rows/32, cols/32, 8, 32]` nibble-LUT
/// bytes and `[rows/32, cols/32, 32]` scales into dense row-major `[rows, cols]` f32.
fn dequantize_packed_lut_f32(
    packed_lut: &[u8],
    scales_blocked: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    let groups = cols / 32;
    let num_rb = rows / 32;
    for rb in 0..num_rb {
        let r0 = rb * 32;
        for g in 0..groups {
            let w_off = (rb * groups + g) * 256;
            let s_off = (rb * groups + g) * 32;
            for ri in 0..32 {
                let scale = scales_blocked[s_off + ri];
                let row_dst = &mut out[(r0 + ri) * cols + g * 32..(r0 + ri) * cols + g * 32 + 32];
                for k in 0..8 {
                    let byte = packed_lut[w_off + k * 32 + ri];
                    let lo = byte & 0x0F;
                    let hi = byte >> 4;
                    let t0 = ((lo / 4) as i8) - 1;
                    let t1 = ((lo % 4) as i8) - 1;
                    let t2 = ((hi / 4) as i8) - 1;
                    let t3 = ((hi % 4) as i8) - 1;
                    row_dst[k * 4] = (t0 as f32) * scale;
                    row_dst[k * 4 + 1] = (t1 as f32) * scale;
                    row_dst[k * 4 + 2] = (t2 as f32) * scale;
                    row_dst[k * 4 + 3] = (t3 as f32) * scale;
                }
            }
        }
    }
}

#[inline]
fn unpack_32_scaled(packed: &[u8], flat0: usize, scale: f32, w_buf: &mut [f32; 32]) {
    let mut byte_idx = flat0 / TRITS_PER_BYTE;
    let rem = flat0 % TRITS_PER_BYTE;
    let mut i = 0usize;

    if rem != 0 {
        let trits = &TERNARY_LUT[packed[byte_idx] as usize];
        for k in rem..TRITS_PER_BYTE {
            w_buf[i] = (trits[k] as f32) * scale;
            i += 1;
        }
        byte_idx += 1;
    }

    while i + TRITS_PER_BYTE <= 32 {
        let trits = &TERNARY_LUT[packed[byte_idx] as usize];
        w_buf[i] = (trits[0] as f32) * scale;
        w_buf[i + 1] = (trits[1] as f32) * scale;
        w_buf[i + 2] = (trits[2] as f32) * scale;
        w_buf[i + 3] = (trits[3] as f32) * scale;
        w_buf[i + 4] = (trits[4] as f32) * scale;
        i += TRITS_PER_BYTE;
        byte_idx += 1;
    }

    if i < 32 {
        let trits = &TERNARY_LUT[packed[byte_idx] as usize];
        let mut k = 0usize;
        while i < 32 {
            w_buf[i] = (trits[k] as f32) * scale;
            i += 1;
            k += 1;
        }
    }
}

#[inline]
fn dot32_frames_scalar(w: &[f32; 32], x: &[f32], cols: usize, c0: usize, acc: &mut [f32]) {
    for (f, dst) in acc.iter_mut().enumerate() {
        let xr = &x[f * cols + c0..f * cols + c0 + 32];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for k in (0..32).step_by(4) {
            s0 += w[k] * xr[k];
            s1 += w[k + 1] * xr[k + 1];
            s2 += w[k + 2] * xr[k + 2];
            s3 += w[k + 3] * xr[k + 3];
        }
        *dst += (s0 + s1) + (s2 + s3);
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot32_frames_avx2(w: &[f32; 32], x: &[f32], cols: usize, c0: usize, acc: &mut [f32]) {
    use std::arch::x86_64::*;

    let wp = w.as_ptr();
    let w0 = _mm256_loadu_ps(wp);
    let w1 = _mm256_loadu_ps(wp.add(8));
    let w2 = _mm256_loadu_ps(wp.add(16));
    let w3 = _mm256_loadu_ps(wp.add(24));

    let x_base = x.as_ptr().add(c0);
    for (f, dst) in acc.iter_mut().enumerate() {
        let xp = x_base.add(f * cols);
        let a0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xp));
        let a1 = _mm256_mul_ps(w1, _mm256_loadu_ps(xp.add(8)));
        let a0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp.add(16)), a0);
        let a1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp.add(24)), a1);
        let sum = _mm256_add_ps(a0, a1);
        let hi = _mm256_extractf128_ps(sum, 1);
        let lo = _mm256_castps256_ps128(sum);
        let s4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s4);
        let s2 = _mm_add_ps(s4, shuf);
        let shuf2 = _mm_movehl_ps(shuf, s2);
        let s1 = _mm_add_ss(s2, shuf2);
        *dst += _mm_cvtss_f32(s1);
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn dot32_frames_neon(w: &[f32; 32], x: &[f32], cols: usize, c0: usize, acc: &mut [f32]) {
    use std::arch::aarch64::*;

    let wp = w.as_ptr();
    let w0 = vld1q_f32(wp);
    let w1 = vld1q_f32(wp.add(4));
    let w2 = vld1q_f32(wp.add(8));
    let w3 = vld1q_f32(wp.add(12));
    let w4 = vld1q_f32(wp.add(16));
    let w5 = vld1q_f32(wp.add(20));
    let w6 = vld1q_f32(wp.add(24));
    let w7 = vld1q_f32(wp.add(28));

    let x_base = x.as_ptr().add(c0);
    for (f, dst) in acc.iter_mut().enumerate() {
        let xp = x_base.add(f * cols);
        let mut a0 = vmulq_f32(w0, vld1q_f32(xp));
        let mut a1 = vmulq_f32(w1, vld1q_f32(xp.add(4)));
        a0 = vfmaq_f32(a0, w2, vld1q_f32(xp.add(8)));
        a1 = vfmaq_f32(a1, w3, vld1q_f32(xp.add(12)));
        a0 = vfmaq_f32(a0, w4, vld1q_f32(xp.add(16)));
        a1 = vfmaq_f32(a1, w5, vld1q_f32(xp.add(20)));
        a0 = vfmaq_f32(a0, w6, vld1q_f32(xp.add(24)));
        a1 = vfmaq_f32(a1, w7, vld1q_f32(xp.add(28)));
        *dst += vaddvq_f32(vaddq_f32(a0, a1));
    }
}

#[inline]
fn unpack_32_trits_i8(packed: &[u8], flat0: usize, out: &mut [i8; 32]) {
    let mut byte_idx = flat0 / TRITS_PER_BYTE;
    let rem = flat0 % TRITS_PER_BYTE;
    let mut i = 0usize;

    if rem != 0 {
        let trits = &TERNARY_LUT[packed[byte_idx] as usize];
        for k in rem..TRITS_PER_BYTE {
            out[i] = trits[k];
            i += 1;
        }
        byte_idx += 1;
    }
    while i + TRITS_PER_BYTE <= 32 {
        let trits = &TERNARY_LUT[packed[byte_idx] as usize];
        out[i] = trits[0];
        out[i + 1] = trits[1];
        out[i + 2] = trits[2];
        out[i + 3] = trits[3];
        out[i + 4] = trits[4];
        i += TRITS_PER_BYTE;
        byte_idx += 1;
    }
    if i < 32 {
        let trits = &TERNARY_LUT[packed[byte_idx] as usize];
        let mut k = 0usize;
        while i < 32 {
            out[i] = trits[k];
            i += 1;
            k += 1;
        }
    }
}
