//! Production-grade safetensors weight loader for `StudioYebisu-ship-it/Haas-ja-v1.0-Ternary`
//! (`haas-ja-ternary.safetensors`, format `"haas-ja-redux-v1"`).
//!
//! Keeps ternary linear weights compressed in base-3 (5 trits/byte) and performs
//! on-the-fly LUT-based GEMV / batched GEMM without materializing full f32 matrices.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::Read;
use std::ops::Range;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};

use crate::packing::{
    dequantize_ternary_to_f32, ternary_gemv_tl1_f32, QuantKind, TensorSpec, FORMAT, TERNARY_LUT,
    TRITS_PER_BYTE,
};
use crate::HaasError;

/// Official Hugging Face download URL for `haas-ja-ternary.safetensors`.
pub const HAAS_SAFETENSORS_URL: &str =
    "https://huggingface.co/StudioYebisu-ship-it/Haas-ja-v1.0-Ternary/resolve/main/haas-ja-ternary.safetensors";

/// Expected lowercase hex SHA-256 checksum of `haas-ja-ternary.safetensors`.
pub const HAAS_SAFETENSORS_SHA256: &str =
    "d213d05ce39b86a345ed165eec036d3620b040c0945ca66508297b98d3b5d84f";

/// Expected exact byte size of `haas-ja-ternary.safetensors`.
pub const HAAS_SAFETENSORS_BYTES: u64 = 174_627_045;

/// Compressed base-3 ternary 2D weight matrix (5 trits/byte) with per-group f32 scales
/// and an optional pre-repacked T-MAC nibble-LUT group-32 buffer (`[rows/32, cols/32, 8, 32]`,
/// 2 bits/weight) for zero-spill AVX2 (`vpshufb`) / NEON (`vqtbl1q_u8`) ternary GEMM.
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

fn acquire_lut_bufs(lut_len: usize, scale_len: usize) -> (Vec<u8>, Vec<f32>) {
    let pool = LUT_BUF_POOL.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(mut guard) = pool.lock() {
        if let Some(idx) = guard.iter().position(|(l, s)| l.capacity() >= lut_len && s.capacity() >= scale_len) {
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
    (vec![0u8; lut_len], vec![0.0f32; scale_len])
}

/// Precomputed group-major 16-entry `u8` LUT panel for T-MAC ternary GEMM.
/// Reusable across multiple projections sharing the same input (e.g. Q, K, V in self-attention),
/// and automatically recycles its backing buffers into a pool on drop to avoid glibc `mmap`/`munmap`
/// page-fault overhead.
pub struct TernaryLutPanel {
    /// `[groups, t, 256]` bytes: 16 pairs × 16-byte biased (`+64`) `u8` lookup tables.
    pub luts: Vec<u8>,
    /// `[groups, t]` dequantization scales (`absmax / 31.0`).
    pub scales: Vec<f32>,
    pub t: usize,
    pub cols: usize,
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
            if guard.len() < 4 {
                guard.push((luts, scales));
            }
        }
    }
}

impl TernaryLutPanel {
    /// Quantizes `x` (`[t, cols]`, `cols % 32 == 0`) to 6-bit signed `[-31, 31]` and builds
    /// the 16-entry biased `u8` LUTs for every consecutive pair `(x[2k], x[2k+1])`.
    pub fn from_f32(x: &[f32], t: usize, cols: usize) -> Self {
        assert_eq!(cols % 32, 0, "TernaryLutPanel requires cols % 32 == 0");
        assert_eq!(x.len(), t * cols, "TernaryLutPanel input length mismatch");
        let groups = cols / 32;
        let (mut luts, mut scales) = acquire_lut_bufs(t * groups * 256, t * groups);
        build_lut_panel_gw32(x, t, cols, &mut luts, &mut scales);
        Self {
            luts,
            scales,
            t,
            cols,
        }
    }
}

impl TernaryMatrix {
    /// Computes `out = W * x` decoding base-3 trits on the fly with zero full-matrix f32 allocation.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols, "TernaryMatrix::matvec input length mismatch");
        assert_eq!(out.len(), self.rows, "TernaryMatrix::matvec output length mismatch");
        assert!(self.group_width > 0, "TernaryMatrix group_width must be non-zero");

        if self.rows == 0 || self.cols == 0 {
            out.fill(0.0);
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
                    let trit = TERNARY_LUT[packed[flat / TRITS_PER_BYTE] as usize]
                        [flat % TRITS_PER_BYTE];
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
                    let trit = TERNARY_LUT[packed[flat / TRITS_PER_BYTE] as usize]
                        [flat % TRITS_PER_BYTE];
                    group_dot += (trit as f32) * x[c];
                    flat += 1;
                    c += 1;
                }

                acc += group_dot * scale;
            }
            *out_val = acc;
        }
    }

    /// Computes batched matrix multiplication where `x` is `[t, cols]` and `out` is `[t, rows]`.
    pub fn matmul_batch(&self, x: &[f32], t: usize, out: &mut [f32]) {
        assert_eq!(x.len(), t * self.cols, "TernaryMatrix::matmul_batch input length mismatch");
        assert_eq!(out.len(), t * self.rows, "TernaryMatrix::matmul_batch output length mismatch");

        if t == 0 || self.rows == 0 {
            return;
        }
        if self.cols == 0 {
            out.fill(0.0);
            return;
        }

        if !self.packed_lut.is_empty() && t >= 2 {
            let panel = TernaryLutPanel::from_f32(x, t, self.cols);
            self.matmul_with_lut_panel(&panel, None, out);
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
        assert_eq!(out.len(), t * rows, "matmul_with_lut_panel output length mismatch");
        assert!(!self.packed_lut.is_empty(), "packed_lut must be populated");

        let groups = cols / 32;
        let num_rb = rows / 32;
        let p_lut = &self.packed_lut;
        let s_blk = &self.scales_blocked;
        let luts = &panel.luts;
        let x_scales = &panel.scales;

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let use_avx2 =
            std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");

        // Each 32-row block `rb` writes to disjoint columns `[rb*32 .. rb*32+32]` of every frame `f`.
        #[derive(Clone, Copy)]
        struct SendMutPtr(*mut f32);
        // SAFETY: Every parallel task `rb` writes strictly to disjoint column ranges
        // `out[f * rows + rb * 32 .. f * rows + rb * 32 + 32]` for `f in 0..t`.
        unsafe impl Send for SendMutPtr {}
        unsafe impl Sync for SendMutPtr {}

        let out_ptr = SendMutPtr(out.as_mut_ptr());

        (0..num_rb).into_par_iter().for_each(|rb| {
            let r0 = rb * 32;
            let w_blk = &p_lut[rb * groups * 256..(rb + 1) * groups * 256];
            let s_blk_rb = &s_blk[rb * groups * 32..(rb + 1) * groups * 32];
            let bias_rb = bias.map(|b| &b[r0..r0 + 32]);
            // Avoid capturing raw pointer inside nested closures; bind locally.
            let dst_base = out_ptr;

            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if use_avx2 {
                // SAFETY: AVX2 + FMA checked above; all slices sized for `groups`, `t`, and 32-row blocks.
                unsafe {
                    gemm_32rows_avx2_lut(
                        w_blk,
                        s_blk_rb,
                        bias_rb,
                        groups,
                        luts,
                        x_scales,
                        t,
                        rows,
                        r0,
                        dst_base.0,
                    );
                }
                return;
            }

            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            {
                // SAFETY: NEON is mandatory on aarch64.
                unsafe {
                    gemm_32rows_neon_lut(
                        w_blk,
                        s_blk_rb,
                        bias_rb,
                        groups,
                        luts,
                        x_scales,
                        t,
                        rows,
                        r0,
                        dst_base.0,
                    );
                }
                return;
            }

            #[allow(unreachable_code)]
            unsafe {
                gemm_32rows_scalar_lut(
                    w_blk,
                    s_blk_rb,
                    bias_rb,
                    groups,
                    luts,
                    x_scales,
                    t,
                    rows,
                    r0,
                    dst_base.0,
                );
            }
        });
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
        let use_avx2 =
            std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");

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
                        // SAFETY: AVX2 + FMA checked above; slices are guaranteed >= 32 elements.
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
    pub fn dequantize_f32(&self) -> Vec<f32> {
        let total = self.rows * self.cols;
        if total == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0f32; total];
        if self.scales.len() * self.group_width == total {
            dequantize_ternary_to_f32(&self.packed, &self.scales, self.group_width, &mut out);
        } else {
            dequantize_ternary_arbitrary(
                &self.packed,
                &self.scales,
                self.group_width,
                &mut out,
            );
        }
        out
    }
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
        assert!(self.group_width > 0, "Int8Matrix group_width must be non-zero");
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

    /// Computes `out = W * x` for a 2D `[rows, cols]` int8 matrix on the fly with AVX2/NEON SIMD.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(self.shape.len(), 2, "Int8Matrix::matvec requires a 2D matrix");
        let rows = self.shape[0];
        let cols = self.shape[1];
        assert_eq!(x.len(), cols, "Int8Matrix::matvec input length mismatch");
        assert_eq!(out.len(), rows, "Int8Matrix::matvec output length mismatch");
        assert!(self.group_width > 0, "Int8Matrix group_width must be non-zero");

        if rows == 0 || cols == 0 {
            out.fill(0.0);
            return;
        }

        // Fast per-row scale path (`group_width == cols`, e.g. `joint.joint_net.2` [3078, 640]
        // and `encoder.pre_encode.out` [1024, 4096]).
        if self.group_width == cols {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            let use_avx2 = std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma");

            let data = &self.data;
            let scales = &self.scales;

            let compute_row = |r: usize| -> f32 {
                let row = &data[r * cols..(r + 1) * cols];
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if use_avx2 {
                    // SAFETY: AVX2 + FMA checked above; row and x have length `cols`.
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

            if rows >= 512 && cols >= 256 {
                out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    *dst = compute_row(r);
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

    /// Computes batched matrix multiplication where `x` is `[t, cols]` and `out` is `[t, rows]`.
    pub fn matmul_batch(&self, x: &[f32], t: usize, out: &mut [f32]) {
        assert_eq!(self.shape.len(), 2, "Int8Matrix::matmul_batch requires a 2D matrix");
        let rows = self.shape[0];
        let cols = self.shape[1];
        assert_eq!(x.len(), t * cols, "Int8Matrix::matmul_batch input length mismatch");
        assert_eq!(out.len(), t * rows, "Int8Matrix::matmul_batch output length mismatch");

        if t == 0 || rows == 0 {
            return;
        }
        if cols == 0 {
            out.fill(0.0);
            return;
        }

        if t >= 4 && self.group_width == cols && cols % 32 == 0 {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let mut x_q = vec![0i8; t * cols];
                let mut x_sc = vec![0.0f32; t];
                x_q.par_chunks_exact_mut(cols)
                    .zip(x_sc.par_iter_mut())
                    .enumerate()
                    .for_each(|(f, (dst_q, dst_s))| {
                        let src = &x[f * cols..(f + 1) * cols];
                        // SAFETY: AVX2 checked above; cols % 32 == 0.
                        *dst_s = unsafe { quantize_row_i8_avx2(src, dst_q) };
                    });

                let mut out_t = vec![0.0f32; rows * t];
                let data = &self.data;
                let scales = &self.scales;
                out_t
                    .par_chunks_exact_mut(t)
                    .enumerate()
                    .for_each(|(r, dst)| {
                        let w_row = &data[r * cols..(r + 1) * cols];
                        // SAFETY: AVX2 + FMA checked above; cols % 32 == 0.
                        unsafe {
                            dot_i8_i8_frames_avx2(w_row, scales[r], &x_q, &x_sc, cols, t, dst);
                        }
                    });
                for f in 0..t {
                    let dst = &mut out[f * rows..(f + 1) * rows];
                    for r in 0..rows {
                        dst[r] = out_t[r * t + f];
                    }
                }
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

    fn matvec_single_thread(&self, x: &[f32], out: &mut [f32]) {
        let cols = self.shape[1];
        if self.group_width == cols {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            let use_avx2 = std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma");
            for (r, dst) in out.iter_mut().enumerate() {
                let row = &self.data[r * cols..(r + 1) * cols];
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if use_avx2 {
                    *dst = unsafe { dot_i8_f32_avx2(row, x) } * self.scales[r];
                    continue;
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                {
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

/// Polymorphic linear layer weight supporting compressed ternary, int8, or dense f32.
#[derive(Debug, Clone)]
pub enum LinearWeight {
    Ternary(TernaryMatrix),
    Int8(Int8Matrix),
    F32 {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
}

impl LinearWeight {
    pub fn rows(&self) -> usize {
        match self {
            LinearWeight::Ternary(m) => m.rows,
            LinearWeight::Int8(m) => m.shape.first().copied().unwrap_or(0),
            LinearWeight::F32 { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            LinearWeight::Ternary(m) => m.cols,
            LinearWeight::Int8(m) => m.shape.get(1).copied().unwrap_or(0),
            LinearWeight::F32 { cols, .. } => *cols,
        }
    }

    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        match self {
            LinearWeight::Ternary(m) => m.matvec(x, out),
            LinearWeight::Int8(m) => m.matvec(x, out),
            LinearWeight::F32 { data, rows, cols } => {
                assert_eq!(x.len(), *cols, "LinearWeight::F32 matvec input length mismatch");
                assert_eq!(out.len(), *rows, "LinearWeight::F32 matvec output length mismatch");
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                let use_avx2 = std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma");
                for (r, out_val) in out.iter_mut().enumerate() {
                    let row = &data[r * *cols..(r + 1) * *cols];
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    if use_avx2 {
                        *out_val = unsafe { dot_f32_avx2(row, x) };
                        continue;
                    }
                    let mut acc = 0.0f32;
                    for c in 0..*cols {
                        acc += row[c] * x[c];
                    }
                    *out_val = acc;
                }
            }
        }
    }

    pub fn matmul_batch(&self, x: &[f32], t: usize, out: &mut [f32]) {
        match self {
            LinearWeight::Ternary(m) => m.matmul_batch(x, t, out),
            LinearWeight::Int8(m) => m.matmul_batch(x, t, out),
            LinearWeight::F32 { rows, cols, .. } => {
                assert_eq!(x.len(), t * *cols, "LinearWeight::F32 matmul_batch input mismatch");
                assert_eq!(out.len(), t * *rows, "LinearWeight::F32 matmul_batch output mismatch");
                if t == 0 || *rows == 0 {
                    return;
                }
                if *cols == 0 {
                    out.fill(0.0);
                    return;
                }
                if t >= 4 {
                    out.par_chunks_exact_mut(*rows)
                        .zip(x.par_chunks_exact(*cols))
                        .for_each(|(out_row, x_row)| {
                            self.matvec(x_row, out_row);
                        });
                } else {
                    for frame in 0..t {
                        let x_row = &x[frame * *cols..(frame + 1) * *cols];
                        let out_row = &mut out[frame * *rows..(frame + 1) * *rows];
                        self.matvec(x_row, out_row);
                    }
                }
            }
        }
    }

    /// Computes batched linear projection `x @ W^T + bias` into caller-supplied `out` (`[t, rows]`).
    pub fn linear_batch_into(
        &self,
        x: &[f32],
        panel: Option<&TernaryLutPanel>,
        bias: Option<&[f32]>,
        t: usize,
        out: &mut [f32],
    ) {
        let rows = self.rows();
        assert_eq!(out.len(), t * rows, "LinearWeight::linear_batch_into output length mismatch");
        if let LinearWeight::Ternary(m) = self {
            if !m.packed_lut.is_empty() && t >= 2 {
                if let Some(p) = panel {
                    m.matmul_with_lut_panel(p, bias, out);
                } else {
                    let owned = TernaryLutPanel::from_f32(x, t, m.cols);
                    m.matmul_with_lut_panel(&owned, bias, out);
                }
                return;
            }
        }
        self.matmul_batch(x, t, out);
        if let Some(b) = bias {
            assert_eq!(b.len(), rows, "LinearWeight::linear_batch_into bias length mismatch");
            if rows > 0 {
                for frame in out.chunks_exact_mut(rows) {
                    for (o, &bi) in frame.iter_mut().zip(b.iter()) {
                        *o += bi;
                    }
                }
            }
        }
    }

    /// Computes batched linear projection `x @ W^T + bias` returning `[t, rows]`.
    pub fn linear_batch(&self, x: &[f32], bias: Option<&[f32]>, t: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; t * self.rows()];
        self.linear_batch_into(x, None, bias, t, &mut out);
        out
    }

    /// Computes batched linear projection reusing a prebuilt [`TernaryLutPanel`] when available.
    pub fn linear_batch_with_panel(
        &self,
        x: &[f32],
        panel: Option<&TernaryLutPanel>,
        bias: Option<&[f32]>,
        t: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; t * self.rows()];
        self.linear_batch_into(x, panel, bias, t, &mut out);
        out
    }

    /// Returns true if this weight can consume a [`TernaryLutPanel`].
    pub fn supports_lut_panel(&self) -> bool {
        matches!(self, LinearWeight::Ternary(m) if !m.packed_lut.is_empty())
    }
}

enum Backing {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl Backing {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Backing::Mmap(m) => m.as_ref(),
            Backing::Owned(v) => v.as_slice(),
        }
    }
}

struct TensorEntry {
    dtype: Dtype,
    shape: Vec<usize>,
    range: Range<usize>,
}

/// Loaded `haas-ja-ternary.safetensors` container with parsed `haas-ja-redux-v1` metadata.
pub struct HaasWeights {
    backing: Backing,
    specs: HashMap<String, TensorSpec>,
    tensors: HashMap<String, TensorEntry>,
}

impl HaasWeights {
    /// Opens and memory-maps a `haas-ja-ternary.safetensors` file.
    pub fn load(path: &Path) -> Result<Self, HaasError> {
        let file = File::open(path)?;
        // SAFETY: Read-only memory map of an immutable model weights file.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_backing(Backing::Mmap(mmap))
    }

    /// Loads `HaasWeights` from an in-memory safetensors byte slice (useful for tests).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, HaasError> {
        Self::from_backing(Backing::Owned(bytes.to_vec()))
    }

    fn from_backing(backing: Backing) -> Result<Self, HaasError> {
        let bytes = backing.as_bytes();
        let (_, metadata) = SafeTensors::read_metadata(bytes)?;
        let meta = metadata
            .metadata()
            .as_ref()
            .ok_or(HaasError::MissingMetadata("__metadata__"))?;

        let format = meta
            .get("format")
            .ok_or(HaasError::MissingMetadata("format"))?;
        if format != FORMAT {
            return Err(HaasError::InvalidFormat(format.clone()));
        }

        let spec_json = meta
            .get("spec")
            .ok_or(HaasError::MissingMetadata("spec"))?;
        let specs: HashMap<String, TensorSpec> = serde_json::from_str(spec_json)?;

        let st = SafeTensors::deserialize(bytes)?;
        let base_ptr = bytes.as_ptr() as usize;
        let mut tensors = HashMap::with_capacity(st.len());
        for (name, view) in st.iter() {
            let data = view.data();
            let start = (data.as_ptr() as usize).checked_sub(base_ptr).ok_or_else(|| {
                HaasError::InvalidFormat(format!("tensor `{name}` pointer out of range"))
            })?;
            let end = start + data.len();
            if end > bytes.len() {
                return Err(HaasError::InvalidFormat(format!(
                    "tensor `{name}` slice exceeds buffer"
                )));
            }
            tensors.insert(
                name.to_string(),
                TensorEntry {
                    dtype: view.dtype(),
                    shape: view.shape().to_vec(),
                    range: start..end,
                },
            );
        }

        Ok(Self {
            backing,
            specs,
            tensors,
        })
    }

    /// Verifies that the file at `path` matches `HAAS_SAFETENSORS_SHA256`.
    pub fn verify_sha256(path: &Path) -> Result<bool, HaasError> {
        let mut file = File::open(path)?;
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for b in digest {
            let _ = write!(&mut hex, "{b:02x}");
        }
        Ok(hex == HAAS_SAFETENSORS_SHA256)
    }

    /// Returns the raw embedded SentencePiece `.model` protobuf bytes from the `vocab` tensor.
    pub fn vocab_bytes(&self) -> Result<&[u8], HaasError> {
        let entry = self
            .tensors
            .get("vocab")
            .ok_or_else(|| HaasError::MissingTensor("vocab".to_string()))?;
        if entry.dtype != Dtype::U8 {
            return Err(HaasError::InvalidFormat(format!(
                "expected U8 dtype for `vocab`, found {:?}",
                entry.dtype
            )));
        }
        Ok(&self.backing.as_bytes()[entry.range.clone()])
    }

    /// Returns `true` if a tensor with `name` exists in the safetensors archive.
    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Returns the logical unpacked shape of tensor `name`.
    pub fn get_shape(&self, name: &str) -> Result<Vec<usize>, HaasError> {
        if let Some(spec) = self.specs.get(name) {
            return Ok(spec.shape.clone());
        }
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| HaasError::MissingTensor(name.to_string()))?;
        Ok(entry.shape.clone())
    }

    /// Loads tensor `name` as `Vec<f32>`, supporting `F32`, `BF16`, `F16`, `int8`-spec,
    /// and `ternary`-spec tensors.
    pub fn get_f32(&self, name: &str) -> Result<Vec<f32>, HaasError> {
        if let Some(spec) = self.specs.get(name) {
            return self.dequantize_spec_f32(name, spec);
        }
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| HaasError::MissingTensor(name.to_string()))?;
        self.decode_raw_f32(name, entry)
    }

    /// Optional variant of [`Self::get_f32`]; returns `None` when tensor `name` is absent.
    pub fn get_f32_opt(&self, name: &str) -> Option<Vec<f32>> {
        if !self.has_tensor(name) {
            return None;
        }
        self.get_f32(name).ok()
    }

    /// Loads a 2D linear layer weight while keeping ternary and int8 weights compressed.
    pub fn get_linear(&self, name: &str) -> Result<LinearWeight, HaasError> {
        if let Some(spec) = self.specs.get(name) {
            let (rows, cols) = match spec.shape.as_slice() {
                [r, c] => (*r, *c),
                [r, c, 1] => (*r, *c),
                _ => {
                    return Err(HaasError::InvalidFormat(format!(
                        "linear tensor `{name}` must be 2D (or [rows, cols, 1]), got shape {:?}",
                        spec.shape
                    )));
                }
            };
            if spec.width == 0 {
                return Err(HaasError::InvalidFormat(format!(
                    "tensor `{name}` has zero group width"
                )));
            }
            let numel = rows * cols;
            let scales = self.read_scales(name, numel, spec.width)?;

            match spec.kind {
                QuantKind::Ternary => {
                    let entry = self
                        .tensors
                        .get(name)
                        .ok_or_else(|| HaasError::MissingTensor(name.to_string()))?;
                    if entry.dtype != Dtype::U8 {
                        return Err(HaasError::InvalidFormat(format!(
                            "ternary tensor `{name}` must be U8, found {:?}",
                            entry.dtype
                        )));
                    }
                    let raw = &self.backing.as_bytes()[entry.range.clone()];
                    let needed = numel.div_ceil(TRITS_PER_BYTE);
                    if raw.len() < needed {
                        return Err(HaasError::InvalidFormat(format!(
                            "ternary tensor `{name}` has {} bytes, expected at least {needed}",
                            raw.len()
                        )));
                    }
                    let packed = raw[..needed].to_vec();
                    let (packed_lut, scales_blocked) =
                        TernaryMatrix::build_packed_lut(&packed, &scales, rows, cols, spec.width);
                    Ok(LinearWeight::Ternary(TernaryMatrix {
                        packed,
                        packed_lut,
                        scales_blocked,
                        scales,
                        group_width: spec.width,
                        rows,
                        cols,
                    }))
                }
                QuantKind::Int8 => {
                    let entry = self
                        .tensors
                        .get(name)
                        .ok_or_else(|| HaasError::MissingTensor(name.to_string()))?;
                    if entry.dtype != Dtype::I8 {
                        return Err(HaasError::InvalidFormat(format!(
                            "int8 tensor `{name}` must be I8, found {:?}",
                            entry.dtype
                        )));
                    }
                    let raw = &self.backing.as_bytes()[entry.range.clone()];
                    if raw.len() != numel {
                        return Err(HaasError::InvalidFormat(format!(
                            "int8 tensor `{name}` has {} bytes, expected {numel}",
                            raw.len()
                        )));
                    }
                    let data: Vec<i8> = raw.iter().map(|&b| b as i8).collect();
                    Ok(LinearWeight::Int8(Int8Matrix {
                        data,
                        scales,
                        group_width: spec.width,
                        shape: spec.shape.clone(),
                    }))
                }
            }
        } else {
            let entry = self
                .tensors
                .get(name)
                .ok_or_else(|| HaasError::MissingTensor(name.to_string()))?;
            let (rows, cols) = match entry.shape.as_slice() {
                [r, c] => (*r, *c),
                [r, c, 1] => (*r, *c),
                _ => {
                    return Err(HaasError::InvalidFormat(format!(
                        "linear tensor `{name}` must be 2D (or [rows, cols, 1]), got shape {:?}",
                        entry.shape
                    )));
                }
            };
            let data = self.decode_raw_f32(name, entry)?;
            Ok(LinearWeight::F32 { data, rows, cols })
        }
    }

    fn read_scales(
        &self,
        name: &str,
        numel: usize,
        width: usize,
    ) -> Result<Vec<f32>, HaasError> {
        let scale_name = format!("{name}_scale");
        let scale_entry = self
            .tensors
            .get(&scale_name)
            .ok_or_else(|| HaasError::MissingTensor(scale_name.clone()))?;
        let scales = self.decode_raw_f32(&scale_name, scale_entry)?;
        let expected_groups = numel.div_ceil(width);
        if scales.len() < expected_groups {
            return Err(HaasError::InvalidFormat(format!(
                "scale tensor `{scale_name}` has {} values, expected at least {expected_groups}",
                scales.len()
            )));
        }
        Ok(scales)
    }

    fn dequantize_spec_f32(&self, name: &str, spec: &TensorSpec) -> Result<Vec<f32>, HaasError> {
        if spec.width == 0 {
            return Err(HaasError::InvalidFormat(format!(
                "tensor `{name}` has zero group width"
            )));
        }
        let numel = spec.numel();
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| HaasError::MissingTensor(name.to_string()))?;
        let scales = self.read_scales(name, numel, spec.width)?;
        let raw = &self.backing.as_bytes()[entry.range.clone()];

        match spec.kind {
            QuantKind::Ternary => {
                if entry.dtype != Dtype::U8 {
                    return Err(HaasError::InvalidFormat(format!(
                        "ternary tensor `{name}` must be U8, found {:?}",
                        entry.dtype
                    )));
                }
                let needed = numel.div_ceil(TRITS_PER_BYTE);
                if raw.len() < needed {
                    return Err(HaasError::InvalidFormat(format!(
                        "ternary tensor `{name}` has {} bytes, expected at least {needed}",
                        raw.len()
                    )));
                }
                let mut out = vec![0.0f32; numel];
                if scales.len() * spec.width == numel {
                    dequantize_ternary_to_f32(&raw[..needed], &scales, spec.width, &mut out);
                } else {
                    dequantize_ternary_arbitrary(&raw[..needed], &scales, spec.width, &mut out);
                }
                Ok(out)
            }
            QuantKind::Int8 => {
                if entry.dtype != Dtype::I8 {
                    return Err(HaasError::InvalidFormat(format!(
                        "int8 tensor `{name}` must be I8, found {:?}",
                        entry.dtype
                    )));
                }
                if raw.len() != numel {
                    return Err(HaasError::InvalidFormat(format!(
                        "int8 tensor `{name}` has {} bytes, expected {numel}",
                        raw.len()
                    )));
                }
                let mat = Int8Matrix {
                    data: raw.iter().map(|&b| b as i8).collect(),
                    scales,
                    group_width: spec.width,
                    shape: spec.shape.clone(),
                };
                Ok(mat.dequantize_f32())
            }
        }
    }

    fn decode_raw_f32(&self, name: &str, entry: &TensorEntry) -> Result<Vec<f32>, HaasError> {
        let raw = &self.backing.as_bytes()[entry.range.clone()];
        match entry.dtype {
            Dtype::F32 => {
                if raw.len() % 4 != 0 {
                    return Err(HaasError::InvalidFormat(format!(
                        "F32 tensor `{name}` byte length {} not divisible by 4",
                        raw.len()
                    )));
                }
                Ok(raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect())
            }
            Dtype::BF16 => {
                if raw.len() % 2 != 0 {
                    return Err(HaasError::InvalidFormat(format!(
                        "BF16 tensor `{name}` byte length {} not divisible by 2",
                        raw.len()
                    )));
                }
                Ok(raw
                    .chunks_exact(2)
                    .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect())
            }
            Dtype::F16 => {
                if raw.len() % 2 != 0 {
                    return Err(HaasError::InvalidFormat(format!(
                        "F16 tensor `{name}` byte length {} not divisible by 2",
                        raw.len()
                    )));
                }
                Ok(raw
                    .chunks_exact(2)
                    .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect())
            }
            other => Err(HaasError::InvalidFormat(format!(
                "unsupported dtype {other:?} for f32 conversion of tensor `{name}`"
            ))),
        }
    }
}

fn dequantize_ternary_arbitrary(packed: &[u8], scales: &[f32], width: usize, out: &mut [f32]) {
    for (idx, dst) in out.iter_mut().enumerate() {
        let trit = TERNARY_LUT[packed[idx / TRITS_PER_BYTE] as usize][idx % TRITS_PER_BYTE];
        *dst = (trit as f32) * scales[idx / width];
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

/// Builds group-major `[groups, t, 256]` 16-entry biased (`+64`) `u8` LUTs for T-MAC ternary GEMM
/// (`x` quantized to `[-31, 31]`, so each pair lookup is in `[2, 126]` and `p0 + p1` fits in `u8`
/// `[4, 252]` via a single `vpaddb`, halving `unpack`/`maddubs` ops).
/// `scales` has group-major shape `[groups, t]`.
fn build_lut_panel_gw32(x: &[f32], t: usize, cols: usize, luts: &mut [u8], scales: &mut [f32]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");

    luts.par_chunks_exact_mut(t * 256)
        .zip(scales.par_chunks_exact_mut(t))
        .enumerate()
        .for_each(|(g, (g_luts, g_scales))| {
            let c0 = g * 32;
            let mut q = [0i8; 32];
            for f in 0..t {
                let src = &x[f * cols + c0..f * cols + c0 + 32];
                let scale = {
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    if use_avx2 {
                        // SAFETY: AVX2 checked above; src and q are 32 elements.
                        unsafe { quantize_32_i6_avx2(src.as_ptr(), q.as_mut_ptr()) }
                    } else {
                        quantize_32_i6_scalar(src, &mut q)
                    }
                    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
                    {
                        quantize_32_i6_scalar(src, &mut q)
                    }
                };
                g_scales[f] = scale;
                let dst = &mut g_luts[f * 256..(f + 1) * 256];
                if scale == 0.0 {
                    dst.fill(64u8);
                    continue;
                }
                for p in 0..16 {
                    let a = q[2 * p] as i32;
                    let b = q[2 * p + 1] as i32;
                    let l = &mut dst[p * 16..(p + 1) * 16];
                    l[0] = (-a - b + 64) as u8;
                    l[1] = (-a + 64) as u8;
                    l[2] = (-a + b + 64) as u8;
                    l[3] = 64u8;
                    l[4] = (-b + 64) as u8;
                    l[5] = 64u8;
                    l[6] = (b + 64) as u8;
                    l[7] = 64u8;
                    l[8] = (a - b + 64) as u8;
                    l[9] = (a + 64) as u8;
                    l[10] = (a + b + 64) as u8;
                    l[11] = 64u8;
                    l[12] = 64u8;
                    l[13] = 64u8;
                    l[14] = 64u8;
                    l[15] = 64u8;
                }
            }
        });
}

#[inline]
fn quantize_32_i6_scalar(src: &[f32], dst: &mut [i8; 32]) -> f32 {
    let mut absmax = 0.0f32;
    for &v in src {
        let av = v.abs();
        if av > absmax {
            absmax = av;
        }
    }
    if absmax <= 1e-12 {
        dst.fill(0);
        return 0.0;
    }
    let inv = 31.0 / absmax;
    for k in 0..32 {
        dst[k] = (src[k] * inv).round().clamp(-31.0, 31.0) as i8;
    }
    absmax / 31.0
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn quantize_32_i6_avx2(src: *const f32, dst: *mut i8) -> f32 {
    use std::arch::x86_64::*;

    let sign_mask = _mm256_set1_ps(-0.0);
    let v0 = _mm256_loadu_ps(src);
    let v1 = _mm256_loadu_ps(src.add(8));
    let v2 = _mm256_loadu_ps(src.add(16));
    let v3 = _mm256_loadu_ps(src.add(24));

    let m0 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
    let m1 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
    let m = _mm256_max_ps(m0, m1);
    let hi = _mm256_extractf128_ps(m, 1);
    let lo = _mm256_castps256_ps128(m);
    let m4 = _mm_max_ps(lo, hi);
    let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    let m1s = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
    let absmax = _mm_cvtss_f32(m1s);

    if absmax <= 1e-12 {
        _mm256_storeu_si256(dst as *mut __m256i, _mm256_setzero_si256());
        return 0.0;
    }

    let inv = _mm256_set1_ps(31.0 / absmax);
    let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, inv));
    let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, inv));
    let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, inv));
    let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, inv));

    let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
    let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
    let b = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
    _mm256_storeu_si256(dst as *mut __m256i, b);

    absmax / 31.0
}

#[allow(clippy::too_many_arguments)]
unsafe fn gemm_32rows_scalar_lut(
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
                for ri in 0..32 {
                    let byte = wk[ri];
                    acc[ri] += (l0[(byte & 0x0F) as usize] as i32)
                        + (l1[(byte >> 4) as usize] as i32);
                }
            }
            for ri in 0..32 {
                y[ri] += ((acc[ri] - 1024) as f32) * (sg[ri] * xs);
            }
        }
        let dst = std::slice::from_raw_parts_mut(out_ptr.add(f * rows + r0), 32);
        dst.copy_from_slice(&y);
    }
}

/// Zero-spill T-MAC AVX2 (`vpshufb` + `vpaddb` + `vpmaddubsw`) micro-kernel:
/// processes 32 output rows × 3 frames simultaneously (`17.45 MACs/instruction`),
/// reading group-major contiguous LUTs (`[groups, t, 256]`) and keeping the 32-row
/// weight block L1/L2-resident across all `t` frames.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_32rows_avx2_lut(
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
    let bias_1024 = _mm256_set1_epi16(1024);

    let w_base = w_blk.as_ptr();
    let s_base = s_blk.as_ptr();
    let luts_base = luts.as_ptr();
    let xs_base = x_scales.as_ptr();
    let g_lut_stride = t * 256;

    const TF: usize = 24;
    let mut y_tile = [[0.0f32; 32]; TF];

    macro_rules! accum_f32_32 {
        ($yp:expr, $acc_lo:expr, $acc_hi:expr, $ws0:expr, $ws1:expr, $ws2:expr, $ws3:expr, $xs:expr) => {{
            let acc_lo = _mm256_sub_epi16($acc_lo, bias_1024);
            let acc_hi = _mm256_sub_epi16($acc_hi, bias_1024);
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
            let l0b = _mm256_broadcastsi128_si256(_mm_loadu_si128($lp.add($off + 16) as *const __m128i));
            let s0 = _mm256_add_epi8(_mm256_shuffle_epi8(l0a, $lo0), _mm256_shuffle_epi8(l0b, $hi0));
            let l1a = _mm256_broadcastsi128_si256(_mm_loadu_si128($lp.add($off + 32) as *const __m128i));
            let l1b = _mm256_broadcastsi128_si256(_mm_loadu_si128($lp.add($off + 48) as *const __m128i));
            let s1 = _mm256_add_epi8(_mm256_shuffle_epi8(l1a, $lo1), _mm256_shuffle_epi8(l1b, $hi1));
            $acc_lo = _mm256_add_epi16($acc_lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(s0, s1), ones_i8));
            $acc_hi = _mm256_add_epi16($acc_hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(s0, s1), ones_i8));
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

        // `g`-outer, `f`-inner: each 32-row × 32-col weight group (256 B) and its 32 f32 scales
        // (128 B) are decoded ONCE and reused across all `tf` frames in L1d!
        let mut lo_arr = [_mm256_setzero_si256(); 8];
        let mut hi_arr = [_mm256_setzero_si256(); 8];
        for g in 0..groups {
            let wp = w_base.add(g * 256);
            for k in 0..8 {
                let w = _mm256_loadu_si256(wp.add(k * 32) as *const __m256i);
                lo_arr[k] = _mm256_and_si256(w, mask_0f);
                hi_arr[k] = _mm256_and_si256(_mm256_srli_epi16(w, 4), mask_0f);
            }
            let sp = s_base.add(g * 32);
            let ws0 = _mm256_loadu_ps(sp);
            let ws1 = _mm256_loadu_ps(sp.add(8));
            let ws2 = _mm256_loadu_ps(sp.add(16));
            let ws3 = _mm256_loadu_ps(sp.add(24));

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

                for m in 0..4 {
                    let off = m * 64;
                    let lo0 = lo_arr[2 * m];
                    let hi0 = hi_arr[2 * m];
                    let lo1 = lo_arr[2 * m + 1];
                    let hi1 = hi_arr[2 * m + 1];

                    lut_pair_step!(l0p, off, lo0, hi0, lo1, hi1, acc0_lo, acc0_hi);
                    lut_pair_step!(l1p, off, lo0, hi0, lo1, hi1, acc1_lo, acc1_hi);
                    lut_pair_step!(l2p, off, lo0, hi0, lo1, hi1, acc2_lo, acc2_hi);
                }

                let xs0 = _mm256_set1_ps(*g_xs.add(lf));
                let xs1 = _mm256_set1_ps(*g_xs.add(lf + 1));
                let xs2 = _mm256_set1_ps(*g_xs.add(lf + 2));

                let y0p = y_tile[lf].as_mut_ptr();
                let y1p = y_tile[lf + 1].as_mut_ptr();
                let y2p = y_tile[lf + 2].as_mut_ptr();
                accum_f32_32!(y0p, acc0_lo, acc0_hi, ws0, ws1, ws2, ws3, xs0);
                accum_f32_32!(y1p, acc1_lo, acc1_hi, ws0, ws1, ws2, ws3, xs1);
                accum_f32_32!(y2p, acc2_lo, acc2_hi, ws0, ws1, ws2, ws3, xs2);
                lf += 3;
            }

            while lf < tf {
                let l0p = g_luts.add(lf * 256);
                let mut acc0_lo = _mm256_setzero_si256();
                let mut acc0_hi = _mm256_setzero_si256();
                for m in 0..4 {
                    let off = m * 64;
                    let lo0 = lo_arr[2 * m];
                    let hi0 = hi_arr[2 * m];
                    let lo1 = lo_arr[2 * m + 1];
                    let hi1 = hi_arr[2 * m + 1];
                    lut_pair_step!(l0p, off, lo0, hi0, lo1, hi1, acc0_lo, acc0_hi);
                }
                let xs0 = _mm256_set1_ps(*g_xs.add(lf));
                let y0p = y_tile[lf].as_mut_ptr();
                accum_f32_32!(y0p, acc0_lo, acc0_hi, ws0, ws1, ws2, ws3, xs0);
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

/// ARM64 NEON (`vqtbl1q_u8`) T-MAC 32-row LUT micro-kernel (group-major LUTs, +64 bias).
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_32rows_neon_lut(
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

    let mut y = [0.0f32; 32];
    for f in 0..t {
        if let Some(b) = bias_rb {
            y.copy_from_slice(b);
        } else {
            y = [0.0f32; 32];
        }
        for g in 0..groups {
            let wp = w_base.add(g * 256);
            let lp = luts_base.add(g * g_lut_stride + f * 256);
            let mut a0 = vdupq_n_u16(0);
            let mut a1 = vdupq_n_u16(0);
            let mut a2 = vdupq_n_u16(0);
            let mut a3 = vdupq_n_u16(0);

            for k in 0..8 {
                let w_lo = vld1q_u8(wp.add(k * 32));
                let w_hi = vld1q_u8(wp.add(k * 32 + 16));
                let la = vld1q_u8(lp.add(k * 32));
                let lb = vld1q_u8(lp.add(k * 32 + 16));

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
            let xs = vdupq_n_f32(*xs_base.add(g * t + f));
            let yp = y.as_mut_ptr();
            let accs = [s0, s1, s2, s3];
            for (idx, sv) in accs.iter().enumerate() {
                let off = idx * 8;
                let lo_f = vcvtq_f32_s32(vmovl_s16(vget_low_s16(*sv)));
                let hi_f = vcvtq_f32_s32(vmovl_s16(vget_high_s16(*sv)));
                let w_lo = vmulq_f32(vld1q_f32(sp.add(off)), xs);
                let w_hi = vmulq_f32(vld1q_f32(sp.add(off + 4)), xs);
                vst1q_f32(yp.add(off), vfmaq_f32(vld1q_f32(yp.add(off)), lo_f, w_lo));
                vst1q_f32(
                    yp.add(off + 4),
                    vfmaq_f32(vld1q_f32(yp.add(off + 4)), hi_f, w_hi),
                );
            }
        }
        let dst = std::slice::from_raw_parts_mut(out_ptr.add(f * rows + r0), 32);
        dst.copy_from_slice(&y);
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
        let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(wp.add(i) as *const __m128i)));
        let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(wp.add(i + 8) as *const __m128i)));
        let w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(wp.add(i + 16) as *const __m128i)));
        let w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(wp.add(i + 24) as *const __m128i)));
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
        m1 = _mm256_max_ps(m1, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(sp.add(i + 8))));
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

/// 4-frame blocked INT8 AVX2 (`vpmaddubsw` + `vpmaddwd`) for `Int8Matrix::matmul_batch`
/// (`pre_encode.out` [1024, 4096]): 32 MACs/instruction, decodes each `i8` weight ONCE per 4 frames.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_i8_i8_frames_avx2(
    w: &[i8],
    scale: f32,
    x_q: &[i8],
    x_sc: &[f32],
    cols: usize,
    t: usize,
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;

    let wp = w.as_ptr();
    let xp = x_q.as_ptr();
    let ones_i16 = _mm256_set1_epi16(1);

    let hsum_i32 = |v: __m256i| -> i32 {
        let hi = _mm256_extracti128_si256(v, 1);
        let lo = _mm256_castsi256_si128(v);
        let s4 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xB1));
        _mm_cvtsi128_si32(s1)
    };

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
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(wa, s0), ones_i16));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(wa, s1), ones_i16));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(wa, s2), ones_i16));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(wa, s3), ones_i16));
            i += 32;
        }
        dst[f] = (hsum_i32(a0) as f32) * (scale * x_sc[f]);
        dst[f + 1] = (hsum_i32(a1) as f32) * (scale * x_sc[f + 1]);
        dst[f + 2] = (hsum_i32(a2) as f32) * (scale * x_sc[f + 2]);
        dst[f + 3] = (hsum_i32(a3) as f32) * (scale * x_sc[f + 3]);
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
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(wa, s0), ones_i16));
            i += 32;
        }
        dst[f] = (hsum_i32(a0) as f32) * (scale * x_sc[f]);
        f += 1;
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
        a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vld1q_f32(xp.add(i)));
        a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vld1q_f32(xp.add(i + 4)));
        a2 = vfmaq_f32(a2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vld1q_f32(xp.add(i + 8)));
        a3 = vfmaq_f32(a3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vld1q_f32(xp.add(i + 12)));
        i += 16;
    }
    let mut total = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    while i < n {
        total += (*wp.add(i) as f32) * (*xp.add(i));
        i += 1;
    }
    total
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2(w: &[f32], x: &[f32]) -> f32 {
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
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(xp.add(i)), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(i + 8)), _mm256_loadu_ps(xp.add(i + 8)), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(i + 16)), _mm256_loadu_ps(xp.add(i + 16)), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(i + 24)), _mm256_loadu_ps(xp.add(i + 24)), a3);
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
        total += (*wp.add(i)) * (*xp.add(i));
        i += 1;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packing::pack_ternary;
    use safetensors::tensor::TensorView;

    fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn ternary_lut_gemm_matches_dequant() {
        let rows = 64;
        let cols = 64;
        let group_width = 32;
        let t = 5;
        let trits: Vec<i8> = (0..rows * cols)
            .map(|i| (((i * 7 + 3) % 3) as i8) - 1)
            .collect();
        let scales: Vec<f32> = (0..rows * (cols / group_width))
            .map(|i| 0.25 + ((i % 7) as f32) * 0.1)
            .collect();
        let packed = pack_ternary(&trits);
        let (packed_lut, scales_blocked) =
            TernaryMatrix::build_packed_lut(&packed, &scales, rows, cols, group_width);
        let mat = TernaryMatrix {
            packed,
            packed_lut,
            scales_blocked,
            scales,
            group_width,
            rows,
            cols,
        };
        let x: Vec<f32> = (0..t * cols)
            .map(|i| ((i as f32) * 0.13).sin() * 2.0)
            .collect();
        let dense = mat.dequantize_f32();
        let mut expected = vec![0.0f32; t * rows];
        let mut max_l1 = 0.0f32;
        for f in 0..t {
            for r in 0..rows {
                let mut sum = 0.0f32;
                let mut l1 = 0.0f32;
                for c in 0..cols {
                    let prod = dense[r * cols + c] * x[f * cols + c];
                    sum += prod;
                    l1 += prod.abs();
                }
                expected[f * rows + r] = sum;
                max_l1 = max_l1.max(l1);
            }
        }
        let mut actual = vec![0.0f32; t * rows];
        mat.matmul_batch(&x, t, &mut actual);
        let mut max_err = 0.0f32;
        for (&a, &e) in actual.iter().zip(expected.iter()) {
            max_err = max_err.max((a - e).abs());
        }
        assert!(
            max_err / max_l1.max(1e-6) < 0.01,
            "LUT GEMM L1-normalized error too high: max_err={max_err}, max_l1={max_l1}"
        );
    }

    #[test]
    fn ternary_matvec_non_multiple_of_5_matches_dequant() {
        let rows = 4;
        let cols = 7; // not divisible by 5
        let group_width = 7;
        let trits: Vec<i8> = (0..rows * cols).map(|i| ((i * 2 + 1) % 3) as i8 - 1).collect();
        let scales = vec![0.5, -0.25, 1.25, 0.75];
        let packed = pack_ternary(&trits);
        let mat = TernaryMatrix {
            packed,
            packed_lut: Vec::new(),
            scales_blocked: Vec::new(),
            scales,
            group_width,
            rows,
            cols,
        };

        let x: Vec<f32> = (0..cols).map(|c| (c as f32) * 0.4 - 1.1).collect();
        let dense = mat.dequantize_f32();
        let mut expected = vec![0.0f32; rows];
        for r in 0..rows {
            expected[r] = (0..cols).map(|c| dense[r * cols + c] * x[c]).sum();
        }

        let mut actual = vec![0.0f32; rows];
        mat.matvec(&x, &mut actual);
        for (a, e) in actual.iter().zip(expected.iter()) {
            assert!((a - e).abs() < 1e-5, "mismatch {a} vs {e}");
        }
    }

    #[test]
    fn safetensors_from_bytes_loads_ternary_int8_f32_and_vocab() {
        let t_rows = 3;
        let t_cols = 5;
        let t_trits: Vec<i8> = vec![
            1, 0, -1, 1, -1,
            -1, -1, 0, 1, 0,
            0, 1, 1, -1, 1,
        ];
        let t_packed = pack_ternary(&t_trits);
        let t_scales_bytes = f32_to_le_bytes(&[0.5, 1.0, 2.0]);

        let i8_data: Vec<u8> = vec![2i8, -3, 4, -1].into_iter().map(|v| v as u8).collect();
        let i8_scales_bytes = f32_to_le_bytes(&[0.25, 0.5]);

        let bias_bytes = f32_to_le_bytes(&[0.1, 0.2, 0.3]);
        let vocab_raw = b"\x0a\x03\x0a\x01a".to_vec();

        let spec_str = r#"{"fc.weight":["ternary",5,[3,5]],"proj.weight":["int8",2,[2,2]]}"#;
        let mut meta = HashMap::new();
        meta.insert("format".to_string(), FORMAT.to_string());
        meta.insert("spec".to_string(), spec_str.to_string());

        let tensors = vec![
            ("fc.weight", TensorView::new(Dtype::U8, vec![t_packed.len()], &t_packed).unwrap()),
            ("fc.weight_scale", TensorView::new(Dtype::F32, vec![3], &t_scales_bytes).unwrap()),
            ("proj.weight", TensorView::new(Dtype::I8, vec![2, 2], &i8_data).unwrap()),
            ("proj.weight_scale", TensorView::new(Dtype::F32, vec![2], &i8_scales_bytes).unwrap()),
            ("fc.bias", TensorView::new(Dtype::F32, vec![3], &bias_bytes).unwrap()),
            ("vocab", TensorView::new(Dtype::U8, vec![vocab_raw.len()], &vocab_raw).unwrap()),
        ];
        let raw_file = safetensors::serialize(tensors, &Some(meta)).unwrap();

        let weights = HaasWeights::from_bytes(&raw_file).unwrap();
        assert!(weights.has_tensor("fc.weight"));
        assert!(!weights.has_tensor("nonexistent"));
        assert_eq!(weights.vocab_bytes().unwrap(), vocab_raw.as_slice());
        assert_eq!(weights.get_shape("fc.weight").unwrap(), vec![t_rows, t_cols]);

        let linear = weights.get_linear("fc.weight").unwrap();
        assert!(matches!(linear, LinearWeight::Ternary(_)));
        let bias = weights.get_f32("fc.bias").unwrap();
        let x: Vec<f32> = (0..5 * t_cols).map(|i| (i as f32) * 0.1).collect();
        let y = linear.linear_batch(&x, Some(&bias), 5);
        assert_eq!(y.len(), 5 * t_rows);

        let proj_f32 = weights.get_f32("proj.weight").unwrap();
        assert_eq!(proj_f32, vec![0.5, -0.75, 2.0, -0.5]);
    }
}
