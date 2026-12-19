//! Production-grade safetensors weight loader for `StudioYebisu-ship-it/Haas-ja-v1.0-Ternary`
//! (`haas-ja-ternary.safetensors`, format `"haas-ja-redux-v1"`).
//!
//! Keeps ternary linear weights compressed in pre-repacked 2-bit T-MAC nibble-LUT format
//! (releasing redundant base-3 `packed` + `scales` buffers) and performs zero-spill SIMD
//! LUT-based GEMM / GEMV without materializing full f32 matrices.

use std::cell::RefCell;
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
    dequantize_q4_to_f32, dequantize_ternary_to_f32, q4_gemv_f32, ternary_gemv_tl1_f32, QuantKind,
    TensorSpec, FORMAT, TERNARY_LUT, TRITS_PER_BYTE,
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

/// Official Hugging Face download URL for Haas-ja-v1.5-Ternary (`haas-ja-ternary.safetensors`).
pub const HAAS_V15_TERNARY_URL: &str =
    "https://huggingface.co/StudioYebisu-ship-it/Haas-ja-v1.5-Ternary-4bit/resolve/main/output/haas-ja-ternary.safetensors";

/// Expected lowercase hex SHA-256 checksum of Haas-ja-v1.5-Ternary.
pub const HAAS_V15_TERNARY_SHA256: &str =
    "7336e3c5430803d504587f0365b16488f444116f6c6b8f087c57ceb62f0ab1c7";

/// Expected exact byte size of Haas-ja-v1.5-Ternary.
pub const HAAS_V15_TERNARY_BYTES: u64 = 176_211_094;

/// Official Hugging Face download URL for Haas-ja-v1.5-Q4 (`haas-ja-q4.safetensors`).
pub const HAAS_V15_Q4_URL: &str =
    "https://huggingface.co/StudioYebisu-ship-it/Haas-ja-v1.5-Ternary-4bit/resolve/main/output/haas-ja-q4.safetensors";

/// Expected lowercase hex SHA-256 checksum of Haas-ja-v1.5-Q4.
pub const HAAS_V15_Q4_SHA256: &str =
    "559901173f1b651fea2d6c776d3eef2b1b69a857b7a31cb7043a38c05c62443f";

/// Expected exact byte size of Haas-ja-v1.5-Q4.
pub const HAAS_V15_Q4_BYTES: u64 = 338_528_822;

/// Optional v1.5 mode tag tensor name for intended-mode conditioning.
pub const MODE_TAG_TENSOR: &str = "mode_tags.prednet_term";

/// Optional v1.5 speaker modulation linear weight tensor name.
pub const SPEAKER_MOD_WEIGHT_TENSOR: &str = "speaker_modulation.proj.0.weight";

/// Optional v1.5 speaker modulation linear bias tensor name.
pub const SPEAKER_MOD_BIAS_TENSOR: &str = "speaker_modulation.proj.0.bias";

/// Cached runtime CPU SIMD capabilities (queried once per process).
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct CpuCaps {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    avx2_fma: bool,
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    avx2: bool,
}

#[allow(dead_code)]
static CPU_CAPS: OnceLock<CpuCaps> = OnceLock::new();

#[inline]
#[allow(dead_code)]
fn cpu_caps() -> CpuCaps {
    *CPU_CAPS.get_or_init(|| CpuCaps {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        avx2_fma: std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"),
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        avx2: std::arch::is_x86_feature_detected!("avx2"),
    })
}

/// Experimental 5-bit T-MAC activation mode (`OHV_TMAC_BITS=5`, vs `OHV_TMAC_BITS=6` / default):
/// quantizes activations to `[-15, 15]` with signed `i8` zero-bias LUTs (`[-30, 30]`), enabling
/// 4-pair signed `vpaddb` accumulation (`[-120, 120]`) and direct `vpmaddubsw(ones_u8, ...)` /
/// `vaddw_s8` widening with zero bias subtraction. Default is 6-bit (`false`).
#[inline]
fn use_tmac_5bit() -> bool {
    static MODE_5BIT: OnceLock<bool> = OnceLock::new();
    *MODE_5BIT.get_or_init(|| std::env::var("OHV_TMAC_BITS").ok().as_deref() == Some("5"))
}

/// Wrapper for sharing a raw `*mut f32` output base pointer across disjoint Rayon row-block tasks.
#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);

// SAFETY: Every Rayon task using `SendMutPtr` writes exclusively to disjoint column slices
// `out[f * rows + r0 .. f * rows + r0 + block_rows]` for `f in 0..t`.
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

/// Compressed ternary 2D weight matrix with an optional pre-repacked T-MAC nibble-LUT
/// group-32 buffer (`[rows/32, cols/32, 8, 32]`, 2 bits/weight) for zero-spill AVX2 (`vpshufb`)
/// / NEON (`vqtbl1q_u8`) ternary GEMM and GEMV.
///
/// When `packed_lut` is populated via [`HaasWeights::get_linear`], the redundant base-3 `packed`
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
    /// Reusable quantized `i8` activation scratchpad for `Int8Matrix::matvec`.
    #[cfg(any(
        all(feature = "simd", target_arch = "x86_64"),
        all(feature = "simd", target_arch = "aarch64")
    ))]
    static MATVEC_I8_BUF: RefCell<Vec<i8>> = RefCell::new(Vec::new());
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
    is_5bit: bool,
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
    fn matvec_packed_lut(&self, x: &[f32], out: &mut [f32]) {
        self.matvec_packed_lut_with_mode(x, out, use_tmac_5bit());
    }

    fn matvec_packed_lut_with_mode(&self, x: &[f32], out: &mut [f32], is_5bit: bool) {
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

/// Polymorphic linear layer weight supporting compressed ternary, int8, Q4, or dense f32.
#[derive(Debug, Clone)]
pub enum LinearWeight {
    Ternary(TernaryMatrix),
    Int8(Int8Matrix),
    Q4(Q4Matrix),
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
            LinearWeight::Q4(m) => m.rows,
            LinearWeight::F32 { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            LinearWeight::Ternary(m) => m.cols,
            LinearWeight::Int8(m) => m.shape.get(1).copied().unwrap_or(0),
            LinearWeight::Q4(m) => m.cols,
            LinearWeight::F32 { cols, .. } => *cols,
        }
    }

    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        match self {
            LinearWeight::Ternary(m) => m.matvec(x, out),
            LinearWeight::Int8(m) => m.matvec(x, out),
            LinearWeight::Q4(m) => m.matvec(x, out),
            LinearWeight::F32 { data, rows, cols } => {
                assert_eq!(
                    x.len(),
                    *cols,
                    "LinearWeight::F32 matvec input length mismatch"
                );
                assert_eq!(
                    out.len(),
                    *rows,
                    "LinearWeight::F32 matvec output length mismatch"
                );
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                let use_avx2 = cpu_caps().avx2_fma;
                for (r, out_val) in out.iter_mut().enumerate() {
                    let row = &data[r * *cols..(r + 1) * *cols];
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    if use_avx2 {
                        // SAFETY: AVX2 + FMA verified via `cpu_caps()`.
                        *out_val = unsafe { dot_f32_avx2(row, x) };
                        continue;
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    {
                        // SAFETY: NEON is mandatory on aarch64.
                        *out_val = unsafe { dot_f32_neon(row, x) };
                        continue;
                    }
                    #[allow(unreachable_code)]
                    {
                        let mut acc = 0.0f32;
                        for c in 0..*cols {
                            acc += row[c] * x[c];
                        }
                        *out_val = acc;
                    }
                }
            }
        }
    }

    pub fn matmul_batch(&self, x: &[f32], t: usize, out: &mut [f32]) {
        match self {
            LinearWeight::Ternary(m) => m.matmul_batch(x, t, out),
            LinearWeight::Int8(m) => m.matmul_batch(x, t, out),
            LinearWeight::Q4(m) => m.matmul_batch(x, t, out),
            LinearWeight::F32 { rows, cols, .. } => {
                assert_eq!(
                    x.len(),
                    t * *cols,
                    "LinearWeight::F32 matmul_batch input mismatch"
                );
                assert_eq!(
                    out.len(),
                    t * *rows,
                    "LinearWeight::F32 matmul_batch output mismatch"
                );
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
        assert_eq!(
            out.len(),
            t * rows,
            "LinearWeight::linear_batch_into output length mismatch"
        );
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
            assert_eq!(
                b.len(),
                rows,
                "LinearWeight::linear_batch_into bias length mismatch"
            );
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

        let spec_json = meta.get("spec").ok_or(HaasError::MissingMetadata("spec"))?;
        let specs: HashMap<String, TensorSpec> = serde_json::from_str(spec_json)?;

        let st = SafeTensors::deserialize(bytes)?;
        let base_ptr = bytes.as_ptr() as usize;
        let mut tensors = HashMap::with_capacity(st.len());
        for (name, view) in st.iter() {
            let data = view.data();
            let start = (data.as_ptr() as usize)
                .checked_sub(base_ptr)
                .ok_or_else(|| {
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
        Self::verify_sha256_expected(path, HAAS_SAFETENSORS_SHA256)
    }

    /// Verifies that the file at `path` matches `expected_hex` (case-insensitive hex).
    pub fn verify_sha256_expected(path: &Path, expected_hex: &str) -> Result<bool, HaasError> {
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
        Ok(hex.eq_ignore_ascii_case(expected_hex))
    }

    /// Returns the total number of quantized tensors declared in `__metadata__["spec"]`.
    pub fn quantized_tensor_count(&self) -> usize {
        self.specs.len()
    }

    /// Returns the distinct [`QuantKind`] values declared in `__metadata__["spec"]`.
    pub fn spec_quant_kinds(&self) -> Vec<QuantKind> {
        let (mut has_ternary, mut has_int8, mut has_q4) = (false, false, false);
        for spec in self.specs.values() {
            match spec.kind {
                QuantKind::Ternary => has_ternary = true,
                QuantKind::Int8 => has_int8 = true,
                QuantKind::Q4 => has_q4 = true,
            }
        }
        let mut out = Vec::with_capacity(3);
        if has_ternary {
            out.push(QuantKind::Ternary);
        }
        if has_int8 {
            out.push(QuantKind::Int8);
        }
        if has_q4 {
            out.push(QuantKind::Q4);
        }
        out
    }

    /// Returns `true` if the v1.5 intended-mode tag tensor is present.
    pub fn has_mode_tags(&self) -> bool {
        self.has_tensor(MODE_TAG_TENSOR)
    }

    /// Loads the optional v1.5 intended-mode tag tensor (`[1, 640]` or `[640]`).
    pub fn mode_tag_intended(&self) -> Result<Option<Vec<f32>>, HaasError> {
        if !self.has_mode_tags() {
            return Ok(None);
        }
        let shape = self.get_shape(MODE_TAG_TENSOR)?;
        if shape != [1, 640] && shape != [640] {
            return Err(HaasError::ShapeMismatch(format!(
                "`{MODE_TAG_TENSOR}` expected shape [1, 640] or [640], got {shape:?}"
            )));
        }
        let vals = self.get_f32(MODE_TAG_TENSOR)?;
        if vals.len() != 640 {
            return Err(HaasError::ShapeMismatch(format!(
                "`{MODE_TAG_TENSOR}` expected 640 elements, got {}",
                vals.len()
            )));
        }
        Ok(Some(vals))
    }

    /// Returns `true` if both v1.5 speaker modulation weight and bias tensors are present.
    pub fn has_speaker_modulation(&self) -> bool {
        self.has_tensor(SPEAKER_MOD_WEIGHT_TENSOR) && self.has_tensor(SPEAKER_MOD_BIAS_TENSOR)
    }

    /// Loads optional v1.5 speaker modulation `(weight, bias)` tensors.
    /// Returns `Ok(None)` if neither tensor is present; errors if only one is present or shapes mismatch.
    pub fn speaker_modulation(&self) -> Result<Option<(Vec<f32>, Vec<f32>)>, HaasError> {
        let has_w = self.has_tensor(SPEAKER_MOD_WEIGHT_TENSOR);
        let has_b = self.has_tensor(SPEAKER_MOD_BIAS_TENSOR);
        match (has_w, has_b) {
            (false, false) => Ok(None),
            (true, false) => Err(HaasError::MissingTensor(
                SPEAKER_MOD_BIAS_TENSOR.to_string(),
            )),
            (false, true) => Err(HaasError::MissingTensor(
                SPEAKER_MOD_WEIGHT_TENSOR.to_string(),
            )),
            (true, true) => {
                let w_shape = self.get_shape(SPEAKER_MOD_WEIGHT_TENSOR)?;
                if w_shape != [2048, 192] {
                    return Err(HaasError::ShapeMismatch(format!(
                        "`{SPEAKER_MOD_WEIGHT_TENSOR}` expected shape [2048, 192], got {w_shape:?}"
                    )));
                }
                let b_shape = self.get_shape(SPEAKER_MOD_BIAS_TENSOR)?;
                if b_shape != [2048] {
                    return Err(HaasError::ShapeMismatch(format!(
                        "`{SPEAKER_MOD_BIAS_TENSOR}` expected shape [2048], got {b_shape:?}"
                    )));
                }
                let weight = self.get_f32(SPEAKER_MOD_WEIGHT_TENSOR)?;
                let bias = self.get_f32(SPEAKER_MOD_BIAS_TENSOR)?;
                if weight.len() != 2048 * 192 {
                    return Err(HaasError::ShapeMismatch(format!(
                        "`{SPEAKER_MOD_WEIGHT_TENSOR}` expected {} elements, got {}",
                        2048 * 192,
                        weight.len()
                    )));
                }
                if bias.len() != 2048 {
                    return Err(HaasError::ShapeMismatch(format!(
                        "`{SPEAKER_MOD_BIAS_TENSOR}` expected 2048 elements, got {}",
                        bias.len()
                    )));
                }
                Ok(Some((weight, bias)))
            }
        }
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
    /// `q4`-spec, and `ternary`-spec tensors.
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

    /// Loads a 2D linear layer weight while keeping ternary, int8, and Q4 weights compressed.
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
                    let (packed_lut, scales_blocked) = TernaryMatrix::build_packed_lut(
                        &raw[..needed],
                        &scales,
                        rows,
                        cols,
                        spec.width,
                    );
                    // Free redundant base-3 `packed` and `scales` once `packed_lut` is built.
                    let (packed, scales) = if !packed_lut.is_empty() {
                        (Vec::new(), Vec::new())
                    } else {
                        (raw[..needed].to_vec(), scales)
                    };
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
                QuantKind::Q4 => {
                    let entry = self
                        .tensors
                        .get(name)
                        .ok_or_else(|| HaasError::MissingTensor(name.to_string()))?;
                    if entry.dtype != Dtype::U8 {
                        return Err(HaasError::InvalidFormat(format!(
                            "q4 tensor `{name}` must be U8, found {:?}",
                            entry.dtype
                        )));
                    }
                    let raw = &self.backing.as_bytes()[entry.range.clone()];
                    let needed = numel.div_ceil(2);
                    if raw.len() != needed {
                        return Err(HaasError::InvalidFormat(format!(
                            "q4 tensor `{name}` has {} bytes, expected {needed}",
                            raw.len()
                        )));
                    }
                    Ok(LinearWeight::Q4(Q4Matrix {
                        packed: raw.to_vec(),
                        scales,
                        group_width: spec.width,
                        rows,
                        cols,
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

    fn read_scales(&self, name: &str, numel: usize, width: usize) -> Result<Vec<f32>, HaasError> {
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
            QuantKind::Q4 => {
                if entry.dtype != Dtype::U8 {
                    return Err(HaasError::InvalidFormat(format!(
                        "q4 tensor `{name}` must be U8, found {:?}",
                        entry.dtype
                    )));
                }
                let needed = numel.div_ceil(2);
                if raw.len() != needed {
                    return Err(HaasError::InvalidFormat(format!(
                        "q4 tensor `{name}` has {} bytes, expected {needed}",
                        raw.len()
                    )));
                }
                let mut out = vec![0.0f32; numel];
                dequantize_q4_to_f32(raw, &scales, spec.width, &mut out);
                Ok(out)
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

/// Builds group-major `[groups, t, 256]` 16-entry biased `u8` LUTs for T-MAC ternary GEMM.
/// - 6-bit mode (`is_5bit == false`): `x` quantized to `[-31, 31]`, `+64` bias (`[2, 126]`).
/// - 5-bit mode (`is_5bit == true`): `x` quantized to `[-15, 15]`, `+30` bias (`[0, 60]`),
///   enabling 4-pair `vpaddb` accumulation (`[0, 240] <= 255`) without `u8` overflow.
/// Parallelizes over groups with Rayon when `groups * t >= 256`.
fn build_lut_panel_gw32(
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
fn build_lut_frame_gw32(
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
fn gemv_32rows_scalar_lut(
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
unsafe fn gemv_32rows_avx2_lut(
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
unsafe fn gemm_32rows_avx2_lut_5bit(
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
unsafe fn gemv_32rows_avx2_lut_5bit(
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
unsafe fn gemv_32rows_neon_lut(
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
unsafe fn gemm_32rows_neon_lut_5bit(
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
unsafe fn gemv_32rows_neon_lut_5bit(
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
        a1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(wp.add(i + 8)),
            _mm256_loadu_ps(xp.add(i + 8)),
            a1,
        );
        a2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(wp.add(i + 16)),
            _mm256_loadu_ps(xp.add(i + 16)),
            a2,
        );
        a3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(wp.add(i + 24)),
            _mm256_loadu_ps(xp.add(i + 24)),
            a3,
        );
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

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon(w: &[f32], x: &[f32]) -> f32 {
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
        a0 = vfmaq_f32(a0, vld1q_f32(wp.add(i)), vld1q_f32(xp.add(i)));
        a1 = vfmaq_f32(a1, vld1q_f32(wp.add(i + 4)), vld1q_f32(xp.add(i + 4)));
        a2 = vfmaq_f32(a2, vld1q_f32(wp.add(i + 8)), vld1q_f32(xp.add(i + 8)));
        a3 = vfmaq_f32(a3, vld1q_f32(wp.add(i + 12)), vld1q_f32(xp.add(i + 12)));
        i += 16;
    }
    let mut total = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    while i < n {
        total += (*wp.add(i)) * (*xp.add(i));
        i += 1;
    }
    total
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packing::{pack_q4, pack_ternary};
    use safetensors::tensor::TensorView;

    fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    struct Lcg(u64);
    impl Lcg {
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn next_f32(&mut self) -> f32 {
            ((self.next_u32() as f32) / (u32::MAX as f32)) * 2.0 - 1.0
        }
    }

    fn scalar_lut_gemm_ref(mat: &TernaryMatrix, panel: &TernaryLutPanel) -> Vec<f32> {
        let rows = mat.rows;
        let groups = mat.cols / 32;
        let t = panel.t;
        let mut out = vec![0.0f32; t * rows];
        let row_blocks = rows / 32;
        for rb in 0..row_blocks {
            let r0 = rb * 32;
            let w_blk = &mat.packed_lut[rb * groups * 256..(rb + 1) * groups * 256];
            let s_blk = &mat.scales_blocked[rb * groups * 32..(rb + 1) * groups * 32];
            // SAFETY: `out` has length `t * rows`, `r0 + 32 <= rows`, and each `rb` writes disjoint
            // 32-element slices.
            unsafe {
                gemm_32rows_scalar_lut(
                    w_blk,
                    s_blk,
                    None,
                    groups,
                    &panel.luts,
                    &panel.scales,
                    t,
                    rows,
                    r0,
                    panel.is_5bit,
                    out.as_mut_ptr(),
                );
            }
        }
        out
    }

    fn scalar_lut_gemv_ref(mat: &TernaryMatrix, x: &[f32], is_5bit: bool) -> Vec<f32> {
        let rows = mat.rows;
        let groups = mat.cols / 32;
        let mut luts = vec![0u8; groups * 256];
        let mut x_scales = vec![0.0f32; groups];
        build_lut_frame_gw32(x, groups, &mut luts, &mut x_scales, is_5bit);
        let mut out = vec![0.0f32; rows];
        let row_blocks = rows / 32;
        for rb in 0..row_blocks {
            let r0 = rb * 32;
            let w_blk = &mat.packed_lut[rb * groups * 256..(rb + 1) * groups * 256];
            let s_blk = &mat.scales_blocked[rb * groups * 32..(rb + 1) * groups * 32];
            gemv_32rows_scalar_lut(
                w_blk,
                s_blk,
                groups,
                &luts,
                &x_scales,
                is_5bit,
                &mut out[r0..r0 + 32],
            );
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
            packed: Vec::new(),
            packed_lut,
            scales_blocked,
            scales: Vec::new(),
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
        let panel = TernaryLutPanel::from_f32_with_mode(&x, t, cols, false);
        let scalar_ref = scalar_lut_gemm_ref(&mat, &panel);
        let mut actual = vec![0.0f32; t * rows];
        mat.matmul_batch_with_panel(&panel, None, &mut actual);

        let mut max_simd_diff = 0.0f32;
        let mut max_err = 0.0f32;
        for ((&a, &s), &e) in actual.iter().zip(scalar_ref.iter()).zip(expected.iter()) {
            assert!(a.is_finite(), "non-finite output {a}");
            max_simd_diff = max_simd_diff.max((a - s).abs());
            max_err = max_err.max((a - e).abs());
        }
        assert!(
            max_simd_diff / max_l1.max(1.0) < 1e-5,
            "SIMD vs scalar LUT GEMM mismatch: max_simd_diff={max_simd_diff}, max_l1={max_l1}"
        );
        assert!(
            max_err / max_l1.max(1e-6) < 0.01,
            "LUT GEMM L1-normalized error too high: max_err={max_err}, max_l1={max_l1}"
        );
    }

    #[test]
    fn ternary_lut_gemm_parity_multi_t() {
        let mut rng = Lcg(0xDEAD_BEEF_1234_5678);
        let rows = 64;
        let cols = 128;
        let group_width = 32;
        let trits: Vec<i8> = (0..rows * cols)
            .map(|_| (rng.next_u32() % 3) as i8 - 1)
            .collect();
        let scales: Vec<f32> = (0..rows * (cols / group_width))
            .map(|_| 0.1 + rng.next_f32().abs() * 1.5)
            .collect();
        let packed = pack_ternary(&trits);
        let (packed_lut, scales_blocked) =
            TernaryMatrix::build_packed_lut(&packed, &scales, rows, cols, group_width);

        // Verify dequantize_f32 matches dense reference even after freeing `packed` and `scales`.
        let mat = TernaryMatrix {
            packed: Vec::new(),
            packed_lut,
            scales_blocked,
            scales: Vec::new(),
            group_width,
            rows,
            cols,
        };
        let dense = mat.dequantize_f32();
        assert_eq!(dense.len(), rows * cols);

        for &t in &[1usize, 3, 7, 93] {
            let x: Vec<f32> = (0..t * cols).map(|_| rng.next_f32() * 3.0).collect();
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
            let panel = TernaryLutPanel::from_f32_with_mode(&x, t, cols, false);
            let scalar_ref = scalar_lut_gemm_ref(&mat, &panel);
            let mut actual = vec![0.0f32; t * rows];
            mat.matmul_batch_with_panel(&panel, None, &mut actual);

            let mut max_simd_diff = 0.0f32;
            let mut max_err = 0.0f32;
            for ((&a, &s), &e) in actual.iter().zip(scalar_ref.iter()).zip(expected.iter()) {
                assert!(a.is_finite(), "non-finite output for t={t}: {a}");
                max_simd_diff = max_simd_diff.max((a - s).abs());
                max_err = max_err.max((a - e).abs());
            }
            assert!(
                max_simd_diff / max_l1.max(1.0) < 1e-5,
                "SIMD vs scalar ternary matmul_batch mismatch for t={t}: max_simd_diff={max_simd_diff}"
            );
            let rel = max_err / max_l1.max(1e-6);
            assert!(
                rel < 0.01,
                "ternary matmul_batch parity failed for t={t}: rel={rel} (max_err={max_err}, max_l1={max_l1})"
            );
        }
    }

    #[test]
    fn ternary_lut_gemm_5bit_parity() {
        let mut rng = Lcg(0x5555_AAAA_1357_2468);
        let rows = 64;
        let cols = 128;
        let group_width = 32;
        let trits: Vec<i8> = (0..rows * cols)
            .map(|_| (rng.next_u32() % 3) as i8 - 1)
            .collect();
        let scales: Vec<f32> = (0..rows * (cols / group_width))
            .map(|_| 0.1 + rng.next_f32().abs() * 1.5)
            .collect();
        let packed = pack_ternary(&trits);
        let (packed_lut, scales_blocked) =
            TernaryMatrix::build_packed_lut(&packed, &scales, rows, cols, group_width);
        let mat = TernaryMatrix {
            packed: Vec::new(),
            packed_lut,
            scales_blocked,
            scales: Vec::new(),
            group_width,
            rows,
            cols,
        };
        let dense = mat.dequantize_f32();

        // 1. Batched 5-bit GEMM (`t = 1, 3, 7, 93`): exact SIMD-vs-scalar + quantized-vs-FP32.
        for &t in &[1usize, 3, 7, 93] {
            let x: Vec<f32> = (0..t * cols).map(|_| rng.next_f32() * 3.0).collect();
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
            let panel = TernaryLutPanel::from_f32_with_mode(&x, t, cols, true);
            let scalar_ref = scalar_lut_gemm_ref(&mat, &panel);
            let mut actual = vec![0.0f32; t * rows];
            mat.matmul_batch_with_panel(&panel, None, &mut actual);

            let mut max_simd_diff = 0.0f32;
            let mut max_err = 0.0f32;
            for ((&a, &s), &e) in actual.iter().zip(scalar_ref.iter()).zip(expected.iter()) {
                assert!(a.is_finite(), "non-finite 5-bit output for t={t}: {a}");
                max_simd_diff = max_simd_diff.max((a - s).abs());
                max_err = max_err.max((a - e).abs());
            }
            assert!(
                max_simd_diff / max_l1.max(1.0) < 1e-5,
                "SIMD vs scalar 5-bit GEMM mismatch for t={t}: max_simd_diff={max_simd_diff}"
            );
            let rel = max_err / max_l1.max(1e-6);
            assert!(
                rel < 0.025,
                "5-bit ternary matmul_batch parity failed for t={t}: rel={rel}"
            );
        }

        // 2. Single-frame 5-bit GEMV: exact SIMD-vs-scalar + quantized-vs-FP32.
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32() * 2.5).collect();
        let mut expected = vec![0.0f32; rows];
        let mut max_l1 = 0.0f32;
        for r in 0..rows {
            let mut sum = 0.0f32;
            let mut l1 = 0.0f32;
            for c in 0..cols {
                let prod = dense[r * cols + c] * x[c];
                sum += prod;
                l1 += prod.abs();
            }
            expected[r] = sum;
            max_l1 = max_l1.max(l1);
        }
        let scalar_ref = scalar_lut_gemv_ref(&mat, &x, true);
        let mut actual = vec![0.0f32; rows];
        mat.matvec_packed_lut_with_mode(&x, &mut actual, true);
        let mut max_simd_diff = 0.0f32;
        let mut max_err = 0.0f32;
        for ((&a, &s), &e) in actual.iter().zip(scalar_ref.iter()).zip(expected.iter()) {
            assert!(a.is_finite(), "non-finite 5-bit matvec output: {a}");
            max_simd_diff = max_simd_diff.max((a - s).abs());
            max_err = max_err.max((a - e).abs());
        }
        assert!(
            max_simd_diff / max_l1.max(1.0) < 1e-5,
            "SIMD vs scalar 5-bit GEMV mismatch: max_simd_diff={max_simd_diff}"
        );
        let rel = max_err / max_l1.max(1e-6);
        assert!(rel < 0.025, "5-bit ternary matvec parity failed: rel={rel}");
    }

    #[test]
    fn ternary_matvec_packed_lut_parity() {
        let mut rng = Lcg(0xCAFE_BABE_8765_4321);
        for &(rows, cols) in &[(64usize, 128usize), (1024usize, 256usize)] {
            let group_width = 32;
            let trits: Vec<i8> = (0..rows * cols)
                .map(|_| (rng.next_u32() % 3) as i8 - 1)
                .collect();
            let scales: Vec<f32> = (0..rows * (cols / group_width))
                .map(|_| 0.1 + rng.next_f32().abs() * 1.2)
                .collect();
            let packed = pack_ternary(&trits);
            let (packed_lut, scales_blocked) =
                TernaryMatrix::build_packed_lut(&packed, &scales, rows, cols, group_width);
            let mat = TernaryMatrix {
                packed: Vec::new(),
                packed_lut,
                scales_blocked,
                scales: Vec::new(),
                group_width,
                rows,
                cols,
            };
            let dense = mat.dequantize_f32();
            let x: Vec<f32> = (0..cols).map(|_| rng.next_f32() * 2.5).collect();
            let mut expected = vec![0.0f32; rows];
            let mut max_l1 = 0.0f32;
            for r in 0..rows {
                let mut sum = 0.0f32;
                let mut l1 = 0.0f32;
                for c in 0..cols {
                    let prod = dense[r * cols + c] * x[c];
                    sum += prod;
                    l1 += prod.abs();
                }
                expected[r] = sum;
                max_l1 = max_l1.max(l1);
            }
            let scalar_ref = scalar_lut_gemv_ref(&mat, &x, false);
            let mut actual = vec![0.0f32; rows];
            mat.matvec_packed_lut_with_mode(&x, &mut actual, false);
            let mut max_simd_diff = 0.0f32;
            let mut max_err = 0.0f32;
            for ((&a, &s), &e) in actual.iter().zip(scalar_ref.iter()).zip(expected.iter()) {
                assert!(a.is_finite(), "non-finite matvec output: {a}");
                max_simd_diff = max_simd_diff.max((a - s).abs());
                max_err = max_err.max((a - e).abs());
            }
            assert!(
                max_simd_diff / max_l1.max(1.0) < 1e-5,
                "SIMD vs scalar ternary matvec mismatch ({rows}x{cols}): max_simd_diff={max_simd_diff}"
            );
            let rel = max_err / max_l1.max(1e-6);
            assert!(
                rel < 0.01,
                "ternary matvec parity failed ({rows}x{cols}): rel={rel}"
            );
        }
    }

    #[test]
    fn int8_matmul_batch_and_matvec_parity() {
        let mut rng = Lcg(0x1357_9BDF_2468_ACE0);

        // 1. Batched Int8 GEMM with non-multiple-of-4/8 row count (`rows = 67`) and multi-t.
        let rows = 67;
        let cols = 128;
        let data: Vec<i8> = (0..rows * cols)
            .map(|_| ((rng.next_u32() % 255) as i32 - 127) as i8)
            .collect();
        let scales: Vec<f32> = (0..rows)
            .map(|_| 0.01 + rng.next_f32().abs() * 0.1)
            .collect();
        let mat = Int8Matrix {
            data,
            scales,
            group_width: cols,
            shape: vec![rows, cols],
        };
        let dense = mat.dequantize_f32();

        for &t in &[1usize, 3, 4, 7, 19] {
            let x: Vec<f32> = (0..t * cols).map(|_| rng.next_f32() * 2.0).collect();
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
                assert!(a.is_finite(), "non-finite int8 matmul_batch output: {a}");
                max_err = max_err.max((a - e).abs());
            }
            let rel = max_err / max_l1.max(1e-6);
            assert!(
                rel < 0.002,
                "int8 matmul_batch parity failed for t={t}: rel={rel}"
            );
        }

        // 2. Int8 matvec hitting both Rayon 128-row chunks (`rows = 602, cols = 256`) and tail rows.
        let mv_rows = 602;
        let mv_cols = 256;
        let mv_data: Vec<i8> = (0..mv_rows * mv_cols)
            .map(|_| ((rng.next_u32() % 255) as i32 - 127) as i8)
            .collect();
        let mv_scales: Vec<f32> = (0..mv_rows)
            .map(|_| 0.01 + rng.next_f32().abs() * 0.1)
            .collect();
        let mv_mat = Int8Matrix {
            data: mv_data,
            scales: mv_scales,
            group_width: mv_cols,
            shape: vec![mv_rows, mv_cols],
        };
        let mv_dense = mv_mat.dequantize_f32();
        let x: Vec<f32> = (0..mv_cols).map(|_| rng.next_f32() * 2.0).collect();
        let mut expected = vec![0.0f32; mv_rows];
        let mut max_l1 = 0.0f32;
        for r in 0..mv_rows {
            let mut sum = 0.0f32;
            let mut l1 = 0.0f32;
            for c in 0..mv_cols {
                let prod = mv_dense[r * mv_cols + c] * x[c];
                sum += prod;
                l1 += prod.abs();
            }
            expected[r] = sum;
            max_l1 = max_l1.max(l1);
        }
        let mut actual = vec![0.0f32; mv_rows];
        mv_mat.matvec(&x, &mut actual);
        let mut max_err = 0.0f32;
        for (&a, &e) in actual.iter().zip(expected.iter()) {
            assert!(a.is_finite(), "non-finite int8 matvec output: {a}");
            max_err = max_err.max((a - e).abs());
        }
        let rel = max_err / max_l1.max(1e-6);
        assert!(rel < 0.002, "int8 matvec parity failed: rel={rel}");
    }

    #[test]
    fn ternary_matvec_non_multiple_of_5_matches_dequant() {
        let rows = 4;
        let cols = 7; // not divisible by 5
        let group_width = 7;
        let trits: Vec<i8> = (0..rows * cols)
            .map(|i| ((i * 2 + 1) % 3) as i8 - 1)
            .collect();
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
        let t_trits: Vec<i8> = vec![1, 0, -1, 1, -1, -1, -1, 0, 1, 0, 0, 1, 1, -1, 1];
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
            (
                "fc.weight",
                TensorView::new(Dtype::U8, vec![t_packed.len()], &t_packed).unwrap(),
            ),
            (
                "fc.weight_scale",
                TensorView::new(Dtype::F32, vec![3], &t_scales_bytes).unwrap(),
            ),
            (
                "proj.weight",
                TensorView::new(Dtype::I8, vec![2, 2], &i8_data).unwrap(),
            ),
            (
                "proj.weight_scale",
                TensorView::new(Dtype::F32, vec![2], &i8_scales_bytes).unwrap(),
            ),
            (
                "fc.bias",
                TensorView::new(Dtype::F32, vec![3], &bias_bytes).unwrap(),
            ),
            (
                "vocab",
                TensorView::new(Dtype::U8, vec![vocab_raw.len()], &vocab_raw).unwrap(),
            ),
        ];
        let raw_file = safetensors::serialize(tensors, &Some(meta)).unwrap();

        let weights = HaasWeights::from_bytes(&raw_file).unwrap();
        assert!(weights.has_tensor("fc.weight"));
        assert!(!weights.has_tensor("nonexistent"));
        assert_eq!(weights.vocab_bytes().unwrap(), vocab_raw.as_slice());
        assert_eq!(
            weights.get_shape("fc.weight").unwrap(),
            vec![t_rows, t_cols]
        );

        let linear = weights.get_linear("fc.weight").unwrap();
        assert!(matches!(linear, LinearWeight::Ternary(_)));
        let bias = weights.get_f32("fc.bias").unwrap();
        let x: Vec<f32> = (0..5 * t_cols).map(|i| (i as f32) * 0.1).collect();
        let y = linear.linear_batch(&x, Some(&bias), 5);
        assert_eq!(y.len(), 5 * t_rows);

        let proj_f32 = weights.get_f32("proj.weight").unwrap();
        assert_eq!(proj_f32, vec![0.5, -0.75, 2.0, -0.5]);
        assert_eq!(
            weights.spec_quant_kinds(),
            vec![QuantKind::Ternary, QuantKind::Int8]
        );
        assert!(!weights.has_mode_tags());
        assert!(weights.mode_tag_intended().unwrap().is_none());
        assert!(!weights.has_speaker_modulation());
        assert!(weights.speaker_modulation().unwrap().is_none());
    }

    #[test]
    fn q4_matrix_matvec_and_matmul_batch_match_dequant() {
        let mut rng = Lcg(0x9E37_79B9_7F4A_7C15);

        // Aligned group-64 across multiple `t` values (1, 3, 4, 7, 13) and non-multiple-of-8 rows.
        let (rows, cols, gw) = (19usize, 128usize, 64usize);
        let vals: Vec<i8> = (0..rows * cols)
            .map(|_| ((rng.next_u32() % 16) as i8) - 8)
            .collect();
        let scales: Vec<f32> = (0..rows * (cols / gw))
            .map(|_| 0.02 + rng.next_f32().abs() * 0.2)
            .collect();
        let packed = pack_q4(&vals);
        let mat = Q4Matrix {
            packed,
            scales,
            group_width: gw,
            rows,
            cols,
        };
        let dense = mat.dequantize_f32();
        let lw = LinearWeight::Q4(mat);
        assert!(!lw.supports_lut_panel());
        assert_eq!(lw.rows(), rows);
        assert_eq!(lw.cols(), cols);

        for &t in &[1usize, 3, 4, 7, 13] {
            let x: Vec<f32> = (0..t * cols).map(|_| rng.next_f32() * 2.0).collect();
            let mut actual = vec![0.0f32; t * rows];
            lw.matmul_batch(&x, t, &mut actual);
            for f in 0..t {
                for r in 0..rows {
                    let expected: f32 = (0..cols)
                        .map(|c| dense[r * cols + c] * x[f * cols + c])
                        .sum();
                    let got = actual[f * rows + r];
                    assert!(
                        (got - expected).abs() < 1e-3,
                        "Q4 matmul_batch mismatch t={t} f={f} r={r}: {got} vs {expected}"
                    );
                }
            }
        }

        // Unaligned odd cols & odd width.
        let (u_rows, u_cols, u_gw) = (5usize, 7usize, 3usize);
        let u_total = u_rows * u_cols;
        let u_vals: Vec<i8> = (0..u_total)
            .map(|_| ((rng.next_u32() % 16) as i8) - 8)
            .collect();
        let u_scales: Vec<f32> = (0..u_total.div_ceil(u_gw))
            .map(|_| 0.05 + rng.next_f32().abs() * 0.2)
            .collect();
        let u_mat = Q4Matrix {
            packed: pack_q4(&u_vals),
            scales: u_scales,
            group_width: u_gw,
            rows: u_rows,
            cols: u_cols,
        };
        let u_dense = u_mat.dequantize_f32();
        let u_x: Vec<f32> = (0..5 * u_cols).map(|_| rng.next_f32() * 1.5).collect();
        let mut u_out = vec![0.0f32; 5 * u_rows];
        u_mat.matmul_batch(&u_x, 5, &mut u_out);
        for f in 0..5 {
            for r in 0..u_rows {
                let expected: f32 = (0..u_cols)
                    .map(|c| u_dense[r * u_cols + c] * u_x[f * u_cols + c])
                    .sum();
                let got = u_out[f * u_rows + r];
                assert!(
                    (got - expected).abs() < 1e-4,
                    "unaligned Q4 matmul_batch f={f} r={r}: {got} vs {expected}"
                );
            }
        }

        // Large aligned matrix exercising Rayon 64-row matvec chunking (with partial last chunk).
        let (l_rows, l_cols, l_gw) = (2100usize, 128usize, 64usize);
        let l_vals: Vec<i8> = (0..l_rows * l_cols)
            .map(|i| (((i * 11 + 5) % 16) as i8) - 8)
            .collect();
        let l_scales: Vec<f32> = (0..l_rows * (l_cols / l_gw))
            .map(|g| 0.01 + ((g % 9) as f32) * 0.01)
            .collect();
        let l_mat = Q4Matrix {
            packed: pack_q4(&l_vals),
            scales: l_scales,
            group_width: l_gw,
            rows: l_rows,
            cols: l_cols,
        };
        let l_x: Vec<f32> = (0..l_cols).map(|i| ((i as f32) * 0.09).cos()).collect();
        let mut l_out = vec![0.0f32; l_rows];
        l_mat.matvec(&l_x, &mut l_out);
        let l_dense = l_mat.dequantize_f32();
        for &r in &[0usize, 63, 64, 127, 2099] {
            let expected: f32 = (0..l_cols).map(|c| l_dense[r * l_cols + c] * l_x[c]).sum();
            assert!(
                (l_out[r] - expected).abs() < 1e-3,
                "large Q4 matvec r={r}: {} vs {expected}",
                l_out[r]
            );
        }
    }

    #[test]
    fn safetensors_loads_q4_and_validates_dtype_and_len() {
        let (rows, cols, gw) = (4usize, 64usize, 64usize);
        let vals: Vec<i8> = (0..rows * cols)
            .map(|i| (((i * 3 + 1) % 16) as i8) - 8)
            .collect();
        let packed = pack_q4(&vals);
        let scales = vec![0.125f32, 0.25, 0.5, 1.0];
        let scales_bytes = f32_to_le_bytes(&scales);
        let bias = vec![0.5f32, -0.5, 1.0, -1.0];
        let bias_bytes = f32_to_le_bytes(&bias);

        let spec_str = r#"{"q4.weight":["q4",64,[4,64]]}"#;
        let mut meta = HashMap::new();
        meta.insert("format".to_string(), FORMAT.to_string());
        meta.insert("spec".to_string(), spec_str.to_string());

        let tensors = vec![
            (
                "q4.weight",
                TensorView::new(Dtype::U8, vec![packed.len()], &packed).unwrap(),
            ),
            (
                "q4.weight_scale",
                TensorView::new(Dtype::F32, vec![4], &scales_bytes).unwrap(),
            ),
            (
                "q4.bias",
                TensorView::new(Dtype::F32, vec![4], &bias_bytes).unwrap(),
            ),
        ];
        let raw_file = safetensors::serialize(tensors, &Some(meta.clone())).unwrap();
        let weights = HaasWeights::from_bytes(&raw_file).unwrap();
        assert_eq!(weights.spec_quant_kinds(), vec![QuantKind::Q4]);

        let lw = weights.get_linear("q4.weight").unwrap();
        assert!(matches!(lw, LinearWeight::Q4(_)));
        assert!(!lw.supports_lut_panel());
        let expected_dense: Vec<f32> = vals
            .iter()
            .enumerate()
            .map(|(i, &v)| (v as f32) * scales[i / gw])
            .collect();
        assert_eq!(weights.get_f32("q4.weight").unwrap(), expected_dense);

        let x: Vec<f32> = (0..2 * cols).map(|i| (i as f32) * 0.02 - 0.5).collect();
        let y = lw.linear_batch(&x, Some(&bias), 2);
        for f in 0..2 {
            for r in 0..rows {
                let expected: f32 = bias[r]
                    + (0..cols)
                        .map(|c| expected_dense[r * cols + c] * x[f * cols + c])
                        .sum::<f32>();
                assert!((y[f * rows + r] - expected).abs() < 1e-4);
            }
        }

        // Wrong dtype (I8 instead of U8) must error in both get_linear and get_f32.
        let bad_dtype = safetensors::serialize(
            vec![
                (
                    "q4.weight",
                    TensorView::new(Dtype::I8, vec![packed.len()], &packed).unwrap(),
                ),
                (
                    "q4.weight_scale",
                    TensorView::new(Dtype::F32, vec![4], &scales_bytes).unwrap(),
                ),
            ],
            &Some(meta.clone()),
        )
        .unwrap();
        let bad_dw = HaasWeights::from_bytes(&bad_dtype).unwrap();
        assert!(bad_dw.get_linear("q4.weight").is_err());
        assert!(bad_dw.get_f32("q4.weight").is_err());

        // Wrong byte length (short by 1 byte) must error in both get_linear and get_f32.
        let short_packed = &packed[..packed.len() - 1];
        let bad_len = safetensors::serialize(
            vec![
                (
                    "q4.weight",
                    TensorView::new(Dtype::U8, vec![short_packed.len()], short_packed).unwrap(),
                ),
                (
                    "q4.weight_scale",
                    TensorView::new(Dtype::F32, vec![4], &scales_bytes).unwrap(),
                ),
            ],
            &Some(meta),
        )
        .unwrap();
        let bad_lw = HaasWeights::from_bytes(&bad_len).unwrap();
        assert!(bad_lw.get_linear("q4.weight").is_err());
        assert!(bad_lw.get_f32("q4.weight").is_err());
    }

    #[test]
    fn v15_mode_tags_and_speaker_modulation_loading_and_validation() {
        let mut meta = HashMap::new();
        meta.insert("format".to_string(), FORMAT.to_string());
        meta.insert("spec".to_string(), "{}".to_string());

        let mode_vals: Vec<f32> = (0..640).map(|i| (i as f32) * 0.001).collect();
        let mode_bytes = f32_to_le_bytes(&mode_vals);
        let spk_w: Vec<f32> = (0..2048 * 192).map(|i| ((i % 13) as f32) * 0.01).collect();
        let spk_w_bytes = f32_to_le_bytes(&spk_w);
        let spk_b: Vec<f32> = (0..2048).map(|i| (i as f32) * -0.001).collect();
        let spk_b_bytes = f32_to_le_bytes(&spk_b);

        // 1. Valid [1, 640] mode tag + valid speaker modulation [2048, 192] & [2048].
        let valid_st = safetensors::serialize(
            vec![
                (
                    MODE_TAG_TENSOR,
                    TensorView::new(Dtype::F32, vec![1, 640], &mode_bytes).unwrap(),
                ),
                (
                    SPEAKER_MOD_WEIGHT_TENSOR,
                    TensorView::new(Dtype::F32, vec![2048, 192], &spk_w_bytes).unwrap(),
                ),
                (
                    SPEAKER_MOD_BIAS_TENSOR,
                    TensorView::new(Dtype::F32, vec![2048], &spk_b_bytes).unwrap(),
                ),
            ],
            &Some(meta.clone()),
        )
        .unwrap();
        let w = HaasWeights::from_bytes(&valid_st).unwrap();
        assert!(w.has_mode_tags());
        assert_eq!(w.mode_tag_intended().unwrap().unwrap(), mode_vals);
        assert!(w.has_speaker_modulation());
        let (got_w, got_b) = w.speaker_modulation().unwrap().unwrap();
        assert_eq!(got_w, spk_w);
        assert_eq!(got_b, spk_b);

        // 2. Valid 1D [640] mode tag.
        let mode_1d_st = safetensors::serialize(
            vec![(
                MODE_TAG_TENSOR,
                TensorView::new(Dtype::F32, vec![640], &mode_bytes).unwrap(),
            )],
            &Some(meta.clone()),
        )
        .unwrap();
        let w1d = HaasWeights::from_bytes(&mode_1d_st).unwrap();
        assert_eq!(w1d.mode_tag_intended().unwrap().unwrap(), mode_vals);

        // 3. Invalid mode tag shape.
        let bad_mode_bytes = f32_to_le_bytes(&[0.0f32; 2 * 640]);
        let bad_mode_st = safetensors::serialize(
            vec![(
                MODE_TAG_TENSOR,
                TensorView::new(Dtype::F32, vec![2, 640], &bad_mode_bytes).unwrap(),
            )],
            &Some(meta.clone()),
        )
        .unwrap();
        assert!(matches!(
            HaasWeights::from_bytes(&bad_mode_st)
                .unwrap()
                .mode_tag_intended(),
            Err(HaasError::ShapeMismatch(_))
        ));

        // 4. Only weight present (missing bias) -> error.
        let only_w_st = safetensors::serialize(
            vec![(
                SPEAKER_MOD_WEIGHT_TENSOR,
                TensorView::new(Dtype::F32, vec![2048, 192], &spk_w_bytes).unwrap(),
            )],
            &Some(meta.clone()),
        )
        .unwrap();
        let ow = HaasWeights::from_bytes(&only_w_st).unwrap();
        assert!(!ow.has_speaker_modulation());
        assert!(matches!(
            ow.speaker_modulation(),
            Err(HaasError::MissingTensor(_))
        ));

        // 5. Only bias present (missing weight) -> error.
        let only_b_st = safetensors::serialize(
            vec![(
                SPEAKER_MOD_BIAS_TENSOR,
                TensorView::new(Dtype::F32, vec![2048], &spk_b_bytes).unwrap(),
            )],
            &Some(meta.clone()),
        )
        .unwrap();
        let ob = HaasWeights::from_bytes(&only_b_st).unwrap();
        assert!(!ob.has_speaker_modulation());
        assert!(matches!(
            ob.speaker_modulation(),
            Err(HaasError::MissingTensor(_))
        ));

        // 6. Bad speaker modulation shapes -> ShapeMismatch.
        let bad_w_bytes = f32_to_le_bytes(&[0.0f32; 64]);
        let bad_spk_st = safetensors::serialize(
            vec![
                (
                    SPEAKER_MOD_WEIGHT_TENSOR,
                    TensorView::new(Dtype::F32, vec![8, 8], &bad_w_bytes).unwrap(),
                ),
                (
                    SPEAKER_MOD_BIAS_TENSOR,
                    TensorView::new(Dtype::F32, vec![2048], &spk_b_bytes).unwrap(),
                ),
            ],
            &Some(meta.clone()),
        )
        .unwrap();
        assert!(matches!(
            HaasWeights::from_bytes(&bad_spk_st)
                .unwrap()
                .speaker_modulation(),
            Err(HaasError::ShapeMismatch(_))
        ));

        let bad_b_bytes = f32_to_le_bytes(&[0.0f32; 1024]);
        let bad_spkb_st = safetensors::serialize(
            vec![
                (
                    SPEAKER_MOD_WEIGHT_TENSOR,
                    TensorView::new(Dtype::F32, vec![2048, 192], &spk_w_bytes).unwrap(),
                ),
                (
                    SPEAKER_MOD_BIAS_TENSOR,
                    TensorView::new(Dtype::F32, vec![1024], &bad_b_bytes).unwrap(),
                ),
            ],
            &Some(meta),
        )
        .unwrap();
        assert!(matches!(
            HaasWeights::from_bytes(&bad_spkb_st)
                .unwrap()
                .speaker_modulation(),
            Err(HaasError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn verify_sha256_expected_checks_digest() {
        let path =
            std::env::temp_dir().join(format!("ohv_haas_sha256_test_{}.bin", std::process::id()));
        std::fs::write(&path, b"abc").unwrap();
        let expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert!(HaasWeights::verify_sha256_expected(&path, expected).unwrap());
        assert!(
            HaasWeights::verify_sha256_expected(&path, &expected.to_ascii_uppercase()).unwrap()
        );
        assert!(!HaasWeights::verify_sha256_expected(&path, HAAS_V15_Q4_SHA256).unwrap());
        let _ = std::fs::remove_file(&path);
    }
}
