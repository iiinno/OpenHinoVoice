//! Production-grade safetensors weight loader for `StudioYebisu-ship-it/Haas-ja-v1.0-Ternary`
//! (`haas-ja-ternary.safetensors`, format `"haas-ja-redux-v1"`).
//!
//! Keeps ternary linear weights compressed in pre-repacked 2-bit T-MAC nibble-LUT format
//! (releasing redundant base-3 `packed` + `scales` buffers) and performs zero-spill SIMD
//! LUT-based GEMM / GEMV without materializing full f32 matrices.

mod int8;
mod loader;
mod q4;
mod ternary;
mod ternary_kernels;
#[cfg(test)]
mod tests;

pub use int8::Int8Matrix;
pub use loader::HaasWeights;
pub use q4::Q4Matrix;
pub use ternary::{TernaryLutPanel, TernaryMatrix};

use std::sync::OnceLock;

use rayon::prelude::*;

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
