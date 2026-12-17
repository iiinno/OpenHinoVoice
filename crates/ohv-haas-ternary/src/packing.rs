//! Exact base-3 ternary / int8 unpacking and fused SIMD TL1 LUT-GEMV kernels
//! matching `StudioYebisu-ship-it/Haas-ja-v1.0-Ternary/packing.py`.

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use std::sync::OnceLock;

use serde::Deserialize;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
fn has_avx2_fma() -> bool {
    static CAPS: OnceLock<bool> = OnceLock::new();
    *CAPS.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    })
}

/// Exact safetensors `__metadata__["format"]` magic string from `packing.py`.
pub const FORMAT: &str = "haas-ja-redux-v1";

/// Base-3 packing density: 5 trits per byte (3^5 = 243 <= 256).
pub const TRITS_PER_BYTE: usize = 5;

/// Compile-time 256x5 LUT: `((b / [1, 3, 9, 27, 81]) % 3) - 1`.
pub const TERNARY_LUT: [[i8; 5]; 256] = build_ternary_lut();

const fn build_ternary_lut() -> [[i8; 5]; 256] {
    let mut lut = [[0i8; 5]; 256];
    let divs: [usize; 5] = [1, 3, 9, 27, 81];
    let mut b = 0usize;
    while b < 256 {
        let mut k = 0usize;
        while k < 5 {
            lut[b][k] = (((b / divs[k]) % 3) as i8) - 1;
            k += 1;
        }
        b += 1;
    }
    lut
}

const SPLIT_LUT_IDX: [(u8, u8); 256] = build_split_idx();

const fn build_split_idx() -> [(u8, u8); 256] {
    let mut tbl = [(0u8, 0u8); 256];
    let mut b = 0usize;
    while b < 256 {
        tbl[b] = ((b % 27) as u8, (b / 27) as u8);
        b += 1;
    }
    tbl
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuantKind {
    Ternary,
    Int8,
}

/// Parsed entry from `__metadata__["spec"][key]`: `[kind, width, shape]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub kind: QuantKind,
    pub width: usize,
    pub shape: Vec<usize>,
}

impl<'de> Deserialize<'de> for TensorSpec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let (kind, width, shape): (QuantKind, usize, Vec<usize>) =
            Deserialize::deserialize(deserializer)?;
        Ok(Self { kind, width, shape })
    }
}

impl TensorSpec {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Packs `{-1, 0, +1}` trits into base-3 bytes.
pub fn pack_ternary(trits: &[i8]) -> Vec<u8> {
    let n_bytes = trits.len().div_ceil(TRITS_PER_BYTE);
    let mut out = Vec::with_capacity(n_bytes);
    let pows: [u8; 5] = [1, 3, 9, 27, 81];
    for chunk in trits.chunks(TRITS_PER_BYTE) {
        let mut byte = 0u8;
        for (k, &t) in chunk.iter().enumerate() {
            debug_assert!((-1..=1).contains(&t));
            byte += ((t + 1) as u8) * pows[k];
        }
        for &p in &pows[chunk.len()..] {
            byte += p;
        }
        out.push(byte);
    }
    out
}

/// Unpacks base-3 ternary bytes into `out`.
pub fn unpack_ternary(packed: &[u8], out: &mut [i8]) {
    let full_bytes = out.len() / TRITS_PER_BYTE;
    let rem = out.len() % TRITS_PER_BYTE;
    for (i, &byte) in packed[..full_bytes].iter().enumerate() {
        let base = i * TRITS_PER_BYTE;
        out[base..base + TRITS_PER_BYTE].copy_from_slice(&TERNARY_LUT[byte as usize]);
    }
    if rem > 0 {
        let trits = &TERNARY_LUT[packed[full_bytes] as usize];
        let base = full_bytes * TRITS_PER_BYTE;
        out[base..base + rem].copy_from_slice(&trits[..rem]);
    }
}

/// Dequantizes a ternary-packed tensor into `out` matching `packing.py::unpack`.
pub fn dequantize_ternary_to_f32(packed: &[u8], scales: &[f32], width: usize, out: &mut [f32]) {
    let total = scales.len() * width;
    assert_eq!(out.len(), total);
    let mut idx = 0usize;
    let mut byte_idx = 0usize;
    let mut trit_in_byte = 0usize;

    for &scale in scales {
        let end = idx + width;
        while idx < end {
            let trits = &TERNARY_LUT[packed[byte_idx] as usize];
            if trit_in_byte == 0 && idx + TRITS_PER_BYTE <= end {
                for k in 0..TRITS_PER_BYTE {
                    out[idx + k] = (trits[k] as f32) * scale;
                }
                idx += TRITS_PER_BYTE;
                byte_idx += 1;
            } else {
                out[idx] = (trits[trit_in_byte] as f32) * scale;
                idx += 1;
                trit_in_byte += 1;
                if trit_in_byte == TRITS_PER_BYTE {
                    trit_in_byte = 0;
                    byte_idx += 1;
                }
            }
        }
    }
}

/// Dequantizes an `int8`-packed tensor into `out`.
pub fn dequantize_int8_to_f32(packed: &[i8], scales: &[f32], width: usize, out: &mut [f32]) {
    assert_eq!(out.len(), scales.len() * width);
    assert_eq!(packed.len(), out.len());
    for (g, &scale) in scales.iter().enumerate() {
        let base = g * width;
        for j in 0..width {
            out[base + j] = (packed[base + j] as f32) * scale;
        }
    }
}

/// Computes `y = W * x` directly from compressed base-3 ternary bytes.
pub fn ternary_gemv_f32(
    packed: &[u8],
    scales: &[f32],
    width: usize,
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) {
    assert_eq!(x.len(), cols);
    assert_eq!(y.len(), rows);
    assert_eq!(scales.len() * width, rows * cols);

    if cols % TRITS_PER_BYTE == 0 && cols % width == 0 && width % TRITS_PER_BYTE == 0 {
        ternary_gemv_tl1_f32(packed, scales, width, rows, cols, x, y);
        return;
    }

    let mut elem_idx = 0usize;
    for (r, out_val) in y.iter_mut().enumerate() {
        let row_start = r * cols;
        let mut acc = 0.0f32;
        let mut c = 0usize;
        while c < cols {
            let global = row_start + c;
            let scale = scales[global / width];
            let step = (width - (global % width)).min(cols - c);
            let mut group_dot = 0.0f32;
            for k in 0..step {
                let gidx = elem_idx + k;
                let trit = TERNARY_LUT[packed[gidx / TRITS_PER_BYTE] as usize][gidx % TRITS_PER_BYTE];
                match trit {
                    1 => group_dot += x[c + k],
                    -1 => group_dot -= x[c + k],
                    _ => {}
                }
            }
            acc += group_dot * scale;
            elem_idx += step;
            c += step;
        }
        *out_val = acc;
    }
}

/// TL1 activation-side split-LUT ternary GEMV (`cols % 5 == 0`, `width % 5 == 0`).
pub fn ternary_gemv_tl1_f32(
    packed: &[u8],
    scales: &[f32],
    width: usize,
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) {
    let blocks_per_row = cols / TRITS_PER_BYTE;
    let blocks_per_group = width / TRITS_PER_BYTE;
    let groups_per_row = cols / width;

    let mut lut3 = vec![[0.0f32; 27]; blocks_per_row];
    let mut lut2 = vec![[0.0f32; 9]; blocks_per_row];
    for b in 0..blocks_per_row {
        let base = b * TRITS_PER_BYTE;
        let (x0, x1, x2, x3, x4) = (x[base], x[base + 1], x[base + 2], x[base + 3], x[base + 4]);
        for i in 0..27usize {
            let t0 = ((i % 3) as i32 - 1) as f32;
            let t1 = (((i / 3) % 3) as i32 - 1) as f32;
            let t2 = (((i / 9) % 3) as i32 - 1) as f32;
            lut3[b][i] = t0 * x0 + t1 * x1 + t2 * x2;
        }
        for j in 0..9usize {
            let t3 = ((j % 3) as i32 - 1) as f32;
            let t4 = (((j / 3) % 3) as i32 - 1) as f32;
            lut2[b][j] = t3 * x3 + t4 * x4;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if has_avx2_fma() {
        // SAFETY: AVX2 + FMA checked at runtime above.
        unsafe {
            ternary_gemv_tl1_avx2(
                packed,
                scales,
                rows,
                blocks_per_row,
                blocks_per_group,
                groups_per_row,
                &lut3,
                &lut2,
                y,
            );
        }
        return;
    }

    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe {
            ternary_gemv_tl1_neon(
                packed,
                scales,
                rows,
                blocks_per_row,
                blocks_per_group,
                groups_per_row,
                &lut3,
                &lut2,
                y,
            );
        }
        return;
    }

    ternary_gemv_tl1_scalar(
        packed,
        scales,
        rows,
        blocks_per_row,
        blocks_per_group,
        groups_per_row,
        &lut3,
        &lut2,
        y,
    );
}

#[allow(clippy::too_many_arguments)]
fn ternary_gemv_tl1_scalar(
    packed: &[u8],
    scales: &[f32],
    rows: usize,
    blocks_per_row: usize,
    blocks_per_group: usize,
    groups_per_row: usize,
    lut3: &[[f32; 27]],
    lut2: &[[f32; 9]],
    y: &mut [f32],
) {
    for r in 0..rows {
        let row_bytes = &packed[r * blocks_per_row..(r + 1) * blocks_per_row];
        let row_scales = &scales[r * groups_per_row..(r + 1) * groups_per_row];
        let mut acc = 0.0f32;
        for (g, &scale) in row_scales.iter().enumerate() {
            let b0 = g * blocks_per_group;
            let mut g_acc = 0.0f32;
            for b in b0..b0 + blocks_per_group {
                let (lo, hi) = SPLIT_LUT_IDX[row_bytes[b] as usize];
                g_acc += lut3[b][lo as usize] + lut2[b][hi as usize];
            }
            acc += g_acc * scale;
        }
        y[r] = acc;
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn ternary_gemv_tl1_avx2(
    packed: &[u8],
    scales: &[f32],
    rows: usize,
    blocks_per_row: usize,
    blocks_per_group: usize,
    groups_per_row: usize,
    lut3: &[[f32; 27]],
    lut2: &[[f32; 9]],
    y: &mut [f32],
) {
    use std::arch::x86_64::*;

    let mut r = 0usize;
    while r + 4 <= rows {
        let mut acc = _mm_setzero_ps();
        for g in 0..groups_per_row {
            let b0 = g * blocks_per_group;
            let mut g_acc = _mm_setzero_ps();
            for b in b0..b0 + blocks_per_group {
                let l3 = lut3.get_unchecked(b);
                let l2 = lut2.get_unchecked(b);
                let (lo0, hi0) = *SPLIT_LUT_IDX
                    .get_unchecked(*packed.get_unchecked(r * blocks_per_row + b) as usize);
                let (lo1, hi1) = *SPLIT_LUT_IDX
                    .get_unchecked(*packed.get_unchecked((r + 1) * blocks_per_row + b) as usize);
                let (lo2, hi2) = *SPLIT_LUT_IDX
                    .get_unchecked(*packed.get_unchecked((r + 2) * blocks_per_row + b) as usize);
                let (lo3, hi3) = *SPLIT_LUT_IDX
                    .get_unchecked(*packed.get_unchecked((r + 3) * blocks_per_row + b) as usize);

                let v3 = _mm_set_ps(
                    *l3.get_unchecked(lo3 as usize),
                    *l3.get_unchecked(lo2 as usize),
                    *l3.get_unchecked(lo1 as usize),
                    *l3.get_unchecked(lo0 as usize),
                );
                let v2 = _mm_set_ps(
                    *l2.get_unchecked(hi3 as usize),
                    *l2.get_unchecked(hi2 as usize),
                    *l2.get_unchecked(hi1 as usize),
                    *l2.get_unchecked(hi0 as usize),
                );
                g_acc = _mm_add_ps(g_acc, _mm_add_ps(v3, v2));
            }
            let sc = _mm_set_ps(
                *scales.get_unchecked((r + 3) * groups_per_row + g),
                *scales.get_unchecked((r + 2) * groups_per_row + g),
                *scales.get_unchecked((r + 1) * groups_per_row + g),
                *scales.get_unchecked(r * groups_per_row + g),
            );
            acc = _mm_fmadd_ps(g_acc, sc, acc);
        }
        _mm_storeu_ps(y.as_mut_ptr().add(r), acc);
        r += 4;
    }

    if r < rows {
        ternary_gemv_tl1_scalar(
            &packed[r * blocks_per_row..],
            &scales[r * groups_per_row..],
            rows - r,
            blocks_per_row,
            blocks_per_group,
            groups_per_row,
            lut3,
            lut2,
            &mut y[r..],
        );
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn ternary_gemv_tl1_neon(
    packed: &[u8],
    scales: &[f32],
    rows: usize,
    blocks_per_row: usize,
    blocks_per_group: usize,
    groups_per_row: usize,
    lut3: &[[f32; 27]],
    lut2: &[[f32; 9]],
    y: &mut [f32],
) {
    use std::arch::aarch64::*;

    let mut r = 0usize;
    while r + 4 <= rows {
        let mut acc = vdupq_n_f32(0.0);
        for g in 0..groups_per_row {
            let b0 = g * blocks_per_group;
            let mut g_acc = vdupq_n_f32(0.0);
            for b in b0..b0 + blocks_per_group {
                let l3 = lut3.get_unchecked(b);
                let l2 = lut2.get_unchecked(b);
                let (lo0, hi0) = *SPLIT_LUT_IDX
                    .get_unchecked(*packed.get_unchecked(r * blocks_per_row + b) as usize);
                let (lo1, hi1) = *SPLIT_LUT_IDX
                    .get_unchecked(*packed.get_unchecked((r + 1) * blocks_per_row + b) as usize);
                let (lo2, hi2) = *SPLIT_LUT_IDX
                    .get_unchecked(*packed.get_unchecked((r + 2) * blocks_per_row + b) as usize);
                let (lo3, hi3) = *SPLIT_LUT_IDX
                    .get_unchecked(*packed.get_unchecked((r + 3) * blocks_per_row + b) as usize);

                let arr3 = [
                    *l3.get_unchecked(lo0 as usize),
                    *l3.get_unchecked(lo1 as usize),
                    *l3.get_unchecked(lo2 as usize),
                    *l3.get_unchecked(lo3 as usize),
                ];
                let arr2 = [
                    *l2.get_unchecked(hi0 as usize),
                    *l2.get_unchecked(hi1 as usize),
                    *l2.get_unchecked(hi2 as usize),
                    *l2.get_unchecked(hi3 as usize),
                ];
                g_acc = vaddq_f32(
                    g_acc,
                    vaddq_f32(vld1q_f32(arr3.as_ptr()), vld1q_f32(arr2.as_ptr())),
                );
            }
            let sc_arr = [
                *scales.get_unchecked(r * groups_per_row + g),
                *scales.get_unchecked((r + 1) * groups_per_row + g),
                *scales.get_unchecked((r + 2) * groups_per_row + g),
                *scales.get_unchecked((r + 3) * groups_per_row + g),
            ];
            acc = vfmaq_f32(acc, g_acc, vld1q_f32(sc_arr.as_ptr()));
        }
        vst1q_f32(y.as_mut_ptr().add(r), acc);
        r += 4;
    }

    if r < rows {
        ternary_gemv_tl1_scalar(
            &packed[r * blocks_per_row..],
            &scales[r * groups_per_row..],
            rows - r,
            blocks_per_row,
            blocks_per_group,
            groups_per_row,
            lut3,
            lut2,
            &mut y[r..],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base3_pack_unpack_roundtrip() {
        let trits: Vec<i8> = vec![-1, 0, 1, -1, 1, 0, 0, -1, 1, 1, -1, 0];
        let packed = pack_ternary(&trits);
        assert_eq!(packed.len(), 3);
        let mut unpacked = vec![0i8; trits.len()];
        unpack_ternary(&packed, &mut unpacked);
        assert_eq!(unpacked, trits);
    }

    #[test]
    fn tl1_gemv_matches_dense_dequant() {
        let rows = 6;
        let cols = 10;
        let width = 5;
        let trits: Vec<i8> = (0..rows * cols).map(|i| (i % 3) as i8 - 1).collect();
        let scales: Vec<f32> = (0..(rows * cols) / width)
            .map(|g| 0.25 + (g as f32) * 0.1)
            .collect();
        let packed = pack_ternary(&trits);
        let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.3 - 1.0).collect();

        let mut dense = vec![0.0f32; rows * cols];
        dequantize_ternary_to_f32(&packed, &scales, width, &mut dense);
        let mut expected = vec![0.0f32; rows];
        for r in 0..rows {
            expected[r] = (0..cols).map(|c| dense[r * cols + c] * x[c]).sum();
        }

        let mut actual = vec![0.0f32; rows];
        ternary_gemv_f32(&packed, &scales, width, rows, cols, &x, &mut actual);
        for (a, e) in actual.iter().zip(expected.iter()) {
            assert!((a - e).abs() < 1e-4, "mismatch {a} vs {e}");
        }
    }
}
