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
    Q4,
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

/// Packs signed 4-bit integers (`-8..=7`, clamped) two per byte matching
/// `((c[::2] + 8) | ((c[1::2] + 8) << 4)).byte()`.
/// Odd lengths pad the trailing high nibble with `0` code (e.g. `&[0]` -> `[8]`).
pub fn pack_q4(values: &[i8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len().div_ceil(2));
    for chunk in values.chunks(2) {
        let lo = (chunk[0].clamp(-8, 7) + 8) as u8;
        let hi = if chunk.len() > 1 {
            (chunk[1].clamp(-8, 7) + 8) as u8
        } else {
            0u8
        };
        out.push(lo | (hi << 4));
    }
    out
}

/// Unpacks signed 4-bit values from offset-binary nibble pairs matching
/// `((b & 15) as i8) - 8`, `((b >> 4) as i8) - 8`.
pub fn unpack_q4(packed: &[u8], count: usize) -> Vec<i8> {
    assert!(
        packed.len() >= count.div_ceil(2),
        "unpack_q4: packed length {} too small for {count} elements",
        packed.len()
    );
    let mut out = Vec::with_capacity(count);
    let full_pairs = count / 2;
    for &b in &packed[..full_pairs] {
        out.push(((b & 15) as i8) - 8);
        out.push(((b >> 4) as i8) - 8);
    }
    if count % 2 == 1 {
        out.push(((packed[full_pairs] & 15) as i8) - 8);
    }
    out
}

/// Dequantizes a signed 4-bit group-quantized tensor into `out`.
pub fn dequantize_q4_to_f32(packed: &[u8], scales: &[f32], width: usize, out: &mut [f32]) {
    assert!(
        width > 0,
        "dequantize_q4_to_f32: group width must be non-zero"
    );
    let numel = out.len();
    assert!(
        packed.len() >= numel.div_ceil(2),
        "dequantize_q4_to_f32: packed length {} too small for {numel} elements",
        packed.len()
    );
    assert!(
        scales.len() >= numel.div_ceil(width),
        "dequantize_q4_to_f32: scales length {} too small for {numel} elements with width {width}",
        scales.len()
    );
    for (g, &scale) in scales.iter().enumerate() {
        let start = g * width;
        if start >= numel {
            break;
        }
        let end = (start + width).min(numel);
        let mut idx = start;
        if idx % 2 == 1 {
            let b = packed[idx / 2];
            out[idx] = (((b >> 4) as i8) - 8) as f32 * scale;
            idx += 1;
        }
        while idx + 1 < end {
            let b = packed[idx / 2];
            out[idx] = (((b & 15) as i8) - 8) as f32 * scale;
            out[idx + 1] = (((b >> 4) as i8) - 8) as f32 * scale;
            idx += 2;
        }
        if idx < end {
            let b = packed[idx / 2];
            out[idx] = (((b & 15) as i8) - 8) as f32 * scale;
        }
    }
}

/// Computes `out = W * x` directly from signed 4-bit packed nibble pairs.
pub fn q4_gemv_f32(
    packed: &[u8],
    scales: &[f32],
    width: usize,
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) {
    assert!(width > 0, "q4_gemv_f32: group width must be non-zero");
    assert_eq!(x.len(), cols, "q4_gemv_f32: input length mismatch");
    assert_eq!(out.len(), rows, "q4_gemv_f32: output length mismatch");
    if rows == 0 || cols == 0 {
        out.fill(0.0);
        return;
    }
    let numel = rows
        .checked_mul(cols)
        .expect("q4_gemv_f32: dimensions overflow");
    assert!(
        packed.len() >= numel.div_ceil(2),
        "q4_gemv_f32: packed length {} too small for {numel} elements",
        packed.len()
    );
    assert!(
        scales.len() >= numel.div_ceil(width),
        "q4_gemv_f32: scales length {} too small for {numel} elements with width {width}",
        scales.len()
    );

    if cols % width == 0 && width % 2 == 0 {
        let groups_per_row = cols / width;
        let bytes_per_row = cols / 2;
        let bytes_per_group = width / 2;

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if has_avx2_fma() && width % 8 == 0 {
            // SAFETY: AVX2 + FMA checked above; cols % width == 0 and width % 8 == 0.
            unsafe {
                q4_gemv_aligned_avx2(
                    packed,
                    scales,
                    rows,
                    bytes_per_row,
                    groups_per_row,
                    bytes_per_group,
                    x,
                    out,
                );
            }
            return;
        }

        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if width % 16 == 0 {
            // SAFETY: NEON is mandatory on aarch64; cols % width == 0 and width % 16 == 0.
            unsafe {
                q4_gemv_aligned_neon(
                    packed,
                    scales,
                    rows,
                    bytes_per_row,
                    groups_per_row,
                    bytes_per_group,
                    x,
                    out,
                );
            }
            return;
        }

        for (r, out_val) in out.iter_mut().enumerate() {
            let row_bytes = &packed[r * bytes_per_row..(r + 1) * bytes_per_row];
            let row_scales = &scales[r * groups_per_row..(r + 1) * groups_per_row];
            let mut acc = 0.0f32;
            for (g, &scale) in row_scales.iter().enumerate() {
                let b0 = g * bytes_per_group;
                let x0 = g * width;
                let mut g_dot = 0.0f32;
                for k in 0..bytes_per_group {
                    let b = row_bytes[b0 + k];
                    let w0 = (((b & 15) as i8) - 8) as f32;
                    let w1 = (((b >> 4) as i8) - 8) as f32;
                    g_dot += w0 * x[x0 + 2 * k] + w1 * x[x0 + 2 * k + 1];
                }
                acc += g_dot * scale;
            }
            *out_val = acc;
        }
        return;
    }

    for (r, out_val) in out.iter_mut().enumerate() {
        let row_start = r * cols;
        let mut acc = 0.0f32;
        let mut c = 0usize;
        while c < cols {
            let global = row_start + c;
            let scale = scales[global / width];
            let step = (width - (global % width)).min(cols - c);
            let mut g_dot = 0.0f32;
            let mut k = 0usize;
            if (global % 2) == 1 && k < step {
                let b = packed[global / 2];
                let w = (((b >> 4) as i8) - 8) as f32;
                g_dot += w * x[c + k];
                k += 1;
            }
            while k + 1 < step {
                let gidx = global + k;
                let b = packed[gidx / 2];
                let w0 = (((b & 15) as i8) - 8) as f32;
                let w1 = (((b >> 4) as i8) - 8) as f32;
                g_dot += w0 * x[c + k] + w1 * x[c + k + 1];
                k += 2;
            }
            if k < step {
                let gidx = global + k;
                let b = packed[gidx / 2];
                let w = if gidx % 2 == 0 {
                    (((b & 15) as i8) - 8) as f32
                } else {
                    (((b >> 4) as i8) - 8) as f32
                };
                g_dot += w * x[c + k];
            }
            acc += g_dot * scale;
            c += step;
        }
        *out_val = acc;
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn q4_gemv_aligned_avx2(
    packed: &[u8],
    scales: &[f32],
    rows: usize,
    bytes_per_row: usize,
    groups_per_row: usize,
    bytes_per_group: usize,
    x: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let mask_0f = _mm_set1_epi8(0x0F);
    let eight_i32 = _mm256_set1_epi32(8);
    let width = bytes_per_group * 2;
    let xp_base = x.as_ptr();

    for (r, out_val) in out.iter_mut().enumerate().take(rows) {
        let row_bytes = packed.as_ptr().add(r * bytes_per_row);
        let row_scales = scales.as_ptr().add(r * groups_per_row);
        let mut acc = 0.0f32;
        for g in 0..groups_per_row {
            let wp = row_bytes.add(g * bytes_per_group);
            let xp = xp_base.add(g * width);
            let mut g_vec = _mm256_setzero_ps();
            let mut k = 0usize;
            while k + 4 <= bytes_per_group {
                let raw4 = std::ptr::read_unaligned(wp.add(k) as *const i32);
                let raw = _mm_cvtsi32_si128(raw4);
                let lo = _mm_and_si128(raw, mask_0f);
                let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
                let inter = _mm_unpacklo_epi8(lo, hi);
                let wf =
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(inter), eight_i32));
                g_vec = _mm256_fmadd_ps(wf, _mm256_loadu_ps(xp.add(2 * k)), g_vec);
                k += 4;
            }
            let hi = _mm256_extractf128_ps(g_vec, 1);
            let lo = _mm256_castps256_ps128(g_vec);
            let s4 = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(s4);
            let s2 = _mm_add_ps(s4, shuf);
            let shuf2 = _mm_movehl_ps(shuf, s2);
            let g_dot = _mm_cvtss_f32(_mm_add_ss(s2, shuf2));
            acc += g_dot * *row_scales.add(g);
        }
        *out_val = acc;
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn q4_gemv_aligned_neon(
    packed: &[u8],
    scales: &[f32],
    rows: usize,
    bytes_per_row: usize,
    groups_per_row: usize,
    bytes_per_group: usize,
    x: &[f32],
    out: &mut [f32],
) {
    use std::arch::aarch64::*;

    let mask_0f = vdup_n_u8(0x0F);
    let eight_s8 = vdup_n_s8(8);
    let width = bytes_per_group * 2;
    let xp_base = x.as_ptr();

    for (r, out_val) in out.iter_mut().enumerate().take(rows) {
        let row_bytes = packed.as_ptr().add(r * bytes_per_row);
        let row_scales = scales.as_ptr().add(r * groups_per_row);
        let mut acc = 0.0f32;
        for g in 0..groups_per_row {
            let wp = row_bytes.add(g * bytes_per_group);
            let xp = xp_base.add(g * width);
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            let mut k = 0usize;
            while k + 8 <= bytes_per_group {
                let raw = vld1_u8(wp.add(k));
                let lo = vand_u8(raw, mask_0f);
                let hi = vshr_n_u8::<4>(raw);
                let zipped = vzip_u8(lo, hi);
                let s0 = vsub_s8(vreinterpret_s8_u8(zipped.0), eight_s8);
                let s1 = vsub_s8(vreinterpret_s8_u8(zipped.1), eight_s8);
                let q0 = vmovl_s8(s0);
                let q1 = vmovl_s8(s1);
                let x_ptr = xp.add(2 * k);
                a0 = vfmaq_f32(
                    a0,
                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0))),
                    vld1q_f32(x_ptr),
                );
                a1 = vfmaq_f32(
                    a1,
                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0))),
                    vld1q_f32(x_ptr.add(4)),
                );
                a2 = vfmaq_f32(
                    a2,
                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1))),
                    vld1q_f32(x_ptr.add(8)),
                );
                a3 = vfmaq_f32(
                    a3,
                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1))),
                    vld1q_f32(x_ptr.add(12)),
                );
                k += 8;
            }
            let g_dot = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
            acc += g_dot * *row_scales.add(g);
        }
        *out_val = acc;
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
                let trit =
                    TERNARY_LUT[packed[gidx / TRITS_PER_BYTE] as usize][gidx % TRITS_PER_BYTE];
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

    #[test]
    fn q4_quant_kind_deserializes_lowercase() {
        let spec: TensorSpec = serde_json::from_str(r#"["q4",64,[128,64]]"#).unwrap();
        assert_eq!(spec.kind, QuantKind::Q4);
        assert_eq!(spec.width, 64);
        assert_eq!(spec.shape, vec![128, 64]);
    }

    #[test]
    fn q4_pack_unpack_roundtrip_and_odd_length() {
        let all_vals: Vec<i8> = (-8..=7).collect();
        let packed = pack_q4(&all_vals);
        assert_eq!(packed.len(), 8);
        assert_eq!(unpack_q4(&packed, all_vals.len()), all_vals);

        // Odd length pads high nibble with 0 code (`&[0]` -> `[8]`).
        assert_eq!(pack_q4(&[0]), vec![8]);
        assert_eq!(unpack_q4(&[8], 1), vec![0]);

        let odd: Vec<i8> = vec![-8, 0, 7, -1, 3];
        let packed_odd = pack_q4(&odd);
        assert_eq!(packed_odd.len(), 3);
        assert_eq!(packed_odd[2], 11);
        assert_eq!(unpack_q4(&packed_odd, odd.len()), odd);

        // Clamping outside -8..=7.
        let clamped = pack_q4(&[-12, 20]);
        assert_eq!(unpack_q4(&clamped, 2), vec![-8, 7]);
    }

    #[test]
    fn q4_dequant_and_gemv_match_dense_aligned_and_unaligned() {
        // Aligned group-64 path (hits AVX2/NEON/aligned scalar).
        let (rows, cols, width) = (5, 128, 64);
        let vals: Vec<i8> = (0..rows * cols)
            .map(|i| (((i * 7 + 3) % 16) as i8) - 8)
            .collect();
        let scales: Vec<f32> = (0..(rows * cols) / width)
            .map(|g| 0.05 + (g as f32) * 0.03)
            .collect();
        let packed = pack_q4(&vals);
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.17).sin() * 1.5).collect();

        let mut dense = vec![0.0f32; rows * cols];
        dequantize_q4_to_f32(&packed, &scales, width, &mut dense);
        for (i, &d) in dense.iter().enumerate() {
            let expected = (vals[i] as f32) * scales[i / width];
            assert!(
                (d - expected).abs() < 1e-6,
                "dequant mismatch at {i}: {d} vs {expected}"
            );
        }

        let mut actual = vec![0.0f32; rows];
        q4_gemv_f32(&packed, &scales, width, rows, cols, &x, &mut actual);
        for r in 0..rows {
            let expected: f32 = (0..cols).map(|c| dense[r * cols + c] * x[c]).sum();
            assert!(
                (actual[r] - expected).abs() < 1e-4,
                "aligned gemv r={r}: {} vs {expected}",
                actual[r]
            );
        }

        // Unaligned odd cols & odd width path (groups cross rows & byte boundaries).
        let (u_rows, u_cols, u_width): (usize, usize, usize) = (3, 7, 5);
        let u_total = u_rows * u_cols;
        let u_vals: Vec<i8> = (0..u_total)
            .map(|i| (((i * 5 + 1) % 16) as i8) - 8)
            .collect();
        let u_scales: Vec<f32> = (0..u_total.div_ceil(u_width))
            .map(|g| 0.2 + (g as f32) * 0.15)
            .collect();
        let u_packed = pack_q4(&u_vals);
        let u_x: Vec<f32> = (0..u_cols).map(|i| (i as f32) * 0.4 - 1.2).collect();

        let mut u_dense = vec![0.0f32; u_total];
        dequantize_q4_to_f32(&u_packed, &u_scales, u_width, &mut u_dense);
        for (i, &d) in u_dense.iter().enumerate() {
            let expected = (u_vals[i] as f32) * u_scales[i / u_width];
            assert!(
                (d - expected).abs() < 1e-6,
                "unaligned dequant at {i}: {d} vs {expected}"
            );
        }

        let mut u_actual = vec![0.0f32; u_rows];
        q4_gemv_f32(
            &u_packed,
            &u_scales,
            u_width,
            u_rows,
            u_cols,
            &u_x,
            &mut u_actual,
        );
        for r in 0..u_rows {
            let expected: f32 = (0..u_cols).map(|c| u_dense[r * u_cols + c] * u_x[c]).sum();
            assert!(
                (u_actual[r] - expected).abs() < 1e-4,
                "unaligned gemv r={r}: {} vs {expected}",
                u_actual[r]
            );
        }
    }
}
