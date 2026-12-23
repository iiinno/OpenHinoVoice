//! 8x Conv2d pre-encoder subsampling layers and AVX2/SSE/NEON 2D convolution kernels.

use rayon::prelude::*;

use super::simd_kernels::axpy_slice;
use super::{resize_zero, Conv2dLayer};
use crate::HaasError;

#[cfg(test)]
pub(super) fn conv2d(
    input: &[f32],
    c_in: usize,
    h_in: usize,
    w_in: usize,
    layer: &Conv2dLayer,
) -> Result<(Vec<f32>, usize, usize), HaasError> {
    let mut output = Vec::new();
    let (h_out, w_out) = conv2d_into(input, c_in, h_in, w_in, layer, &mut output)?;
    output.truncate(layer.c_out * h_out * w_out);
    Ok((output, h_out, w_out))
}

pub(super) fn conv2d_into(
    input: &[f32],
    c_in: usize,
    h_in: usize,
    w_in: usize,
    layer: &Conv2dLayer,
    output_buf: &mut Vec<f32>,
) -> Result<(usize, usize), HaasError> {
    if c_in != layer.c_in_per_group * layer.groups {
        return Err(HaasError::InvalidFormat(format!(
            "conv2d channel mismatch: c_in={c_in}, c_in_per_group={}, groups={}",
            layer.c_in_per_group, layer.groups
        )));
    }
    let pad = layer.padding;
    let stride = layer.stride;
    if h_in + 2 * pad < layer.kh || w_in + 2 * pad < layer.kw {
        return Ok((0, 0));
    }
    let h_out = (h_in + 2 * pad - layer.kh) / stride + 1;
    let w_out = (w_in + 2 * pad - layer.kw) / stride + 1;
    let out_hw = h_out * w_out;
    let in_hw = h_in * w_in;

    let out_total = layer.c_out * out_hw;
    resize_zero(output_buf, out_total);
    let output = &mut output_buf[..out_total];

    let c_out_per_group = layer.c_out / layer.groups;
    let c_in_per_group = layer.c_in_per_group;
    let kh = layer.kh;
    let kw = layer.kw;
    let bias = layer.bias.as_deref();
    let relu = layer.relu;

    // Fast path for 1x1 pointwise convolutions (j = 3, 6):
    // Cache/TLB-blocked 16-output-channel (POS_TILE=128, IC_TILE=32) AVX2 FMA / NEON GEMM,
    // falling back to 4-output-channel SIMD when c_out is not a multiple of 16.
    if kh == 1 && kw == 1 && stride == 1 && pad == 0 && layer.groups == 1 {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if use_avx2 && layer.c_out % 16 == 0 {
            output
                .par_chunks_mut(16 * out_hw)
                .enumerate()
                .for_each(|(oc16, out_planes)| {
                    let oc = oc16 * 16;
                    // SAFETY: AVX2 + FMA checked above; out_planes has 16 * out_hw floats.
                    unsafe {
                        conv2d_1x1_16oc_avx2(
                            input,
                            &layer.weight[oc * c_in..(oc + 16) * c_in],
                            bias.map(|v| &v[oc..oc + 16]),
                            out_planes,
                            c_in,
                            out_hw,
                            relu,
                        );
                    }
                });
            return Ok((h_out, w_out));
        }

        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        if layer.c_out % 16 == 0 {
            output
                .par_chunks_mut(16 * out_hw)
                .enumerate()
                .for_each(|(oc16, out_planes)| {
                    let oc = oc16 * 16;
                    // SAFETY: NEON is mandatory on aarch64; out_planes has 16 * out_hw floats.
                    unsafe {
                        conv2d_1x1_16oc_neon(
                            input,
                            &layer.weight[oc * c_in..(oc + 16) * c_in],
                            bias.map(|v| &v[oc..oc + 16]),
                            out_planes,
                            c_in,
                            out_hw,
                            relu,
                        );
                    }
                });
            return Ok((h_out, w_out));
        }

        if layer.c_out % 4 == 0 {
            output
                .par_chunks_mut(4 * out_hw)
                .enumerate()
                .for_each(|(oc4, out_planes)| {
                    let oc = oc4 * 4;
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    if use_avx2 {
                        // SAFETY: AVX2 + FMA checked above; out_planes has 4 * out_hw floats.
                        unsafe {
                            conv2d_1x1_4oc_avx2(
                                input,
                                &layer.weight[oc * c_in..(oc + 4) * c_in],
                                bias.map(|v| &v[oc..oc + 4]),
                                out_planes,
                                c_in,
                                out_hw,
                                relu,
                            );
                        }
                        return;
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    {
                        // SAFETY: NEON is mandatory on aarch64; out_planes has 4 * out_hw floats.
                        unsafe {
                            conv2d_1x1_4oc_neon(
                                input,
                                &layer.weight[oc * c_in..(oc + 4) * c_in],
                                bias.map(|v| &v[oc..oc + 4]),
                                out_planes,
                                c_in,
                                out_hw,
                                relu,
                            );
                        }
                        return;
                    }
                    #[allow(unreachable_code)]
                    for r in 0..4 {
                        let out_plane = &mut out_planes[r * out_hw..(r + 1) * out_hw];
                        let b = bias.map_or(0.0, |v| v[oc + r]);
                        out_plane.fill(b);
                        let w_row = &layer.weight[(oc + r) * c_in..(oc + r + 1) * c_in];
                        for ic in 0..c_in {
                            let w_val = w_row[ic];
                            let src = &input[ic * in_hw..(ic + 1) * in_hw];
                            axpy_slice(out_plane, src, w_val);
                        }
                        if relu {
                            for o in out_plane.iter_mut() {
                                if *o < 0.0 {
                                    *o = 0.0;
                                }
                            }
                        }
                    }
                });
            return Ok((h_out, w_out));
        }
    }

    // Fast path for conv.0 (c_in == 1, 3x3 stride-2 pad-1, c_out % 4 == 0):
    // Load & deinterleave shared 1-channel input rows ONCE per 4 output channels!
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if kh == 3
        && kw == 3
        && stride == 2
        && pad == 1
        && c_in == 1
        && layer.groups == 1
        && layer.c_out % 4 == 0
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        output
            .par_chunks_mut(4 * out_hw)
            .enumerate()
            .for_each(|(oc4, out_planes)| {
                let oc = oc4 * 4;
                // SAFETY: AVX2 + FMA checked above; out_planes has 4 * out_hw floats.
                unsafe {
                    conv2d_3x3_s2_4oc_c1_avx2(
                        input,
                        h_in,
                        w_in,
                        h_out,
                        w_out,
                        &layer.weight[oc * 9..(oc + 4) * 9],
                        bias.map(|v| &v[oc..oc + 4]),
                        relu,
                        out_planes,
                    );
                }
            });
        return Ok((h_out, w_out));
    }

    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if kh == 3
        && kw == 3
        && stride == 2
        && pad == 1
        && c_in == 1
        && layer.groups == 1
        && layer.c_out % 4 == 0
    {
        output
            .par_chunks_mut(4 * out_hw)
            .enumerate()
            .for_each(|(oc4, out_planes)| {
                let oc = oc4 * 4;
                // SAFETY: NEON is mandatory on aarch64; out_planes has 4 * out_hw floats.
                unsafe {
                    conv2d_3x3_s2_4oc_c1_neon(
                        input,
                        h_in,
                        w_in,
                        h_out,
                        w_out,
                        &layer.weight[oc * 9..(oc + 4) * 9],
                        bias.map(|v| &v[oc..oc + 4]),
                        relu,
                        out_planes,
                    );
                }
            });
        return Ok((h_out, w_out));
    }

    // Fast path for 3x3 stride-2 pad-1 depthwise or single-input-channel convolutions (j = 0, 2, 5)
    // Parallelized in chunks of 4 output channels to minimize Rayon overhead.
    if kh == 3 && kw == 3 && stride == 2 && pad == 1 && c_in_per_group == 1 {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");

        let chunk_oc = if layer.c_out % 4 == 0 { 4 } else { 1 };
        output
            .par_chunks_mut(chunk_oc * out_hw)
            .enumerate()
            .for_each(|(blk, out_planes)| {
                for r in 0..chunk_oc {
                    let oc = blk * chunk_oc + r;
                    let out_plane = &mut out_planes[r * out_hw..(r + 1) * out_hw];
                    let ic = oc / c_out_per_group;
                    let in_plane = &input[ic * in_hw..(ic + 1) * in_hw];
                    let w = &layer.weight[oc * 9..(oc + 1) * 9];
                    let b = bias.map_or(0.0, |v| v[oc]);

                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    if use_avx2 {
                        // SAFETY: AVX2 + FMA checked above; slice lengths match h/w dimensions.
                        unsafe {
                            conv2d_3x3_s2_plane_avx2(
                                in_plane, h_in, w_in, h_out, w_out, w, b, relu, out_plane,
                            );
                        }
                        continue;
                    }

                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    {
                        // SAFETY: NEON is mandatory on aarch64; slice lengths match h/w dimensions.
                        unsafe {
                            conv2d_3x3_s2_plane_neon(
                                in_plane, h_in, w_in, h_out, w_out, w, b, relu, out_plane,
                            );
                        }
                        continue;
                    }

                    #[allow(unreachable_code)]
                    {
                        let (w0, w1, w2, w3, w4, w5, w6, w7, w8) =
                            (w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8]);

                        for oh in 0..h_out {
                            let ih = (oh * 2) as isize - 1;
                            let interior_h = ih >= 0 && (ih as usize + 2) < h_in;
                            let out_row = &mut out_plane[oh * w_out..(oh + 1) * w_out];

                            if interior_h && w_out >= 2 {
                                let r0 = &in_plane[(ih as usize) * w_in..(ih as usize + 1) * w_in];
                                let r1 =
                                    &in_plane[(ih as usize + 1) * w_in..(ih as usize + 2) * w_in];
                                let r2 =
                                    &in_plane[(ih as usize + 2) * w_in..(ih as usize + 3) * w_in];

                                // Left border (ow = 0, iw_base = -1)
                                {
                                    let mut s = b + r0[0] * w1 + r1[0] * w4 + r2[0] * w7;
                                    if w_in > 1 {
                                        s += r0[1] * w2 + r1[1] * w5 + r2[1] * w8;
                                    }
                                    out_row[0] = if relu && s < 0.0 { 0.0 } else { s };
                                }

                                let ow_end = if (w_out - 1) * 2 + 1 < w_in {
                                    w_out
                                } else {
                                    w_out - 1
                                };

                                for ow in 1..ow_end {
                                    let c = ow * 2 - 1;
                                    let s = b
                                        + r0[c] * w0
                                        + r0[c + 1] * w1
                                        + r0[c + 2] * w2
                                        + r1[c] * w3
                                        + r1[c + 1] * w4
                                        + r1[c + 2] * w5
                                        + r2[c] * w6
                                        + r2[c + 1] * w7
                                        + r2[c + 2] * w8;
                                    out_row[ow] = if relu && s < 0.0 { 0.0 } else { s };
                                }

                                // Right border (if needed)
                                if ow_end < w_out {
                                    let ow = w_out - 1;
                                    let c = ow * 2 - 1;
                                    let mut s = b + r0[c] * w0 + r1[c] * w3 + r2[c] * w6;
                                    if c + 1 < w_in {
                                        s += r0[c + 1] * w1 + r1[c + 1] * w4 + r2[c + 1] * w7;
                                    }
                                    if c + 2 < w_in {
                                        s += r0[c + 2] * w2 + r1[c + 2] * w5 + r2[c + 2] * w8;
                                    }
                                    out_row[ow] = if relu && s < 0.0 { 0.0 } else { s };
                                }
                            } else {
                                for ow in 0..w_out {
                                    let iw_base = (ow * 2) as isize - 1;
                                    let mut sum = b;
                                    for ki in 0..3 {
                                        let ih_k = ih + ki as isize;
                                        if ih_k < 0 || ih_k >= h_in as isize {
                                            continue;
                                        }
                                        let row_off = (ih_k as usize) * w_in;
                                        for kj in 0..3 {
                                            let iw_k = iw_base + kj as isize;
                                            if iw_k < 0 || iw_k >= w_in as isize {
                                                continue;
                                            }
                                            sum +=
                                                in_plane[row_off + iw_k as usize] * w[ki * 3 + kj];
                                        }
                                    }
                                    out_row[ow] = if relu && sum < 0.0 { 0.0 } else { sum };
                                }
                            }
                        }
                    }
                }
            });
        return Ok((h_out, w_out));
    }

    output
        .par_chunks_mut(out_hw)
        .enumerate()
        .for_each(|(oc, out_plane)| {
            let g = oc / c_out_per_group;
            let ic_start = g * c_in_per_group;
            let b = bias.map_or(0.0, |v| v[oc]);
            let w_oc_base = oc * c_in_per_group * kh * kw;

            for oh in 0..h_out {
                let ih_base = (oh * stride) as isize - pad as isize;
                for ow in 0..w_out {
                    let iw_base = (ow * stride) as isize - pad as isize;
                    let mut sum = b;

                    for ic_rel in 0..c_in_per_group {
                        let ic_offset = (ic_start + ic_rel) * in_hw;
                        let w_ic_base = w_oc_base + ic_rel * kh * kw;
                        for ki in 0..kh {
                            let ih = ih_base + ki as isize;
                            if ih < 0 || ih >= h_in as isize {
                                continue;
                            }
                            let in_row = ic_offset + (ih as usize) * w_in;
                            let w_row = w_ic_base + ki * kw;
                            for kj in 0..kw {
                                let iw = iw_base + kj as isize;
                                if iw < 0 || iw >= w_in as isize {
                                    continue;
                                }
                                sum += input[in_row + iw as usize] * layer.weight[w_row + kj];
                            }
                        }
                    }

                    if relu && sum < 0.0 {
                        sum = 0.0;
                    }
                    out_plane[oh * w_out + ow] = sum;
                }
            }
        });

    Ok((h_out, w_out))
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn deinterleave_3tap_avx2(
    p: *const f32,
    c: usize,
) -> (
    std::arch::x86_64::__m256,
    std::arch::x86_64::__m256,
    std::arch::x86_64::__m256,
) {
    use std::arch::x86_64::*;
    let a = _mm256_loadu_ps(p.add(c));
    let b = _mm256_loadu_ps(p.add(c + 8));
    let a2 = _mm256_loadu_ps(p.add(c + 2));
    let b2 = _mm256_loadu_ps(p.add(c + 10));

    let e_tmp = _mm256_shuffle_ps::<0x88>(a, b);
    let o_tmp = _mm256_shuffle_ps::<0xDD>(a, b);
    let e2_tmp = _mm256_shuffle_ps::<0x88>(a2, b2);

    let even = _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(e_tmp)));
    let odd = _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(o_tmp)));
    let even2 = _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(
        e2_tmp,
    )));
    (even, odd, even2)
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn deinterleave_3tap_sse(
    p: *const f32,
    c: usize,
) -> (
    std::arch::x86_64::__m128,
    std::arch::x86_64::__m128,
    std::arch::x86_64::__m128,
) {
    use std::arch::x86_64::*;
    let a = _mm_loadu_ps(p.add(c));
    let b = _mm_loadu_ps(p.add(c + 4));
    let a2 = _mm_loadu_ps(p.add(c + 2));
    let b2 = _mm_loadu_ps(p.add(c + 6));
    let even = _mm_shuffle_ps::<0x88>(a, b);
    let odd = _mm_shuffle_ps::<0xDD>(a, b);
    let even2 = _mm_shuffle_ps::<0x88>(a2, b2);
    (even, odd, even2)
}

/// 4-output-channel fused AVX2 kernel for `conv.0` (`c_in=1, 3x3, stride=2, pad=1`),
/// loading and deinterleaving the shared input rows ONCE per 4 output channels.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn conv2d_3x3_s2_4oc_c1_avx2(
    in_plane: &[f32],
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    w4: &[f32],
    bias4: Option<&[f32]>,
    relu: bool,
    out_planes: &mut [f32],
) {
    use std::arch::x86_64::*;

    let out_hw = h_out * w_out;
    let zero = _mm256_setzero_ps();
    let zero128 = _mm_setzero_ps();
    let b = [
        bias4.map_or(0.0, |v| v[0]),
        bias4.map_or(0.0, |v| v[1]),
        bias4.map_or(0.0, |v| v[2]),
        bias4.map_or(0.0, |v| v[3]),
    ];
    let bv = [
        _mm256_set1_ps(b[0]),
        _mm256_set1_ps(b[1]),
        _mm256_set1_ps(b[2]),
        _mm256_set1_ps(b[3]),
    ];
    let bv128 = [
        _mm_set1_ps(b[0]),
        _mm_set1_ps(b[1]),
        _mm_set1_ps(b[2]),
        _mm_set1_ps(b[3]),
    ];

    let op0 = out_planes.as_mut_ptr();
    let op1 = op0.add(out_hw);
    let op2 = op0.add(2 * out_hw);
    let op3 = op0.add(3 * out_hw);
    let ops = [op0, op1, op2, op3];

    let w_slice = [&w4[0..9], &w4[9..18], &w4[18..27], &w4[27..36]];

    let ow_end = if w_out >= 2 && (w_out - 1) * 2 + 1 < w_in {
        w_out
    } else {
        w_out.saturating_sub(1)
    };

    for oh in 0..h_out {
        let ih = (oh * 2) as isize - 1;
        let interior_h = ih >= 0 && (ih as usize + 2) < h_in;
        let row_off = oh * w_out;

        if interior_h && w_out >= 2 {
            let r0 = &in_plane[(ih as usize) * w_in..(ih as usize + 1) * w_in];
            let r1 = &in_plane[(ih as usize + 1) * w_in..(ih as usize + 2) * w_in];
            let r2 = &in_plane[(ih as usize + 2) * w_in..(ih as usize + 3) * w_in];

            // Left border (ow = 0)
            for (r, op) in ops.iter().enumerate() {
                let w = w_slice[r];
                let mut s = b[r] + r0[0] * w[1] + r1[0] * w[4] + r2[0] * w[7];
                if w_in > 1 {
                    s += r0[1] * w[2] + r1[1] * w[5] + r2[1] * w[8];
                }
                *op.add(row_off) = if relu && s < 0.0 { 0.0 } else { s };
            }

            // Interior: 8 pixels x 4 output channels sharing deinterleaved inputs
            let p0 = r0.as_ptr();
            let p1 = r1.as_ptr();
            let p2 = r2.as_ptr();
            let mut ow = 1usize;
            while ow + 8 <= ow_end && (ow * 2 - 1) + 18 <= w_in {
                let c = ow * 2 - 1;
                let (r0e, r0o, r0e2) = deinterleave_3tap_avx2(p0, c);
                let (r1e, r1o, r1e2) = deinterleave_3tap_avx2(p1, c);
                let (r2e, r2o, r2e2) = deinterleave_3tap_avx2(p2, c);

                for r in 0..4 {
                    let wp = w_slice[r].as_ptr();
                    let mut acc = bv[r];
                    acc = _mm256_fmadd_ps(r0e, _mm256_broadcast_ss(&*wp), acc);
                    acc = _mm256_fmadd_ps(r0o, _mm256_broadcast_ss(&*wp.add(1)), acc);
                    acc = _mm256_fmadd_ps(r0e2, _mm256_broadcast_ss(&*wp.add(2)), acc);
                    acc = _mm256_fmadd_ps(r1e, _mm256_broadcast_ss(&*wp.add(3)), acc);
                    acc = _mm256_fmadd_ps(r1o, _mm256_broadcast_ss(&*wp.add(4)), acc);
                    acc = _mm256_fmadd_ps(r1e2, _mm256_broadcast_ss(&*wp.add(5)), acc);
                    acc = _mm256_fmadd_ps(r2e, _mm256_broadcast_ss(&*wp.add(6)), acc);
                    acc = _mm256_fmadd_ps(r2o, _mm256_broadcast_ss(&*wp.add(7)), acc);
                    acc = _mm256_fmadd_ps(r2e2, _mm256_broadcast_ss(&*wp.add(8)), acc);
                    if relu {
                        acc = _mm256_max_ps(acc, zero);
                    }
                    _mm256_storeu_ps(ops[r].add(row_off + ow), acc);
                }
                ow += 8;
            }

            // 4-pixel 128-bit tail
            while ow + 4 <= ow_end && (ow * 2 - 1) + 10 <= w_in {
                let c = ow * 2 - 1;
                let (r0e, r0o, r0e2) = deinterleave_3tap_sse(p0, c);
                let (r1e, r1o, r1e2) = deinterleave_3tap_sse(p1, c);
                let (r2e, r2o, r2e2) = deinterleave_3tap_sse(p2, c);

                for r in 0..4 {
                    let wp = w_slice[r].as_ptr();
                    let mut acc = bv128[r];
                    acc = _mm_fmadd_ps(r0e, _mm_broadcast_ss(&*wp), acc);
                    acc = _mm_fmadd_ps(r0o, _mm_broadcast_ss(&*wp.add(1)), acc);
                    acc = _mm_fmadd_ps(r0e2, _mm_broadcast_ss(&*wp.add(2)), acc);
                    acc = _mm_fmadd_ps(r1e, _mm_broadcast_ss(&*wp.add(3)), acc);
                    acc = _mm_fmadd_ps(r1o, _mm_broadcast_ss(&*wp.add(4)), acc);
                    acc = _mm_fmadd_ps(r1e2, _mm_broadcast_ss(&*wp.add(5)), acc);
                    acc = _mm_fmadd_ps(r2e, _mm_broadcast_ss(&*wp.add(6)), acc);
                    acc = _mm_fmadd_ps(r2o, _mm_broadcast_ss(&*wp.add(7)), acc);
                    acc = _mm_fmadd_ps(r2e2, _mm_broadcast_ss(&*wp.add(8)), acc);
                    if relu {
                        acc = _mm_max_ps(acc, zero128);
                    }
                    _mm_storeu_ps(ops[r].add(row_off + ow), acc);
                }
                ow += 4;
            }

            // Scalar tail for remaining interior pixels
            while ow < ow_end {
                let c = ow * 2 - 1;
                let (v0, v1, v2) = (r0[c], r0[c + 1], r0[c + 2]);
                let (v3, v4, v5) = (r1[c], r1[c + 1], r1[c + 2]);
                let (v6, v7, v8) = (r2[c], r2[c + 1], r2[c + 2]);
                for (r, op) in ops.iter().enumerate() {
                    let w = w_slice[r];
                    let s = b[r]
                        + v0 * w[0]
                        + v1 * w[1]
                        + v2 * w[2]
                        + v3 * w[3]
                        + v4 * w[4]
                        + v5 * w[5]
                        + v6 * w[6]
                        + v7 * w[7]
                        + v8 * w[8];
                    *op.add(row_off + ow) = if relu && s < 0.0 { 0.0 } else { s };
                }
                ow += 1;
            }

            // Right border
            if ow_end < w_out {
                let ow = w_out - 1;
                let c = ow * 2 - 1;
                for (r, op) in ops.iter().enumerate() {
                    let w = w_slice[r];
                    let mut s = b[r] + r0[c] * w[0] + r1[c] * w[3] + r2[c] * w[6];
                    if c + 1 < w_in {
                        s += r0[c + 1] * w[1] + r1[c + 1] * w[4] + r2[c + 1] * w[7];
                    }
                    if c + 2 < w_in {
                        s += r0[c + 2] * w[2] + r1[c + 2] * w[5] + r2[c + 2] * w[8];
                    }
                    *op.add(row_off + ow) = if relu && s < 0.0 { 0.0 } else { s };
                }
            }
        } else {
            for ow in 0..w_out {
                let iw_base = (ow * 2) as isize - 1;
                let mut sums = b;
                for ki in 0..3 {
                    let ih_k = ih + ki as isize;
                    if ih_k < 0 || ih_k >= h_in as isize {
                        continue;
                    }
                    let in_row = (ih_k as usize) * w_in;
                    for kj in 0..3 {
                        let iw_k = iw_base + kj as isize;
                        if iw_k < 0 || iw_k >= w_in as isize {
                            continue;
                        }
                        let v = in_plane[in_row + iw_k as usize];
                        let kidx = ki * 3 + kj;
                        sums[0] += v * w_slice[0][kidx];
                        sums[1] += v * w_slice[1][kidx];
                        sums[2] += v * w_slice[2][kidx];
                        sums[3] += v * w_slice[3][kidx];
                    }
                }
                for (r, op) in ops.iter().enumerate() {
                    let s = sums[r];
                    *op.add(row_off + ow) = if relu && s < 0.0 { 0.0 } else { s };
                }
            }
        }
    }
}

/// Whole-plane hoisted AVX2 kernel for 3x3 stride-2 pad-1 depthwise convolutions (`conv.2`, `conv.5`).
/// Broadcasts bias and all 9 kernel weights ONCE per channel instead of once per output row.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn conv2d_3x3_s2_plane_avx2(
    in_plane: &[f32],
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    w: &[f32],
    b: f32,
    relu: bool,
    out_plane: &mut [f32],
) {
    use std::arch::x86_64::*;

    let (ws0, ws1, ws2, ws3, ws4, ws5, ws6, ws7, ws8) =
        (w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8]);

    let bv = _mm256_set1_ps(b);
    let zero = _mm256_setzero_ps();
    let w0 = _mm256_set1_ps(ws0);
    let w1 = _mm256_set1_ps(ws1);
    let w2 = _mm256_set1_ps(ws2);
    let w3 = _mm256_set1_ps(ws3);
    let w4 = _mm256_set1_ps(ws4);
    let w5 = _mm256_set1_ps(ws5);
    let w6 = _mm256_set1_ps(ws6);
    let w7 = _mm256_set1_ps(ws7);
    let w8 = _mm256_set1_ps(ws8);

    let bv128 = _mm256_castps256_ps128(bv);
    let zero128 = _mm_setzero_ps();

    let ow_end = if w_out >= 2 && (w_out - 1) * 2 + 1 < w_in {
        w_out
    } else {
        w_out.saturating_sub(1)
    };

    for oh in 0..h_out {
        let ih = (oh * 2) as isize - 1;
        let interior_h = ih >= 0 && (ih as usize + 2) < h_in;
        let out_row = &mut out_plane[oh * w_out..(oh + 1) * w_out];

        if interior_h && w_out >= 2 {
            let r0 = &in_plane[(ih as usize) * w_in..(ih as usize + 1) * w_in];
            let r1 = &in_plane[(ih as usize + 1) * w_in..(ih as usize + 2) * w_in];
            let r2 = &in_plane[(ih as usize + 2) * w_in..(ih as usize + 3) * w_in];

            // Left border (ow = 0)
            {
                let mut s = b + r0[0] * ws1 + r1[0] * ws4 + r2[0] * ws7;
                if w_in > 1 {
                    s += r0[1] * ws2 + r1[1] * ws5 + r2[1] * ws8;
                }
                out_row[0] = if relu && s < 0.0 { 0.0 } else { s };
            }

            let p0 = r0.as_ptr();
            let p1 = r1.as_ptr();
            let p2 = r2.as_ptr();
            let op = out_row.as_mut_ptr();
            let mut ow = 1usize;

            while ow + 8 <= ow_end && (ow * 2 - 1) + 18 <= w_in {
                let c = ow * 2 - 1;
                let (r0e, r0o, r0e2) = deinterleave_3tap_avx2(p0, c);
                let (r1e, r1o, r1e2) = deinterleave_3tap_avx2(p1, c);
                let (r2e, r2o, r2e2) = deinterleave_3tap_avx2(p2, c);

                let mut acc = bv;
                acc = _mm256_fmadd_ps(r0e, w0, acc);
                acc = _mm256_fmadd_ps(r0o, w1, acc);
                acc = _mm256_fmadd_ps(r0e2, w2, acc);
                acc = _mm256_fmadd_ps(r1e, w3, acc);
                acc = _mm256_fmadd_ps(r1o, w4, acc);
                acc = _mm256_fmadd_ps(r1e2, w5, acc);
                acc = _mm256_fmadd_ps(r2e, w6, acc);
                acc = _mm256_fmadd_ps(r2o, w7, acc);
                acc = _mm256_fmadd_ps(r2e2, w8, acc);

                if relu {
                    acc = _mm256_max_ps(acc, zero);
                }
                _mm256_storeu_ps(op.add(ow), acc);
                ow += 8;
            }

            while ow + 4 <= ow_end && (ow * 2 - 1) + 10 <= w_in {
                let c = ow * 2 - 1;
                let (r0e, r0o, r0e2) = deinterleave_3tap_sse(p0, c);
                let (r1e, r1o, r1e2) = deinterleave_3tap_sse(p1, c);
                let (r2e, r2o, r2e2) = deinterleave_3tap_sse(p2, c);

                let mut acc = bv128;
                acc = _mm_fmadd_ps(r0e, _mm256_castps256_ps128(w0), acc);
                acc = _mm_fmadd_ps(r0o, _mm256_castps256_ps128(w1), acc);
                acc = _mm_fmadd_ps(r0e2, _mm256_castps256_ps128(w2), acc);
                acc = _mm_fmadd_ps(r1e, _mm256_castps256_ps128(w3), acc);
                acc = _mm_fmadd_ps(r1o, _mm256_castps256_ps128(w4), acc);
                acc = _mm_fmadd_ps(r1e2, _mm256_castps256_ps128(w5), acc);
                acc = _mm_fmadd_ps(r2e, _mm256_castps256_ps128(w6), acc);
                acc = _mm_fmadd_ps(r2o, _mm256_castps256_ps128(w7), acc);
                acc = _mm_fmadd_ps(r2e2, _mm256_castps256_ps128(w8), acc);

                if relu {
                    acc = _mm_max_ps(acc, zero128);
                }
                _mm_storeu_ps(op.add(ow), acc);
                ow += 4;
            }

            while ow < ow_end {
                let c = ow * 2 - 1;
                let s = b
                    + r0[c] * ws0
                    + r0[c + 1] * ws1
                    + r0[c + 2] * ws2
                    + r1[c] * ws3
                    + r1[c + 1] * ws4
                    + r1[c + 2] * ws5
                    + r2[c] * ws6
                    + r2[c + 1] * ws7
                    + r2[c + 2] * ws8;
                *op.add(ow) = if relu && s < 0.0 { 0.0 } else { s };
                ow += 1;
            }

            if ow_end < w_out {
                let ow = w_out - 1;
                let c = ow * 2 - 1;
                let mut s = b + r0[c] * ws0 + r1[c] * ws3 + r2[c] * ws6;
                if c + 1 < w_in {
                    s += r0[c + 1] * ws1 + r1[c + 1] * ws4 + r2[c + 1] * ws7;
                }
                if c + 2 < w_in {
                    s += r0[c + 2] * ws2 + r1[c + 2] * ws5 + r2[c + 2] * ws8;
                }
                out_row[ow] = if relu && s < 0.0 { 0.0 } else { s };
            }
        } else {
            for ow in 0..w_out {
                let iw_base = (ow * 2) as isize - 1;
                let mut sum = b;
                for ki in 0..3 {
                    let ih_k = ih + ki as isize;
                    if ih_k < 0 || ih_k >= h_in as isize {
                        continue;
                    }
                    let row_off = (ih_k as usize) * w_in;
                    for kj in 0..3 {
                        let iw_k = iw_base + kj as isize;
                        if iw_k < 0 || iw_k >= w_in as isize {
                            continue;
                        }
                        sum += in_plane[row_off + iw_k as usize] * w[ki * 3 + kj];
                    }
                }
                out_row[ow] = if relu && sum < 0.0 { 0.0 } else { sum };
            }
        }
    }
}

/// Cache- and TLB-blocked 16-output-channel 1x1 pointwise convolution kernel (AVX2 + FMA).
///
/// Tiles spatial positions in blocks of `POS_TILE = 128` (512 B/channel) and input channels in
/// blocks of `IC_TILE = 32` (16 KB total input working set across 32 pages — fits inside both
/// the 32 KB L1D cache and 64-entry L1 DTLB), reusing each L1-resident input tile across 16
/// output channels (4x less L3/DRAM traffic than 4-oc unblocked streaming) while accumulating
/// `ic` in exact `0..c_in` order for numerical equivalence.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn conv2d_1x1_16oc_avx2(
    input: &[f32],
    w16: &[f32],
    bias16: Option<&[f32]>,
    out_planes: &mut [f32],
    c_in: usize,
    hw: usize,
    relu: bool,
) {
    use std::arch::x86_64::*;

    const OC_BLK: usize = 16;
    const POS_TILE: usize = 128;
    const IC_TILE: usize = 32;

    let mut tile = [0.0f32; OC_BLK * POS_TILE];
    let zero = _mm256_setzero_ps();
    let inp = input.as_ptr();
    let wp_base = w16.as_ptr();
    let op_base = out_planes.as_mut_ptr();
    let tp_base = tile.as_mut_ptr();

    let mut pos_base = 0usize;
    while pos_base < hw {
        let pos_len = (hw - pos_base).min(POS_TILE);

        // Initialize L1-resident accumulator tile with bias
        for r in 0..OC_BLK {
            let b = bias16.map_or(0.0, |v| v[r]);
            let bv = _mm256_set1_ps(b);
            let dst = tp_base.add(r * POS_TILE);
            let mut p = 0usize;
            while p + 8 <= pos_len {
                _mm256_storeu_ps(dst.add(p), bv);
                p += 8;
            }
            while p < pos_len {
                *dst.add(p) = b;
                p += 1;
            }
        }

        // Accumulate input channels in L1/TLB-resident blocks of IC_TILE = 32
        let mut ic_base = 0usize;
        while ic_base < c_in {
            let ic_end = (ic_base + IC_TILE).min(c_in);

            for oc4 in 0..4 {
                let r0 = oc4 * 4;
                let wp0 = wp_base.add(r0 * c_in);
                let wp1 = wp0.add(c_in);
                let wp2 = wp0.add(2 * c_in);
                let wp3 = wp0.add(3 * c_in);

                let tp0 = tp_base.add(r0 * POS_TILE);
                let tp1 = tp0.add(POS_TILE);
                let tp2 = tp0.add(2 * POS_TILE);
                let tp3 = tp0.add(3 * POS_TILE);

                let mut p = 0usize;
                while p + 16 <= pos_len {
                    let mut a0_0 = _mm256_loadu_ps(tp0.add(p));
                    let mut a0_1 = _mm256_loadu_ps(tp0.add(p + 8));
                    let mut a1_0 = _mm256_loadu_ps(tp1.add(p));
                    let mut a1_1 = _mm256_loadu_ps(tp1.add(p + 8));
                    let mut a2_0 = _mm256_loadu_ps(tp2.add(p));
                    let mut a2_1 = _mm256_loadu_ps(tp2.add(p + 8));
                    let mut a3_0 = _mm256_loadu_ps(tp3.add(p));
                    let mut a3_1 = _mm256_loadu_ps(tp3.add(p + 8));

                    let gpos = pos_base + p;
                    for ic in ic_base..ic_end {
                        let src = inp.add(ic * hw + gpos);
                        let x0 = _mm256_loadu_ps(src);
                        let x1 = _mm256_loadu_ps(src.add(8));

                        let w0 = _mm256_broadcast_ss(&*wp0.add(ic));
                        a0_0 = _mm256_fmadd_ps(x0, w0, a0_0);
                        a0_1 = _mm256_fmadd_ps(x1, w0, a0_1);

                        let w1 = _mm256_broadcast_ss(&*wp1.add(ic));
                        a1_0 = _mm256_fmadd_ps(x0, w1, a1_0);
                        a1_1 = _mm256_fmadd_ps(x1, w1, a1_1);

                        let w2 = _mm256_broadcast_ss(&*wp2.add(ic));
                        a2_0 = _mm256_fmadd_ps(x0, w2, a2_0);
                        a2_1 = _mm256_fmadd_ps(x1, w2, a2_1);

                        let w3 = _mm256_broadcast_ss(&*wp3.add(ic));
                        a3_0 = _mm256_fmadd_ps(x0, w3, a3_0);
                        a3_1 = _mm256_fmadd_ps(x1, w3, a3_1);
                    }

                    _mm256_storeu_ps(tp0.add(p), a0_0);
                    _mm256_storeu_ps(tp0.add(p + 8), a0_1);
                    _mm256_storeu_ps(tp1.add(p), a1_0);
                    _mm256_storeu_ps(tp1.add(p + 8), a1_1);
                    _mm256_storeu_ps(tp2.add(p), a2_0);
                    _mm256_storeu_ps(tp2.add(p + 8), a2_1);
                    _mm256_storeu_ps(tp3.add(p), a3_0);
                    _mm256_storeu_ps(tp3.add(p + 8), a3_1);
                    p += 16;
                }

                while p + 8 <= pos_len {
                    let mut a0 = _mm256_loadu_ps(tp0.add(p));
                    let mut a1 = _mm256_loadu_ps(tp1.add(p));
                    let mut a2 = _mm256_loadu_ps(tp2.add(p));
                    let mut a3 = _mm256_loadu_ps(tp3.add(p));

                    let gpos = pos_base + p;
                    for ic in ic_base..ic_end {
                        let x0 = _mm256_loadu_ps(inp.add(ic * hw + gpos));
                        a0 = _mm256_fmadd_ps(x0, _mm256_broadcast_ss(&*wp0.add(ic)), a0);
                        a1 = _mm256_fmadd_ps(x0, _mm256_broadcast_ss(&*wp1.add(ic)), a1);
                        a2 = _mm256_fmadd_ps(x0, _mm256_broadcast_ss(&*wp2.add(ic)), a2);
                        a3 = _mm256_fmadd_ps(x0, _mm256_broadcast_ss(&*wp3.add(ic)), a3);
                    }

                    _mm256_storeu_ps(tp0.add(p), a0);
                    _mm256_storeu_ps(tp1.add(p), a1);
                    _mm256_storeu_ps(tp2.add(p), a2);
                    _mm256_storeu_ps(tp3.add(p), a3);
                    p += 8;
                }

                while p < pos_len {
                    let mut s0 = *tp0.add(p);
                    let mut s1 = *tp1.add(p);
                    let mut s2 = *tp2.add(p);
                    let mut s3 = *tp3.add(p);
                    let gpos = pos_base + p;
                    for ic in ic_base..ic_end {
                        let x = *inp.add(ic * hw + gpos);
                        s0 += x * *wp0.add(ic);
                        s1 += x * *wp1.add(ic);
                        s2 += x * *wp2.add(ic);
                        s3 += x * *wp3.add(ic);
                    }
                    *tp0.add(p) = s0;
                    *tp1.add(p) = s1;
                    *tp2.add(p) = s2;
                    *tp3.add(p) = s3;
                    p += 1;
                }
            }

            ic_base = ic_end;
        }

        // Write completed tile out to `out_planes` with optional ReLU
        for r in 0..OC_BLK {
            let src = tp_base.add(r * POS_TILE);
            let dst = op_base.add(r * hw + pos_base);
            let mut p = 0usize;
            if relu {
                while p + 8 <= pos_len {
                    let v = _mm256_max_ps(_mm256_loadu_ps(src.add(p)), zero);
                    _mm256_storeu_ps(dst.add(p), v);
                    p += 8;
                }
                while p < pos_len {
                    *dst.add(p) = (*src.add(p)).max(0.0);
                    p += 1;
                }
            } else {
                while p + 8 <= pos_len {
                    _mm256_storeu_ps(dst.add(p), _mm256_loadu_ps(src.add(p)));
                    p += 8;
                }
                while p < pos_len {
                    *dst.add(p) = *src.add(p);
                    p += 1;
                }
            }
        }

        pos_base += pos_len;
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn conv2d_1x1_4oc_avx2(
    input: &[f32],
    w4: &[f32],
    bias4: Option<&[f32]>,
    out_planes: &mut [f32],
    c_in: usize,
    hw: usize,
    relu: bool,
) {
    use std::arch::x86_64::*;

    let b0 = bias4.map_or(0.0, |b| b[0]);
    let b1 = bias4.map_or(0.0, |b| b[1]);
    let b2 = bias4.map_or(0.0, |b| b[2]);
    let b3 = bias4.map_or(0.0, |b| b[3]);
    let bv0 = _mm256_set1_ps(b0);
    let bv1 = _mm256_set1_ps(b1);
    let bv2 = _mm256_set1_ps(b2);
    let bv3 = _mm256_set1_ps(b3);
    let zero = _mm256_setzero_ps();

    let inp = input.as_ptr();
    let wp0 = w4.as_ptr();
    let wp1 = wp0.add(c_in);
    let wp2 = wp0.add(2 * c_in);
    let wp3 = wp0.add(3 * c_in);

    let op0 = out_planes.as_mut_ptr();
    let op1 = op0.add(hw);
    let op2 = op0.add(2 * hw);
    let op3 = op0.add(3 * hw);

    let mut pos = 0usize;
    while pos + 16 <= hw {
        let mut a0_0 = bv0;
        let mut a0_1 = bv0;
        let mut a1_0 = bv1;
        let mut a1_1 = bv1;
        let mut a2_0 = bv2;
        let mut a2_1 = bv2;
        let mut a3_0 = bv3;
        let mut a3_1 = bv3;

        for ic in 0..c_in {
            let src = inp.add(ic * hw + pos);
            let x0 = _mm256_loadu_ps(src);
            let x1 = _mm256_loadu_ps(src.add(8));

            let w0 = _mm256_broadcast_ss(&*wp0.add(ic));
            a0_0 = _mm256_fmadd_ps(x0, w0, a0_0);
            a0_1 = _mm256_fmadd_ps(x1, w0, a0_1);

            let w1 = _mm256_broadcast_ss(&*wp1.add(ic));
            a1_0 = _mm256_fmadd_ps(x0, w1, a1_0);
            a1_1 = _mm256_fmadd_ps(x1, w1, a1_1);

            let w2 = _mm256_broadcast_ss(&*wp2.add(ic));
            a2_0 = _mm256_fmadd_ps(x0, w2, a2_0);
            a2_1 = _mm256_fmadd_ps(x1, w2, a2_1);

            let w3 = _mm256_broadcast_ss(&*wp3.add(ic));
            a3_0 = _mm256_fmadd_ps(x0, w3, a3_0);
            a3_1 = _mm256_fmadd_ps(x1, w3, a3_1);
        }

        if relu {
            a0_0 = _mm256_max_ps(a0_0, zero);
            a0_1 = _mm256_max_ps(a0_1, zero);
            a1_0 = _mm256_max_ps(a1_0, zero);
            a1_1 = _mm256_max_ps(a1_1, zero);
            a2_0 = _mm256_max_ps(a2_0, zero);
            a2_1 = _mm256_max_ps(a2_1, zero);
            a3_0 = _mm256_max_ps(a3_0, zero);
            a3_1 = _mm256_max_ps(a3_1, zero);
        }

        _mm256_storeu_ps(op0.add(pos), a0_0);
        _mm256_storeu_ps(op0.add(pos + 8), a0_1);
        _mm256_storeu_ps(op1.add(pos), a1_0);
        _mm256_storeu_ps(op1.add(pos + 8), a1_1);
        _mm256_storeu_ps(op2.add(pos), a2_0);
        _mm256_storeu_ps(op2.add(pos + 8), a2_1);
        _mm256_storeu_ps(op3.add(pos), a3_0);
        _mm256_storeu_ps(op3.add(pos + 8), a3_1);

        pos += 16;
    }

    while pos + 8 <= hw {
        let mut a0 = bv0;
        let mut a1 = bv1;
        let mut a2 = bv2;
        let mut a3 = bv3;

        for ic in 0..c_in {
            let x0 = _mm256_loadu_ps(inp.add(ic * hw + pos));
            a0 = _mm256_fmadd_ps(x0, _mm256_broadcast_ss(&*wp0.add(ic)), a0);
            a1 = _mm256_fmadd_ps(x0, _mm256_broadcast_ss(&*wp1.add(ic)), a1);
            a2 = _mm256_fmadd_ps(x0, _mm256_broadcast_ss(&*wp2.add(ic)), a2);
            a3 = _mm256_fmadd_ps(x0, _mm256_broadcast_ss(&*wp3.add(ic)), a3);
        }

        if relu {
            a0 = _mm256_max_ps(a0, zero);
            a1 = _mm256_max_ps(a1, zero);
            a2 = _mm256_max_ps(a2, zero);
            a3 = _mm256_max_ps(a3, zero);
        }

        _mm256_storeu_ps(op0.add(pos), a0);
        _mm256_storeu_ps(op1.add(pos), a1);
        _mm256_storeu_ps(op2.add(pos), a2);
        _mm256_storeu_ps(op3.add(pos), a3);
        pos += 8;
    }

    while pos < hw {
        let (mut s0, mut s1, mut s2, mut s3) = (b0, b1, b2, b3);
        for ic in 0..c_in {
            let x = *inp.add(ic * hw + pos);
            s0 += x * *wp0.add(ic);
            s1 += x * *wp1.add(ic);
            s2 += x * *wp2.add(ic);
            s3 += x * *wp3.add(ic);
        }
        if relu {
            s0 = s0.max(0.0);
            s1 = s1.max(0.0);
            s2 = s2.max(0.0);
            s3 = s3.max(0.0);
        }
        *op0.add(pos) = s0;
        *op1.add(pos) = s1;
        *op2.add(pos) = s2;
        *op3.add(pos) = s3;
        pos += 1;
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[inline]
unsafe fn deinterleave_3tap_neon(
    p: *const f32,
    c: usize,
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    let pair = vld2q_f32(p.add(c));
    let even = pair.0;
    let odd = pair.1;
    let even2 = vextq_f32::<1>(even, vdupq_n_f32(*p.add(c + 8)));
    (even, odd, even2)
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
unsafe fn conv2d_3x3_s2_4oc_c1_neon(
    in_plane: &[f32],
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    w4: &[f32],
    bias4: Option<&[f32]>,
    relu: bool,
    out_planes: &mut [f32],
) {
    use std::arch::aarch64::*;

    let out_hw = h_out * w_out;
    let zero = vdupq_n_f32(0.0);
    let b = [
        bias4.map_or(0.0, |v| v[0]),
        bias4.map_or(0.0, |v| v[1]),
        bias4.map_or(0.0, |v| v[2]),
        bias4.map_or(0.0, |v| v[3]),
    ];
    let bv = [
        vdupq_n_f32(b[0]),
        vdupq_n_f32(b[1]),
        vdupq_n_f32(b[2]),
        vdupq_n_f32(b[3]),
    ];

    let op0 = out_planes.as_mut_ptr();
    let ops = [
        op0,
        op0.add(out_hw),
        op0.add(2 * out_hw),
        op0.add(3 * out_hw),
    ];
    let w_slice = [&w4[0..9], &w4[9..18], &w4[18..27], &w4[27..36]];

    let ow_end = if w_out >= 2 && (w_out - 1) * 2 + 1 < w_in {
        w_out
    } else {
        w_out.saturating_sub(1)
    };

    for oh in 0..h_out {
        let ih = (oh * 2) as isize - 1;
        let interior_h = ih >= 0 && (ih as usize + 2) < h_in;
        let row_off = oh * w_out;

        if interior_h && w_out >= 2 {
            let r0 = &in_plane[(ih as usize) * w_in..(ih as usize + 1) * w_in];
            let r1 = &in_plane[(ih as usize + 1) * w_in..(ih as usize + 2) * w_in];
            let r2 = &in_plane[(ih as usize + 2) * w_in..(ih as usize + 3) * w_in];

            for (r, op) in ops.iter().enumerate() {
                let w = w_slice[r];
                let mut s = b[r] + r0[0] * w[1] + r1[0] * w[4] + r2[0] * w[7];
                if w_in > 1 {
                    s += r0[1] * w[2] + r1[1] * w[5] + r2[1] * w[8];
                }
                *op.add(row_off) = if relu && s < 0.0 { 0.0 } else { s };
            }

            let p0 = r0.as_ptr();
            let p1 = r1.as_ptr();
            let p2 = r2.as_ptr();
            let mut ow = 1usize;
            while ow + 4 <= ow_end && (ow * 2 - 1) + 9 <= w_in {
                let c = ow * 2 - 1;
                let (r0e, r0o, r0e2) = deinterleave_3tap_neon(p0, c);
                let (r1e, r1o, r1e2) = deinterleave_3tap_neon(p1, c);
                let (r2e, r2o, r2e2) = deinterleave_3tap_neon(p2, c);

                for r in 0..4 {
                    let w = w_slice[r];
                    let mut acc = bv[r];
                    acc = vfmaq_n_f32(acc, r0e, w[0]);
                    acc = vfmaq_n_f32(acc, r0o, w[1]);
                    acc = vfmaq_n_f32(acc, r0e2, w[2]);
                    acc = vfmaq_n_f32(acc, r1e, w[3]);
                    acc = vfmaq_n_f32(acc, r1o, w[4]);
                    acc = vfmaq_n_f32(acc, r1e2, w[5]);
                    acc = vfmaq_n_f32(acc, r2e, w[6]);
                    acc = vfmaq_n_f32(acc, r2o, w[7]);
                    acc = vfmaq_n_f32(acc, r2e2, w[8]);
                    if relu {
                        acc = vmaxq_f32(acc, zero);
                    }
                    vst1q_f32(ops[r].add(row_off + ow), acc);
                }
                ow += 4;
            }

            while ow < ow_end {
                let c = ow * 2 - 1;
                let (v0, v1, v2) = (r0[c], r0[c + 1], r0[c + 2]);
                let (v3, v4, v5) = (r1[c], r1[c + 1], r1[c + 2]);
                let (v6, v7, v8) = (r2[c], r2[c + 1], r2[c + 2]);
                for (r, op) in ops.iter().enumerate() {
                    let w = w_slice[r];
                    let s = b[r]
                        + v0 * w[0]
                        + v1 * w[1]
                        + v2 * w[2]
                        + v3 * w[3]
                        + v4 * w[4]
                        + v5 * w[5]
                        + v6 * w[6]
                        + v7 * w[7]
                        + v8 * w[8];
                    *op.add(row_off + ow) = if relu && s < 0.0 { 0.0 } else { s };
                }
                ow += 1;
            }

            if ow_end < w_out {
                let ow = w_out - 1;
                let c = ow * 2 - 1;
                for (r, op) in ops.iter().enumerate() {
                    let w = w_slice[r];
                    let mut s = b[r] + r0[c] * w[0] + r1[c] * w[3] + r2[c] * w[6];
                    if c + 1 < w_in {
                        s += r0[c + 1] * w[1] + r1[c + 1] * w[4] + r2[c + 1] * w[7];
                    }
                    if c + 2 < w_in {
                        s += r0[c + 2] * w[2] + r1[c + 2] * w[5] + r2[c + 2] * w[8];
                    }
                    *op.add(row_off + ow) = if relu && s < 0.0 { 0.0 } else { s };
                }
            }
        } else {
            for ow in 0..w_out {
                let iw_base = (ow * 2) as isize - 1;
                let mut sums = b;
                for ki in 0..3 {
                    let ih_k = ih + ki as isize;
                    if ih_k < 0 || ih_k >= h_in as isize {
                        continue;
                    }
                    let in_row = (ih_k as usize) * w_in;
                    for kj in 0..3 {
                        let iw_k = iw_base + kj as isize;
                        if iw_k < 0 || iw_k >= w_in as isize {
                            continue;
                        }
                        let v = in_plane[in_row + iw_k as usize];
                        let kidx = ki * 3 + kj;
                        sums[0] += v * w_slice[0][kidx];
                        sums[1] += v * w_slice[1][kidx];
                        sums[2] += v * w_slice[2][kidx];
                        sums[3] += v * w_slice[3][kidx];
                    }
                }
                for (r, op) in ops.iter().enumerate() {
                    let s = sums[r];
                    *op.add(row_off + ow) = if relu && s < 0.0 { 0.0 } else { s };
                }
            }
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
unsafe fn conv2d_3x3_s2_plane_neon(
    in_plane: &[f32],
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    w: &[f32],
    b: f32,
    relu: bool,
    out_plane: &mut [f32],
) {
    use std::arch::aarch64::*;

    let (ws0, ws1, ws2, ws3, ws4, ws5, ws6, ws7, ws8) =
        (w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8]);
    let bv = vdupq_n_f32(b);
    let zero = vdupq_n_f32(0.0);

    let ow_end = if w_out >= 2 && (w_out - 1) * 2 + 1 < w_in {
        w_out
    } else {
        w_out.saturating_sub(1)
    };

    for oh in 0..h_out {
        let ih = (oh * 2) as isize - 1;
        let interior_h = ih >= 0 && (ih as usize + 2) < h_in;
        let out_row = &mut out_plane[oh * w_out..(oh + 1) * w_out];

        if interior_h && w_out >= 2 {
            let r0 = &in_plane[(ih as usize) * w_in..(ih as usize + 1) * w_in];
            let r1 = &in_plane[(ih as usize + 1) * w_in..(ih as usize + 2) * w_in];
            let r2 = &in_plane[(ih as usize + 2) * w_in..(ih as usize + 3) * w_in];

            {
                let mut s = b + r0[0] * ws1 + r1[0] * ws4 + r2[0] * ws7;
                if w_in > 1 {
                    s += r0[1] * ws2 + r1[1] * ws5 + r2[1] * ws8;
                }
                out_row[0] = if relu && s < 0.0 { 0.0 } else { s };
            }

            let p0 = r0.as_ptr();
            let p1 = r1.as_ptr();
            let p2 = r2.as_ptr();
            let op = out_row.as_mut_ptr();
            let mut ow = 1usize;

            while ow + 4 <= ow_end && (ow * 2 - 1) + 9 <= w_in {
                let c = ow * 2 - 1;
                let (r0e, r0o, r0e2) = deinterleave_3tap_neon(p0, c);
                let (r1e, r1o, r1e2) = deinterleave_3tap_neon(p1, c);
                let (r2e, r2o, r2e2) = deinterleave_3tap_neon(p2, c);

                let mut acc = bv;
                acc = vfmaq_n_f32(acc, r0e, ws0);
                acc = vfmaq_n_f32(acc, r0o, ws1);
                acc = vfmaq_n_f32(acc, r0e2, ws2);
                acc = vfmaq_n_f32(acc, r1e, ws3);
                acc = vfmaq_n_f32(acc, r1o, ws4);
                acc = vfmaq_n_f32(acc, r1e2, ws5);
                acc = vfmaq_n_f32(acc, r2e, ws6);
                acc = vfmaq_n_f32(acc, r2o, ws7);
                acc = vfmaq_n_f32(acc, r2e2, ws8);

                if relu {
                    acc = vmaxq_f32(acc, zero);
                }
                vst1q_f32(op.add(ow), acc);
                ow += 4;
            }

            while ow < ow_end {
                let c = ow * 2 - 1;
                let s = b
                    + r0[c] * ws0
                    + r0[c + 1] * ws1
                    + r0[c + 2] * ws2
                    + r1[c] * ws3
                    + r1[c + 1] * ws4
                    + r1[c + 2] * ws5
                    + r2[c] * ws6
                    + r2[c + 1] * ws7
                    + r2[c + 2] * ws8;
                *op.add(ow) = if relu && s < 0.0 { 0.0 } else { s };
                ow += 1;
            }

            if ow_end < w_out {
                let ow = w_out - 1;
                let c = ow * 2 - 1;
                let mut s = b + r0[c] * ws0 + r1[c] * ws3 + r2[c] * ws6;
                if c + 1 < w_in {
                    s += r0[c + 1] * ws1 + r1[c + 1] * ws4 + r2[c + 1] * ws7;
                }
                if c + 2 < w_in {
                    s += r0[c + 2] * ws2 + r1[c + 2] * ws5 + r2[c + 2] * ws8;
                }
                out_row[ow] = if relu && s < 0.0 { 0.0 } else { s };
            }
        } else {
            for ow in 0..w_out {
                let iw_base = (ow * 2) as isize - 1;
                let mut sum = b;
                for ki in 0..3 {
                    let ih_k = ih + ki as isize;
                    if ih_k < 0 || ih_k >= h_in as isize {
                        continue;
                    }
                    let row_off = (ih_k as usize) * w_in;
                    for kj in 0..3 {
                        let iw_k = iw_base + kj as isize;
                        if iw_k < 0 || iw_k >= w_in as isize {
                            continue;
                        }
                        sum += in_plane[row_off + iw_k as usize] * w[ki * 3 + kj];
                    }
                }
                out_row[ow] = if relu && sum < 0.0 { 0.0 } else { sum };
            }
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
unsafe fn conv2d_1x1_16oc_neon(
    input: &[f32],
    w16: &[f32],
    bias16: Option<&[f32]>,
    out_planes: &mut [f32],
    c_in: usize,
    hw: usize,
    relu: bool,
) {
    use std::arch::aarch64::*;

    const OC_BLK: usize = 16;
    const POS_TILE: usize = 128;
    const IC_TILE: usize = 32;

    let mut tile = [0.0f32; OC_BLK * POS_TILE];
    let zero = vdupq_n_f32(0.0);
    let inp = input.as_ptr();
    let wp_base = w16.as_ptr();
    let op_base = out_planes.as_mut_ptr();
    let tp_base = tile.as_mut_ptr();

    let mut pos_base = 0usize;
    while pos_base < hw {
        let pos_len = (hw - pos_base).min(POS_TILE);

        for r in 0..OC_BLK {
            let b = bias16.map_or(0.0, |v| v[r]);
            let bv = vdupq_n_f32(b);
            let dst = tp_base.add(r * POS_TILE);
            let mut p = 0usize;
            while p + 4 <= pos_len {
                vst1q_f32(dst.add(p), bv);
                p += 4;
            }
            while p < pos_len {
                *dst.add(p) = b;
                p += 1;
            }
        }

        let mut ic_base = 0usize;
        while ic_base < c_in {
            let ic_end = (ic_base + IC_TILE).min(c_in);

            for oc4 in 0..4 {
                let r0 = oc4 * 4;
                let wp0 = wp_base.add(r0 * c_in);
                let wp1 = wp0.add(c_in);
                let wp2 = wp0.add(2 * c_in);
                let wp3 = wp0.add(3 * c_in);

                let tp0 = tp_base.add(r0 * POS_TILE);
                let tp1 = tp0.add(POS_TILE);
                let tp2 = tp0.add(2 * POS_TILE);
                let tp3 = tp0.add(3 * POS_TILE);

                let mut p = 0usize;
                while p + 8 <= pos_len {
                    let mut a0_0 = vld1q_f32(tp0.add(p));
                    let mut a0_1 = vld1q_f32(tp0.add(p + 4));
                    let mut a1_0 = vld1q_f32(tp1.add(p));
                    let mut a1_1 = vld1q_f32(tp1.add(p + 4));
                    let mut a2_0 = vld1q_f32(tp2.add(p));
                    let mut a2_1 = vld1q_f32(tp2.add(p + 4));
                    let mut a3_0 = vld1q_f32(tp3.add(p));
                    let mut a3_1 = vld1q_f32(tp3.add(p + 4));

                    let gpos = pos_base + p;
                    for ic in ic_base..ic_end {
                        let src = inp.add(ic * hw + gpos);
                        let x0 = vld1q_f32(src);
                        let x1 = vld1q_f32(src.add(4));

                        let w0 = *wp0.add(ic);
                        a0_0 = vfmaq_n_f32(a0_0, x0, w0);
                        a0_1 = vfmaq_n_f32(a0_1, x1, w0);

                        let w1 = *wp1.add(ic);
                        a1_0 = vfmaq_n_f32(a1_0, x0, w1);
                        a1_1 = vfmaq_n_f32(a1_1, x1, w1);

                        let w2 = *wp2.add(ic);
                        a2_0 = vfmaq_n_f32(a2_0, x0, w2);
                        a2_1 = vfmaq_n_f32(a2_1, x1, w2);

                        let w3 = *wp3.add(ic);
                        a3_0 = vfmaq_n_f32(a3_0, x0, w3);
                        a3_1 = vfmaq_n_f32(a3_1, x1, w3);
                    }

                    vst1q_f32(tp0.add(p), a0_0);
                    vst1q_f32(tp0.add(p + 4), a0_1);
                    vst1q_f32(tp1.add(p), a1_0);
                    vst1q_f32(tp1.add(p + 4), a1_1);
                    vst1q_f32(tp2.add(p), a2_0);
                    vst1q_f32(tp2.add(p + 4), a2_1);
                    vst1q_f32(tp3.add(p), a3_0);
                    vst1q_f32(tp3.add(p + 4), a3_1);
                    p += 8;
                }

                while p + 4 <= pos_len {
                    let mut a0 = vld1q_f32(tp0.add(p));
                    let mut a1 = vld1q_f32(tp1.add(p));
                    let mut a2 = vld1q_f32(tp2.add(p));
                    let mut a3 = vld1q_f32(tp3.add(p));

                    let gpos = pos_base + p;
                    for ic in ic_base..ic_end {
                        let x0 = vld1q_f32(inp.add(ic * hw + gpos));
                        a0 = vfmaq_n_f32(a0, x0, *wp0.add(ic));
                        a1 = vfmaq_n_f32(a1, x0, *wp1.add(ic));
                        a2 = vfmaq_n_f32(a2, x0, *wp2.add(ic));
                        a3 = vfmaq_n_f32(a3, x0, *wp3.add(ic));
                    }

                    vst1q_f32(tp0.add(p), a0);
                    vst1q_f32(tp1.add(p), a1);
                    vst1q_f32(tp2.add(p), a2);
                    vst1q_f32(tp3.add(p), a3);
                    p += 4;
                }

                while p < pos_len {
                    let mut s0 = *tp0.add(p);
                    let mut s1 = *tp1.add(p);
                    let mut s2 = *tp2.add(p);
                    let mut s3 = *tp3.add(p);
                    let gpos = pos_base + p;
                    for ic in ic_base..ic_end {
                        let x = *inp.add(ic * hw + gpos);
                        s0 += x * *wp0.add(ic);
                        s1 += x * *wp1.add(ic);
                        s2 += x * *wp2.add(ic);
                        s3 += x * *wp3.add(ic);
                    }
                    *tp0.add(p) = s0;
                    *tp1.add(p) = s1;
                    *tp2.add(p) = s2;
                    *tp3.add(p) = s3;
                    p += 1;
                }
            }

            ic_base = ic_end;
        }

        for r in 0..OC_BLK {
            let src = tp_base.add(r * POS_TILE);
            let dst = op_base.add(r * hw + pos_base);
            let mut p = 0usize;
            if relu {
                while p + 4 <= pos_len {
                    vst1q_f32(dst.add(p), vmaxq_f32(vld1q_f32(src.add(p)), zero));
                    p += 4;
                }
                while p < pos_len {
                    *dst.add(p) = (*src.add(p)).max(0.0);
                    p += 1;
                }
            } else {
                while p + 4 <= pos_len {
                    vst1q_f32(dst.add(p), vld1q_f32(src.add(p)));
                    p += 4;
                }
                while p < pos_len {
                    *dst.add(p) = *src.add(p);
                    p += 1;
                }
            }
        }

        pos_base += pos_len;
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
unsafe fn conv2d_1x1_4oc_neon(
    input: &[f32],
    w4: &[f32],
    bias4: Option<&[f32]>,
    out_planes: &mut [f32],
    c_in: usize,
    hw: usize,
    relu: bool,
) {
    use std::arch::aarch64::*;

    let b0 = bias4.map_or(0.0, |b| b[0]);
    let b1 = bias4.map_or(0.0, |b| b[1]);
    let b2 = bias4.map_or(0.0, |b| b[2]);
    let b3 = bias4.map_or(0.0, |b| b[3]);
    let bv0 = vdupq_n_f32(b0);
    let bv1 = vdupq_n_f32(b1);
    let bv2 = vdupq_n_f32(b2);
    let bv3 = vdupq_n_f32(b3);
    let zero = vdupq_n_f32(0.0);

    let inp = input.as_ptr();
    let wp0 = w4.as_ptr();
    let wp1 = wp0.add(c_in);
    let wp2 = wp0.add(2 * c_in);
    let wp3 = wp0.add(3 * c_in);

    let op0 = out_planes.as_mut_ptr();
    let op1 = op0.add(hw);
    let op2 = op0.add(2 * hw);
    let op3 = op0.add(3 * hw);

    let mut pos = 0usize;
    while pos + 8 <= hw {
        let mut a0_0 = bv0;
        let mut a0_1 = bv0;
        let mut a1_0 = bv1;
        let mut a1_1 = bv1;
        let mut a2_0 = bv2;
        let mut a2_1 = bv2;
        let mut a3_0 = bv3;
        let mut a3_1 = bv3;

        for ic in 0..c_in {
            let src = inp.add(ic * hw + pos);
            let x0 = vld1q_f32(src);
            let x1 = vld1q_f32(src.add(4));

            let w0 = *wp0.add(ic);
            a0_0 = vfmaq_n_f32(a0_0, x0, w0);
            a0_1 = vfmaq_n_f32(a0_1, x1, w0);

            let w1 = *wp1.add(ic);
            a1_0 = vfmaq_n_f32(a1_0, x0, w1);
            a1_1 = vfmaq_n_f32(a1_1, x1, w1);

            let w2 = *wp2.add(ic);
            a2_0 = vfmaq_n_f32(a2_0, x0, w2);
            a2_1 = vfmaq_n_f32(a2_1, x1, w2);

            let w3 = *wp3.add(ic);
            a3_0 = vfmaq_n_f32(a3_0, x0, w3);
            a3_1 = vfmaq_n_f32(a3_1, x1, w3);
        }

        if relu {
            a0_0 = vmaxq_f32(a0_0, zero);
            a0_1 = vmaxq_f32(a0_1, zero);
            a1_0 = vmaxq_f32(a1_0, zero);
            a1_1 = vmaxq_f32(a1_1, zero);
            a2_0 = vmaxq_f32(a2_0, zero);
            a2_1 = vmaxq_f32(a2_1, zero);
            a3_0 = vmaxq_f32(a3_0, zero);
            a3_1 = vmaxq_f32(a3_1, zero);
        }

        vst1q_f32(op0.add(pos), a0_0);
        vst1q_f32(op0.add(pos + 4), a0_1);
        vst1q_f32(op1.add(pos), a1_0);
        vst1q_f32(op1.add(pos + 4), a1_1);
        vst1q_f32(op2.add(pos), a2_0);
        vst1q_f32(op2.add(pos + 4), a2_1);
        vst1q_f32(op3.add(pos), a3_0);
        vst1q_f32(op3.add(pos + 4), a3_1);
        pos += 8;
    }

    while pos + 4 <= hw {
        let mut a0 = bv0;
        let mut a1 = bv1;
        let mut a2 = bv2;
        let mut a3 = bv3;

        for ic in 0..c_in {
            let x0 = vld1q_f32(inp.add(ic * hw + pos));
            a0 = vfmaq_n_f32(a0, x0, *wp0.add(ic));
            a1 = vfmaq_n_f32(a1, x0, *wp1.add(ic));
            a2 = vfmaq_n_f32(a2, x0, *wp2.add(ic));
            a3 = vfmaq_n_f32(a3, x0, *wp3.add(ic));
        }

        if relu {
            a0 = vmaxq_f32(a0, zero);
            a1 = vmaxq_f32(a1, zero);
            a2 = vmaxq_f32(a2, zero);
            a3 = vmaxq_f32(a3, zero);
        }

        vst1q_f32(op0.add(pos), a0);
        vst1q_f32(op1.add(pos), a1);
        vst1q_f32(op2.add(pos), a2);
        vst1q_f32(op3.add(pos), a3);
        pos += 4;
    }

    while pos < hw {
        let (mut s0, mut s1, mut s2, mut s3) = (b0, b1, b2, b3);
        for ic in 0..c_in {
            let x = *inp.add(ic * hw + pos);
            s0 += x * *wp0.add(ic);
            s1 += x * *wp1.add(ic);
            s2 += x * *wp2.add(ic);
            s3 += x * *wp3.add(ic);
        }
        if relu {
            s0 = s0.max(0.0);
            s1 = s1.max(0.0);
            s2 = s2.max(0.0);
            s3 = s3.max(0.0);
        }
        *op0.add(pos) = s0;
        *op1.add(pos) = s1;
        *op2.add(pos) = s2;
        *op3.add(pos) = s3;
        pos += 1;
    }
}
