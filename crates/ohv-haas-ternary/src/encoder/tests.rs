use super::conformer::{depthwise_conv_1d_folded, layer_norm_row_scalar};
use super::conv2d::conv2d;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use super::simd_kernels::run_attn_head_avx2;
use super::simd_kernels::silu;
use super::*;

/// Literal PyTorch `F.pad(bd, (1, 0)) -> view(2T, T) -> [1:, :] -> view(T, 2T-1) -> [:, :T]`
fn literal_rel_shift(bd_raw: &[f32], t: usize) -> Vec<f32> {
    let cols = 2 * t - 1;
    let pad_cols = 2 * t;
    let mut padded = vec![0.0_f32; t * pad_cols];
    for i in 0..t {
        for m in 0..cols {
            padded[i * pad_cols + (m + 1)] = bd_raw[i * cols + m];
        }
    }
    // Reshape to (2T, T), drop row 0 -> starts at flat offset T, then reshape to (T, 2T - 1)
    let dropped = &padded[t..];
    let mut out = vec![0.0_f32; t * t];
    for i in 0..t {
        for j in 0..t {
            out[i * t + j] = dropped[i * cols + j];
        }
    }
    out
}

#[test]
fn test_rel_shift_index_matches_pad_reshape_slice() {
    for t in [1usize, 2, 3, 5, 17] {
        let cols = 2 * t - 1;
        let bd_raw: Vec<f32> = (0..t * cols).map(|v| (v as f32) * 0.25 - 3.0).collect();
        let expected = literal_rel_shift(&bd_raw, t);
        for i in 0..t {
            for j in 0..t {
                let m = (t - 1) + j - i;
                let actual = bd_raw[i * cols + m];
                assert_eq!(
                    actual,
                    expected[i * t + j],
                    "mismatch at t={t}, i={i}, j={j}"
                );
            }
        }
    }
}

#[test]
fn test_sinusoidal_positions_center_and_symmetry() {
    let n = 5;
    let d = 16;
    let pe = sinusoidal_positions(n, d);
    assert_eq!(pe.len(), (2 * n - 1) * d);

    let center = n - 1;
    for i in 0..(d / 2) {
        assert!(pe[center * d + 2 * i].abs() < 1e-6);
        assert!((pe[center * d + 2 * i + 1] - 1.0).abs() < 1e-6);
    }

    for offset in 1..n {
        let pos = center - offset;
        let neg = center + offset;
        for i in 0..(d / 2) {
            assert!((pe[pos * d + 2 * i] + pe[neg * d + 2 * i]).abs() < 1e-5);
            assert!((pe[pos * d + 2 * i + 1] - pe[neg * d + 2 * i + 1]).abs() < 1e-5);
        }
    }

    // Verify slicing a larger precomputed table matches direct generation exactly.
    let full = sinusoidal_positions(16, d);
    let start = (16 - n) * d;
    let end = (16 + n - 1) * d;
    assert_eq!(&full[start..end], &pe[..]);
}

#[test]
fn test_conv2d_stride2_pad1_and_depthwise() {
    // 1x1x4x4 input with 1-channel 3x3 all-ones kernel, stride=2, pad=1
    let input = vec![1.0_f32; 16];
    let layer = Conv2dLayer {
        weight: vec![1.0_f32; 9],
        bias: Some(vec![0.5]),
        c_out: 1,
        c_in_per_group: 1,
        kh: 3,
        kw: 3,
        stride: 2,
        padding: 1,
        groups: 1,
        relu: true,
    };
    let (out, h_out, w_out) = conv2d(&input, 1, 4, 4, &layer).unwrap();
    assert_eq!((h_out, w_out), (2, 2));
    // (0,0) sees 2x2=4; (0,2) sees 2x3=6; (2,0) sees 3x2=6; (2,2) sees 3x3=9; +0.5 bias
    assert_eq!(out, vec![4.5, 6.5, 6.5, 9.5]);

    // Larger 1x1x10x40 input with c_out=4 to exercise the fused 4-oc AVX2 conv.0 path.
    let h_in = 10usize;
    let w_in = 40usize;
    let big_in: Vec<f32> = (0..h_in * w_in)
        .map(|i| ((i as f32) * 0.17).sin() * 2.0 - 0.3)
        .collect();
    let w_big: Vec<f32> = (0..36).map(|i| ((i as f32) * 0.37).cos() * 0.5).collect();
    let b_big = vec![0.25, -0.1, 0.05, 0.4];
    let layer_big = Conv2dLayer {
        weight: w_big.clone(),
        bias: Some(b_big.clone()),
        c_out: 4,
        c_in_per_group: 1,
        kh: 3,
        kw: 3,
        stride: 2,
        padding: 1,
        groups: 1,
        relu: true,
    };
    let (actual, ho, wo) = conv2d(&big_in, 1, h_in, w_in, &layer_big).unwrap();
    assert_eq!((ho, wo), (5, 20));
    for oc in 0..4 {
        for oh in 0..ho {
            for ow in 0..wo {
                let mut sum = b_big[oc];
                for ki in 0..3 {
                    let ih = (oh * 2) as isize - 1 + ki as isize;
                    if ih < 0 || ih >= h_in as isize {
                        continue;
                    }
                    for kj in 0..3 {
                        let iw = (ow * 2) as isize - 1 + kj as isize;
                        if iw < 0 || iw >= w_in as isize {
                            continue;
                        }
                        sum +=
                            big_in[ih as usize * w_in + iw as usize] * w_big[oc * 9 + ki * 3 + kj];
                    }
                }
                let expected = sum.max(0.0);
                let got = actual[oc * ho * wo + oh * wo + ow];
                assert!(
                    (got - expected).abs() < 1e-5,
                    "conv2d mismatch at oc={oc} ({oh},{ow}): {got} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn test_layer_norm_matches_scalar_reference() {
    let seq_len = 5;
    let d_model = 1024;
    let x: Vec<f32> = (0..seq_len * d_model)
        .map(|i| ((i as f32) * 0.031).sin() * 3.5 + ((i as f32) * 0.007).cos())
        .collect();
    let ln = LayerNormWeights {
        weight: (0..d_model).map(|i| 0.5 + (i as f32) * 0.001).collect(),
        bias: (0..d_model).map(|i| -0.25 + (i as f32) * 0.0005).collect(),
    };

    let mut actual = vec![0.0_f32; seq_len * d_model];
    layer_norm(&x, seq_len, d_model, &ln, &mut actual);

    let mut expected = vec![0.0_f32; seq_len * d_model];
    for t in 0..seq_len {
        layer_norm_row_scalar(
            &x[t * d_model..(t + 1) * d_model],
            &ln.weight,
            &ln.bias,
            &mut expected[t * d_model..(t + 1) * d_model],
        );
    }

    let max_diff = actual
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff < 1e-5, "layer_norm max diff {max_diff} >= 1e-5");
}

#[test]
fn test_folded_batch_norm_matches_unfolded_depthwise_conv() {
    let seq_len = 12;
    let d_model = 64;
    let kernel_size = 9;
    let pad = kernel_size / 2;

    let glu: Vec<f32> = (0..seq_len * d_model)
        .map(|i| ((i as f32) * 0.11).sin() * 1.7)
        .collect();
    let dw_raw: Vec<f32> = (0..d_model * kernel_size)
        .map(|i| ((i as f32) * 0.23).cos() * 0.4)
        .collect();
    let dw_bias: Vec<f32> = (0..d_model).map(|i| (i as f32) * 0.01 - 0.3).collect();
    let bn_weight: Vec<f32> = (0..d_model).map(|i| 0.8 + (i as f32) * 0.005).collect();
    let bn_bias: Vec<f32> = (0..d_model).map(|i| -0.1 + (i as f32) * 0.002).collect();
    let bn_mean: Vec<f32> = (0..d_model)
        .map(|i| ((i as f32) * 0.3).sin() * 0.5)
        .collect();
    let bn_var: Vec<f32> = (0..d_model).map(|i| 0.2 + (i as f32) * 0.03).collect();

    let (dw_kd_folded, fused_bias) = fold_depthwise_bn(
        &dw_raw,
        Some(&dw_bias),
        kernel_size,
        d_model,
        &bn_weight,
        &bn_bias,
        &bn_mean,
        &bn_var,
    );

    let mut max_diff = 0.0_f32;
    for t in 0..seq_len {
        for c in 0..d_model {
            // Unfolded reference: conv -> BN -> SiLU
            let mut conv_val = dw_bias[c];
            for ki in 0..kernel_size {
                let ti = t as isize + ki as isize - pad as isize;
                if ti >= 0 && ti < seq_len as isize {
                    conv_val += glu[ti as usize * d_model + c] * dw_raw[c * kernel_size + ki];
                }
            }
            let bn_scale = bn_weight[c] / (bn_var[c] + BATCH_NORM_EPS).sqrt();
            let bn_shift = bn_bias[c] - bn_mean[c] * bn_scale;
            let ref_val = silu(conv_val * bn_scale + bn_shift);

            // Folded path: fused_bias + sum(glu * dw_kd_folded) -> SiLU
            let mut folded_val = fused_bias[c];
            for ki in 0..kernel_size {
                let ti = t as isize + ki as isize - pad as isize;
                if ti >= 0 && ti < seq_len as isize {
                    folded_val += glu[ti as usize * d_model + c] * dw_kd_folded[ki * d_model + c];
                }
            }
            let act_val = silu(folded_val);

            max_diff = max_diff.max((ref_val - act_val).abs());
        }
    }
    assert!(max_diff < 1e-5, "folded BN max diff {max_diff} >= 1e-5");
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[test]
fn test_attn_head_4q_avx2_matches_scalar_reference() {
    if !(std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma"))
    {
        return;
    }
    let d_model = D_MODEL;
    let scale = (HEAD_DIM as f32).powf(-0.5);
    for (seq_len, valid_j) in [(1, 1), (3, 2), (4, 4), (7, 5), (19, 17)] {
        let pos_len = 2 * seq_len - 1;
        let q: Vec<f32> = (0..seq_len * d_model)
            .map(|i| ((i as f32) * 0.017).sin() * 0.5)
            .collect();
        let k_h: Vec<f32> = (0..seq_len * HEAD_DIM)
            .map(|i| ((i as f32) * 0.023).cos() * 0.5)
            .collect();
        let v_h: Vec<f32> = (0..seq_len * HEAD_DIM)
            .map(|i| ((i as f32) * 0.013).sin() * 0.8)
            .collect();
        let p_h: Vec<f32> = (0..pos_len * HEAD_DIM)
            .map(|i| ((i as f32) * 0.019).cos() * 0.3)
            .collect();
        let bias_u: Vec<f32> = (0..HEAD_DIM).map(|i| (i as f32) * 0.002 - 0.1).collect();
        let bias_v: Vec<f32> = (0..HEAD_DIM).map(|i| 0.1 - (i as f32) * 0.002).collect();

        let h_off = HEAD_DIM; // test non-zero head offset
        let mut concat_avx2 = vec![0.0_f32; seq_len * d_model];
        let mut scores_4 = vec![0.0_f32; 4 * seq_len];

        // SAFETY: AVX2 + FMA checked above.
        unsafe {
            run_attn_head_avx2(
                &q,
                &k_h,
                &v_h,
                &p_h,
                &bias_u,
                &bias_v,
                seq_len,
                valid_j,
                d_model,
                h_off,
                scale,
                &mut scores_4,
                concat_avx2.as_mut_ptr(),
            );
        }

        // Scalar reference
        let mut max_diff = 0.0_f32;
        for i in 0..seq_len {
            let mut scores = vec![0.0_f32; valid_j];
            let mut max_s = f32::NEG_INFINITY;
            for j in 0..valid_j {
                let m = (seq_len - 1) + j - i;
                let mut acc = 0.0_f32;
                for d in 0..HEAD_DIM {
                    let qv = q[i * d_model + h_off + d];
                    acc += (qv + bias_u[d]) * k_h[j * HEAD_DIM + d]
                        + (qv + bias_v[d]) * p_h[m * HEAD_DIM + d];
                }
                scores[j] = acc * scale;
                max_s = max_s.max(scores[j]);
            }
            let mut exp_sum = 0.0_f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                exp_sum += *s;
            }
            for d in 0..HEAD_DIM {
                let mut ref_out = 0.0_f32;
                for j in 0..valid_j {
                    ref_out += (scores[j] / exp_sum) * v_h[j * HEAD_DIM + d];
                }
                let got = concat_avx2[i * d_model + h_off + d];
                max_diff = max_diff.max((ref_out - got).abs());
            }
        }
        assert!(
            max_diff < 1e-5,
            "4q AVX2 attention mismatch for seq={seq_len}, valid_j={valid_j}: {max_diff}"
        );
    }
}

#[test]
fn conv2d_1x1_tiled_and_3x3_s2_match_scalar_reference() {
    // 1) 1x1 pointwise: c_out=32 (16-oc tiled), c_in=67 (crosses IC_TILE=32 + tail),
    //    hw=15*20=300 (crosses POS_TILE=128 + 16/8/scalar tails).
    let (c_in, c_out, h, w) = (67, 32, 15, 20);
    let hw = h * w;
    let input: Vec<f32> = (0..c_in * hw)
        .map(|i| (((i * 29 + 7) % 89) as f32 - 44.0) * 0.02)
        .collect();
    let weight: Vec<f32> = (0..c_out * c_in)
        .map(|i| (((i * 41 + 3) % 73) as f32 - 36.0) * 0.02)
        .collect();
    let bias: Vec<f32> = (0..c_out).map(|i| (i as f32 - 10.0) * 0.01).collect();
    let layer_1x1 = Conv2dLayer {
        weight: weight.clone(),
        bias: Some(bias.clone()),
        c_out,
        c_in_per_group: c_in,
        kh: 1,
        kw: 1,
        stride: 1,
        padding: 0,
        groups: 1,
        relu: true,
    };
    let mut out_1x1 = Vec::new();
    let (ho, wo) = conv2d_into(&input, c_in, h, w, &layer_1x1, &mut out_1x1).unwrap();
    assert_eq!((ho, wo), (h, w));
    for oc in 0..c_out {
        for pos in 0..hw {
            let mut ref_v = bias[oc];
            for ic in 0..c_in {
                ref_v += input[ic * hw + pos] * weight[oc * c_in + ic];
            }
            ref_v = ref_v.max(0.0);
            let got = out_1x1[oc * hw + pos];
            assert!(
                (got - ref_v).abs() < 1e-4,
                "1x1 tiled mismatch oc={oc} pos={pos}: got={got} ref={ref_v}"
            );
        }
    }

    // 2) 3x3 stride-2 pad-1 depthwise: c=8, h_in=17, w_in=40 (covers 8-wide, 4-wide, scalar tail, borders)
    let (c_dw, h_in, w_in) = (8, 17, 40);
    let in_dw: Vec<f32> = (0..c_dw * h_in * w_in)
        .map(|i| (((i * 17 + 11) % 61) as f32 - 30.0) * 0.03)
        .collect();
    let w_dw: Vec<f32> = (0..c_dw * 9)
        .map(|i| (((i * 23 + 5) % 47) as f32 - 23.0) * 0.04)
        .collect();
    let b_dw: Vec<f32> = (0..c_dw).map(|i| (i as f32 - 3.0) * 0.05).collect();
    let layer_dw = Conv2dLayer {
        weight: w_dw.clone(),
        bias: Some(b_dw.clone()),
        c_out: c_dw,
        c_in_per_group: 1,
        kh: 3,
        kw: 3,
        stride: 2,
        padding: 1,
        groups: c_dw,
        relu: true,
    };
    let mut out_dw = Vec::new();
    let (h_out, w_out) = conv2d_into(&in_dw, c_dw, h_in, w_in, &layer_dw, &mut out_dw).unwrap();
    for oc in 0..c_dw {
        for oh in 0..h_out {
            for ow in 0..w_out {
                let mut acc = b_dw[oc];
                for ki in 0..3 {
                    let ih = (oh * 2 + ki) as isize - 1;
                    if ih < 0 || ih >= h_in as isize {
                        continue;
                    }
                    for kj in 0..3 {
                        let iw = (ow * 2 + kj) as isize - 1;
                        if iw < 0 || iw >= w_in as isize {
                            continue;
                        }
                        acc += in_dw[oc * h_in * w_in + (ih as usize) * w_in + (iw as usize)]
                            * w_dw[oc * 9 + ki * 3 + kj];
                    }
                }
                let ref_v = acc.max(0.0);
                let got = out_dw[oc * h_out * w_out + oh * w_out + ow];
                assert!(
                    (got - ref_v).abs() < 1e-4,
                    "3x3 s2 dw mismatch oc={oc} ({oh},{ow}): got={got} ref={ref_v}"
                );
            }
        }
    }
}

#[test]
fn test_streaming_masks_offset_and_boundaries() {
    let empty = streaming_masks(0, 70, 2, 8, 0);
    assert_eq!(empty.n_frames, 0);
    assert!(empty.attn_blocked.is_empty());
    assert!(empty.visible_start.is_empty());
    assert!(empty.visible_end.is_empty());

    // offset = 0, left = 2, chunk = 2, right = 1, n_frames = 6
    let m0 = streaming_masks(6, 2, 2, 1, 0);
    assert_eq!(m0.visible_start, vec![0, 0, 0, 0, 2, 2]);
    assert_eq!(m0.visible_end, vec![2, 2, 4, 4, 6, 6]);
    for i in 0..6 {
        for j in 0..6 {
            let expected = j < m0.visible_start[i] || j > m0.visible_end[i];
            assert_eq!(m0.attn_blocked[i * 6 + j], expected, "m0 ({i},{j})");
        }
    }

    // Non-zero offset (offset = 1), left = 1, chunk = 3, right = 1, n_frames = 7
    // i=0: t=-1, div_euclid(-1, 3)=-1, cs=-3+1=-2 -> start=0, end=1
    // i=1..=3: cs=1 -> start=0, end=4
    // i=4..=6: cs=4 -> start=3, end=7
    let m1 = streaming_masks(7, 1, 3, 1, 1);
    assert_eq!(m1.visible_start, vec![0, 0, 0, 0, 3, 3, 3]);
    assert_eq!(m1.visible_end, vec![1, 4, 4, 4, 7, 7, 7]);
    for i in 0..7 {
        assert!(m1.visible_end[i] >= i);
        for j in 0..7 {
            let expected = j < m1.visible_start[i] || j > m1.visible_end[i];
            assert_eq!(m1.attn_blocked[i * 7 + j], expected, "m1 ({i},{j})");
        }
    }

    // offset wraps modulo chunk
    assert_eq!(streaming_masks(7, 1, 3, 1, 4), m1);
    assert_eq!(streaming_masks(7, 1, 3, 1, 7), m1);
}

#[test]
fn test_depthwise_conv_future_leak_correction_matches_masked_conv() {
    let seq_len = 12;
    let d_model = 16;
    let kernel_size = 9;
    let pad = kernel_size / 2;

    let glu: Vec<f32> = (0..seq_len * d_model)
        .map(|i| ((i as f32) * 0.13).sin() * 1.9 + 0.1)
        .collect();
    let dw_raw: Vec<f32> = (0..d_model * kernel_size)
        .map(|i| ((i as f32) * 0.27).cos() * 0.45)
        .collect();
    let dw_bias: Vec<f32> = (0..d_model).map(|i| (i as f32) * 0.02 - 0.2).collect();
    let bn_weight: Vec<f32> = (0..d_model).map(|i| 0.7 + (i as f32) * 0.03).collect();
    let bn_bias: Vec<f32> = (0..d_model).map(|i| -0.15 + (i as f32) * 0.02).collect();
    let bn_mean: Vec<f32> = (0..d_model)
        .map(|i| ((i as f32) * 0.4).sin() * 0.3)
        .collect();
    let bn_var: Vec<f32> = (0..d_model).map(|i| 0.25 + (i as f32) * 0.05).collect();

    let (dw_kd, fused_bias) = fold_depthwise_bn(
        &dw_raw,
        Some(&dw_bias),
        kernel_size,
        d_model,
        &bn_weight,
        &bn_bias,
        &bn_mean,
        &bn_var,
    );

    let masks = streaming_masks(seq_len, 4, 2, 1, 0);
    let mut actual = vec![0.0_f32; seq_len * d_model];
    depthwise_conv_1d_folded(
        &glu,
        &dw_kd,
        &fused_bias,
        seq_len,
        d_model,
        kernel_size,
        Some(&masks.visible_end),
        &mut actual,
    );

    let mut offline = vec![0.0_f32; seq_len * d_model];
    depthwise_conv_1d_folded(
        &glu,
        &dw_kd,
        &fused_bias,
        seq_len,
        d_model,
        kernel_size,
        None,
        &mut offline,
    );

    let mut max_diff_unfolded = 0.0_f32;
    let mut max_diff_subtract = 0.0_f32;
    let mut max_diff_vs_offline = 0.0_f32;
    for t in 0..seq_len {
        let ve = masks.visible_end[t];
        for c in 0..d_model {
            // Reference 1: naive unfolded masked conv -> BN -> SiLU
            let mut conv_masked = dw_bias[c];
            for ki in 0..kernel_size {
                let ti = t as isize + ki as isize - pad as isize;
                if ti >= 0 && ti < seq_len as isize && ti <= ve as isize {
                    conv_masked += glu[ti as usize * d_model + c] * dw_raw[c * kernel_size + ki];
                }
            }
            let bn_scale = bn_weight[c] / (bn_var[c] + BATCH_NORM_EPS).sqrt();
            let bn_shift = bn_bias[c] - bn_mean[c] * bn_scale;
            let ref_unfolded = silu(conv_masked * bn_scale + bn_shift);

            // Reference 2: full folded conv minus leaked future taps o in 1..=4
            let mut full_folded = fused_bias[c];
            for ki in 0..kernel_size {
                let ti = t as isize + ki as isize - pad as isize;
                if ti >= 0 && ti < seq_len as isize {
                    full_folded += glu[ti as usize * d_model + c] * dw_kd[ki * d_model + c];
                }
            }
            for o in 1..=pad {
                if t + o > ve && t + o < seq_len {
                    full_folded -= glu[(t + o) * d_model + c] * dw_kd[(pad + o) * d_model + c];
                }
            }
            let ref_subtract = silu(full_folded);

            let got = actual[t * d_model + c];
            max_diff_unfolded = max_diff_unfolded.max((got - ref_unfolded).abs());
            max_diff_subtract = max_diff_subtract.max((got - ref_subtract).abs());
            max_diff_vs_offline = max_diff_vs_offline.max((got - offline[t * d_model + c]).abs());
        }
    }
    assert!(
        max_diff_unfolded < 1e-5,
        "unfolded masked conv max diff {max_diff_unfolded}"
    );
    assert!(
        max_diff_subtract < 1e-5,
        "future-leak subtract max diff {max_diff_subtract}"
    );
    assert!(
        max_diff_vs_offline > 1e-2,
        "expected streaming mask to alter frames with blocked future taps"
    );
}

#[test]
fn test_apply_film_matches_reference_formula() {
    let t = 3;
    let d_model = 4;
    let out_dim = 2 * d_model;
    let raw_vp: Vec<f32> = (0..SPEAKER_EMBED_DIM)
        .map(|i| ((i as f32) * 0.07).sin())
        .collect();
    let vp = SpeakerVoiceprint::from_slice(&raw_vp).unwrap();
    let weight: Vec<f32> = (0..out_dim * SPEAKER_EMBED_DIM)
        .map(|i| ((i as f32) * 0.11).cos() * 0.05)
        .collect();
    let bias: Vec<f32> = (0..out_dim).map(|r| (r as f32) * 0.1 - 0.3).collect();

    let orig_x: Vec<f32> = (0..t * d_model)
        .map(|i| ((i as f32) * 0.31).sin() * 2.0)
        .collect();
    let mut x = orig_x.clone();
    apply_film_with_params(&mut x, t, d_model, &weight, &bias, &vp).unwrap();

    let emb = vp.as_slice();
    let mut gb = vec![0.0_f32; out_dim];
    for (r, dst) in gb.iter_mut().enumerate() {
        let row = &weight[r * SPEAKER_EMBED_DIM..(r + 1) * SPEAKER_EMBED_DIM];
        let mut acc = bias[r];
        for (&w, &e) in row.iter().zip(emb.iter()) {
            acc += w * e;
        }
        *dst = acc;
    }
    for frame in 0..t {
        for d in 0..d_model {
            let v = orig_x[frame * d_model + d];
            let expected = v + v * gb[d] + gb[d_model + d];
            let got = x[frame * d_model + d];
            assert!(
                (got - expected).abs() < 1e-5,
                "FiLM mismatch at ({frame},{d}): got={got} expected={expected}"
            );
        }
    }
}
