use std::collections::HashMap;

use safetensors::tensor::TensorView;
use safetensors::Dtype;

use crate::packing::{pack_q4, pack_ternary, QuantKind, FORMAT};
use crate::HaasError;

use super::ternary_kernels::{
    build_lut_frame_gw32, gemm_32rows_scalar_lut, gemv_32rows_scalar_lut,
};
use super::*;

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
    assert!(HaasWeights::verify_sha256_expected(&path, &expected.to_ascii_uppercase()).unwrap());
    assert!(!HaasWeights::verify_sha256_expected(&path, HAAS_V15_Q4_SHA256).unwrap());
    let _ = std::fs::remove_file(&path);
}
