use super::matvec::f32_matvec_into;
use super::ops::sigmoid_mul_in_place;
use super::*;

#[allow(clippy::too_many_arguments)]
fn kda_step_math_scalar_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    f: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    beta: &[f32],
    memory: &mut [f32],
    num_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let proj_dim = num_heads * head_dim;
    let q_scale = 1.0 / (head_dim as f32).sqrt();
    let mut y = vec![0.0f32; proj_dim];
    for h in 0..num_heads {
        let base = h * head_dim;
        let mut qn = q[base..base + head_dim].to_vec();
        let mut kn = k[base..base + head_dim].to_vec();
        let q_inv = 1.0 / (qn.iter().map(|&x| x * x).sum::<f32>() + L2_NORM_EPS).sqrt();
        let k_inv = 1.0 / (kn.iter().map(|&x| x * x).sum::<f32>() + L2_NORM_EPS).sqrt();
        for x in &mut qn {
            *x *= q_inv;
        }
        for x in &mut kn {
            *x *= k_inv;
        }
        let v_h = &v[base..base + head_dim];
        let f_h = &f[base..base + head_dim];
        let a_exp = a_log[h].exp();
        let beta_h = beta[h];
        let mem_h = &mut memory[h * head_dim * head_dim..(h + 1) * head_dim * head_dim];

        for ki in 0..head_dim {
            let decay = (-a_exp * softplus(f_h[ki] + dt_bias[base + ki])).exp();
            for vi in 0..head_dim {
                mem_h[ki * head_dim + vi] *= decay;
            }
        }
        let mut pv = vec![0.0f32; head_dim];
        for ki in 0..head_dim {
            for vi in 0..head_dim {
                pv[vi] += mem_h[ki * head_dim + vi] * kn[ki];
            }
        }
        let mut er = vec![0.0f32; head_dim];
        for vi in 0..head_dim {
            er[vi] = v_h[vi] - pv[vi];
        }
        for ki in 0..head_dim {
            for vi in 0..head_dim {
                mem_h[ki * head_dim + vi] += (beta_h * kn[ki]) * er[vi];
            }
        }
        for ki in 0..head_dim {
            for vi in 0..head_dim {
                y[base + vi] += mem_h[ki * head_dim + vi] * (qn[ki] * q_scale);
            }
        }
    }
    y
}

#[test]
fn activations_and_norms_are_finite_on_extremes() {
    for &z in &[-1.0e4_f32, -50.0, -1.0, 0.0, 1.0, 50.0, 1.0e4] {
        let sp = softplus(z);
        let sg = sigmoid(z);
        let sl = silu(z);
        assert!(sp.is_finite() && sp >= 0.0, "softplus({z}) = {sp}");
        assert!(
            sg.is_finite() && (0.0..=1.0).contains(&sg),
            "sigmoid({z}) = {sg}"
        );
        assert!(sl.is_finite(), "silu({z}) = {sl}");
    }

    let mut v = vec![3.0, -4.0, 0.0, 5.0];
    let w = vec![1.0, 2.0, 0.5, 1.5];
    rms_norm_in_place(&mut v, &w, RMS_NORM_EPS);
    assert!(v.iter().all(|x| x.is_finite()));

    let mut zeros = vec![0.0f32; 8];
    l2_normalize_in_place(&mut zeros, L2_NORM_EPS);
    assert!(zeros.iter().all(|&x| x == 0.0));
}

#[test]
fn fused_kda_step_math_matches_scalar_reference() {
    let mut state_fast = KdaState::new();
    let mut state_ref = KdaState::new();
    let proj = KDA_PROJ_DIM;
    let q: Vec<f32> = (0..proj).map(|i| ((i as f32) * 0.13).sin()).collect();
    let k: Vec<f32> = (0..proj).map(|i| ((i as f32) * 0.29).cos()).collect();
    let v: Vec<f32> = (0..proj).map(|i| ((i as f32) * 0.07).sin() * 2.0).collect();
    let f: Vec<f32> = (0..proj).map(|i| (i as f32) * 0.02 - 3.0).collect();
    let a_log = vec![-0.5, 0.0, 0.2, -1.0, 0.5];
    let dt_bias = vec![0.1f32; proj];
    let beta = vec![0.5, 0.8, 0.2, 0.9, 0.4];

    for _ in 0..8 {
        let y_fast = kda_step_math(
            &q,
            &k,
            &v,
            &f,
            &a_log,
            &dt_bias,
            &beta,
            &mut state_fast.layers[0].memory,
            KDA_NUM_HEADS,
            KDA_HEAD_DIM,
        );
        let y_ref = kda_step_math_scalar_ref(
            &q,
            &k,
            &v,
            &f,
            &a_log,
            &dt_bias,
            &beta,
            &mut state_ref.layers[0].memory,
            KDA_NUM_HEADS,
            KDA_HEAD_DIM,
        );
        let max_y_diff = y_fast
            .iter()
            .zip(y_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_y_diff < 1e-5, "KDA y diff {max_y_diff}");

        let max_m_diff = state_fast.layers[0]
            .memory
            .iter()
            .zip(state_ref.layers[0].memory.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_m_diff < 1e-5, "KDA memory diff {max_m_diff}");
    }
    assert!(state_fast.layers[0].memory.iter().any(|&x| x.abs() > 1e-6));
    state_fast.reset();
    assert!(state_fast.layers[0].memory.iter().all(|&x| x == 0.0));
}

#[test]
fn kda_step_math_matches_exact_small_delta_rule() {
    let mut memory = vec![0.0f32; 4];
    let y = kda_step_math(
        &[1.0, 0.0],
        &[1.0, 0.0],
        &[2.0, 3.0],
        &[0.0, 0.0],
        &[0.0],
        &[0.0, 0.0],
        &[0.5],
        &mut memory,
        1,
        2,
    );
    let s = 1.0 / 2.0_f32.sqrt();
    assert!((memory[0] - 1.0).abs() < 1e-5);
    assert!((memory[1] - 1.5).abs() < 1e-5);
    assert!((y[0] - 1.0 * s).abs() < 1e-5);
    assert!((y[1] - 1.5 * s).abs() < 1e-5);
}

#[test]
fn greedy_decoder_handles_duration_skip_and_symbol_cap() {
    let joint_dim = 2;
    let out_rows = (VOCAB_SIZE + 1) + TDT_NUM_DURATIONS;
    let mut joint_out_bias = vec![-10.0f32; out_rows];
    joint_out_bias[42] = 5.0;
    joint_out_bias[VOCAB_SIZE + 1] = 5.0; // dur = 0

    let decoder = HaasDecoder {
        embed: vec![0.0f32; (VOCAB_SIZE + 1) * 2],
        embed_vocab: VOCAB_SIZE + 1,
        d_pred: 2,
        mode_tag_intended: None,
        layers: Vec::new(),
        final_norm_weight: vec![1.0, 1.0],
        final_norm_bias: None,
        joint_pred: LinearWeight::F32 {
            data: vec![0.0f32; joint_dim * 2],
            rows: joint_dim,
            cols: 2,
        },
        joint_pred_bias: None,
        joint_out: LinearWeight::F32 {
            data: vec![0.0f32; out_rows * joint_dim],
            rows: out_rows,
            cols: joint_dim,
        },
        joint_out_bias: Some(joint_out_bias),
        joint_dim,
    };

    let enc_proj = vec![0.0f32; 2 * joint_dim]; // 2 frames
    let mut scratch = decoder.new_scratch();
    let tokens1 = decoder.decode_greedy_with_scratch(&enc_proj, 2, &mut scratch);
    let tokens2 = decoder.decode_greedy_with_scratch(&enc_proj, 2, &mut scratch);
    assert_eq!(tokens1.len(), 2 * MAX_SYMBOLS_PER_FRAME);
    assert_eq!(tokens1, tokens2);
    assert!(tokens1.iter().all(|&t| t == 42));
}

#[test]
fn f32_matvec_into_matches_scalar_across_shapes() {
    for &(rows, cols) in &[
        (1, 1),
        (3, 7),
        (4, 8),
        (5, 15),
        (7, 16),
        (13, 25),
        (64, 320),
        (320, 64),
    ] {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 19 + 5) % 53) as f32 - 26.0) * 0.03)
            .collect();
        let bias: Vec<f32> = (0..rows).map(|r| (r as f32 - 3.5) * 0.05).collect();

        for with_bias in [false, true] {
            let mut got = vec![0.0f32; rows];
            f32_matvec_into(
                &data,
                rows,
                cols,
                if with_bias { Some(&bias) } else { None },
                &x,
                &mut got,
            );
            for r in 0..rows {
                let mut exp = if with_bias { bias[r] } else { 0.0 };
                for c in 0..cols {
                    exp += data[r * cols + c] * x[c];
                }
                assert!(
                    (got[r] - exp).abs() < 1e-4,
                    "f32_matvec_into mismatch rows={rows} cols={cols} with_bias={with_bias} r={r}: got={} exp={}",
                    got[r],
                    exp
                );
            }
        }
    }
}

#[test]
fn simd_layer_norm_and_sigmoid_mul_match_scalar() {
    let n = 325;
    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).sin() * 2.5).collect();
    let w: Vec<f32> = (0..n)
        .map(|i| 0.5 + ((i as f32) * 0.07).cos() * 0.3)
        .collect();
    let b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.11).sin() * 0.2).collect();

    let mut got = vec![0.0f32; n];
    layer_norm_into(&x, &w, Some(&b), LAYER_NORM_EPS, &mut got);

    let mean = x.iter().copied().sum::<f32>() / (n as f32);
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (n as f32);
    let inv_std = 1.0 / (var + LAYER_NORM_EPS).sqrt();
    for i in 0..n {
        let exp = (x[i] - mean) * inv_std * w[i] + b[i];
        assert!(
            (got[i] - exp).abs() < 1e-5,
            "layer_norm mismatch at {i}: got={} exp={exp}",
            got[i]
        );
    }

    let mut y_simd = x.clone();
    let gate: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.23).cos() * 6.0).collect();
    sigmoid_mul_in_place(&mut y_simd, &gate);
    for i in 0..n {
        let exp = x[i] * sigmoid(gate[i]);
        assert!(
            (y_simd[i] - exp).abs() < 1e-4,
            "sigmoid_mul mismatch at {i}: got={} exp={exp}",
            y_simd[i]
        );
    }
}

#[test]
fn intended_mode_adds_mode_tag_and_errors_when_missing() {
    let d_pred = 4;
    let joint_dim = 4;
    let out_rows = (VOCAB_SIZE + 1) + TDT_NUM_DURATIONS;
    let mut eye = vec![0.0_f32; joint_dim * d_pred];
    for i in 0..joint_dim {
        eye[i * d_pred + i] = 1.0;
    }
    let mut embed = vec![0.0_f32; (VOCAB_SIZE + 1) * d_pred];
    embed[0] = 1.0;
    embed[1] = 2.0;
    embed[2] = 3.0;
    embed[3] = 4.0;
    let mode_tag = vec![4.0, 1.0, -2.0, 1.0];

    let mut joint_out_bias = vec![-10.0_f32; out_rows];
    joint_out_bias[BLANK_ID] = 5.0;
    joint_out_bias[VOCAB_SIZE + 1 + 2] = 5.0; // dur = 2

    let mut decoder = HaasDecoder {
        embed: embed.clone(),
        embed_vocab: VOCAB_SIZE + 1,
        d_pred,
        mode_tag_intended: Some(mode_tag.clone()),
        layers: Vec::new(),
        final_norm_weight: vec![1.0_f32; d_pred],
        final_norm_bias: None,
        joint_pred: LinearWeight::F32 {
            data: eye,
            rows: joint_dim,
            cols: d_pred,
        },
        joint_pred_bias: None,
        joint_out: LinearWeight::F32 {
            data: vec![0.0_f32; out_rows * joint_dim],
            rows: out_rows,
            cols: joint_dim,
        },
        joint_out_bias: Some(joint_out_bias),
        joint_dim,
    };

    assert!(decoder.supports_intended_mode());
    let mut st_v = decoder.new_state();
    let mut st_i = decoder.new_state();
    let pred_v = decoder
        .step_predictor_with_mode(0, TranscriptMode::Verbatim, &mut st_v)
        .unwrap();
    let pred_i = decoder
        .step_predictor_with_mode(0, TranscriptMode::Intended, &mut st_i)
        .unwrap();

    let expected_v = layer_norm(&embed[..d_pred], &[1.0; 4], None, LAYER_NORM_EPS);
    let shifted: Vec<f32> = embed[..d_pred]
        .iter()
        .zip(mode_tag.iter())
        .map(|(a, b)| a + b)
        .collect();
    let expected_i = layer_norm(&shifted, &[1.0; 4], None, LAYER_NORM_EPS);

    for d in 0..d_pred {
        assert!((pred_v[d] - expected_v[d]).abs() < 1e-5);
        assert!((pred_i[d] - expected_i[d]).abs() < 1e-5);
    }
    let diff_vi = pred_v
        .iter()
        .zip(pred_i.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(diff_vi > 1e-2);

    // Missing mode_tag must error cleanly on Intended mode.
    decoder.mode_tag_intended = None;
    assert!(!decoder.supports_intended_mode());
    let zero_enc = [0.0_f32; 8];
    let err = decoder
        .decode_greedy_with_mode(&zero_enc, 2, TranscriptMode::Intended)
        .unwrap_err();
    assert!(
        matches!(err, HaasError::InferenceError(ref msg) if msg.contains("mode_tags.prednet_term")),
        "unexpected error: {err:?}"
    );

    // Chunked decode with carry_t across chunk boundaries matches offline duration skips.
    let mut scratch = decoder.new_scratch();
    decoder
        .init_stream_scratch(TranscriptMode::Verbatim, &mut scratch)
        .unwrap();
    let full_enc = [0.0_f32; 20];
    let (toks_a, carry_a) = decoder
        .decode_chunk_with_mode_and_scratch(
            &full_enc[..2 * joint_dim],
            2,
            0,
            TranscriptMode::Verbatim,
            &mut scratch,
        )
        .unwrap();
    assert_eq!(carry_a, 0);
    let (toks_b, carry_b) = decoder
        .decode_chunk_with_mode_and_scratch(
            &full_enc[2 * joint_dim..3 * joint_dim],
            1,
            carry_a,
            TranscriptMode::Verbatim,
            &mut scratch,
        )
        .unwrap();
    assert_eq!(carry_b, 1);
    let (toks_c, carry_c) = decoder
        .decode_chunk_with_mode_and_scratch(
            &full_enc[3 * joint_dim..4 * joint_dim],
            1,
            carry_b,
            TranscriptMode::Verbatim,
            &mut scratch,
        )
        .unwrap();
    assert_eq!(carry_c, 0);
    assert!(toks_a.is_empty() && toks_b.is_empty() && toks_c.is_empty());
}
