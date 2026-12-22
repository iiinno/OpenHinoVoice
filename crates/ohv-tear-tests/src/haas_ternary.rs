//! anomalyco/tear property- & model-based test suite for `ohv-haas-ternary`.
//!
//! Verifies:
//! 1. Base-3 ternary packing/unpacking round-trip across arbitrary lengths (including non-multiples of 5).
//! 2. `ternary_gemv_f32` vs `dequantize_ternary_to_f32` numerical equivalence across arbitrary
//!    `(rows, cols, width)` dimensions, covering both TL1 SIMD fast paths (`cols % 5 == 0`)
//!    and non-divisible-by-5 fallback paths.
//! 3. Pure-Rust `EmbeddedSentencePiece::from_model_proto` fuzz/property tests with synthetic
//!    protobuf `ModelProto` bytes containing UTF-8 pieces, `▁` metaspace, `<0xXX>` byte-fallback
//!    tokens, skipped extra fields, and `BLANK_TOKEN_ID = 3072`.
//! 4. `segment_audio` contiguity, non-emptiness, and `<= 30s` (480,000 samples) invariants
//!    across lengths from `0` to `2_000_000` samples.

use ohv_haas_ternary::engine::{EmbeddedSentencePiece, BLANK_TOKEN_ID};
use ohv_haas_ternary::frontend::{segment_audio, SAMPLE_RATE};
use ohv_haas_ternary::packing::{
    dequantize_ternary_to_f32, pack_ternary, ternary_gemv_f32, unpack_ternary, TRITS_PER_BYTE,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tear_host::{Choice, Failure, Host, HostCtx, Hosts, Sent, Test, TestInfo, World};

const MAX_SEGMENT_SAMPLES: usize = 30 * SAMPLE_RATE as usize; // 480,000
const BUG_TERNARY_SCALE: &str = "ternary-scale-mismatch";

/// Deterministic SplitMix64 PRNG for zero-dependency reproducible property generation.
#[derive(Clone, Debug)]
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range_usize(&mut self, lo: usize, hi_inclusive: usize) -> usize {
        if hi_inclusive <= lo {
            return lo;
        }
        let span = (hi_inclusive - lo) as u64 + 1;
        lo + (self.next_u64() % span) as usize
    }

    fn next_f32_signed(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

/// Encodes a synthetic SentencePiece `ModelProto` with repeated field 1 (`SentencePiece`),
/// plus optional extra protobuf fields (wire types 0, 1, 2, 5) to exercise `skip_field`.
fn encode_model_proto(pieces: &[String], with_extra_fields: bool) -> Vec<u8> {
    let mut proto = Vec::new();
    for (idx, piece) in pieces.iter().enumerate() {
        let mut entry = Vec::new();
        if with_extra_fields && idx % 2 == 0 {
            // SentencePiece.score (field 2, wire type 5 = fixed32)
            encode_varint((2 << 3) | 5, &mut entry);
            entry.extend_from_slice(&(-1.5f32 - idx as f32).to_le_bytes());
        }
        // SentencePiece.piece (field 1, wire type 2 = length-delimited UTF-8)
        encode_varint((1 << 3) | 2, &mut entry);
        encode_varint(piece.len() as u64, &mut entry);
        entry.extend_from_slice(piece.as_bytes());
        if with_extra_fields {
            // SentencePiece.type (field 3, wire type 0 = varint)
            encode_varint((3 << 3) | 0, &mut entry);
            encode_varint(if piece.starts_with("<0x") { 6 } else { 1 }, &mut entry);
        }

        // ModelProto.pieces (field 1, wire type 2 = length-delimited)
        encode_varint((1 << 3) | 2, &mut proto);
        encode_varint(entry.len() as u64, &mut proto);
        proto.extend_from_slice(&entry);
    }

    if with_extra_fields {
        // ModelProto.trainer_spec (field 2, wire type 2 = length-delimited)
        let dummy = [0x08u8, 0x01, 0x10, 0x02];
        encode_varint((2 << 3) | 2, &mut proto);
        encode_varint(dummy.len() as u64, &mut proto);
        proto.extend_from_slice(&dummy);
        // Arbitrary unknown fixed64 (field 7, wire type 1)
        encode_varint((7 << 3) | 1, &mut proto);
        proto.extend_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
    }

    proto
}

pub fn check_pack_unpack_roundtrip(seed: u64, len: usize) -> Result<(), String> {
    let mut rng = Rng64::new(seed);
    let trits: Vec<i8> = (0..len).map(|_| (rng.next_u64() % 3) as i8 - 1).collect();
    let packed = pack_ternary(&trits);
    let expected_bytes = len.div_ceil(TRITS_PER_BYTE);
    if packed.len() != expected_bytes {
        return Err(format!(
            "packed len mismatch for {len} trits: got {}, expected {expected_bytes}",
            packed.len()
        ));
    }
    let mut unpacked = vec![0i8; len];
    unpack_ternary(&packed, &mut unpacked);
    if unpacked != trits {
        return Err(format!("pack/unpack roundtrip mismatch at len={len}"));
    }
    Ok(())
}

pub fn check_gemv_matches_dequant(
    seed: u64,
    rows: usize,
    cols: usize,
    width: usize,
    plant_scale_bug: bool,
) -> Result<(), String> {
    assert!(rows > 0 && cols > 0 && width > 0);
    assert_eq!((rows * cols) % width, 0);

    let mut rng = Rng64::new(seed);
    let total = rows * cols;
    let trits: Vec<i8> = (0..total).map(|_| (rng.next_u64() % 3) as i8 - 1).collect();
    let scales: Vec<f32> = (0..(total / width))
        .map(|_| rng.next_f32_signed(2.0))
        .collect();
    let x: Vec<f32> = (0..cols).map(|_| rng.next_f32_signed(2.0)).collect();

    let packed = pack_ternary(&trits);
    let mut dense = vec![0.0f32; total];
    dequantize_ternary_to_f32(&packed, &scales, width, &mut dense);

    let mut expected = vec![0.0f32; rows];
    for r in 0..rows {
        let mut sum = 0.0f64;
        for c in 0..cols {
            sum += f64::from(dense[r * cols + c]) * f64::from(x[c]);
        }
        expected[r] = sum as f32;
    }

    let mut actual = vec![0.0f32; rows];
    ternary_gemv_f32(&packed, &scales, width, rows, cols, &x, &mut actual);
    if plant_scale_bug && rows > 0 {
        actual[0] += 1.0;
    }

    for (r, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let tol = 1e-4 + 1e-4 * e.abs();
        if !a.is_finite() || (a - e).abs() > tol {
            return Err(format!(
                "gemv mismatch at row={r} (rows={rows}, cols={cols}, width={width}): actual={a}, expected={e}, tol={tol}"
            ));
        }
    }
    Ok(())
}

pub fn check_sentencepiece_proto_property(seed: u64, vocab_len: usize) -> Result<(), String> {
    let mut rng = Rng64::new(seed);
    let alphabet = [
        "▁こんにちは",
        "世界",
        "▁音声",
        "テスト",
        "▁Haas",
        "Ternary",
        "<0xE3>",
        "<0x81>",
        "<0x82>",
        "<0x0A>",
        "▁",
        "。",
        "、",
        "😀",
        "OpenHinoVoice",
        "▁123",
    ];

    let clamped_len = vocab_len.min(BLANK_TOKEN_ID);
    let mut pieces = Vec::with_capacity(clamped_len);
    for i in 0..clamped_len {
        let base = alphabet[(rng.next_u64() as usize + i) % alphabet.len()];
        let piece = if i % 5 == 0 {
            format!("<0x{:02X}>", (rng.next_u64() & 0xFF) as u8)
        } else if i % 3 == 0 {
            format!("▁{base}")
        } else {
            base.to_owned()
        };
        pieces.push(piece);
    }

    let proto = encode_model_proto(&pieces, (seed & 1) == 0);
    let sp = EmbeddedSentencePiece::from_model_proto(&proto)
        .map_err(|e| format!("from_model_proto failed: {e}"))?;

    if sp.vocab_size() != pieces.len() {
        return Err(format!(
            "vocab_size mismatch: got {}, expected {}",
            sp.vocab_size(),
            pieces.len()
        ));
    }

    let mut token_ids = Vec::new();
    let mut expected_raw = String::new();
    let mut expected_bytes: Vec<u8> = Vec::new();
    let seq_len = rng.range_usize(0, 32);
    for _ in 0..seq_len {
        match rng.next_u64() % 5 {
            // Explicitly inject BLANK_TOKEN_ID (3072)
            0 => token_ids.push(BLANK_TOKEN_ID as u32),
            // Inject out-of-bounds token ID
            1 => token_ids.push((BLANK_TOKEN_ID + 17) as u32),
            _ if !pieces.is_empty() => {
                let id = (rng.next_u64() as usize) % pieces.len();
                token_ids.push(id as u32);
                let piece = &pieces[id];
                if let Some(hex) = piece
                    .strip_prefix("<0x")
                    .or_else(|| piece.strip_prefix("<0X"))
                    .and_then(|s| s.strip_suffix('>'))
                    .filter(|h| h.len() == 2 && h.as_bytes().iter().all(u8::is_ascii_hexdigit))
                {
                    if let Ok(b) = u8::from_str_radix(hex, 16) {
                        expected_bytes.push(b);
                        continue;
                    }
                }
                if !expected_bytes.is_empty() {
                    expected_raw.push_str(&String::from_utf8_lossy(&expected_bytes));
                    expected_bytes.clear();
                }
                expected_raw.push_str(piece);
            }
            _ => token_ids.push(BLANK_TOKEN_ID as u32),
        }
    }
    if !expected_bytes.is_empty() {
        expected_raw.push_str(&String::from_utf8_lossy(&expected_bytes));
    }

    let expected = expected_raw
        .replace('\u{2581}', " ")
        .trim_start_matches(' ')
        .to_string();
    let actual = sp.decode(&token_ids);
    if actual != expected {
        return Err(format!(
            "SentencePiece decode mismatch: actual={actual:?}, expected={expected:?}"
        ));
    }
    Ok(())
}

pub fn check_segment_audio_property(seed: u64, len: usize) -> Result<(), String> {
    let mut rng = Rng64::new(seed);
    let mut pcm = vec![0.0f32; len];
    // Populate sparse synthetic energy bursts so minimum-energy search is non-trivial without
    // spending excessive CPU on 2,000,000 samples.
    let stride = (len / 2048).max(1);
    let mut idx = 0usize;
    while idx < len {
        pcm[idx] = rng.next_f32_signed(0.8);
        idx += stride;
    }

    let segments = segment_audio(&pcm);
    if len == 0 {
        if segments.len() != 1 || !segments[0].is_empty() {
            return Err(format!(
                "empty audio should yield 1 empty segment, got {} segments",
                segments.len()
            ));
        }
        return Ok(());
    }

    if segments.is_empty() {
        return Err(format!("segment_audio returned 0 segments for len={len}"));
    }

    let mut offset = 0usize;
    for (i, seg) in segments.iter().enumerate() {
        if seg.is_empty() {
            return Err(format!("segment {i} is empty for len={len}"));
        }
        if seg.len() > MAX_SEGMENT_SAMPLES {
            return Err(format!(
                "segment {i} exceeded 30s ({MAX_SEGMENT_SAMPLES}): got {} for len={len}",
                seg.len()
            ));
        }
        if offset + seg.len() > len {
            return Err(format!(
                "segments overflowed input len={len} at segment {i}"
            ));
        }
        if !std::ptr::eq(seg.as_ptr(), pcm[offset..].as_ptr()) {
            return Err(format!(
                "segment {i} is not contiguous with pcm[{offset}..] for len={len}"
            ));
        }
        offset += seg.len();
    }

    if offset != len {
        return Err(format!(
            "segments covered {offset} samples instead of full len={len}"
        ));
    }
    Ok(())
}

// ============================================================================
// Tear-Host MBT/PBT Suite: `haas-ternary`
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HaasAction {
    PackUnpack(usize),
    GemvTl1 {
        rows: usize,
        cols: usize,
        width: usize,
    },
    GemvNonDiv5 {
        rows: usize,
        cols: usize,
        width: usize,
    },
    SentencePieceProto(usize),
    SegmentAudio(usize),
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct HaasSnapshot {
    pub checks_passed: usize,
    pub last_check: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct HaasOracle {
    pub steps: usize,
}

pub struct HaasApp {
    seed: u64,
    checks_passed: usize,
    last_check: String,
    last_error: Option<String>,
    plant_scale_bug: bool,
}

impl HaasApp {
    fn new(plant_scale_bug: bool) -> Self {
        Self {
            seed: 0x51A5_7E42,
            checks_passed: 0,
            last_check: "init".to_owned(),
            last_error: None,
            plant_scale_bug,
        }
    }

    fn next_seed(&mut self) -> u64 {
        self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        self.seed
    }

    fn apply(&mut self, action: HaasAction) -> Result<String, Failure> {
        let seed = self.next_seed();
        let res = match action {
            HaasAction::PackUnpack(len) => {
                self.last_check = format!("pack_unpack({len})");
                check_pack_unpack_roundtrip(seed, len)
            }
            HaasAction::GemvTl1 { rows, cols, width } => {
                self.last_check = format!("gemv_tl1({rows}x{cols},w={width})");
                check_gemv_matches_dequant(seed, rows, cols, width, self.plant_scale_bug)
            }
            HaasAction::GemvNonDiv5 { rows, cols, width } => {
                self.last_check = format!("gemv_non_div5({rows}x{cols},w={width})");
                check_gemv_matches_dequant(seed, rows, cols, width, false)
            }
            HaasAction::SentencePieceProto(vocab_len) => {
                self.last_check = format!("sp_proto({vocab_len})");
                check_sentencepiece_proto_property(seed, vocab_len)
            }
            HaasAction::SegmentAudio(len) => {
                self.last_check = format!("segment_audio({len})");
                check_segment_audio_property(seed, len)
            }
        };

        match res {
            Ok(()) => {
                self.checks_passed += 1;
                Ok(self.last_check.clone())
            }
            Err(msg) => {
                self.last_error = Some(msg.clone());
                Ok(format!("err:{msg}"))
            }
        }
    }
}

pub struct HaasHost;

impl Host for HaasHost {
    type App = HaasApp;
    type Action = HaasAction;
    type Reply = String;
    type Snap = HaasSnapshot;

    fn open(&self, ctx: &HostCtx) -> Result<HaasApp, Failure> {
        Ok(HaasApp::new(ctx.bug.as_deref() == Some(BUG_TERNARY_SCALE)))
    }

    fn act(
        &self,
        app: &mut HaasApp,
        action: HaasAction,
        _ctx: &HostCtx,
    ) -> Result<String, Failure> {
        app.apply(action)
    }

    fn observe(&self, app: &HaasApp, _ctx: &HostCtx) -> Option<HaasSnapshot> {
        Some(HaasSnapshot {
            checks_passed: app.checks_passed,
            last_check: app.last_check.clone(),
        })
    }
}

pub struct HaasTernaryTest;

impl Test for HaasTernaryTest {
    type State = HaasOracle;
    type Action = HaasAction;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "haas-ternary".to_owned(),
            description: Some(
                "Haas-ja-v1.0-Ternary base-3 pack/unpack, TL1 & non-div5 GEMV equivalence, SentencePiece ModelProto fuzz, and segment_audio invariants".to_owned(),
            ),
            max_steps: Some(30),
            bug: Some(BUG_TERNARY_SCALE.to_owned()),
            hosts: vec!["haas".to_owned()],
            ..TestInfo::default()
        }
    }

    fn hosts(&self) -> Hosts {
        Hosts::new().host("haas", HaasHost)
    }

    fn state(&self) -> HaasOracle {
        HaasOracle::default()
    }

    fn choices(&self, _w: &World<'_, HaasOracle>) -> Vec<Choice<HaasAction>> {
        vec![
            Choice::exact(HaasAction::PackUnpack(0)),
            Choice::exact(HaasAction::PackUnpack(7)).weight(2),
            Choice::exact(HaasAction::PackUnpack(127)).weight(2),
            Choice::exact(HaasAction::GemvTl1 {
                rows: 1,
                cols: 10,
                width: 5,
            }),
            Choice::exact(HaasAction::GemvTl1 {
                rows: 7,
                cols: 30,
                width: 10,
            })
            .weight(3),
            Choice::exact(HaasAction::GemvTl1 {
                rows: 12,
                cols: 40,
                width: 20,
            })
            .weight(2),
            Choice::exact(HaasAction::GemvNonDiv5 {
                rows: 3,
                cols: 7,
                width: 7,
            })
            .weight(3),
            Choice::exact(HaasAction::GemvNonDiv5 {
                rows: 4,
                cols: 9,
                width: 6,
            })
            .weight(3),
            Choice::exact(HaasAction::GemvNonDiv5 {
                rows: 5,
                cols: 13,
                width: 5,
            })
            .weight(2),
            Choice::exact(HaasAction::SentencePieceProto(0)),
            Choice::exact(HaasAction::SentencePieceProto(64)).weight(3),
            Choice::exact(HaasAction::SentencePieceProto(BLANK_TOKEN_ID)).weight(2),
            Choice::exact(HaasAction::SegmentAudio(0)),
            Choice::exact(HaasAction::SegmentAudio(480_000)),
            Choice::exact(HaasAction::SegmentAudio(480_001)).weight(2),
            Choice::exact(HaasAction::SegmentAudio(960_500)).weight(2),
            Choice::exact(HaasAction::SegmentAudio(2_000_000)).weight(2),
        ]
    }

    fn act(&self, w: &mut World<'_, HaasOracle>, action: HaasAction) -> Result<(), Failure> {
        w.state.steps += 1;
        w.send("haas", action);
        Ok(())
    }

    fn reply(
        &self,
        _w: &mut World<'_, HaasOracle>,
        _sent: &Sent,
        _reply: Value,
    ) -> Result<(), Failure> {
        Ok(())
    }

    fn check(&self, w: &World<'_, HaasOracle>) -> Result<(), Failure> {
        let app = w.app::<HaasApp>("haas");
        if let Some(ref err) = app.last_error {
            return Err(Failure::assert("haas-ternary-property", err.clone()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pbt_base3_pack_unpack_arbitrary_lengths() {
        let mut rng = Rng64::new(0x1111_2222_3333_4444);
        for len in [0usize, 1, 2, 3, 4, 5, 6, 9, 10, 11, 31, 64, 127, 257] {
            check_pack_unpack_roundtrip(rng.next_u64(), len).expect("edge pack/unpack");
        }
        for trial in 0..200u64 {
            let len = rng.range_usize(0, 513);
            check_pack_unpack_roundtrip(trial.wrapping_mul(31) ^ rng.next_u64(), len)
                .expect("random pack/unpack");
        }
    }

    #[test]
    fn pbt_ternary_gemv_matches_dequant_including_non_div5() {
        let mut rng = Rng64::new(0xAAAA_BBBB_CCCC_DDDD);
        let explicit_cases = [
            // TL1 SIMD fast path (cols % 5 == 0 && width % 5 == 0 && cols % width == 0)
            (1, 5, 5),
            (4, 10, 5),
            (7, 20, 10),
            (9, 45, 15),
            (16, 60, 20),
            // Non-divisible-by-5 cols and cross-row group widths
            (1, 1, 1),
            (3, 7, 7),
            (4, 9, 6),
            (5, 11, 5),
            (6, 13, 3),
            (8, 17, 4),
            (7, 23, 7),
        ];
        for (rows, cols, width) in explicit_cases {
            check_gemv_matches_dequant(rng.next_u64(), rows, cols, width, false)
                .expect("explicit gemv case");
        }

        for _ in 0..150 {
            let rows = rng.range_usize(1, 16);
            let cols = rng.range_usize(1, 64);
            let total = rows * cols;
            let divisors: Vec<usize> = (1..=total.min(32)).filter(|d| total % d == 0).collect();
            let width = divisors[rng.range_usize(0, divisors.len() - 1)];
            check_gemv_matches_dequant(rng.next_u64(), rows, cols, width, false)
                .expect("random gemv case");
        }
    }

    #[test]
    fn pbt_sentencepiece_model_proto_fuzz_and_blank_skip() {
        let mut rng = Rng64::new(0x5A5A_1234_9876_FEDC);
        for vocab_len in [0usize, 1, 16, 128, BLANK_TOKEN_ID] {
            check_sentencepiece_proto_property(rng.next_u64(), vocab_len)
                .expect("edge sentencepiece proto");
        }
        for _ in 0..100 {
            let vocab_len = rng.range_usize(1, 256);
            check_sentencepiece_proto_property(rng.next_u64(), vocab_len)
                .expect("random sentencepiece proto");
        }
    }

    #[test]
    fn pbt_segment_audio_contiguous_and_bounded() {
        let mut rng = Rng64::new(0xCAFE_BABE_0000_2026);
        let boundaries = [
            0usize, 1, 480, 16_000, 479_999, 480_000, 480_001, 496_000, 960_000, 960_001,
            1_440_000, 2_000_000,
        ];
        for len in boundaries {
            check_segment_audio_property(rng.next_u64(), len).expect("boundary segment_audio");
        }
        for _ in 0..40 {
            let len = rng.range_usize(0, 2_000_000);
            check_segment_audio_property(rng.next_u64(), len).expect("random segment_audio");
        }
    }
}
