//! Primitive, real-behavior audio -> VAD -> Japanese formatting E2E probes.
//! Runs identically on Linux/Colab and Windows using deterministic synthetic PCM.

use std::f32::consts::PI;
use std::time::Instant;

use ohv_format_fast::{
    FastLexicon, FormatProfile, FormattingPipeline, LexiconEntry, SpeculativeStage, Tier0Config,
};
use ohv_speech_ffi::{HybridVadConfig, HybridVadGate, VadEvent};
use ohv_win_io::{PcmRingBuffer, StreamingDownsampler16k};

use crate::{ProbeResult, ProbeStatus};

const OVERHEAD_BUDGET_MS: f64 = 5.0;

/// Runs all cross-platform audio & formatting probes in sequence.
pub fn run_audio_probes() -> Vec<ProbeResult> {
    vec![
        probe_onset_preroll_and_silence_close_48k(),
        probe_keyboard_click_impulse_and_clean_speech_16k(),
        probe_japanese_formatting_profiles(),
    ]
}

/// Invariant 1 & 4:
/// Pumps 48kHz PCM (ambient -> quiet consonant onset -> voiced speech -> trailing silence)
/// in real 10ms frames through PcmRingBuffer -> StreamingDownsampler16k -> HybridVadGate -> FormattingPipeline.
/// Proves Issue #21 (onset clipping) cannot regress, silence closes cleanly, and total non-ASR overhead < 5.0 ms.
fn probe_onset_preroll_and_silence_close_48k() -> ProbeResult {
    let name = "audio_48k_preroll_vad_budget";
    let input_rate = 48_000usize;
    let frame_48k = input_rate / 100; // 480 samples = 10ms

    // Build deterministic 48kHz waveform calibrated to HybridVadConfig::default()
    // (preroll=240ms, silence_close=600ms, min_speech_rms=0.003):
    //   0..300ms  : low ambient floor (amp 0.0005, RMS ~0.00035)
    // 300..420ms  : quiet consonant onset (amp 0.0032, RMS ~0.00226 < 0.003 threshold)
    // 420..870ms  : voiced speech (amp 0.12, RMS ~0.065 >> 0.003 threshold)
    // 870..1570ms : trailing silence (700ms > 600ms silence_close_ms)
    let mut pcm_48k = Vec::with_capacity((input_rate * 1570) / 1000);
    append_sine(&mut pcm_48k, input_rate, 300, 120.0, 0.0005);
    append_sine(&mut pcm_48k, input_rate, 120, 320.0, 0.0032);
    append_voiced_speech(&mut pcm_48k, input_rate, 450, 0.12);
    append_silence(&mut pcm_48k, input_rate, 700);

    let ring = PcmRingBuffer::with_capacity_pow2(4096);
    let mut downsampler = StreamingDownsampler16k::new(input_rate as u32);
    let mut vad = HybridVadGate::new(HybridVadConfig::default(), None);
    let pipeline = build_real_japanese_pipeline();

    let mut frame_buf = vec![0.0f32; frame_48k];
    let mut down_16k = Vec::with_capacity(256);

    let mut onset_seen = false;
    let mut utterances: Vec<Vec<f32>> = Vec::new();

    let t0 = Instant::now();
    for chunk in pcm_48k.chunks(frame_48k) {
        let pushed = ring.push_slice(chunk);
        if pushed != chunk.len() {
            return ProbeResult {
                name,
                status: ProbeStatus::Fail,
                elapsed_ms: elapsed_ms(t0),
                detail: format!("ring overflow: pushed {pushed}/{}", chunk.len()),
            };
        }
        let popped = ring.pop_into(&mut frame_buf[..chunk.len()]);
        down_16k.clear();
        downsampler.process(&frame_buf[..popped], &mut down_16k);

        let events = match vad.push_frame(&down_16k) {
            Ok(ev) => ev,
            Err(e) => {
                return ProbeResult {
                    name,
                    status: ProbeStatus::Fail,
                    elapsed_ms: elapsed_ms(t0),
                    detail: format!("VAD push_frame error: {e}"),
                };
            }
        };

        for ev in events {
            match ev {
                VadEvent::PreGateOnset => onset_seen = true,
                VadEvent::UtteranceReady { pcm, .. } => utterances.push(pcm),
                _ => {}
            }
        }
    }

    // Run real formatter on the closed utterance (representing the non-ASR post-decode step).
    let formatted = pipeline.format(
        "えーと、ひのぼいすを　じーぴーゆーあいで作る。",
        FormatProfile::Chat,
    );
    let total_ms = elapsed_ms(t0);

    if !onset_seen {
        return ProbeResult {
            name,
            status: ProbeStatus::Fail,
            elapsed_ms: total_ms,
            detail: "PreGateOnset never fired on voiced speech".into(),
        };
    }
    if utterances.len() != 1 {
        return ProbeResult {
            name,
            status: ProbeStatus::Fail,
            elapsed_ms: total_ms,
            detail: format!("expected 1 closed utterance, got {}", utterances.len()),
        };
    }

    let utt = &utterances[0];
    // Expected >= 240ms preroll + 430ms post-onset speech + 600ms silence close (~1270ms = 20,320 samples @ 16kHz)
    let min_expected_samples = (16_000 * 1220) / 1000;
    if utt.len() < min_expected_samples {
        return ProbeResult {
            name,
            status: ProbeStatus::Fail,
            elapsed_ms: total_ms,
            detail: format!(
                "preroll/utterance too short: {} samples (< {min_expected_samples})",
                utt.len()
            ),
        };
    }

    // Verify quiet sub-threshold consonant onset (300..420ms, preserved inside the 240ms preroll window)
    // was not clipped. Onset triggers after 20ms of voiced speech (440ms), so utt[0] = 200ms and
    // samples 1600..3520 correspond directly to the 300..420ms quiet consonant (RMS ~0.00226).
    let quiet_window = &utt[1600..3520];
    let quiet_rms = rms(quiet_window);
    if quiet_rms < 0.0015 {
        return ProbeResult {
            name,
            status: ProbeStatus::Fail,
            elapsed_ms: total_ms,
            detail: format!(
                "Issue #21 regression: quiet onset preroll clipped (rms={quiet_rms:.5} < 0.0015)"
            ),
        };
    }

    if formatted.text != "OpenHinoVoiceを GPUIで作る" {
        return ProbeResult {
            name,
            status: ProbeStatus::Fail,
            elapsed_ms: total_ms,
            detail: format!("unexpected Chat formatted output: {:?}", formatted.text),
        };
    }

    if total_ms >= OVERHEAD_BUDGET_MS {
        return ProbeResult {
            name,
            status: ProbeStatus::Fail,
            elapsed_ms: total_ms,
            detail: format!("non-ASR overhead {total_ms:.3}ms >= {OVERHEAD_BUDGET_MS:.1}ms budget"),
        };
    }

    ProbeResult {
        name,
        status: ProbeStatus::Pass,
        elapsed_ms: total_ms,
        detail: format!(
            "preroll_rms={quiet_rms:.4}, utt_samples={}, fmt_us={}",
            utt.len(),
            formatted.elapsed_us
        ),
    }
}

/// Verifies short keyboard-click impulses do not false-trigger VAD, while a real speech utterance
/// immediately afterward triggers onset and closes cleanly on silence.
fn probe_keyboard_click_impulse_and_clean_speech_16k() -> ProbeResult {
    let name = "audio_16k_click_reject_speech_close";
    let rate = 16_000usize;
    let frame_len = rate / 100; // 160 samples = 10ms

    // 200ms silence + 3 sharp 1-sample key clicks (amp 0.06 -> frame RMS ~0.0047 > 0.003,
    // rejected by HybridVadGate impulse + 20ms sustained-onset filter)
    // + 200ms silence + 400ms clean speech (amp 0.10) + 700ms trailing silence (> 600ms silence_close_ms).
    let mut pcm = Vec::with_capacity((rate * 1750) / 1000);
    append_silence(&mut pcm, rate, 200);
    for _ in 0..3 {
        let mut click_block = vec![0.0f32; (rate * 80) / 1000];
        click_block[10] = 0.06;
        pcm.extend_from_slice(&click_block);
    }
    let click_phase_end_frames = pcm.len() / frame_len;

    append_silence(&mut pcm, rate, 200);
    append_voiced_speech(&mut pcm, rate, 400, 0.10);
    append_silence(&mut pcm, rate, 700);

    let ring = PcmRingBuffer::with_capacity_pow2(2048);
    let mut downsampler = StreamingDownsampler16k::new(rate as u32);
    let mut vad = HybridVadGate::new(HybridVadConfig::default(), None);

    let mut frame_buf = vec![0.0f32; frame_len];
    let mut out_16k = Vec::with_capacity(frame_len);

    let mut false_onsets_during_clicks = 0usize;
    let mut speech_onsets = 0usize;
    let mut utterances_closed = 0usize;

    let t0 = Instant::now();
    for (frame_idx, chunk) in pcm.chunks(frame_len).enumerate() {
        ring.push_slice(chunk);
        let popped = ring.pop_into(&mut frame_buf[..chunk.len()]);
        out_16k.clear();
        downsampler.process(&frame_buf[..popped], &mut out_16k);

        let events = match vad.push_frame(&out_16k) {
            Ok(ev) => ev,
            Err(e) => {
                return ProbeResult {
                    name,
                    status: ProbeStatus::Fail,
                    elapsed_ms: elapsed_ms(t0),
                    detail: format!("VAD error: {e}"),
                };
            }
        };

        for ev in events {
            match ev {
                VadEvent::PreGateOnset => {
                    if frame_idx < click_phase_end_frames {
                        false_onsets_during_clicks += 1;
                    } else {
                        speech_onsets += 1;
                    }
                }
                VadEvent::UtteranceReady { .. } => {
                    utterances_closed += 1;
                }
                _ => {}
            }
        }
    }
    let ms = elapsed_ms(t0);

    if false_onsets_during_clicks > 0 {
        return ProbeResult {
            name,
            status: ProbeStatus::Fail,
            elapsed_ms: ms,
            detail: format!("keyboard clicks caused {false_onsets_during_clicks} false VAD onsets"),
        };
    }
    if speech_onsets != 1 || utterances_closed != 1 {
        return ProbeResult {
            name,
            status: ProbeStatus::Fail,
            elapsed_ms: ms,
            detail: format!(
                "expected 1 onset & 1 closed utterance, got onsets={speech_onsets}, closed={utterances_closed}"
            ),
        };
    }

    ProbeResult {
        name,
        status: ProbeStatus::Pass,
        elapsed_ms: ms,
        detail: "0 click false-triggers, 1 clean utterance closed".into(),
    }
}

/// Verifies deterministic Japanese Aho-Corasick lexicon + filler stripping + Code/Chat profiles.
fn probe_japanese_formatting_profiles() -> ProbeResult {
    let name = "format_ja_lexicon_code_chat";
    let t0 = Instant::now();
    let pipeline = build_real_japanese_pipeline();

    let cases = [
        (
            FormatProfile::Chat,
            "えーと、ひのぼいすを　じーぴーゆーあいで作る。",
            "OpenHinoVoiceを GPUIで作る",
        ),
        (
            FormatProfile::Code,
            "あのー、Ｖ１のしーえーぴーあいを実装する。",
            "V1のC-APIを実装する。",
        ),
    ];

    let mut total_fmt_us = 0u64;
    for (profile, raw, expected) in cases {
        let out = pipeline.format(raw, profile);
        total_fmt_us += out.elapsed_us;
        if out.stage != SpeculativeStage::Tier0Instant {
            return ProbeResult {
                name,
                status: ProbeStatus::Fail,
                elapsed_ms: elapsed_ms(t0),
                detail: format!("expected Tier0Instant stage, got {:?}", out.stage),
            };
        }
        if out.text != expected {
            return ProbeResult {
                name,
                status: ProbeStatus::Fail,
                elapsed_ms: elapsed_ms(t0),
                detail: format!(
                    "profile={profile:?} mismatch: got {:?}, expected {:?}",
                    out.text, expected
                ),
            };
        }
    }

    let ms = elapsed_ms(t0);
    if ms >= OVERHEAD_BUDGET_MS {
        return ProbeResult {
            name,
            status: ProbeStatus::Fail,
            elapsed_ms: ms,
            detail: format!("formatter took {ms:.3}ms >= {OVERHEAD_BUDGET_MS:.1}ms"),
        };
    }

    ProbeResult {
        name,
        status: ProbeStatus::Pass,
        elapsed_ms: ms,
        detail: format!("Chat & Code verbatim match (tier0={total_fmt_us}us)"),
    }
}

fn build_real_japanese_pipeline() -> FormattingPipeline {
    let lexicon = FastLexicon::compile(&[
        LexiconEntry {
            reading: "ひのぼいす".into(),
            surface: "OpenHinoVoice".into(),
        },
        LexiconEntry {
            reading: "じーぴーゆーあい".into(),
            surface: "GPUI".into(),
        },
        LexiconEntry {
            reading: "しーえーぴーあい".into(),
            surface: "C-API".into(),
        },
    ]);
    FormattingPipeline::new(lexicon, Tier0Config::default())
}

fn append_silence(dst: &mut Vec<f32>, rate: usize, ms: usize) {
    let n = (rate * ms) / 1000;
    dst.resize(dst.len() + n, 0.0);
}

fn append_sine(dst: &mut Vec<f32>, rate: usize, ms: usize, freq_hz: f32, amp: f32) {
    let n = (rate * ms) / 1000;
    for i in 0..n {
        let t = i as f32 / rate as f32;
        dst.push((2.0 * PI * freq_hz * t).sin() * amp);
    }
}

fn append_voiced_speech(dst: &mut Vec<f32>, rate: usize, ms: usize, amp: f32) {
    let n = (rate * ms) / 1000;
    for i in 0..n {
        let t = i as f32 / rate as f32;
        let s = 0.7 * (2.0 * PI * 220.0 * t).sin() + 0.3 * (2.0 * PI * 440.0 * t).sin();
        dst.push(s * amp);
    }
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt()
}

fn elapsed_ms(t0: Instant) -> f64 {
    t0.elapsed().as_secs_f64() * 1000.0
}
