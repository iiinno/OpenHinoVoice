//! Hybrid sub-10ms RMS pre-gate + streaming Silero-VAD (`1.2 MB`) utterance boundary detector.

use std::collections::VecDeque;

use crate::ffi::{FfiError, SpeechDetection};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadBackendMode {
    HybridSilero,
    RmsFallback,
}

#[derive(Debug, Clone)]
pub struct HybridVadConfig {
    pub sample_rate: u32,
    pub preroll_ms: u32,
    pub silence_close_ms: u32,
    pub min_speech_rms: f32,
    pub speech_ratio: f32,
}

impl Default for HybridVadConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            preroll_ms: 240,
            silence_close_ms: 600,
            min_speech_rms: 0.003,
            speech_ratio: 1.8,
        }
    }
}

#[derive(Debug, Clone)]
pub enum VadEvent {
    PreGateOnset,
    SpeechConfirmed {
        start_sec: f64,
    },
    PreGateFalseAlarm,
    UtteranceReady {
        start_sec: f64,
        end_sec: f64,
        pcm: Vec<f32>,
    },
}

#[derive(Debug, Clone, Default)]
pub struct VadMetrics {
    pub noise_floor_rms: f32,
    pub last_frame_rms: f32,
    pub regions_emitted: usize,
}

/// Hybrid RMS pre-gate + optional streaming Silero-VAD (`speech.cpp` C-API).
pub struct HybridVadGate {
    config: HybridVadConfig,
    detection: Option<SpeechDetection>,
    preroll: VecDeque<f32>,
    active_pcm: Vec<f32>,
    noise_floor: f32,
    in_speech: bool,
    onset_samples: usize,
    silence_samples: usize,
    seen_regions: usize,
    metrics: VadMetrics,
}

/// Minimum sustained non-impulsive speech duration (ms) required before firing
/// `PreGateOnset`. Rejects 1-frame mechanical keyboard clicks / mic pops while
/// keeping 100% of onset samples intact inside the preroll buffer.
const ONSET_MIN_MS: usize = 20;

/// Peak-to-RMS crest factor above which a >=64-sample frame is classified as a
/// sharp impulsive transient (e.g., 1–2 sample key click) rather than speech.
const IMPULSE_CREST_FACTOR: f32 = 8.0;

impl HybridVadGate {
    pub fn new(mut config: HybridVadConfig, detection: Option<SpeechDetection>) -> Self {
        config.sample_rate = config.sample_rate.max(8_000);
        config.preroll_ms = config.preroll_ms.min(5_000);
        config.silence_close_ms = config.silence_close_ms.clamp(20, 15_000);
        if !config.min_speech_rms.is_finite() {
            config.min_speech_rms = 0.003;
        } else {
            config.min_speech_rms = config.min_speech_rms.clamp(0.0005, 0.5);
        }
        if !config.speech_ratio.is_finite() {
            config.speech_ratio = 1.8;
        } else {
            config.speech_ratio = config.speech_ratio.clamp(1.0, 20.0);
        }

        let preroll_cap = (config.sample_rate as usize * config.preroll_ms as usize) / 1000;
        Self {
            config,
            detection,
            preroll: VecDeque::with_capacity(preroll_cap + 512),
            active_pcm: Vec::with_capacity(16_000 * 6),
            noise_floor: 0.0012,
            in_speech: false,
            onset_samples: 0,
            silence_samples: 0,
            seen_regions: 0,
            metrics: VadMetrics::default(),
        }
    }

    pub fn mode(&self) -> VadBackendMode {
        if self.detection.is_some() {
            VadBackendMode::HybridSilero
        } else {
            VadBackendMode::RmsFallback
        }
    }

    pub fn metrics(&self) -> &VadMetrics {
        &self.metrics
    }

    pub fn is_in_speech(&self) -> bool {
        self.in_speech
    }

    /// Resets transient speech/preroll buffers between recording sessions.
    pub fn reset(&mut self) {
        self.preroll.clear();
        self.active_pcm.clear();
        self.in_speech = false;
        self.onset_samples = 0;
        self.silence_samples = 0;
        self.noise_floor = 0.0012;
    }

    /// Feeds a 5–10ms mono `f32` frame and returns any VAD transition events.
    pub fn push_frame(&mut self, frame: &[f32]) -> Result<Vec<VadEvent>, FfiError> {
        let mut events = Vec::new();
        if frame.is_empty() {
            return Ok(events);
        }

        let (rms, peak) = frame_rms_and_peak(frame);
        self.metrics.last_frame_rms = rms;

        let threshold = self
            .config
            .min_speech_rms
            .max(self.noise_floor * self.config.speech_ratio);
        let is_loud = rms >= threshold;
        let is_impulse = frame.len() >= 64 && rms > 0.0 && (peak / rms) > IMPULSE_CREST_FACTOR;

        if !self.in_speech {
            // Only learn background noise from genuinely quiet, non-impulsive frames (<= 0.015 RMS)
            // so soft speech, breaths, or key clicks never inflate the noise floor above voice level.
            if rms <= 0.015 && !is_impulse {
                self.noise_floor = (self.noise_floor * 0.96 + rms * 0.04).clamp(0.0003, 0.015);
            }
            self.metrics.noise_floor_rms = self.noise_floor;
            let max_preroll =
                (self.config.sample_rate as usize * self.config.preroll_ms as usize) / 1000;
            if max_preroll > 0 {
                for &s in frame {
                    let clean = if s.is_finite() { s } else { 0.0 };
                    if self.preroll.len() >= max_preroll {
                        self.preroll.pop_front();
                    }
                    self.preroll.push_back(clean);
                }
            }
            let onset_min_samples =
                ((self.config.sample_rate as usize * ONSET_MIN_MS) / 1000).max(1);
            if is_loud && !is_impulse {
                self.onset_samples = self.onset_samples.saturating_add(frame.len());
                if self.onset_samples >= onset_min_samples {
                    self.in_speech = true;
                    self.onset_samples = 0;
                    self.silence_samples = 0;
                    self.active_pcm.clear();
                    if max_preroll > 0 {
                        self.active_pcm.extend(self.preroll.iter().copied());
                    } else {
                        self.active_pcm.extend(frame.iter().map(|&s| {
                            if s.is_finite() {
                                s
                            } else {
                                0.0
                            }
                        }));
                    }
                    events.push(VadEvent::PreGateOnset);
                }
            } else {
                self.onset_samples = 0;
            }
        } else {
            self.active_pcm
                .extend(frame.iter().map(|&s| if s.is_finite() { s } else { 0.0 }));
            if is_loud {
                self.silence_samples = 0;
            } else {
                self.silence_samples += frame.len();
            }
        }

        if let Some(det) = self.detection.as_mut() {
            det.push(frame)?;
            let (speaking, start_sec, kept) = det.speaking();
            if speaking && kept && !self.in_speech {
                self.in_speech = true;
                self.onset_samples = 0;
                events.push(VadEvent::SpeechConfirmed { start_sec });
            }
            let count = det.region_count();
            while self.seen_regions < count {
                let (s, e) = det.region(self.seen_regions)?;
                self.seen_regions += 1;
                self.metrics.regions_emitted += 1;
                let pcm = std::mem::take(&mut self.active_pcm);
                self.in_speech = false;
                self.onset_samples = 0;
                self.silence_samples = 0;
                events.push(VadEvent::UtteranceReady {
                    start_sec: s,
                    end_sec: e,
                    pcm,
                });
            }
            return Ok(events);
        }

        // Pure RMS fallback when Silero-VAD DLL is unavailable.
        let close_samples =
            ((self.config.sample_rate as usize * self.config.silence_close_ms as usize) / 1000)
                .max(1);
        if self.in_speech && !is_loud && self.silence_samples >= close_samples {
            let pcm = std::mem::take(&mut self.active_pcm);
            self.in_speech = false;
            self.onset_samples = 0;
            self.silence_samples = 0;
            self.metrics.regions_emitted += 1;
            let dur = pcm.len() as f64 / self.config.sample_rate as f64;
            events.push(VadEvent::UtteranceReady {
                start_sec: 0.0,
                end_sec: dur,
                pcm,
            });
        }

        Ok(events)
    }
}

fn frame_rms_and_peak(frame: &[f32]) -> (f32, f32) {
    if frame.is_empty() {
        return (0.0, 0.0);
    }
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    for &s in frame {
        if s.is_finite() {
            let v = s.clamp(-1.0, 1.0);
            let abs = v.abs();
            if abs > peak {
                peak = abs;
            }
            sum_sq += (v as f64) * (v as f64);
        }
    }
    ((sum_sq / frame.len() as f64).sqrt() as f32, peak)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tear_pbt::{gens, prop_assert};

    #[tear_pbt::test]
    fn vad_gate_never_poisons_noise_floor_or_emits_non_finite_pcm() {
        let sr_gen = gens::one_of(vec![
            gens::constant_from(vec![0u32, 8_000, 16_000, 48_000]),
            gens::u32_range(0..=48_000),
        ]);
        let pre_gen = gens::u32_range(0..=1_000);
        let sil_gen = gens::u32_range(0..=1_000);
        let min_rms_gen = gens::f32();
        let ratio_gen = gens::f32();
        let frames_gen = gens::vec(gens::vec(gens::f32(), 0..=160), 1..=24);

        tear_pbt::property(
            (sr_gen, pre_gen, sil_gen, min_rms_gen, ratio_gen, frames_gen),
            |_cx, (sr, pre, sil, min_rms, ratio, frames)| -> Result<(), String> {
                let cfg = HybridVadConfig {
                    sample_rate: sr,
                    preroll_ms: pre,
                    silence_close_ms: sil,
                    min_speech_rms: min_rms,
                    speech_ratio: ratio,
                };
                let mut gate = HybridVadGate::new(cfg, None);
                for frame in &frames {
                    let events = gate.push_frame(frame).expect("rms fallback never errors");
                    prop_assert!(gate.metrics().noise_floor_rms.is_finite());
                    prop_assert!(gate.metrics().last_frame_rms.is_finite());
                    for ev in events {
                        if let VadEvent::UtteranceReady {
                            start_sec,
                            end_sec,
                            pcm,
                        } = ev
                        {
                            prop_assert!(start_sec.is_finite() && end_sec.is_finite());
                            prop_assert!(end_sec >= start_sec);
                            prop_assert!(!pcm.is_empty());
                            prop_assert!(pcm.iter().all(|s| s.is_finite()));
                        }
                    }
                }
                Ok(())
            },
        )
        .check();
    }

    #[test]
    fn rejects_keyboard_click_impulses_and_closes_voiced_speech() {
        let rate = 16_000usize;
        let frame_len = rate / 100; // 10ms = 160 samples
        let mut pcm = vec![0.0f32; (rate * 200) / 1000];
        for amp in [0.06f32, 0.12, 0.25] {
            let mut click_block = vec![0.0f32; (rate * 80) / 1000];
            click_block[10] = amp;
            pcm.extend_from_slice(&click_block);
        }
        let click_phase_end_frames = pcm.len() / frame_len;
        pcm.resize(pcm.len() + (rate * 200) / 1000, 0.0);
        // 400ms voiced speech
        let speech_len = (rate * 400) / 1000;
        for i in 0..speech_len {
            let t = i as f32 / rate as f32;
            let s = 0.7 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                + 0.3 * (2.0 * std::f32::consts::PI * 440.0 * t).sin();
            pcm.push(s * 0.10);
        }
        // 700ms trailing silence (> default 600ms silence_close_ms)
        pcm.resize(pcm.len() + (rate * 700) / 1000, 0.0);

        let mut gate = HybridVadGate::new(HybridVadConfig::default(), None);
        let mut click_onsets = 0usize;
        let mut speech_onsets = 0usize;
        let mut closed = 0usize;

        for (idx, chunk) in pcm.chunks(frame_len).enumerate() {
            for ev in gate.push_frame(chunk).expect("push_frame") {
                match ev {
                    VadEvent::PreGateOnset => {
                        if idx < click_phase_end_frames {
                            click_onsets += 1;
                        } else {
                            speech_onsets += 1;
                        }
                    }
                    VadEvent::UtteranceReady { .. } => closed += 1,
                    _ => {}
                }
            }
        }

        assert_eq!(
            click_onsets, 0,
            "impulsive key clicks must not trigger onset"
        );
        assert_eq!(
            speech_onsets, 1,
            "voiced speech must trigger exactly one onset"
        );
        assert_eq!(
            closed, 1,
            "trailing silence must close exactly one utterance"
        );
    }

    #[test]
    fn preserves_subthreshold_onset_in_preroll_and_closes_on_silence() {
        let rate = 16_000usize;
        let frame_len = rate / 100; // 10ms = 160 samples
        let mut pcm = Vec::with_capacity((rate * 1570) / 1000);
        // 0..300ms ambient (amp 0.0005, RMS ~0.00035)
        for i in 0..(rate * 300) / 1000 {
            let t = i as f32 / rate as f32;
            pcm.push((2.0 * std::f32::consts::PI * 120.0 * t).sin() * 0.0005);
        }
        // 300..420ms quiet sub-threshold consonant (amp 0.0032, RMS ~0.00226 < 0.003)
        for i in 0..(rate * 120) / 1000 {
            let t = i as f32 / rate as f32;
            pcm.push((2.0 * std::f32::consts::PI * 320.0 * t).sin() * 0.0032);
        }
        // 420..870ms voiced speech (amp 0.12)
        for i in 0..(rate * 450) / 1000 {
            let t = i as f32 / rate as f32;
            let s = 0.7 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                + 0.3 * (2.0 * std::f32::consts::PI * 440.0 * t).sin();
            pcm.push(s * 0.12);
        }
        // 870..1570ms trailing silence (700ms > 600ms default silence_close_ms)
        pcm.resize(pcm.len() + (rate * 700) / 1000, 0.0);

        let mut gate = HybridVadGate::new(HybridVadConfig::default(), None);
        let mut onsets = 0usize;
        let mut utterances = Vec::new();
        for chunk in pcm.chunks(frame_len) {
            for ev in gate.push_frame(chunk).expect("push_frame") {
                match ev {
                    VadEvent::PreGateOnset => onsets += 1,
                    VadEvent::UtteranceReady { pcm, .. } => utterances.push(pcm),
                    _ => {}
                }
            }
        }

        assert_eq!(onsets, 1);
        assert_eq!(utterances.len(), 1);
        let utt = &utterances[0];
        assert!(
            utt.len() >= (rate * 1220) / 1000,
            "unexpected short utterance: {}",
            utt.len()
        );
        let (quiet_rms, _) = frame_rms_and_peak(&utt[1600..3520]);
        assert!(
            quiet_rms >= 0.0015,
            "sub-threshold consonant onset clipped from preroll: rms={quiet_rms:.5}"
        );
    }

    #[test]
    fn rejects_single_sample_impulse_inside_20ms_frame() {
        let mut gate = HybridVadGate::new(HybridVadConfig::default(), None);
        let mut frame = vec![0.0f32; 320]; // 20ms @ 16kHz
        frame[42] = 0.15; // crest factor = sqrt(320) ~= 17.9 > 8.0
        let events = gate.push_frame(&frame).expect("push_frame");
        assert!(
            events.is_empty(),
            "single-sample impulse in 20ms frame must not trigger onset"
        );
        assert!(!gate.is_in_speech());
    }
}
