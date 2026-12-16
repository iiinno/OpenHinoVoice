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
            preroll_ms: 250,
            silence_close_ms: 420,
            min_speech_rms: 0.008,
            speech_ratio: 2.2,
        }
    }
}

#[derive(Debug, Clone)]
pub enum VadEvent {
    PreGateOnset,
    SpeechConfirmed { start_sec: f64 },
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
    silence_samples: usize,
    seen_regions: usize,
    metrics: VadMetrics,
}

impl HybridVadGate {
    pub fn new(config: HybridVadConfig, detection: Option<SpeechDetection>) -> Self {
        let preroll_cap = (config.sample_rate as usize * config.preroll_ms as usize) / 1000;
        Self {
            config,
            detection,
            preroll: VecDeque::with_capacity(preroll_cap + 512),
            active_pcm: Vec::with_capacity(16_000 * 6),
            noise_floor: 0.003,
            in_speech: false,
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

    /// Feeds a 5–10ms mono `f32` frame and returns any VAD transition events.
    pub fn push_frame(&mut self, frame: &[f32]) -> Result<Vec<VadEvent>, FfiError> {
        let mut events = Vec::new();
        let rms = frame_rms(frame);
        self.metrics.last_frame_rms = rms;

        let threshold = self
            .config
            .min_speech_rms
            .max(self.noise_floor * self.config.speech_ratio);
        let is_loud = rms >= threshold;

        if !self.in_speech {
            self.noise_floor = self.noise_floor * 0.96 + rms * 0.04;
            self.metrics.noise_floor_rms = self.noise_floor;
            let max_preroll =
                (self.config.sample_rate as usize * self.config.preroll_ms as usize) / 1000;
            for &s in frame {
                if self.preroll.len() >= max_preroll {
                    self.preroll.pop_front();
                }
                self.preroll.push_back(s);
            }
            if is_loud {
                self.in_speech = true;
                self.silence_samples = 0;
                self.active_pcm.clear();
                self.active_pcm.extend(self.preroll.iter().copied());
                events.push(VadEvent::PreGateOnset);
            }
        } else {
            self.active_pcm.extend_from_slice(frame);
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
                events.push(VadEvent::SpeechConfirmed { start_sec });
            }
            let count = det.region_count();
            while self.seen_regions < count {
                let (s, e) = det.region(self.seen_regions)?;
                self.seen_regions += 1;
                self.metrics.regions_emitted += 1;
                let pcm = std::mem::take(&mut self.active_pcm);
                self.in_speech = false;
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
            (self.config.sample_rate as usize * self.config.silence_close_ms as usize) / 1000;
        if self.in_speech && self.silence_samples >= close_samples {
            let pcm = std::mem::take(&mut self.active_pcm);
            self.in_speech = false;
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

fn frame_rms(frame: &[f32]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = frame.iter().map(|s| s * s).sum();
    (sum_sq / frame.len() as f32).sqrt()
}
