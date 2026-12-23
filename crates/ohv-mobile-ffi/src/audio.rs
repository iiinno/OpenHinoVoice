//! Audio preprocessing, streaming linear resampling, PCM scratch buffering,
//! RMS energy computation, and Tier-0 formatting pipeline state.

use std::path::PathBuf;

use ohv_format_fast::{FastLexicon, FormatProfile, FormattingPipeline, LexiconEntry, Tier0Config};

use crate::types::{MobileConfig, DEFAULT_SAMPLE_RATE_HZ};

/// Initial pre-allocated capacity for the 16 kHz utterance PCM buffer (4 seconds).
pub(crate) const INITIAL_PCM_BUFFER_CAP: usize = DEFAULT_SAMPLE_RATE_HZ as usize * 4;

/// Upper bound on recycled scratch buffer capacity (16 seconds @ 16 kHz = 1 MB)
/// so mobile RSS does not stay permanently elevated after long utterances.
pub(crate) const MAX_RETAINED_SCRATCH_CAP: usize = DEFAULT_SAMPLE_RATE_HZ as usize * 16;

/// Minimum 16 kHz samples buffered before emitting the first live streaming partial (0.4 s).
pub(crate) const STREAMING_MIN_SAMPLES: usize = 6_400;

/// Minimum new 16 kHz samples between incremental streaming partial ticks (300 ms).
pub(crate) const STREAMING_PARTIAL_STEP_SAMPLES: usize = 4_800;

/// Minimum RMS floor for triggering live partial preview even when strict VAD threshold isn't crossed yet.
pub(crate) const STREAMING_PARTIAL_RMS_FLOOR: f32 = 0.0025;

/// Zero-allocation streaming linear downsampler/resampler to 16 kHz mono `f32`.
pub(crate) struct LinearDownsampler16k {
    ratio: f64,
    phase: f64,
    last_sample: f32,
}

impl LinearDownsampler16k {
    pub(crate) fn new(input_rate_hz: u32) -> Self {
        let safe_rate = if input_rate_hz == 0 {
            DEFAULT_SAMPLE_RATE_HZ
        } else {
            input_rate_hz.max(1_000)
        };
        Self {
            ratio: safe_rate as f64 / DEFAULT_SAMPLE_RATE_HZ as f64,
            phase: 0.0,
            last_sample: 0.0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.phase = 0.0;
        self.last_sample = 0.0;
    }

    #[inline]
    pub(crate) fn is_passthrough(&self) -> bool {
        (self.ratio - 1.0).abs() < 1e-6
    }

    pub(crate) fn estimate_output_len(&self, input_len: usize) -> usize {
        if input_len == 0 {
            return 0;
        }
        if self.is_passthrough() {
            input_len
        } else {
            ((input_len as f64) / self.ratio).ceil() as usize + 1
        }
    }

    pub(crate) fn push_i16(&mut self, pcm16: &[i16], out: &mut Vec<f32>) {
        if pcm16.is_empty() {
            return;
        }
        if self.is_passthrough() {
            out.reserve(pcm16.len());
            for &s in pcm16 {
                out.push(s as f32 / 32768.0);
            }
            if let Some(&last) = pcm16.last() {
                self.last_sample = last as f32 / 32768.0;
            }
            return;
        }

        let len = pcm16.len();
        out.reserve(self.estimate_output_len(len));
        while (self.phase as usize) < len {
            let idx = self.phase as usize;
            let frac = (self.phase - idx as f64) as f32;
            let s0 = if idx == 0 {
                self.last_sample
            } else {
                pcm16[idx - 1] as f32 / 32768.0
            };
            let s1 = pcm16[idx] as f32 / 32768.0;
            let interp = s0 + (s1 - s0) * frac;
            out.push(if interp.is_finite() { interp } else { 0.0 });
            self.phase += self.ratio;
        }
        self.phase = (self.phase - len as f64).max(0.0);
        if let Some(&last) = pcm16.last() {
            self.last_sample = last as f32 / 32768.0;
        }
    }
}

pub(crate) struct AudioState {
    pub(crate) config: MobileConfig,
    pub(crate) model_path: Option<PathBuf>,
    pub(crate) pcm_buffer: Vec<f32>,
    /// Persistent scratch buffer swapped with `pcm_buffer` on commit to avoid
    /// dropping and reallocating capacity on every utterance.
    pub(crate) scratch_pcm: Vec<f32>,
    pub(crate) downsampler: LinearDownsampler16k,
    pub(crate) speech_detected: bool,
    pub(crate) silence_samples: usize,
    pub(crate) last_partial_samples: usize,
    /// Adaptive ambient noise floor (Desktop `HybridVadGate` parity).
    pub(crate) noise_floor: f32,
}

impl AudioState {
    pub(crate) fn new(config: MobileConfig, model_path: Option<PathBuf>) -> Self {
        let downsampler = LinearDownsampler16k::new(config.sample_rate_hz);
        Self {
            config,
            model_path,
            pcm_buffer: Vec::with_capacity(INITIAL_PCM_BUFFER_CAP),
            scratch_pcm: Vec::with_capacity(INITIAL_PCM_BUFFER_CAP),
            downsampler,
            speech_detected: false,
            silence_samples: 0,
            last_partial_samples: 0,
            noise_floor: 0.004,
        }
    }

    pub(crate) fn reset_utterance_buffers(&mut self) {
        self.pcm_buffer.clear();
        self.downsampler.reset();
        self.speech_detected = false;
        self.silence_samples = 0;
        self.last_partial_samples = 0;
        self.noise_floor = 0.004;
    }

    pub(crate) fn take_pcm_with_scratch(&mut self) -> Vec<f32> {
        let mut out = Vec::new();
        std::mem::swap(&mut out, &mut self.pcm_buffer);
        std::mem::swap(&mut self.pcm_buffer, &mut self.scratch_pcm);
        self.pcm_buffer.clear();
        self.downsampler.reset();
        self.speech_detected = false;
        self.silence_samples = 0;
        self.last_partial_samples = 0;
        self.noise_floor = 0.004;
        out
    }

    pub(crate) fn recycle_scratch(&mut self, mut buf: Vec<f32>) {
        buf.clear();
        if buf.capacity() > MAX_RETAINED_SCRATCH_CAP {
            buf.shrink_to(INITIAL_PCM_BUFFER_CAP);
        }
        if buf.capacity() > self.scratch_pcm.capacity() {
            self.scratch_pcm = buf;
        }
    }
}

pub(crate) struct FormatterState {
    pub(crate) lexicon_entries: Vec<LexiconEntry>,
    pub(crate) lexicon: FastLexicon,
    pub(crate) pipeline: FormattingPipeline,
    pub(crate) enable_fast_format: bool,
    pub(crate) format_profile: FormatProfile,
}

impl FormatterState {
    pub(crate) fn new(config: &MobileConfig) -> Self {
        Self {
            lexicon_entries: Vec::new(),
            lexicon: FastLexicon::empty(),
            pipeline: FormattingPipeline::new(FastLexicon::empty(), config.tier0_config()),
            enable_fast_format: config.enable_fast_format,
            format_profile: config.format_profile,
        }
    }

    pub(crate) fn rebuild(&mut self, tier0: Tier0Config) {
        self.lexicon = FastLexicon::compile(&self.lexicon_entries);
        let pipeline_lexicon = FastLexicon::compile(&self.lexicon_entries);
        self.pipeline = FormattingPipeline::new(pipeline_lexicon, tier0);
    }

    pub(crate) fn format_transcript(&self, raw_text: &str) -> String {
        if self.enable_fast_format {
            self.pipeline.format(raw_text, self.format_profile).text
        } else {
            self.lexicon.apply(raw_text)
        }
    }
}

pub(crate) fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    for &s in samples {
        if s.is_finite() {
            let v = f64::from(s);
            sum_sq += v * v;
        }
    }
    (sum_sq / (samples.len() as f64)).sqrt() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_rms_handles_empty_and_non_finite_samples() {
        assert_eq!(compute_rms(&[]), 0.0);
        let rms = compute_rms(&[0.5, f32::NAN, f32::INFINITY, -0.5]);
        assert!(rms.is_finite());
        assert!((rms - (0.5_f64 / 4.0).sqrt() as f32).abs() < 1e-6);
    }

    #[test]
    fn downsampler_zero_rate_falls_back_to_passthrough() {
        let mut ds = LinearDownsampler16k::new(0);
        assert!(ds.is_passthrough());
        let mut out = Vec::new();
        ds.push_i16(&[0, 16_384, -16_384], &mut out);
        assert_eq!(out.len(), 3);
        assert!((out[1] - 0.5).abs() < 1e-6);
        assert!((out[2] + 0.5).abs() < 1e-6);
    }
}
