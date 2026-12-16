//! Lock-free, pre-allocated 16 kHz PCM -> Log-Mel spectrogram frontend
//! matching `StudioYebisu-ship-it/Haas-ja-v1.0-Ternary/haas.py::frontend`.

use std::sync::Arc;

use rustfft::{num_complex::Complex, Fft, FftPlanner};

pub const SAMPLE_RATE: u32 = 16_000;
pub const MIN_SAMPLES: usize = 480;
pub const PRE_EMPHASIS: f32 = 0.97;
pub const N_FFT: usize = 512;
pub const HOP_LENGTH: usize = 160;
pub const WIN_LENGTH: usize = 400;
pub const LOG_ZERO_GUARD: f32 = 1.0 / 16_777_216.0; // 2^-24
pub const NORM_EPS: f32 = 1e-5;
pub const TIME_PAD_MULTIPLE: usize = 16;

const MAX_CHUNK_SAMPLES: usize = 30 * SAMPLE_RATE as usize; // 480,000
const MIN_SPLIT_SAMPLES: usize = 22 * SAMPLE_RATE as usize;
const ENERGY_WIN: usize = 640;

/// Extracted Log-Mel features `[padded_frames, n_mels]` ready for 8x pre-encode.
#[derive(Debug, Clone)]
pub struct MelFeatures {
    pub data: Vec<f32>,
    pub valid_frames: usize,
    pub padded_frames: usize,
    pub n_mels: usize,
}

/// Reusable scratch buffers to eliminate per-utterance heap allocations.
pub struct FrontendScratchpad {
    preemph: Vec<f32>,
    fft_buf: Vec<Complex<f32>>,
    fft_scratch: Vec<Complex<f32>>,
    power: Vec<f32>,
}

impl FrontendScratchpad {
    pub fn with_capacity(max_samples: usize, fft_scratch_len: usize) -> Self {
        Self {
            preemph: Vec::with_capacity(max_samples + N_FFT),
            fft_buf: vec![Complex::new(0.0, 0.0); N_FFT],
            fft_scratch: vec![Complex::new(0.0, 0.0); fft_scratch_len],
            power: vec![0.0f32; N_FFT / 2 + 1],
        }
    }
}

/// Exact Haas-ja-v1.0 acoustic frontend parameterized by safetensors `window` and `fb`.
pub struct HaasFrontend {
    window: Vec<f32>,
    fb: Vec<f32>,
    n_mels: usize,
    n_freqs: usize,
    fft: Arc<dyn Fft<f32>>,
}

impl HaasFrontend {
    pub fn new(window: Vec<f32>, fb: Vec<f32>, n_mels: usize) -> Self {
        let n_freqs = N_FFT / 2 + 1;
        assert_eq!(window.len(), WIN_LENGTH);
        assert_eq!(fb.len(), n_mels * n_freqs);
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(N_FFT);
        Self {
            window,
            fb,
            n_mels,
            n_freqs,
            fft,
        }
    }

    pub fn new_scratchpad(&self, max_samples: usize) -> FrontendScratchpad {
        FrontendScratchpad::with_capacity(max_samples, self.fft.get_inplace_scratch_len())
    }

    /// Extracts normalized Log-Mel spectrogram into `MelFeatures`.
    pub fn extract(&self, pcm: &[f32], scratch: &mut FrontendScratchpad) -> MelFeatures {
        let raw_len = pcm.len();
        let len = raw_len.max(MIN_SAMPLES);
        let pad = N_FFT / 2;

        scratch.preemph.clear();
        scratch.preemph.resize(len + 2 * pad, 0.0);

        if raw_len > 0 {
            scratch.preemph[pad] = pcm[0];
            for i in 1..raw_len {
                scratch.preemph[pad + i] = pcm[i] - PRE_EMPHASIS * pcm[i - 1];
            }
        }

        let valid_frames = (raw_len / HOP_LENGTH).max(1);
        let total_frames = (len / HOP_LENGTH) + 1;
        let frames = valid_frames.min(total_frames);
        let padded_frames = frames.div_ceil(TIME_PAD_MULTIPLE) * TIME_PAD_MULTIPLE;

        let mut mel = vec![0.0f32; padded_frames * self.n_mels];
        let win_offset = (N_FFT - WIN_LENGTH) / 2;

        for t in 0..frames {
            let start = t * HOP_LENGTH;
            for c in &mut scratch.fft_buf {
                *c = Complex::new(0.0, 0.0);
            }
            for k in 0..WIN_LENGTH {
                scratch.fft_buf[win_offset + k] =
                    Complex::new(scratch.preemph[start + win_offset + k] * self.window[k], 0.0);
            }
            self.fft
                .process_with_scratch(&mut scratch.fft_buf, &mut scratch.fft_scratch);

            for f in 0..self.n_freqs {
                let c = scratch.fft_buf[f];
                scratch.power[f] = c.re * c.re + c.im * c.im;
            }

            let row = &mut mel[t * self.n_mels..(t + 1) * self.n_mels];
            for m in 0..self.n_mels {
                let fb_row = &self.fb[m * self.n_freqs..(m + 1) * self.n_freqs];
                let mut e = 0.0f32;
                for f in 0..self.n_freqs {
                    e += fb_row[f] * scratch.power[f];
                }
                row[m] = (e + LOG_ZERO_GUARD).ln();
            }
        }

        // Per-utterance Bessel-corrected (L - 1) normalization per mel bin.
        if frames > 1 {
            let denom = (frames - 1) as f32;
            for m in 0..self.n_mels {
                let mut sum = 0.0f32;
                for t in 0..frames {
                    sum += mel[t * self.n_mels + m];
                }
                let mean = sum / frames as f32;
                let mut var = 0.0f32;
                for t in 0..frames {
                    let d = mel[t * self.n_mels + m] - mean;
                    var += d * d;
                }
                let inv_std = 1.0 / ((var / denom).sqrt() + NORM_EPS);
                for t in 0..frames {
                    mel[t * self.n_mels + m] = (mel[t * self.n_mels + m] - mean) * inv_std;
                }
            }
        }

        MelFeatures {
            data: mel,
            valid_frames: frames,
            padded_frames,
            n_mels: self.n_mels,
        }
    }
}

/// Splits long audio (> 30s) at the midpoint of the minimum-energy 640-sample window
/// in `[22s, min(30s, len - 1s)]`, matching `haas.py`.
pub fn segment_audio(pcm: &[f32]) -> Vec<&[f32]> {
    if pcm.len() <= MAX_CHUNK_SAMPLES {
        return vec![pcm];
    }
    let mut chunks = Vec::new();
    let mut offset = 0usize;
    while offset < pcm.len() {
        let rem = pcm.len() - offset;
        if rem <= MAX_CHUNK_SAMPLES {
            chunks.push(&pcm[offset..]);
            break;
        }
        let hi = MAX_CHUNK_SAMPLES.min(rem.saturating_sub(SAMPLE_RATE as usize));
        let lo = MIN_SPLIT_SAMPLES.min(hi.saturating_sub(ENERGY_WIN));
        let mut best_pos = hi;
        let mut best_energy = f32::INFINITY;
        let mut pos = lo;
        while pos + ENERGY_WIN <= hi {
            let e: f32 = pcm[offset + pos..offset + pos + ENERGY_WIN]
                .iter()
                .map(|s| s * s)
                .sum();
            if e < best_energy {
                best_energy = e;
                best_pos = pos + ENERGY_WIN / 2;
            }
            pos += ENERGY_WIN / 2;
        }
        chunks.push(&pcm[offset..offset + best_pos]);
        offset += best_pos;
    }
    chunks
}
