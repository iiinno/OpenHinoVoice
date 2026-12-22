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
const TAIL_GUARD_SAMPLES: usize = SAMPLE_RATE as usize; // 16,000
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
    norm_mean: Vec<f32>,
    norm_var: Vec<f32>,
    norm_inv_std: Vec<f32>,
}

impl FrontendScratchpad {
    pub fn with_capacity(max_samples: usize, fft_scratch_len: usize) -> Self {
        Self {
            preemph: Vec::with_capacity(max_samples + N_FFT),
            fft_buf: vec![Complex::new(0.0, 0.0); N_FFT],
            fft_scratch: vec![Complex::new(0.0, 0.0); fft_scratch_len],
            power: vec![0.0f32; N_FFT / 2 + 1],
            norm_mean: Vec::with_capacity(128),
            norm_var: Vec::with_capacity(128),
            norm_inv_std: Vec::with_capacity(128),
        }
    }
}

/// Exact Haas-ja-v1.0 acoustic frontend parameterized by safetensors `window` and `fb`.
pub struct HaasFrontend {
    window: Vec<f32>,
    fb: Vec<f32>,
    /// Per-mel non-zero frequency bin span `(start_bin, end_bin)` (half-open) to skip ~95% zeros.
    fb_sparse: Vec<(usize, usize)>,
    n_mels: usize,
    n_freqs: usize,
    fft: Arc<dyn Fft<f32>>,
}

impl HaasFrontend {
    pub fn new(window: Vec<f32>, fb: Vec<f32>, n_mels: usize) -> Self {
        let n_freqs = N_FFT / 2 + 1;
        assert_eq!(window.len(), WIN_LENGTH);
        assert_eq!(fb.len(), n_mels * n_freqs);

        let mut fb_sparse = Vec::with_capacity(n_mels);
        for m in 0..n_mels {
            let row = &fb[m * n_freqs..(m + 1) * n_freqs];
            let first = row.iter().position(|&v| v != 0.0);
            let span = match first {
                Some(start) => {
                    let last = row.iter().rposition(|&v| v != 0.0).unwrap_or(start);
                    (start, last + 1)
                }
                None => (0, 0),
            };
            fb_sparse.push(span);
        }

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(N_FFT);
        Self {
            window,
            fb,
            fb_sparse,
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

        let valid_frames = (len / HOP_LENGTH).max(1);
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
                scratch.fft_buf[win_offset + k] = Complex::new(
                    scratch.preemph[start + win_offset + k] * self.window[k],
                    0.0,
                );
            }
            self.fft
                .process_with_scratch(&mut scratch.fft_buf, &mut scratch.fft_scratch);

            for f in 0..self.n_freqs {
                let c = scratch.fft_buf[f];
                scratch.power[f] = c.re * c.re + c.im * c.im;
            }

            let row = &mut mel[t * self.n_mels..(t + 1) * self.n_mels];
            for m in 0..self.n_mels {
                let (sb, eb) = self.fb_sparse[m];
                let fb_slice = &self.fb[m * self.n_freqs + sb..m * self.n_freqs + eb];
                let pow_slice = &scratch.power[sb..eb];
                let mut e = 0.0f32;
                for (&w, &p) in fb_slice.iter().zip(pow_slice.iter()) {
                    e += w * p;
                }
                row[m] = (e + LOG_ZERO_GUARD).ln();
            }
        }

        // Per-utterance Bessel-corrected (L - 1) normalization per mel bin.
        // Outer loop over time `t`, inner loop over `m` for L1-contiguous, auto-vectorizable access.
        if frames > 1 {
            let n_mels = self.n_mels;
            let inv_frames = 1.0 / (frames as f32);
            let denom = (frames - 1) as f32;

            scratch.norm_mean.clear();
            scratch.norm_mean.resize(n_mels, 0.0);
            scratch.norm_var.clear();
            scratch.norm_var.resize(n_mels, 0.0);
            scratch.norm_inv_std.clear();
            scratch.norm_inv_std.resize(n_mels, 0.0);

            let mean = &mut scratch.norm_mean;
            let var = &mut scratch.norm_var;
            let inv_std = &mut scratch.norm_inv_std;

            for t in 0..frames {
                let row = &mel[t * n_mels..(t + 1) * n_mels];
                for m in 0..n_mels {
                    mean[m] += row[m];
                }
            }
            for m in 0..n_mels {
                mean[m] *= inv_frames;
            }

            for t in 0..frames {
                let row = &mel[t * n_mels..(t + 1) * n_mels];
                for m in 0..n_mels {
                    let d = row[m] - mean[m];
                    var[m] += d * d;
                }
            }
            for m in 0..n_mels {
                inv_std[m] = 1.0 / ((var[m] / denom).sqrt() + NORM_EPS);
            }

            for t in 0..frames {
                let row = &mut mel[t * n_mels..(t + 1) * n_mels];
                for m in 0..n_mels {
                    row[m] = (row[m] - mean[m]) * inv_std[m];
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

/// Splits long 16 kHz audio (> 30 s / 480,000 samples) into `(start, end)` sample ranges
/// at the midpoint of the minimum-energy 640-sample window in `[22s, min(30s, rem - 1s)]`,
/// matching `haas.py::segments`.
pub fn segment_audio_ranges(pcm: &[f32]) -> Vec<(usize, usize)> {
    if pcm.is_empty() {
        return Vec::new();
    }
    if pcm.len() <= MAX_CHUNK_SAMPLES {
        return vec![(0, pcm.len())];
    }
    let mut ranges = Vec::new();
    let mut offset = 0usize;
    while offset < pcm.len() {
        let rem = pcm.len() - offset;
        if rem <= MAX_CHUNK_SAMPLES {
            ranges.push((offset, pcm.len()));
            break;
        }
        let hi = MAX_CHUNK_SAMPLES.min(rem.saturating_sub(TAIL_GUARD_SAMPLES));
        let lo = MIN_SPLIT_SAMPLES.min(hi.saturating_sub(ENERGY_WIN));
        let mut best_pos = hi;
        let mut best_energy = f32::INFINITY;
        let mut pos = lo;
        while pos + ENERGY_WIN <= hi {
            let e: f32 = pcm[offset + pos..offset + pos + ENERGY_WIN]
                .iter()
                .map(|&s| s * s)
                .sum();
            if e < best_energy {
                best_energy = e;
                best_pos = pos + ENERGY_WIN / 2;
            }
            pos += ENERGY_WIN / 2;
        }
        let split_at = best_pos.max(1).min(rem);
        ranges.push((offset, offset + split_at));
        offset += split_at;
    }
    ranges
}

/// Splits long audio (> 30s) at the midpoint of the minimum-energy 640-sample window
/// in `[22s, min(30s, len - 1s)]`, matching `haas.py`.
pub fn segment_audio(pcm: &[f32]) -> Vec<&[f32]> {
    if pcm.len() <= MAX_CHUNK_SAMPLES {
        return vec![pcm];
    }
    segment_audio_ranges(pcm)
        .into_iter()
        .map(|(s, e)| &pcm[s..e])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_mel_and_contiguous_norm_match_dense_reference() {
        let n_mels = 80;
        let n_freqs = N_FFT / 2 + 1;
        let window: Vec<f32> = (0..WIN_LENGTH)
            .map(|n| {
                0.5 - 0.5 * (2.0 * std::f32::consts::PI * (n as f32) / (WIN_LENGTH as f32)).cos()
            })
            .collect();

        // Build a realistic sparse triangular filterbank.
        let mut fb = vec![0.0f32; n_mels * n_freqs];
        for m in 0..n_mels {
            let center = 2 + m * 3;
            for f in center.saturating_sub(2)..=(center + 2).min(n_freqs - 1) {
                let dist = (f as isize - center as isize).unsigned_abs() as f32;
                fb[m * n_freqs + f] = (1.0 - dist / 3.0).max(0.0);
            }
        }

        // Synthetic 0.5s signal.
        let pcm: Vec<f32> = (0..8_000)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                0.3 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.15 * (2.0 * std::f32::consts::PI * 1320.0 * t).cos()
            })
            .collect();

        let fe = HaasFrontend::new(window.clone(), fb.clone(), n_mels);
        let mut scratch = fe.new_scratchpad(pcm.len());
        let actual = fe.extract(&pcm, &mut scratch);

        // Dense + strided reference calculation.
        let len = pcm.len().max(MIN_SAMPLES);
        let pad = N_FFT / 2;
        let mut preemph = vec![0.0f32; len + 2 * pad];
        preemph[pad] = pcm[0];
        for i in 1..pcm.len() {
            preemph[pad + i] = pcm[i] - PRE_EMPHASIS * pcm[i - 1];
        }
        let frames = (len / HOP_LENGTH).max(1);
        let padded_frames = frames.div_ceil(TIME_PAD_MULTIPLE) * TIME_PAD_MULTIPLE;
        let mut ref_mel = vec![0.0f32; padded_frames * n_mels];
        let win_offset = (N_FFT - WIN_LENGTH) / 2;
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(N_FFT);
        let mut fft_buf = vec![Complex::new(0.0, 0.0); N_FFT];
        let mut fft_scratch = vec![Complex::new(0.0, 0.0); fft.get_inplace_scratch_len()];
        let mut power = vec![0.0f32; n_freqs];

        for t in 0..frames {
            let start = t * HOP_LENGTH;
            fft_buf.fill(Complex::new(0.0, 0.0));
            for k in 0..WIN_LENGTH {
                fft_buf[win_offset + k] =
                    Complex::new(preemph[start + win_offset + k] * window[k], 0.0);
            }
            fft.process_with_scratch(&mut fft_buf, &mut fft_scratch);
            for f in 0..n_freqs {
                power[f] = fft_buf[f].re * fft_buf[f].re + fft_buf[f].im * fft_buf[f].im;
            }
            for m in 0..n_mels {
                let mut e = 0.0f32;
                for f in 0..n_freqs {
                    e += fb[m * n_freqs + f] * power[f];
                }
                ref_mel[t * n_mels + m] = (e + LOG_ZERO_GUARD).ln();
            }
        }
        let denom = (frames - 1) as f32;
        for m in 0..n_mels {
            let mut sum = 0.0f32;
            for t in 0..frames {
                sum += ref_mel[t * n_mels + m];
            }
            let mean = sum / frames as f32;
            let mut var = 0.0f32;
            for t in 0..frames {
                let d = ref_mel[t * n_mels + m] - mean;
                var += d * d;
            }
            let inv_std = 1.0 / ((var / denom).sqrt() + NORM_EPS);
            for t in 0..frames {
                ref_mel[t * n_mels + m] = (ref_mel[t * n_mels + m] - mean) * inv_std;
            }
        }

        assert_eq!(actual.valid_frames, frames);
        assert_eq!(actual.padded_frames, padded_frames);
        assert_eq!(actual.data.len(), ref_mel.len());
        let max_diff = actual
            .data
            .iter()
            .zip(ref_mel.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "max diff {max_diff} >= 1e-5");
    }
}
