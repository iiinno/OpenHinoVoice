//! Microsecond-precision stage timing and rolling p50/p95 latency aggregation.
//!
//! Designed for zero-allocation hot-path recording in [`VoicePipeline`] and
//! real-time display in the GPUI live latency pill (`ohv-ui-overlay`).

use crate::events::{LatencyBreakdown, LatencySummary};
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

/// Target end-to-end latency budget on CPU (voice-end -> formatted paste), in ms.
pub const TARGET_CPU_E2E_MS: f32 = 150.0;

/// Target end-to-end latency budget on GPU (voice-end -> formatted paste), in ms.
pub const TARGET_GPU_E2E_MS: f32 = 60.0;

/// Default rolling window size for the GPUI live latency pill aggregator.
pub const DEFAULT_RING_CAPACITY: usize = 64;

/// Discrete measured stages from voice-end to committed paste.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Stage {
    VadClose,
    AudioTransfer,
    AsrInfer,
    Format,
    Paste,
}

/// Completed per-utterance latency measurements in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UtteranceMetrics {
    pub utterance_id: u64,
    pub vad_close_ms: f32,
    pub audio_transfer_ms: f32,
    pub asr_infer_ms: f32,
    pub format_ms: f32,
    pub paste_ms: f32,
    pub total_e2e_ms: f32,
}

impl UtteranceMetrics {
    /// Returns `true` if total end-to-end latency met the CPU target (< 150 ms).
    pub fn within_cpu_budget(&self) -> bool {
        self.total_e2e_ms < TARGET_CPU_E2E_MS
    }

    /// Returns `true` if total end-to-end latency met the GPU target (< 60 ms).
    pub fn within_gpu_budget(&self) -> bool {
        self.total_e2e_ms < TARGET_GPU_E2E_MS
    }

    /// Sum of the five individual stage durations in milliseconds.
    pub fn stage_sum_ms(&self) -> f32 {
        self.vad_close_ms
            + self.audio_transfer_ms
            + self.asr_infer_ms
            + self.format_ms
            + self.paste_ms
    }

    /// Converts these metrics into a serializable [`LatencyBreakdown`] event payload.
    pub fn to_breakdown(&self) -> LatencyBreakdown {
        LatencyBreakdown {
            utterance_id: self.utterance_id,
            vad_close_ms: self.vad_close_ms,
            audio_transfer_ms: self.audio_transfer_ms,
            asr_infer_ms: self.asr_infer_ms,
            format_ms: self.format_ms,
            paste_ms: self.paste_ms,
            total_e2e_ms: self.total_e2e_ms,
            within_cpu_budget: self.within_cpu_budget(),
            within_gpu_budget: self.within_gpu_budget(),
        }
    }
}

/// Converts integer microseconds into floating-point milliseconds.
#[inline]
pub fn us_to_ms(us: u64) -> f32 {
    us as f32 / 1_000.0
}

/// Monotonic microsecond-precision timer for a single utterance.
#[derive(Debug, Clone)]
pub struct StageTimer {
    utterance_id: u64,
    started_at: Instant,
    active_stage: Option<(Stage, Instant)>,
    vad_close_us: u64,
    audio_transfer_us: u64,
    asr_infer_us: u64,
    format_us: u64,
    paste_us: u64,
}

impl StageTimer {
    /// Starts timing a new utterance at the moment voice-end is detected.
    pub fn start(utterance_id: u64) -> Self {
        Self::start_at(utterance_id, Instant::now())
    }

    /// Starts timing at a caller-supplied monotonic [`Instant`].
    pub fn start_at(utterance_id: u64, now: Instant) -> Self {
        Self {
            utterance_id,
            started_at: now,
            active_stage: None,
            vad_close_us: 0,
            audio_transfer_us: 0,
            asr_infer_us: 0,
            format_us: 0,
            paste_us: 0,
        }
    }

    /// Returns the utterance identifier associated with this timer.
    pub fn utterance_id(&self) -> u64 {
        self.utterance_id
    }

    /// Begins timing `stage`. If another stage is active, it is closed first.
    pub fn begin_stage(&mut self, stage: Stage) {
        let now = Instant::now();
        if let Some((prev, prev_start)) = self.active_stage.take() {
            let elapsed = now.saturating_duration_since(prev_start);
            self.add_stage_us(prev, duration_to_us(elapsed));
        }
        self.active_stage = Some((stage, now));
    }

    /// Ends the currently active stage and returns its duration in milliseconds.
    pub fn end_stage(&mut self) -> Option<f32> {
        let (stage, start) = self.active_stage.take()?;
        let elapsed_us = duration_to_us(Instant::now().saturating_duration_since(start));
        self.add_stage_us(stage, elapsed_us);
        Some(us_to_ms(elapsed_us))
    }

    /// Directly records a measured microsecond duration for `stage` (useful when
    /// a stage such as VAD close or FFI inference reports its own duration).
    pub fn record_stage_us(&mut self, stage: Stage, us: u64) {
        self.add_stage_us(stage, us);
    }

    /// Directly records a [`Duration`] for `stage`.
    pub fn record_duration(&mut self, stage: Stage, duration: Duration) {
        self.add_stage_us(stage, duration_to_us(duration));
    }

    /// Finalizes the timer, closing any active stage and computing `total_e2e_ms`.
    ///
    /// `total_e2e_ms` is guaranteed to be at least the sum of recorded stages
    /// (so externally injected `vad_close_us` that occurred prior to `start()`
    /// is always accounted for in end-to-end latency).
    pub fn finish(mut self) -> UtteranceMetrics {
        let now = Instant::now();
        if let Some((stage, start)) = self.active_stage.take() {
            let elapsed_us = duration_to_us(now.saturating_duration_since(start));
            self.add_stage_us(stage, elapsed_us);
        }

        let wall_us = duration_to_us(now.saturating_duration_since(self.started_at));
        let sum_us = self
            .vad_close_us
            .saturating_add(self.audio_transfer_us)
            .saturating_add(self.asr_infer_us)
            .saturating_add(self.format_us)
            .saturating_add(self.paste_us);
        let total_us = wall_us.saturating_add(self.vad_close_us).max(sum_us);

        UtteranceMetrics {
            utterance_id: self.utterance_id,
            vad_close_ms: us_to_ms(self.vad_close_us),
            audio_transfer_ms: us_to_ms(self.audio_transfer_us),
            asr_infer_ms: us_to_ms(self.asr_infer_us),
            format_ms: us_to_ms(self.format_us),
            paste_ms: us_to_ms(self.paste_us),
            total_e2e_ms: us_to_ms(total_us),
        }
    }

    fn add_stage_us(&mut self, stage: Stage, us: u64) {
        match stage {
            Stage::VadClose => self.vad_close_us = self.vad_close_us.saturating_add(us),
            Stage::AudioTransfer => {
                self.audio_transfer_us = self.audio_transfer_us.saturating_add(us)
            }
            Stage::AsrInfer => self.asr_infer_us = self.asr_infer_us.saturating_add(us),
            Stage::Format => self.format_us = self.format_us.saturating_add(us),
            Stage::Paste => self.paste_us = self.paste_us.saturating_add(us),
        }
    }
}

#[inline]
fn duration_to_us(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

/// Fixed-capacity ring buffer aggregating recent [`UtteranceMetrics`] into
/// p50/p95 statistics for the GPUI live latency pill.
///
/// After construction, [`LatencyRingBuffer::push`] performs zero heap allocations.
#[derive(Debug, Clone)]
pub struct LatencyRingBuffer {
    entries: Vec<UtteranceMetrics>,
    capacity: usize,
    write_idx: usize,
    scratch: Vec<f32>,
}

impl Default for LatencyRingBuffer {
    fn default() -> Self {
        Self::new(DEFAULT_RING_CAPACITY)
    }
}

impl LatencyRingBuffer {
    /// Creates a ring buffer retaining up to `capacity` most recent utterances.
    /// A `capacity` of 0 is clamped to 1.
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            entries: Vec::with_capacity(cap),
            capacity: cap,
            write_idx: 0,
            scratch: Vec::with_capacity(cap),
        }
    }

    /// Maximum number of utterances retained in the ring buffer.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Current number of stored utterances.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no utterances have been recorded yet.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clears all recorded samples without releasing backing capacity.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.write_idx = 0;
    }

    /// Pushes a completed utterance metric into the ring buffer in O(1) time.
    pub fn push(&mut self, metrics: UtteranceMetrics) {
        if self.entries.len() < self.capacity {
            self.entries.push(metrics);
        } else {
            self.entries[self.write_idx] = metrics;
        }
        self.write_idx = (self.write_idx + 1) % self.capacity;
    }

    /// Returns the most recently pushed utterance metrics, if any.
    pub fn latest(&self) -> Option<&UtteranceMetrics> {
        if self.entries.is_empty() {
            return None;
        }
        let idx = if self.write_idx == 0 {
            self.entries.len() - 1
        } else {
            self.write_idx - 1
        };
        self.entries.get(idx)
    }

    /// Computes a rolling [`LatencySummary`] (last, p50, p95) using the internal
    /// pre-allocated scratch buffer (zero heap allocations).
    pub fn summary(&mut self) -> LatencySummary {
        let sample_count = self.entries.len();
        if sample_count == 0 {
            return LatencySummary::default();
        }

        let last_e2e_ms = self.latest().map_or(0.0, |m| m.total_e2e_ms);
        let (p50_e2e_ms, p95_e2e_ms) = self.percentiles_by(|m| m.total_e2e_ms);
        let (p50_asr_ms, p95_asr_ms) = self.percentiles_by(|m| m.asr_infer_ms);

        LatencySummary {
            sample_count,
            last_e2e_ms,
            p50_e2e_ms,
            p95_e2e_ms,
            p50_asr_ms,
            p95_asr_ms,
        }
    }

    /// Computes `(p50, p95)` for a selected metric field using nearest-rank
    /// percentile over the current window.
    fn percentiles_by(&mut self, extract: impl Fn(&UtteranceMetrics) -> f32) -> (f32, f32) {
        self.scratch.clear();
        for entry in &self.entries {
            self.scratch.push(extract(entry));
        }
        self.scratch
            .sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        let p50 = nearest_rank(&self.scratch, 0.50);
        let p95 = nearest_rank(&self.scratch, 0.95);
        (p50, p95)
    }
}

/// Nearest-rank percentile over a non-empty sorted slice (`q` in `[0.0, 1.0]`).
fn nearest_rank(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let n = sorted.len();
    let rank = ((q * n as f32).ceil() as usize).clamp(1, n);
    sorted[rank - 1]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(id: u64, asr_ms: f32, total_ms: f32) -> UtteranceMetrics {
        UtteranceMetrics {
            utterance_id: id,
            vad_close_ms: 4.0,
            audio_transfer_ms: 1.0,
            asr_infer_ms: asr_ms,
            format_ms: 2.0,
            paste_ms: 5.0,
            total_e2e_ms: total_ms,
        }
    }

    #[test]
    fn stage_timer_records_explicit_durations_and_budgets() {
        let mut timer = StageTimer::start(42);
        timer.record_stage_us(Stage::VadClose, 4_500);
        timer.record_stage_us(Stage::AudioTransfer, 500);
        timer.record_stage_us(Stage::AsrInfer, 35_000);
        timer.record_stage_us(Stage::Format, 2_500);
        timer.record_stage_us(Stage::Paste, 7_500);

        let metrics = timer.finish();
        assert_eq!(metrics.utterance_id, 42);
        assert!((metrics.vad_close_ms - 4.5).abs() < 0.01);
        assert!((metrics.audio_transfer_ms - 0.5).abs() < 0.01);
        assert!((metrics.asr_infer_ms - 35.0).abs() < 0.01);
        assert!((metrics.format_ms - 2.5).abs() < 0.01);
        assert!((metrics.paste_ms - 7.5).abs() < 0.01);
        assert!(metrics.total_e2e_ms >= 50.0);
        assert!(metrics.within_cpu_budget());
        assert!(metrics.within_gpu_budget());

        let breakdown = metrics.to_breakdown();
        assert!(breakdown.within_cpu_budget);
        assert!(breakdown.within_gpu_budget);
    }

    #[test]
    fn ring_buffer_computes_p50_p95_and_wraps_cleanly() {
        let mut ring = LatencyRingBuffer::new(4);
        assert!(ring.is_empty());
        assert_eq!(ring.summary().sample_count, 0);

        ring.push(sample(1, 20.0, 40.0));
        ring.push(sample(2, 30.0, 50.0));
        ring.push(sample(3, 40.0, 60.0));
        ring.push(sample(4, 100.0, 140.0));

        let s = ring.summary();
        assert_eq!(s.sample_count, 4);
        assert!((s.last_e2e_ms - 140.0).abs() < 0.01);
        assert!((s.p50_e2e_ms - 50.0).abs() < 0.01);
        assert!((s.p95_e2e_ms - 140.0).abs() < 0.01);

        // Overwrite oldest entry (id=1, 40ms) with a fast GPU utterance (30ms).
        ring.push(sample(5, 18.0, 30.0));
        assert_eq!(ring.len(), 4);
        assert_eq!(ring.latest().unwrap().utterance_id, 5);
        let s2 = ring.summary();
        assert!((s2.last_e2e_ms - 30.0).abs() < 0.01);
        assert!((s2.p50_e2e_ms - 50.0).abs() < 0.01);
    }
}
