//! Zero-allocation lock-free SPSC PCM ring buffer & 16 kHz streaming downsampler.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Power-of-two lock-free Single-Producer Single-Consumer ring buffer for audio callbacks.
pub struct PcmRingBuffer {
    buf: Box<[UnsafeCell<f32>]>,
    mask: usize,
    head: AtomicUsize,
    tail: AtomicUsize,
}

// SAFETY: Single producer writes only at `head`, single consumer reads only at `tail`
// with Acquire/Release ordering.
unsafe impl Sync for PcmRingBuffer {}
unsafe impl Send for PcmRingBuffer {}

impl PcmRingBuffer {
    pub fn with_capacity_pow2(min_capacity: usize) -> Self {
        let clamped = min_capacity.min(1 << 24);
        let cap = clamped.next_power_of_two().max(1024);
        let buf = (0..cap).map(|_| UnsafeCell::new(0.0)).collect::<Vec<_>>();
        Self {
            buf: buf.into_boxed_slice(),
            mask: cap - 1,
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    pub fn capacity(&self) -> usize {
        self.buf.len() - 1
    }

    /// Number of samples currently buffered and available to read.
    pub fn available(&self) -> usize {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Acquire);
        head.wrapping_sub(tail) & self.mask
    }

    /// Producer-only push from WASAPI callback thread (zero alloc, wait-free).
    pub fn push_slice(&self, samples: &[f32]) -> usize {
        let mut head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        let mut written = 0usize;

        for &s in samples {
            let next = (head + 1) & self.mask;
            if next == tail {
                break;
            }
            let clean = if s.is_finite() { s } else { 0.0 };
            unsafe { *self.buf[head].get() = clean };
            head = next;
            written += 1;
        }
        self.head.store(head, Ordering::Release);
        written
    }

    /// Consumer-only drain into a reusable frame buffer.
    pub fn pop_into(&self, dst: &mut [f32]) -> usize {
        let head = self.head.load(Ordering::Acquire);
        let mut tail = self.tail.load(Ordering::Relaxed);
        let mut read = 0usize;

        while read < dst.len() && tail != head {
            dst[read] = unsafe { *self.buf[tail].get() };
            tail = (tail + 1) & self.mask;
            read += 1;
        }
        self.tail.store(tail, Ordering::Release);
        read
    }

    /// Consumer-only discard of all currently queued samples.
    pub fn clear_consumer(&self) {
        let head = self.head.load(Ordering::Acquire);
        self.tail.store(head, Ordering::Release);
    }
}

/// Zero-allocation streaming linear downsampler to 16 kHz mono.
pub struct StreamingDownsampler16k {
    ratio: f64,
    phase: f64,
    last_sample: f32,
}

impl StreamingDownsampler16k {
    pub fn new(input_rate_hz: u32) -> Self {
        let safe_rate = if input_rate_hz == 0 {
            16_000
        } else {
            input_rate_hz.max(1_000)
        };
        Self {
            ratio: safe_rate as f64 / 16_000.0,
            phase: 0.0,
            last_sample: 0.0,
        }
    }

    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if input.is_empty() {
            return;
        }
        if (self.ratio - 1.0).abs() < 1e-6 {
            out.reserve(input.len());
            for &s in input {
                out.push(if s.is_finite() { s } else { 0.0 });
            }
            let last = *input.last().unwrap_or(&0.0);
            self.last_sample = if last.is_finite() { last } else { 0.0 };
            return;
        }

        let len = input.len();
        while (self.phase as usize) < len {
            let idx = self.phase as usize;
            let frac = (self.phase - idx as f64) as f32;
            let raw0 = if idx == 0 {
                self.last_sample
            } else {
                input[idx - 1]
            };
            let raw1 = input[idx];
            let s0 = if raw0.is_finite() { raw0 } else { 0.0 };
            let s1 = if raw1.is_finite() { raw1 } else { 0.0 };
            let interp = s0 + (s1 - s0) * frac;
            out.push(if interp.is_finite() { interp } else { 0.0 });
            self.phase += self.ratio;
        }
        self.phase -= len as f64;
        let last = input[len - 1];
        self.last_sample = if last.is_finite() { last } else { 0.0 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use tear_pbt::{gens, prop_assert, prop_assert_eq};

    #[tear_pbt::test]
    fn ring_buffer_fifo_and_wraparound_invariants() {
        let op_gen = gens::vec(
            gens::tuple((gens::bool(), gens::u16_range(0..=400))),
            1..=64,
        );
        tear_pbt::property(op_gen, |_cx, ops| -> Result<(), String> {
            let rb = PcmRingBuffer::with_capacity_pow2(1024);
            let mut model: VecDeque<f32> = VecDeque::new();
            let mut seq = 1u32;

            for (is_push, count) in ops {
                let count = count as usize;
                if is_push {
                    let mut batch = Vec::with_capacity(count);
                    for _ in 0..count {
                        batch.push(seq as f32);
                        seq += 1;
                    }
                    let free = rb.capacity() - model.len();
                    let expected_written = count.min(free);
                    let written = rb.push_slice(&batch);
                    prop_assert_eq!(written, expected_written);
                    for &s in &batch[..written] {
                        model.push_back(s);
                    }
                } else {
                    let mut out = vec![-1.0f32; count];
                    let expected_read = count.min(model.len());
                    let read = rb.pop_into(&mut out);
                    prop_assert_eq!(read, expected_read);
                    for &actual in &out[..read] {
                        let expected = model.pop_front().unwrap();
                        prop_assert_eq!(actual, expected);
                    }
                }
                prop_assert_eq!(rb.available(), model.len());
            }
            Ok(())
        })
        .check();
    }

    #[tear_pbt::test]
    fn downsampler_terminates_and_emits_only_finite_samples() {
        let rate_gen = gens::one_of(vec![
            gens::constant_from(vec![0u32, 1, 8_000, 16_000, 22_050, 44_100, 48_000, 96_000]),
            gens::u32_range(1..=192_000),
        ]);
        let samples_gen = gens::vec(gens::f32(), 0..=256);
        tear_pbt::property(
            (rate_gen, samples_gen),
            |_cx, (rate, samples)| -> Result<(), String> {
                let mut ds = StreamingDownsampler16k::new(rate);
                let mut out = Vec::new();
                ds.process(&samples, &mut out);
                prop_assert!(out.iter().all(|s| s.is_finite()));
                Ok(())
            },
        )
        .check();
    }
}
