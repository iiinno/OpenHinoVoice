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
        let cap = min_capacity.next_power_of_two().max(1024);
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
            unsafe { *self.buf[head].get() = s };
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
}

/// Zero-allocation streaming linear downsampler to 16 kHz mono.
pub struct StreamingDownsampler16k {
    ratio: f64,
    phase: f64,
    last_sample: f32,
}

impl StreamingDownsampler16k {
    pub fn new(input_rate_hz: u32) -> Self {
        Self {
            ratio: input_rate_hz as f64 / 16_000.0,
            phase: 0.0,
            last_sample: 0.0,
        }
    }

    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if input.is_empty() {
            return;
        }
        if (self.ratio - 1.0).abs() < 1e-6 {
            out.extend_from_slice(input);
            self.last_sample = *input.last().unwrap_or(&0.0);
            return;
        }

        let len = input.len();
        while (self.phase as usize) < len {
            let idx = self.phase as usize;
            let frac = (self.phase - idx as f64) as f32;
            let s0 = if idx == 0 { self.last_sample } else { input[idx - 1] };
            let s1 = input[idx];
            out.push(s0 + (s1 - s0) * frac);
            self.phase += self.ratio;
        }
        self.phase -= len as f64;
        self.last_sample = input[len - 1];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_preserves_order() {
        let rb = PcmRingBuffer::with_capacity_pow2(16);
        assert_eq!(rb.push_slice(&[1.0, 2.0, 3.0, 4.0]), 4);
        let mut out = [0.0f32; 4];
        assert_eq!(rb.pop_into(&mut out), 4);
        assert_eq!(out, [1.0, 2.0, 3.0, 4.0]);
    }
}
