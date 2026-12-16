//! Smooth 60–120fps multi-bar reactive audio level visualizer for GPUI.

use gpui::{div, prelude::*, px, Hsla, IntoElement};

pub struct ReactiveWaveform {
    bars: Vec<f32>,
    phase: f32,
}

impl ReactiveWaveform {
    pub fn new(bar_count: usize) -> Self {
        Self {
            bars: vec![0.15; bar_count.max(3)],
            phase: 0.0,
        }
    }

    /// Updates smoothed multi-band bar heights with fast attack and smooth decay.
    pub fn push_level(&mut self, rms: f32, dt_sec: f32) {
        self.phase = (self.phase + dt_sec * 9.0) % std::f32::consts::TAU;
        let norm = (rms * 14.0).clamp(0.08, 1.0);
        let n = self.bars.len();
        let center = (n as f32 - 1.0) * 0.5;
        for (i, bar) in self.bars.iter_mut().enumerate() {
            let dist = ((i as f32 - center) / center.max(1.0)).abs();
            let envelope = 1.0 - dist * 0.45;
            let wave = 0.8 + 0.2 * (self.phase + i as f32 * 0.85).sin();
            let target = (norm * envelope * wave).clamp(0.12, 1.0);
            let alpha = if target > *bar { 0.45 } else { 0.18 };
            *bar += (target - *bar) * alpha;
        }
    }

    pub fn render_bars(&self, color: Hsla) -> impl IntoElement {
        div()
            .flex()
            .items_center()
            .gap(px(3.0))
            .h(px(24.0))
            .children(self.bars.iter().map(|&h| {
                div()
                    .w(px(3.5))
                    .h(px((h * 22.0).max(4.0)))
                    .rounded(px(9999.0))
                    .bg(color)
            }))
    }
}
