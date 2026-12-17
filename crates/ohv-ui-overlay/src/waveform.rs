//! Smooth 60–120fps multi-bar reactive audio level visualizer for GPUI.

use gpui::{div, prelude::*, px, Hsla, IntoElement};

const ATTACK_TAU_SEC: f32 = 0.028;
const RELEASE_TAU_SEC: f32 = 0.084;

fn smoothing_alpha(dt_sec: f32, rising: bool) -> f32 {
    let dt = dt_sec.clamp(0.0, 0.05);
    let tau = if rising {
        ATTACK_TAU_SEC
    } else {
        RELEASE_TAU_SEC
    };
    1.0 - (-dt / tau).exp()
}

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

    /// Updates smoothed multi-band bar heights with frame-rate independent attack and decay.
    pub fn push_level(&mut self, rms: f32, dt_sec: f32) {
        let dt = dt_sec.clamp(0.0, 0.05);
        self.phase = (self.phase + dt * 9.0) % std::f32::consts::TAU;
        let norm = (rms * 14.0).clamp(0.08, 1.0);
        let n = self.bars.len();
        let center = (n as f32 - 1.0) * 0.5;
        for (i, bar) in self.bars.iter_mut().enumerate() {
            let dist = ((i as f32 - center) / center.max(1.0)).abs();
            let envelope = 1.0 - dist * 0.45;
            let wave = 0.8 + 0.2 * (self.phase + i as f32 * 0.85).sin();
            let target = (norm * envelope * wave).clamp(0.12, 1.0);
            let alpha = smoothing_alpha(dt, target > *bar);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoothing_alpha_is_frame_rate_independent() {
        let a60 = smoothing_alpha(1.0 / 60.0, true);
        let a120 = smoothing_alpha(1.0 / 120.0, true);
        // Two 120fps steps must equal one 60fps step: 1 - (1 - a120)^2 == a60
        let combined_120 = 1.0 - (1.0 - a120).powi(2);
        assert!((combined_120 - a60).abs() < 1e-5);

        let r60 = smoothing_alpha(1.0 / 60.0, false);
        let r120 = smoothing_alpha(1.0 / 120.0, false);
        let combined_r120 = 1.0 - (1.0 - r120).powi(2);
        assert!((combined_r120 - r60).abs() < 1e-5);
        assert!(a60 > r60);
        assert_eq!(smoothing_alpha(0.0, true), 0.0);
    }
}
