//! M3E Expressive Floating Pill with spring-physics width/radius morphing and ms latency badge.

use gpui::{div, prelude::*, px, Context, IntoElement, Render, Window};
use ohv_m3e_theme::{M3ETheme, M3LatencyBadge, SpringPreset, SpringState};

use crate::waveform::ReactiveWaveform;

#[derive(Debug, Clone, PartialEq)]
pub enum OverlayState {
    Idle,
    Listening { partial_text: String },
    Transcribing,
    Committed { text: String, total_ms: f32 },
    Error { message: String },
}

pub struct VoiceOverlayPill {
    pub state: OverlayState,
    pub waveform: ReactiveWaveform,
    width_spring: SpringState,
    radius_spring: SpringState,
}

impl VoiceOverlayPill {
    pub fn new() -> Self {
        Self {
            state: OverlayState::Idle,
            waveform: ReactiveWaveform::new(7),
            width_spring: SpringState::new(14.0, SpringPreset::ExpressiveDefaultSpatial),
            radius_spring: SpringState::new(16.0, SpringPreset::ExpressiveFastSpatial),
        }
    }

    pub fn set_state(&mut self, next: OverlayState) {
        let (target_w, target_r) = match &next {
            OverlayState::Idle => (14.0, 9999.0),
            OverlayState::Listening { partial_text } => {
                let w = if partial_text.is_empty() { 220.0 } else { 380.0 };
                (w, 9999.0)
            }
            OverlayState::Transcribing => (180.0, 24.0),
            OverlayState::Committed { .. } => (260.0, 9999.0),
            OverlayState::Error { .. } => (300.0, 16.0),
        };
        self.width_spring.set_target(target_w);
        self.radius_spring.set_target(target_r);
        self.state = next;
    }

    pub fn tick(&mut self, dt_sec: f32, rms_level: f32) {
        self.width_spring.step(dt_sec);
        self.radius_spring.step(dt_sec);
        self.waveform.push_level(rms_level, dt_sec);
    }
}

impl Default for VoiceOverlayPill {
    fn default() -> Self {
        Self::new()
    }
}

impl Render for VoiceOverlayPill {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = M3ETheme::current(cx);
        let c = theme.colors;
        let width = px(self.width_spring.value.max(14.0));
        let radius = px(self.radius_spring.value.clamp(8.0, 9999.0));

        let (bg, fg) = match &self.state {
            OverlayState::Idle => (c.surface_container_high, c.on_surface_variant),
            OverlayState::Listening { .. } => (c.primary_container, c.on_primary_container),
            OverlayState::Transcribing => (c.tertiary_container, c.on_tertiary_container),
            OverlayState::Committed { .. } => (c.secondary_container, c.on_secondary_container),
            OverlayState::Error { .. } => (c.error_container, c.on_error_container),
        };

        let mut pill = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(12.0))
            .w(width)
            .h(px(44.0))
            .px(px(16.0))
            .rounded(radius)
            .bg(bg)
            .text_color(fg);

        match &self.state {
            OverlayState::Idle => {}
            OverlayState::Listening { partial_text } => {
                pill = pill.child(self.waveform.render_bars(fg)).child(
                    div()
                        .flex_1()
                        .truncate()
                        .text_size(theme.typography.body_medium.font_size)
                        .child(if partial_text.is_empty() {
                            "聞いています...".to_string()
                        } else {
                            partial_text.clone()
                        }),
                );
            }
            OverlayState::Transcribing => {
                pill = pill.child(
                    div()
                        .text_size(theme.typography.label_large.font_size)
                        .child("認識・整形中..."),
                );
            }
            OverlayState::Committed { text, total_ms } => {
                pill = pill
                    .child(
                        div()
                            .flex_1()
                            .truncate()
                            .text_size(theme.typography.body_medium.font_size)
                            .child(format!("✓ {text}")),
                    )
                    .child(M3LatencyBadge::new("", *total_ms));
            }
            OverlayState::Error { message } => {
                pill = pill.child(
                    div()
                        .truncate()
                        .text_size(theme.typography.label_medium.font_size)
                        .child(message.clone()),
                );
            }
        }

        pill
    }
}
