//! M3E Expressive Floating Pill with spring-physics width/height/radius morphing,
//! live reactive waveform, Japanese partial transcript preview, and ms latency badge.

use gpui::{div, prelude::*, px, Context, IntoElement, Render, Window};
use ohv_m3e_theme::{M3EElevation, M3ETheme, M3LatencyBadge, SpringPreset, SpringState};

use crate::waveform::ReactiveWaveform;

const IDLE_DIAMETER_PX: f32 = 14.0;
const ACTIVE_HEIGHT_PX: f32 = 44.0;
const COMPACT_HEIGHT_PX: f32 = 34.0;
const MINIMAL_HEIGHT_PX: f32 = 26.0;
const PILL_FULL_RADIUS_PX: f32 = 22.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HudStyle {
    #[default]
    Standard,
    Compact,
    Minimal,
}

impl HudStyle {
    pub fn from_config(s: &str) -> Self {
        match s {
            "compact" => Self::Compact,
            "minimal" => Self::Minimal,
            _ => Self::Standard,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum OverlayState {
    Idle,
    Listening { partial_text: String },
    Transcribing,
    Committed { text: String, total_ms: f32 },
    Error { message: String },
}

/// Lightweight overlay events decoupled from `ohv-core` so `ohv-ui-overlay`
/// remains a pure GPUI + M3E rendering crate.
#[derive(Debug, Clone, PartialEq)]
pub enum OverlayEvent {
    ResetIdle,
    RecordingStarted,
    AudioLevel { rms: f32, dt_sec: f32 },
    PartialUpdated { text: String, infer_ms: Option<f32> },
    TranscribingStarted,
    Committed { text: String, total_ms: f32 },
    Error { message: String },
}

pub struct VoiceOverlayPill {
    pub state: OverlayState,
    pub waveform: ReactiveWaveform,
    hud_style: HudStyle,
    width_spring: SpringState,
    height_spring: SpringState,
    radius_spring: SpringState,
    last_partial_infer_ms: Option<f32>,
    last_rms: f32,
}

impl VoiceOverlayPill {
    pub fn new() -> Self {
        Self {
            state: OverlayState::Idle,
            waveform: ReactiveWaveform::new(7),
            hud_style: HudStyle::Standard,
            width_spring: SpringState::new(
                IDLE_DIAMETER_PX,
                SpringPreset::ExpressiveDefaultSpatial,
            ),
            height_spring: SpringState::new(IDLE_DIAMETER_PX, SpringPreset::ExpressiveFastSpatial),
            radius_spring: SpringState::new(
                PILL_FULL_RADIUS_PX,
                SpringPreset::ExpressiveFastSpatial,
            ),
            last_partial_infer_ms: None,
            last_rms: 0.0,
        }
    }

    pub fn set_hud_style(&mut self, style: HudStyle) {
        if self.hud_style != style {
            self.hud_style = style;
            let current = self.state.clone();
            self.set_state(current);
        }
    }

    pub fn set_state(&mut self, next: OverlayState) {
        let active_h = match self.hud_style {
            HudStyle::Standard => ACTIVE_HEIGHT_PX,
            HudStyle::Compact => COMPACT_HEIGHT_PX,
            HudStyle::Minimal => MINIMAL_HEIGHT_PX,
        };
        let (target_w, target_h, target_r) = match &next {
            OverlayState::Idle => (IDLE_DIAMETER_PX, IDLE_DIAMETER_PX, PILL_FULL_RADIUS_PX),
            OverlayState::Listening { partial_text } => {
                let w = match self.hud_style {
                    HudStyle::Minimal => 116.0,
                    HudStyle::Compact => {
                        if partial_text.is_empty() {
                            180.0
                        } else {
                            (188.0 + partial_text.chars().count() as f32 * 11.5).clamp(200.0, 440.0)
                        }
                    }
                    HudStyle::Standard => {
                        if partial_text.is_empty() {
                            232.0
                        } else {
                            (248.0 + partial_text.chars().count() as f32 * 13.0).clamp(264.0, 520.0)
                        }
                    }
                };
                (w, active_h, PILL_FULL_RADIUS_PX)
            }
            OverlayState::Transcribing => {
                let w = match self.hud_style {
                    HudStyle::Minimal => 136.0,
                    HudStyle::Compact => 176.0,
                    HudStyle::Standard => 212.0,
                };
                (w, active_h, 18.0)
            }
            OverlayState::Committed { text, .. } => {
                let w = match self.hud_style {
                    HudStyle::Minimal => 160.0,
                    HudStyle::Compact => {
                        (180.0 + text.chars().count() as f32 * 11.5).clamp(200.0, 460.0)
                    }
                    HudStyle::Standard => {
                        (232.0 + text.chars().count() as f32 * 13.0).clamp(264.0, 540.0)
                    }
                };
                (w, active_h, PILL_FULL_RADIUS_PX)
            }
            OverlayState::Error { message } => {
                let w = (240.0 + message.chars().count() as f32 * 11.0).clamp(280.0, 480.0);
                (w, ACTIVE_HEIGHT_PX, 14.0)
            }
        };

        if !matches!(next, OverlayState::Listening { .. }) {
            self.last_partial_infer_ms = None;
        }

        self.width_spring.set_target(target_w);
        self.height_spring.set_target(target_h);
        self.radius_spring.set_target(target_r);
        self.state = next;
    }

    /// Maps an [`OverlayEvent`] into state transitions, spring targets, and waveform updates.
    pub fn apply_event(&mut self, event: OverlayEvent) {
        match event {
            OverlayEvent::ResetIdle => {
                self.last_rms = 0.0;
                self.set_state(OverlayState::Idle);
            }
            OverlayEvent::RecordingStarted => {
                self.last_partial_infer_ms = None;
                self.set_state(OverlayState::Listening {
                    partial_text: String::new(),
                });
            }
            OverlayEvent::AudioLevel { rms, dt_sec } => {
                self.tick(dt_sec, rms);
            }
            OverlayEvent::PartialUpdated { text, infer_ms } => {
                self.last_partial_infer_ms = infer_ms;
                self.set_state(OverlayState::Listening { partial_text: text });
            }
            OverlayEvent::TranscribingStarted => {
                self.set_state(OverlayState::Transcribing);
            }
            OverlayEvent::Committed { text, total_ms } => {
                self.set_state(OverlayState::Committed { text, total_ms });
            }
            OverlayEvent::Error { message } => {
                self.set_state(OverlayState::Error { message });
            }
        }
    }

    /// Advances spring physics and reactive waveform for the given frame delta (`dt_sec`).
    pub fn tick(&mut self, dt_sec: f32, rms_level: f32) {
        let dt = dt_sec.clamp(0.0, 0.05);
        self.width_spring.step(dt);
        self.height_spring.step(dt);
        self.radius_spring.step(dt);

        let effective_rms = match self.state {
            OverlayState::Listening { .. } => rms_level.max(0.0),
            _ => 0.0,
        };
        self.last_rms = effective_rms;
        self.waveform.push_level(effective_rms, dt);
    }

    /// Returns `true` while any spatial spring is still settling or the live waveform is active.
    pub fn is_animating(&self) -> bool {
        !self.springs_settled() || matches!(self.state, OverlayState::Listening { .. })
    }

    /// Returns `true` when width, height, and corner-radius springs have all settled.
    pub fn springs_settled(&self) -> bool {
        self.width_spring.is_settled()
            && self.height_spring.is_settled()
            && self.radius_spring.is_settled()
    }

    /// Current interpolated pill width in logical pixels.
    pub fn current_width(&self) -> f32 {
        self.width_spring.value.max(IDLE_DIAMETER_PX)
    }

    /// Current interpolated pill height in logical pixels.
    pub fn current_height(&self) -> f32 {
        self.height_spring.value.max(IDLE_DIAMETER_PX)
    }

    /// Most recent RMS level fed into the live waveform.
    pub fn last_rms(&self) -> f32 {
        self.last_rms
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
        let width = px(self.current_width());
        let height = px(self.current_height());
        let radius = px(self.radius_spring.value.clamp(8.0, PILL_FULL_RADIUS_PX));

        let (bg, fg, border_color) = match &self.state {
            OverlayState::Idle => (
                c.surface_container_high,
                c.on_surface_variant,
                c.outline_variant,
            ),
            OverlayState::Listening { .. } => (
                c.primary_container,
                c.on_primary_container,
                c.primary.opacity(0.45),
            ),
            OverlayState::Transcribing => (
                c.tertiary_container,
                c.on_tertiary_container,
                c.tertiary.opacity(0.45),
            ),
            OverlayState::Committed { .. } => (
                c.secondary_container,
                c.on_secondary_container,
                c.secondary.opacity(0.45),
            ),
            OverlayState::Error { .. } => (c.error_container, c.on_error_container, c.error),
        };

        let is_idle = matches!(self.state, OverlayState::Idle);

        let mut pill = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(12.0))
            .w(width)
            .h(height)
            .px(if is_idle { px(0.0) } else { px(16.0) })
            .rounded(radius)
            .overflow_hidden()
            .bg(bg)
            .text_color(fg)
            .border_1()
            .border_color(border_color)
            .shadow(M3EElevation::Level3.shadows(theme.is_dark()));

        match &self.state {
            OverlayState::Idle => {}
            OverlayState::Listening { partial_text } => {
                pill = pill.child(self.waveform.render_bars(fg));
                if self.hud_style != HudStyle::Minimal {
                    let max_chars = match self.hud_style {
                        HudStyle::Compact => 22,
                        HudStyle::Standard => 24,
                        HudStyle::Minimal => 0,
                    };
                    let caption = if partial_text.is_empty() {
                        "聞いています...".to_string()
                    } else {
                        truncate_tail_chars(partial_text, max_chars)
                    };
                    pill = pill.child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .overflow_hidden()
                            .text_size(theme.typography.body_medium.font_size)
                            .child(caption),
                    );
                    if self.hud_style == HudStyle::Standard {
                        if let Some(infer_ms) = self.last_partial_infer_ms {
                            pill = pill.child(M3LatencyBadge::new("LIVE", infer_ms));
                        }
                    }
                }
            }
            OverlayState::Transcribing => {
                pill = pill
                    .child(
                        div()
                            .w(px(10.0))
                            .h(px(10.0))
                            .rounded(theme.shapes.full)
                            .bg(c.tertiary),
                    )
                    .child(
                        div()
                            .flex_1()
                            .truncate()
                            .text_size(theme.typography.label_large.font_size)
                            .child(if self.hud_style == HudStyle::Minimal {
                                "認識中..."
                            } else {
                                "認識・整形中..."
                            }),
                    );
            }
            OverlayState::Committed { text, total_ms } => {
                pill = pill.child(
                    div()
                        .flex_1()
                        .truncate()
                        .text_size(theme.typography.body_medium.font_size)
                        .child(format!("✓ {text}")),
                );
                if self.hud_style == HudStyle::Standard {
                    pill = pill.child(M3LatencyBadge::new("E2E", *total_ms));
                }
            }
            OverlayState::Error { message } => {
                pill = pill.child(
                    div()
                        .flex_1()
                        .truncate()
                        .text_size(theme.typography.label_medium.font_size)
                        .child(format!("! {message}")),
                );
            }
        }

        pill
    }
}

/// Preserves the newest trailing characters of live streaming captions, prefixing `"…"` when clipped.
pub(crate) fn truncate_tail_chars(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    let keep = max_chars.saturating_sub(1);
    let tail: String = text.chars().skip(count.saturating_sub(keep)).collect();
    format!("…{tail}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spring_settlement_and_state_transitions() {
        let mut pill = VoiceOverlayPill::new();
        assert!(!pill.is_animating());

        pill.apply_event(OverlayEvent::RecordingStarted);
        assert!(pill.is_animating());
        assert_eq!(
            pill.state,
            OverlayState::Listening {
                partial_text: String::new()
            }
        );

        pill.apply_event(OverlayEvent::PartialUpdated {
            text: "音声入力テスト".to_string(),
            infer_ms: Some(18.4),
        });
        assert!(pill.is_animating());

        pill.apply_event(OverlayEvent::Committed {
            text: "音声入力テスト。".to_string(),
            total_ms: 42.3,
        });
        for _ in 0..240 {
            pill.tick(1.0 / 120.0, 0.0);
        }
        assert!(pill.springs_settled());
        assert!(!pill.is_animating());
    }

    #[test]
    fn truncate_tail_chars_preserves_newest_japanese_text() {
        assert_eq!(truncate_tail_chars("こんにちは", 10), "こんにちは");
        assert_eq!(truncate_tail_chars("こんにちは", 5), "こんにちは");
        assert_eq!(
            truncate_tail_chars("あいうえおかきくけこ", 6),
            "…かきくけこ"
        );
        assert_eq!(truncate_tail_chars("abc", 1), "…");
        assert_eq!(truncate_tail_chars("abc", 0), "");
    }

    #[test]
    fn minimal_transcribing_width_fits_label() {
        let mut pill = VoiceOverlayPill::new();
        pill.set_hud_style(HudStyle::Minimal);
        pill.apply_event(OverlayEvent::TranscribingStarted);
        for _ in 0..240 {
            pill.tick(1.0 / 120.0, 0.0);
        }
        assert!((pill.current_width() - 136.0).abs() < 0.5);
    }
}
