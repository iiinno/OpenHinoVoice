//! Crisp, DPI-independent geometric Material 3 icons rendered natively via GPUI primitives.
//! Avoids missing system glyph boxes while keeping icons unmistakable at 20–24px.

use gpui::{div, prelude::*, px, AnyElement, App, Hsla, IntoElement, Window};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IconKind {
    Mic,
    Keyboard,
    Display,
    AudioWave,
    Sparkle,
    History,
    Sun,
    Moon,
    MiniWindow,
    Check,
}

#[derive(IntoElement)]
pub struct M3Icon {
    kind: IconKind,
    size: f32,
    color: Hsla,
}

impl M3Icon {
    pub fn new(kind: IconKind, color: Hsla) -> Self {
        Self {
            kind,
            size: 22.0,
            color,
        }
    }

    pub fn size(mut self, size: f32) -> Self {
        self.size = size;
        self
    }
}

impl RenderOnce for M3Icon {
    fn render(self, _window: &mut Window, _cx: &mut App) -> impl IntoElement {
        let s = self.size;
        let c = self.color;
        let u = s / 24.0;

        let inner: AnyElement = match self.kind {
            // Classic Material Microphone: capsule + U-cradle + stand
            IconKind::Mic => div()
                .relative()
                .w(px(s))
                .h(px(s))
                // Mic capsule
                .child(
                    div()
                        .absolute()
                        .left(px(8.5 * u))
                        .top(px(2.5 * u))
                        .w(px(7.0 * u))
                        .h(px(11.5 * u))
                        .rounded(px(999.0))
                        .bg(c),
                )
                // U-cradle
                .child(
                    div()
                        .absolute()
                        .left(px(5.5 * u))
                        .top(px(9.5 * u))
                        .w(px(13.0 * u))
                        .h(px(7.5 * u))
                        .rounded_b(px(7.0 * u))
                        .border_b(px((2.0 * u).max(1.5)))
                        .border_l(px((2.0 * u).max(1.5)))
                        .border_r(px((2.0 * u).max(1.5)))
                        .border_color(c),
                )
                // Stem
                .child(
                    div()
                        .absolute()
                        .left(px(11.0 * u))
                        .top(px(17.0 * u))
                        .w(px((2.0 * u).max(1.5)))
                        .h(px(3.5 * u))
                        .bg(c),
                )
                // Base
                .child(
                    div()
                        .absolute()
                        .left(px(7.5 * u))
                        .top(px(20.0 * u))
                        .w(px(9.0 * u))
                        .h(px((2.0 * u).max(1.5)))
                        .rounded(px(999.0))
                        .bg(c),
                )
                .into_any_element(),

            // Keyboard: rounded frame + 2 rows of keys + spacebar
            IconKind::Keyboard => div()
                .flex()
                .flex_col()
                .justify_center()
                .items_center()
                .w(px(s))
                .h(px(s))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .justify_between()
                        .w(px(20.0 * u))
                        .h(px(14.5 * u))
                        .p(px(2.5 * u))
                        .rounded(px(3.5 * u))
                        .border(px((2.0 * u).max(1.5)))
                        .border_color(c)
                        .child(
                            div()
                                .flex()
                                .justify_between()
                                .gap(px(1.5 * u))
                                .child(div().w(px(2.4 * u)).h(px(2.4 * u)).rounded(px(1.0)).bg(c))
                                .child(div().w(px(2.4 * u)).h(px(2.4 * u)).rounded(px(1.0)).bg(c))
                                .child(div().w(px(2.4 * u)).h(px(2.4 * u)).rounded(px(1.0)).bg(c))
                                .child(div().w(px(2.4 * u)).h(px(2.4 * u)).rounded(px(1.0)).bg(c)),
                        )
                        .child(
                            div()
                                .flex()
                                .justify_center()
                                .child(
                                    div()
                                        .w(px(9.0 * u))
                                        .h(px(2.2 * u))
                                        .rounded(px(1.0))
                                        .bg(c),
                                ),
                        ),
                )
                .into_any_element(),

            // Display & Sound: clean monitor/sliders emblem
            IconKind::Display => div()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(px(1.5 * u))
                .w(px(s))
                .h(px(s))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .gap(px(2.0 * u))
                        .w(px(19.0 * u))
                        .h(px(13.0 * u))
                        .rounded(px(3.5 * u))
                        .border(px((2.0 * u).max(1.5)))
                        .border_color(c)
                        .child(div().w(px(3.0 * u)).h(px(3.0 * u)).rounded(px(999.0)).bg(c))
                        .child(div().w(px(7.0 * u)).h(px(2.2 * u)).rounded(px(999.0)).bg(c)),
                )
                .child(
                    div()
                        .w(px(8.5 * u))
                        .h(px((2.2 * u).max(1.5)))
                        .rounded(px(999.0))
                        .bg(c),
                )
                .into_any_element(),

            // AudioWave (Speech Recognition Models): 4 expressive equalizer bars
            IconKind::AudioWave => div()
                .flex()
                .items_center()
                .justify_center()
                .gap(px(2.6 * u))
                .w(px(s))
                .h(px(s))
                .child(
                    div()
                        .w(px(2.6 * u))
                        .h(px(8.0 * u))
                        .rounded(px(999.0))
                        .bg(c),
                )
                .child(
                    div()
                        .w(px(2.6 * u))
                        .h(px(17.0 * u))
                        .rounded(px(999.0))
                        .bg(c),
                )
                .child(
                    div()
                        .w(px(2.6 * u))
                        .h(px(13.0 * u))
                        .rounded(px(999.0))
                        .bg(c),
                )
                .child(
                    div()
                        .w(px(2.6 * u))
                        .h(px(6.5 * u))
                        .rounded(px(999.0))
                        .bg(c),
                )
                .into_any_element(),

            // Sparkle (AI Formatting): crisp plus-star + accent star
            IconKind::Sparkle => div()
                .relative()
                .w(px(s))
                .h(px(s))
                // Vertical beam
                .child(
                    div()
                        .absolute()
                        .left(px(9.0 * u))
                        .top(px(3.0 * u))
                        .w(px(3.2 * u))
                        .h(px(15.0 * u))
                        .rounded(px(999.0))
                        .bg(c),
                )
                // Horizontal beam
                .child(
                    div()
                        .absolute()
                        .left(px(3.0 * u))
                        .top(px(9.0 * u))
                        .w(px(15.0 * u))
                        .h(px(3.2 * u))
                        .rounded(px(999.0))
                        .bg(c),
                )
                // Secondary small sparkle dot bottom-right
                .child(
                    div()
                        .absolute()
                        .right(px(3.0 * u))
                        .bottom(px(3.0 * u))
                        .w(px(4.5 * u))
                        .h(px(4.5 * u))
                        .rounded(px(999.0))
                        .bg(c),
                )
                .into_any_element(),

            // History: 3 crisp list rows with dots
            IconKind::History => div()
                .flex()
                .flex_col()
                .justify_center()
                .gap(px(3.4 * u))
                .w(px(s))
                .h(px(s))
                .px(px(2.5 * u))
                .children([12.0f32, 10.0, 12.0].into_iter().map(|bar_w| {
                    div()
                        .flex()
                        .items_center()
                        .gap(px(2.8 * u))
                        .child(div().w(px(3.0 * u)).h(px(3.0 * u)).rounded(px(999.0)).bg(c))
                        .child(
                            div()
                                .w(px(bar_w * u))
                                .h(px(2.4 * u))
                                .rounded(px(999.0))
                                .bg(c),
                        )
                }))
                .into_any_element(),

            // Sun (Light Theme): center disk + 4 cardinal rays
            IconKind::Sun => div()
                .relative()
                .w(px(s))
                .h(px(s))
                // Center disk
                .child(
                    div()
                        .absolute()
                        .left(px(7.5 * u))
                        .top(px(7.5 * u))
                        .w(px(9.0 * u))
                        .h(px(9.0 * u))
                        .rounded(px(999.0))
                        .bg(c),
                )
                // Top ray
                .child(
                    div()
                        .absolute()
                        .left(px(10.8 * u))
                        .top(px(2.2 * u))
                        .w(px(2.4 * u))
                        .h(px(3.4 * u))
                        .rounded(px(999.0))
                        .bg(c),
                )
                // Bottom ray
                .child(
                    div()
                        .absolute()
                        .left(px(10.8 * u))
                        .bottom(px(2.2 * u))
                        .w(px(2.4 * u))
                        .h(px(3.4 * u))
                        .rounded(px(999.0))
                        .bg(c),
                )
                // Left ray
                .child(
                    div()
                        .absolute()
                        .left(px(2.2 * u))
                        .top(px(10.8 * u))
                        .w(px(3.4 * u))
                        .h(px(2.4 * u))
                        .rounded(px(999.0))
                        .bg(c),
                )
                // Right ray
                .child(
                    div()
                        .absolute()
                        .right(px(2.2 * u))
                        .top(px(10.8 * u))
                        .w(px(3.4 * u))
                        .h(px(2.4 * u))
                        .rounded(px(999.0))
                        .bg(c),
                )
                .into_any_element(),

            // Moon (Dark Theme): clean crescent ring with inner cut accent
            IconKind::Moon => div()
                .relative()
                .w(px(s))
                .h(px(s))
                .child(
                    div()
                        .absolute()
                        .left(px(4.5 * u))
                        .top(px(4.5 * u))
                        .w(px(15.0 * u))
                        .h(px(15.0 * u))
                        .rounded(px(999.0))
                        .border_l(px((4.2 * u).max(2.5)))
                        .border_b(px((4.2 * u).max(2.5)))
                        .border_t(px((2.0 * u).max(1.2)))
                        .border_color(c),
                )
                // Tiny star dot
                .child(
                    div()
                        .absolute()
                        .right(px(4.0 * u))
                        .top(px(4.5 * u))
                        .w(px(3.0 * u))
                        .h(px(3.0 * u))
                        .rounded(px(999.0))
                        .bg(c),
                )
                .into_any_element(),

            // MiniWindow (Floating Pill Toggle): outer screen + floating pill bar
            IconKind::MiniWindow => div()
                .flex()
                .items_center()
                .justify_center()
                .w(px(s))
                .h(px(s))
                .child(
                    div()
                        .relative()
                        .w(px(19.5 * u))
                        .h(px(15.0 * u))
                        .rounded(px(3.5 * u))
                        .border(px((2.0 * u).max(1.5)))
                        .border_color(c)
                        .child(
                            div()
                                .absolute()
                                .right(px(2.5 * u))
                                .bottom(px(2.5 * u))
                                .w(px(8.5 * u))
                                .h(px(4.5 * u))
                                .rounded(px(999.0))
                                .bg(c),
                        ),
                )
                .into_any_element(),

            // Check dot/mark
            IconKind::Check => div()
                .flex()
                .items_center()
                .justify_center()
                .w(px(s))
                .h(px(s))
                .child(
                    div()
                        .w(px(8.0 * u))
                        .h(px(8.0 * u))
                        .rounded(px(999.0))
                        .bg(c),
                )
                .into_any_element(),
        };

        inner
    }
}
