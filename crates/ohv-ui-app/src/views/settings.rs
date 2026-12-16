use gpui::{div, prelude::*, px, App, IntoElement};
use ohv_m3e_theme::{M3Button, M3ButtonVariant, M3Card, M3CardVariant, M3ETheme, M3Slider, M3Switch};

use crate::shell::DesktopAppState;

pub fn render_settings(state: &DesktopAppState, cx: &App) -> impl IntoElement {
    let theme = M3ETheme::current(cx);

    div()
        .flex()
        .flex_col()
        .gap(px(16.0))
        .child(
            div()
                .text_size(theme.typography.title_large.font_size)
                .child("発話区切り・VAD 感度設定"),
        )
        .child(
            M3Card::new(M3CardVariant::Elevated)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child("Silero-VAD ハイブリッド検出（1.2MB）")
                        .child(M3Switch::new("silero-vad-switch", state.vad.silero_enabled)),
                )
                .child(M3Slider::new("プリロール", state.vad.preroll_ms, 0.0, 600.0, "ms"))
                .child(M3Slider::new(
                    "無音確定待ち",
                    state.vad.silence_close_ms,
                    150.0,
                    1200.0,
                    "ms",
                ))
                .child(M3Slider::new("発話判定倍率", state.vad.speech_ratio, 1.2, 5.0, "x"))
                .child(M3Slider::new(
                    "最小発話RMS",
                    state.vad.min_speech_rms * 1000.0,
                    1.0,
                    30.0,
                    "mRMS",
                ))
                .child(
                    div().flex().justify_end().child(
                        M3Button::new("reset-vad", "感度を既定に戻す")
                            .variant(M3ButtonVariant::Outlined),
                    ),
                ),
        )
}
