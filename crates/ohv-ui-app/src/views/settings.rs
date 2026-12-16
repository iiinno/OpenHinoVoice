use gpui::{div, prelude::*, px, App, ClickEvent, Context, IntoElement, SharedString, Window};
use ohv_m3e_theme::{M3Button, M3ButtonVariant, M3Card, M3CardVariant, M3ETheme, M3Slider, M3Switch};

use crate::shell::{DesktopAppShell, DesktopAppState, VadSettingsState};

#[allow(clippy::too_many_arguments)]
fn vad_slider_row(
    id_prefix: &'static str,
    label: &'static str,
    value: f32,
    min: f32,
    max: f32,
    unit: &'static str,
    on_dec: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    on_inc: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(12.0))
        .child(M3Slider::new(label, value, min, max, unit))
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(6.0))
                .child(
                    M3Button::new(SharedString::from(format!("{id_prefix}-dec")), "−")
                        .variant(M3ButtonVariant::Tonal)
                        .on_click(on_dec),
                )
                .child(
                    M3Button::new(SharedString::from(format!("{id_prefix}-inc")), "+")
                        .variant(M3ButtonVariant::Tonal)
                        .on_click(on_inc),
                ),
        )
}

pub fn render_settings(
    state: &DesktopAppState,
    cx: &mut Context<DesktopAppShell>,
) -> impl IntoElement {
    let theme = M3ETheme::current(cx);
    let silero_view = cx.entity();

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
                        .child(
                            M3Switch::new("silero-vad-switch", state.vad.silero_enabled)
                                .on_toggle(move |checked, _w, cx| {
                                    silero_view.update(cx, |this, cx| {
                                        this.state.vad.silero_enabled = checked;
                                        cx.notify();
                                    });
                                }),
                        ),
                )
                .child(vad_slider_row(
                    "vad-preroll",
                    "プリロール",
                    state.vad.preroll_ms,
                    0.0,
                    600.0,
                    "ms",
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        this.state.vad.preroll_ms =
                            (this.state.vad.preroll_ms - 25.0).clamp(0.0, 600.0);
                        cx.notify();
                    }),
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        this.state.vad.preroll_ms =
                            (this.state.vad.preroll_ms + 25.0).clamp(0.0, 600.0);
                        cx.notify();
                    }),
                ))
                .child(vad_slider_row(
                    "vad-silence-close",
                    "無音確定待ち",
                    state.vad.silence_close_ms,
                    150.0,
                    1200.0,
                    "ms",
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        this.state.vad.silence_close_ms =
                            (this.state.vad.silence_close_ms - 20.0).clamp(150.0, 1200.0);
                        cx.notify();
                    }),
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        this.state.vad.silence_close_ms =
                            (this.state.vad.silence_close_ms + 20.0).clamp(150.0, 1200.0);
                        cx.notify();
                    }),
                ))
                .child(vad_slider_row(
                    "vad-speech-ratio",
                    "発話判定倍率",
                    state.vad.speech_ratio,
                    1.2,
                    5.0,
                    "x",
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        let next = ((this.state.vad.speech_ratio - 0.1) * 10.0).round() / 10.0;
                        this.state.vad.speech_ratio = next.clamp(1.2, 5.0);
                        cx.notify();
                    }),
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        let next = ((this.state.vad.speech_ratio + 0.1) * 10.0).round() / 10.0;
                        this.state.vad.speech_ratio = next.clamp(1.2, 5.0);
                        cx.notify();
                    }),
                ))
                .child(vad_slider_row(
                    "vad-min-rms",
                    "最小発話RMS",
                    state.vad.min_speech_rms * 1000.0,
                    1.0,
                    30.0,
                    "mRMS",
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        let next = ((this.state.vad.min_speech_rms - 0.001) * 1000.0).round()
                            / 1000.0;
                        this.state.vad.min_speech_rms = next.clamp(0.001, 0.030);
                        cx.notify();
                    }),
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        let next = ((this.state.vad.min_speech_rms + 0.001) * 1000.0).round()
                            / 1000.0;
                        this.state.vad.min_speech_rms = next.clamp(0.001, 0.030);
                        cx.notify();
                    }),
                ))
                .child(
                    div().flex().justify_end().child(
                        M3Button::new("reset-vad", "感度を既定に戻す")
                            .variant(M3ButtonVariant::Outlined)
                            .on_click(cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                                this.state.vad = VadSettingsState::default();
                                cx.notify();
                            })),
                    ),
                ),
        )
}
