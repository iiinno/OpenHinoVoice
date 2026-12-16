use gpui::{div, prelude::*, px, App, ClickEvent, Context, IntoElement, SharedString, Window};
use ohv_m3e_theme::{
    M3Button, M3ButtonVariant, M3Card, M3CardVariant, M3Chip, M3ETheme, M3Slider, M3Switch,
};

use crate::shell::{DesktopAppShell, DesktopAppState, DesktopCommand, VadSettingsState};

const HOTKEY_CHOICES: &[&str] = &["F8", "F9", "F10", "F12", "Pause", "Ctrl+Space"];
const MAX_MIN_CHOICES: &[u32] = &[1, 3, 5, 10, 30, 60];
const KEEP_WORKER_CHOICES: &[u32] = &[0, 1, 3, 5, 10];

fn setting_toggle_row(
    title: &'static str,
    description: &'static str,
    control: impl IntoElement,
    theme: &M3ETheme,
) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(16.0))
        .py(px(4.0))
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .child(
                    div()
                        .text_size(theme.typography.body_medium.font_size)
                        .text_color(theme.colors.on_surface)
                        .child(title),
                )
                .child(
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(theme.colors.on_surface_variant)
                        .child(description),
                ),
        )
        .child(control)
}

#[allow(clippy::too_many_arguments)]
fn vad_slider_row(
    id_prefix: &'static str,
    label: &'static str,
    hint: &'static str,
    value: f32,
    min: f32,
    max: f32,
    unit: &'static str,
    theme: &M3ETheme,
    on_dec: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    on_inc: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(12.0))
        .py(px(4.0))
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(4.0))
                .child(M3Slider::new(label, value, min, max, unit))
                .child(
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(theme.colors.on_surface_variant)
                        .child(hint),
                ),
        )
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
    let rec_view = cx.entity();
    let copy_view = cx.entity();
    let paste_view = cx.entity();

    let hotkey_chips = div()
        .flex()
        .flex_wrap()
        .gap(px(8.0))
        .children(HOTKEY_CHOICES.iter().enumerate().map(|(i, &hk)| {
            let selected = state.input.hotkey == hk;
            M3Chip::new(hk, selected)
                .id(SharedString::from(format!("hotkey-{i}")))
                .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                    this.state.input.hotkey = hk.to_string();
                    this.dispatch_desktop(DesktopCommand::UpdateInput(this.state.input.clone()));
                    cx.notify();
                }))
        }));

    let max_min_chips = div()
        .flex()
        .flex_wrap()
        .gap(px(8.0))
        .children(MAX_MIN_CHOICES.iter().map(|&mins| {
            let selected = state.input.max_recording_minutes == mins;
            M3Chip::new(format!("{mins}分"), selected)
                .id(SharedString::from(format!("max-min-{mins}")))
                .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                    this.state.input.max_recording_minutes = mins;
                    this.dispatch_desktop(DesktopCommand::UpdateInput(this.state.input.clone()));
                    cx.notify();
                }))
        }));

    let worker_chips = div()
        .flex()
        .flex_wrap()
        .gap(px(8.0))
        .children(KEEP_WORKER_CHOICES.iter().map(|&mins| {
            let selected = state.input.keep_worker_minutes == mins;
            let label = if mins == 0 {
                "残さない".to_string()
            } else {
                format!("{mins}分")
            };
            M3Chip::new(label, selected)
                .id(SharedString::from(format!("keep-worker-{mins}")))
                .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                    this.state.input.keep_worker_minutes = mins;
                    this.dispatch_desktop(DesktopCommand::UpdateInput(this.state.input.clone()));
                    cx.notify();
                }))
        }));

    let mic_chips = div()
        .flex()
        .flex_wrap()
        .gap(px(8.0))
        .children(state.available_devices.iter().enumerate().map(|(i, dev)| {
            let selected = dev == &state.selected_device;
            let dev_clone = dev.clone();
            M3Chip::new(dev.clone(), selected)
                .id(SharedString::from(format!("mic-dev-{i}")))
                .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                    this.state.selected_device = dev_clone.clone();
                    this.dispatch_desktop(DesktopCommand::SelectInputDevice(dev_clone.clone()));
                    cx.notify();
                }))
        }));

    div()
        .flex()
        .flex_col()
        .gap(px(16.0))
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .child(
                    div()
                        .text_size(theme.typography.title_large.font_size)
                        .child("入力とマイク"),
                )
                .child(
                    div()
                        .text_size(theme.typography.body_medium.font_size)
                        .text_color(theme.colors.on_surface_variant)
                        .child("変更した設定はそのまま自動で保存されます"),
                ),
        )
        .child(
            M3Card::new(M3CardVariant::Elevated)
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .child(
                            div()
                                .text_size(theme.typography.title_medium.font_size)
                                .child("開始・確定キー"),
                        )
                        .child(
                            div()
                                .text_size(theme.typography.label_medium.font_size)
                                .text_color(theme.colors.on_surface_variant)
                                .child("1回押すと録音を始め、もう一度押すと文字に変換します"),
                        ),
                )
                .child(hotkey_chips)
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .pt(px(6.0))
                        .child(
                            div()
                                .text_size(theme.typography.body_medium.font_size)
                                .child("1回の最大録音時間"),
                        )
                        .child(
                            div()
                                .text_size(theme.typography.label_medium.font_size)
                                .text_color(theme.colors.on_surface_variant)
                                .child("この時間に達すると自動で変換に進みます"),
                        ),
                )
                .child(max_min_chips)
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .pt(px(6.0))
                        .child(
                            div()
                                .text_size(theme.typography.body_medium.font_size)
                                .child("音声エンジンの待機時間"),
                        )
                        .child(
                            div()
                                .text_size(theme.typography.label_medium.font_size)
                                .text_color(theme.colors.on_surface_variant)
                                .child("録音後もメモリに残しておくと、次の変換が速くなります"),
                        ),
                )
                .child(worker_chips),
        )
        .child(
            M3Card::new(M3CardVariant::Elevated)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(2.0))
                                .child(
                                    div()
                                        .text_size(theme.typography.title_medium.font_size)
                                        .child("使用するマイク"),
                                )
                                .child(
                                    div()
                                        .text_size(theme.typography.label_medium.font_size)
                                        .text_color(theme.colors.on_surface_variant)
                                        .child("USBマイクを繋ぎ直したときは「再検出」を押してください"),
                                ),
                        )
                        .child(
                            M3Button::new("refresh-devices", "再検出")
                                .variant(M3ButtonVariant::Tonal)
                                .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
                                    this.dispatch_desktop(DesktopCommand::RefreshDevices);
                                    cx.notify();
                                })),
                        ),
                )
                .child(mic_chips),
        )
        .child(
            M3Card::new(M3CardVariant::Elevated)
                .child(
                    div()
                        .text_size(theme.typography.title_medium.font_size)
                        .child("入力の自動化"),
                )
                .child(setting_toggle_row(
                    "変換後に自動でコピー",
                    "確定した文章をそのままクリップボードに入れます",
                    M3Switch::new("auto-copy-switch", state.input.auto_copy).on_toggle(
                        move |checked, _w, cx| {
                            copy_view.update(cx, |this, cx| {
                                this.state.input.auto_copy = checked;
                                this.dispatch_desktop(DesktopCommand::UpdateInput(
                                    this.state.input.clone(),
                                ));
                                cx.notify();
                            });
                        },
                    ),
                    &theme,
                ))
                .child(setting_toggle_row(
                    "自動で貼り付け",
                    "開いているアプリへ確定した文章をそのまま入力します",
                    M3Switch::new("auto-paste-switch", state.input.auto_paste).on_toggle(
                        move |checked, _w, cx| {
                            paste_view.update(cx, |this, cx| {
                                this.state.input.auto_paste = checked;
                                this.dispatch_desktop(DesktopCommand::UpdateInput(
                                    this.state.input.clone(),
                                ));
                                cx.notify();
                            });
                        },
                    ),
                    &theme,
                ))
                .child(setting_toggle_row(
                    "貼り付けできなかった文章を一時保存",
                    "入力先がアクティブでなくても、直前の文章を取り戻せます",
                    M3Switch::new("recovery-switch", state.input.recovery_history).on_toggle(
                        move |checked, _w, cx| {
                            rec_view.update(cx, |this, cx| {
                                this.state.input.recovery_history = checked;
                                this.dispatch_desktop(DesktopCommand::UpdateInput(
                                    this.state.input.clone(),
                                ));
                                cx.notify();
                            });
                        },
                    ),
                    &theme,
                )),
        )
        .child(
            M3Card::new(M3CardVariant::Elevated)
                .child(
                    div()
                        .text_size(theme.typography.title_medium.font_size)
                        .child("声の区切りと感度"),
                )
                .child(setting_toggle_row(
                    "高精度な音声検出（Silero-VAD）",
                    "環境音と人の声を精度よく見分け、誤反応を減らします",
                    M3Switch::new("silero-vad-switch", state.vad.silero_enabled).on_toggle(
                        move |checked, _w, cx| {
                            silero_view.update(cx, |this, cx| {
                                this.state.vad.silero_enabled = checked;
                                this.dispatch_desktop(DesktopCommand::UpdateVad(
                                    this.state.vad.clone(),
                                ));
                                cx.notify();
                            });
                        },
                    ),
                    &theme,
                ))
                .child(vad_slider_row(
                    "vad-preroll",
                    "話し始めの余白",
                    "最初のひと声が切れないよう、少し前から録音に含めます",
                    state.vad.preroll_ms,
                    0.0,
                    600.0,
                    "ms",
                    &theme,
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        this.state.vad.preroll_ms =
                            (this.state.vad.preroll_ms - 20.0).clamp(0.0, 600.0);
                        this.dispatch_desktop(DesktopCommand::UpdateVad(this.state.vad.clone()));
                        cx.notify();
                    }),
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        this.state.vad.preroll_ms =
                            (this.state.vad.preroll_ms + 20.0).clamp(0.0, 600.0);
                        this.dispatch_desktop(DesktopCommand::UpdateVad(this.state.vad.clone()));
                        cx.notify();
                    }),
                ))
                .child(vad_slider_row(
                    "vad-silence-close",
                    "話し終わりを待つ時間",
                    "無音がこの時間続くと、話し終わったと判断して変換します",
                    state.vad.silence_close_ms,
                    150.0,
                    1200.0,
                    "ms",
                    &theme,
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        this.state.vad.silence_close_ms =
                            (this.state.vad.silence_close_ms - 20.0).clamp(150.0, 1200.0);
                        this.dispatch_desktop(DesktopCommand::UpdateVad(this.state.vad.clone()));
                        cx.notify();
                    }),
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        this.state.vad.silence_close_ms =
                            (this.state.vad.silence_close_ms + 20.0).clamp(150.0, 1200.0);
                        this.dispatch_desktop(DesktopCommand::UpdateVad(this.state.vad.clone()));
                        cx.notify();
                    }),
                ))
                .child(vad_slider_row(
                    "vad-speech-ratio",
                    "声の拾いやすさ",
                    "値を下げると小さな声でも反応しやすくなります",
                    state.vad.speech_ratio,
                    1.2,
                    5.0,
                    "倍",
                    &theme,
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        let next = ((this.state.vad.speech_ratio - 0.1) * 10.0).round() / 10.0;
                        this.state.vad.speech_ratio = next.clamp(1.2, 5.0);
                        this.dispatch_desktop(DesktopCommand::UpdateVad(this.state.vad.clone()));
                        cx.notify();
                    }),
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        let next = ((this.state.vad.speech_ratio + 0.1) * 10.0).round() / 10.0;
                        this.state.vad.speech_ratio = next.clamp(1.2, 5.0);
                        this.dispatch_desktop(DesktopCommand::UpdateVad(this.state.vad.clone()));
                        cx.notify();
                    }),
                ))
                .child(vad_slider_row(
                    "vad-min-rms",
                    "雑音のカット基準",
                    "キーボード音など小さなノイズを無視するしきい値です",
                    state.vad.min_speech_rms * 1000.0,
                    1.0,
                    30.0,
                    "",
                    &theme,
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        let next = ((this.state.vad.min_speech_rms - 0.001) * 1000.0).round()
                            / 1000.0;
                        this.state.vad.min_speech_rms = next.clamp(0.001, 0.030);
                        this.dispatch_desktop(DesktopCommand::UpdateVad(this.state.vad.clone()));
                        cx.notify();
                    }),
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        let next = ((this.state.vad.min_speech_rms + 0.001) * 1000.0).round()
                            / 1000.0;
                        this.state.vad.min_speech_rms = next.clamp(0.001, 0.030);
                        this.dispatch_desktop(DesktopCommand::UpdateVad(this.state.vad.clone()));
                        cx.notify();
                    }),
                ))
                .child(
                    div().flex().justify_end().child(
                        M3Button::new("reset-vad", "既定値に戻す")
                            .variant(M3ButtonVariant::Outlined)
                            .on_click(cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                                this.state.vad = VadSettingsState::default();
                                this.dispatch_desktop(DesktopCommand::ResetVad);
                                cx.notify();
                            })),
                    ),
                ),
        )
}
