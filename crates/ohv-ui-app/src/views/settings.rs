use gpui::{div, prelude::*, px, App, ClickEvent, Context, IntoElement, SharedString, Window};
use ohv_m3e_theme::{
    M3Button, M3ButtonVariant, M3Card, M3CardVariant, M3Chip, M3ETheme, M3Slider, M3Switch,
};

use crate::shell::{DesktopAppShell, DesktopAppState, DesktopCommand, VadSettingsState};

const HOTKEY_CHOICES: &[&str] = &["F8", "F9", "F10", "F12", "Pause", "Ctrl+Space"];
const MAX_MIN_CHOICES: &[u32] = &[1, 3, 5, 10, 30, 60];
const KEEP_WORKER_CHOICES: &[u32] = &[0, 1, 3, 5, 10];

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
                "残さない (0分)".to_string()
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
                .text_size(theme.typography.title_large.font_size)
                .child("入力・録音設定（config.toml 自動保存）"),
        )
        .child(
            M3Card::new(M3CardVariant::Elevated)
                .child(
                    div()
                        .text_size(theme.typography.title_medium.font_size)
                        .child("録音開始・確定ホットキー（トグル式）"),
                )
                .child(hotkey_chips)
                .child(
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(theme.colors.on_surface_variant)
                        .child("最大録音時間（到達時は自動で認識へ進む）"),
                )
                .child(max_min_chips)
                .child(
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(theme.colors.on_surface_variant)
                        .child("認識エンジンのメモリ常駐時間（keep_worker_minutes）"),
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
                                .text_size(theme.typography.title_medium.font_size)
                                .child("マイク入力デバイス"),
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
                        .flex()
                        .items_center()
                        .justify_between()
                        .child("未入力テキスト救済用の短期リカバリ履歴（recovery_history）")
                        .child(
                            M3Switch::new("recovery-switch", state.input.recovery_history)
                                .on_toggle(move |checked, _w, cx| {
                                    rec_view.update(cx, |this, cx| {
                                        this.state.input.recovery_history = checked;
                                        this.dispatch_desktop(DesktopCommand::UpdateInput(
                                            this.state.input.clone(),
                                        ));
                                        cx.notify();
                                    });
                                }),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child("確定時にクリップボードへ自動コピー")
                        .child(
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
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child("確定時にアクティブウィンドウへ自動貼り付け（Windows）")
                        .child(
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
                        ),
                ),
        )
        .child(
            M3Card::new(M3CardVariant::Elevated)
                .child(
                    div()
                        .text_size(theme.typography.title_medium.font_size)
                        .child("発話区切り・VAD 感度（[segment] / PR #22）"),
                )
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
                                        this.dispatch_desktop(DesktopCommand::UpdateVad(
                                            this.state.vad.clone(),
                                        ));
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
                    "無音確定待ち",
                    state.vad.silence_close_ms,
                    150.0,
                    1200.0,
                    "ms",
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
                    "発話判定倍率",
                    state.vad.speech_ratio,
                    1.2,
                    5.0,
                    "x",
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
                    "最小発話RMS",
                    state.vad.min_speech_rms * 1000.0,
                    1.0,
                    30.0,
                    "mRMS",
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
                        M3Button::new("reset-vad", "感度を既定に戻す")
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
