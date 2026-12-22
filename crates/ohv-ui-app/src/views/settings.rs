use gpui::{div, prelude::*, px, App, ClickEvent, Context, IntoElement, SharedString, Window};
use ohv_m3e_theme::{
    M3Button, M3ButtonVariant, M3Card, M3CardVariant, M3Chip, M3ETheme, M3Slider, M3Switch,
};

use crate::shell::{DesktopAppShell, DesktopCommand, VadSettingsState};
use crate::views::common::{page_title, section_header, setting_chip_row, setting_toggle_row};

const MAX_MIN_CHOICES: &[u32] = &[1, 3, 5, 10, 30, 60];
const KEEP_WORKER_CHOICES: &[u32] = &[0, 1, 3, 5, 10];
const TRANSCRIPT_MODE_CHOICES: &[(&str, &str)] = &[
    ("verbatim", "逐語（Verbatim）"),
    ("intended", "整文（Intended）"),
];

fn normalize_transcript_mode(raw: &str) -> &'static str {
    if raw.trim().eq_ignore_ascii_case("intended") {
        "intended"
    } else {
        "verbatim"
    }
}

const SENSITIVITY_RATIO_MAX: f32 = 4.0;
const SENSITIVITY_RATIO_MIN: f32 = 1.05;
const NOISE_CUT_RMS_MIN: f32 = 0.0005;
const NOISE_CUT_RMS_MAX: f32 = 0.030;

fn speech_ratio_to_sensitivity_pct(ratio: f32) -> f32 {
    let r = ratio.clamp(SENSITIVITY_RATIO_MIN, SENSITIVITY_RATIO_MAX);
    ((SENSITIVITY_RATIO_MAX - r) / (SENSITIVITY_RATIO_MAX - SENSITIVITY_RATIO_MIN) * 100.0)
        .round()
        .clamp(0.0, 100.0)
}

fn sensitivity_pct_to_speech_ratio(pct: f32) -> f32 {
    let p = pct.clamp(0.0, 100.0) / 100.0;
    let raw = SENSITIVITY_RATIO_MAX - p * (SENSITIVITY_RATIO_MAX - SENSITIVITY_RATIO_MIN);
    ((raw * 100.0).round() / 100.0).clamp(SENSITIVITY_RATIO_MIN, SENSITIVITY_RATIO_MAX)
}

fn rms_to_noise_cut_pct(rms: f32) -> f32 {
    let r = rms.clamp(NOISE_CUT_RMS_MIN, NOISE_CUT_RMS_MAX);
    ((r - NOISE_CUT_RMS_MIN) / (NOISE_CUT_RMS_MAX - NOISE_CUT_RMS_MIN) * 100.0)
        .round()
        .clamp(0.0, 100.0)
}

fn noise_cut_pct_to_rms(pct: f32) -> f32 {
    let p = pct.clamp(0.0, 100.0) / 100.0;
    let raw = NOISE_CUT_RMS_MIN + p * (NOISE_CUT_RMS_MAX - NOISE_CUT_RMS_MIN);
    ((raw * 10000.0).round() / 10000.0).clamp(NOISE_CUT_RMS_MIN, NOISE_CUT_RMS_MAX)
}

#[allow(clippy::too_many_arguments)]
fn vad_slider_row(
    id_prefix: &'static str,
    label: &'static str,
    hint: &'static str,
    value: f32,
    min: f32,
    max: f32,
    step: f32,
    unit: &'static str,
    theme: &M3ETheme,
    on_change: impl Fn(f32, &mut Window, &mut App) + 'static,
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
                .gap(px(3.0))
                .child(
                    M3Slider::new(label, value, min, max, unit)
                        .id(SharedString::from(format!("{id_prefix}-track")))
                        .step(step)
                        .integer(true)
                        .on_change(on_change),
                )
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
    shell: &DesktopAppShell,
    cx: &mut Context<DesktopAppShell>,
) -> impl IntoElement {
    let theme = M3ETheme::current(cx);
    let c = theme.colors;
    let state = &shell.state;
    let recording_hotkey = shell.recording_hotkey;

    let silero_view = cx.entity();
    let rec_view = cx.entity();
    let copy_view = cx.entity();
    let paste_view = cx.entity();
    let stream_view = cx.entity();
    let preroll_view = cx.entity();
    let silence_view = cx.entity();
    let sens_view = cx.entity();
    let noise_view = cx.entity();

    let sensitivity_pct = speech_ratio_to_sensitivity_pct(state.vad.speech_ratio);
    let noise_cut_pct = rms_to_noise_cut_pct(state.vad.min_speech_rms);

    let hotkey_box = div()
        .id("hotkey-recorder-box")
        .flex()
        .items_center()
        .justify_between()
        .gap(px(12.0))
        .px(px(14.0))
        .py(px(12.0))
        .rounded(px(12.0))
        .bg(if recording_hotkey {
            c.primary_container
        } else {
            c.surface_container_low
        })
        .border_color(if recording_hotkey {
            c.primary
        } else {
            c.outline_variant
        })
        .child(
            div()
                .id("hotkey-recorder-area")
                .flex()
                .flex_1()
                .min_w_0()
                .items_center()
                .gap(px(10.0))
                .cursor_pointer()
                .on_click(cx.listener(|this, _ev: &ClickEvent, window, cx| {
                    this.recording_hotkey = !this.recording_hotkey;
                    if this.recording_hotkey {
                        window.focus(&this.focus_handle, cx);
                    }
                    cx.notify();
                }))
                .child(
                    div()
                        .text_size(theme.typography.body_medium.font_size)
                        .text_color(if recording_hotkey {
                            c.on_primary_container
                        } else {
                            c.on_surface
                        })
                        .child("録音開始 / 確定"),
                )
                .child(
                    div()
                        .px(px(12.0))
                        .py(px(4.0))
                        .rounded(px(8.0))
                        .bg(if recording_hotkey {
                            c.primary
                        } else {
                            c.surface_container_highest
                        })
                        .text_color(if recording_hotkey {
                            c.on_primary
                        } else {
                            c.on_surface
                        })
                        .text_size(theme.typography.label_large.font_size)
                        .child(if recording_hotkey {
                            "キーを押してください（Esc で中止）".to_string()
                        } else {
                            state.input.hotkey.clone()
                        }),
                ),
        )
        .child(
            M3Button::new(
                "hotkey-record-btn",
                if recording_hotkey { "中止" } else { "変更" },
            )
            .variant(if recording_hotkey {
                M3ButtonVariant::Outlined
            } else {
                M3ButtonVariant::Tonal
            })
            .on_click(cx.listener(|this, _ev: &ClickEvent, window, cx| {
                this.recording_hotkey = !this.recording_hotkey;
                if this.recording_hotkey {
                    window.focus(&this.focus_handle, cx);
                }
                cx.notify();
            })),
        );

    let hotkey_box = if recording_hotkey {
        hotkey_box.border_2()
    } else {
        hotkey_box.border_1()
    };

    let max_min_row = setting_chip_row(
        "最大録音時間",
        "max-min",
        MAX_MIN_CHOICES.iter().map(|&mins| {
            (
                SharedString::from(format!("{mins}分")),
                mins,
                state.input.max_recording_minutes == mins,
            )
        }),
        |mins, this, cx| {
            this.state.input.max_recording_minutes = mins;
            this.dispatch_desktop(DesktopCommand::UpdateInput(this.state.input.clone()));
            cx.notify();
        },
        &theme,
        cx,
    );

    let worker_row = setting_chip_row(
        "エンジン常駐時間",
        "keep-worker",
        KEEP_WORKER_CHOICES.iter().map(|&mins| {
            let label = if mins == 0 {
                SharedString::from("常駐しない")
            } else {
                SharedString::from(format!("{mins}分"))
            };
            (label, mins, state.input.keep_worker_minutes == mins)
        }),
        |mins, this, cx| {
            this.state.input.keep_worker_minutes = mins;
            this.dispatch_desktop(DesktopCommand::UpdateInput(this.state.input.clone()));
            cx.notify();
        },
        &theme,
        cx,
    );

    let active_transcript_mode = normalize_transcript_mode(&state.input.transcript_mode);
    let transcript_mode_row = setting_chip_row(
        "文字起こしモード（Haas v1.5）",
        "transcript-mode",
        TRANSCRIPT_MODE_CHOICES.iter().map(|&(value, label)| {
            (
                SharedString::from(label),
                value,
                active_transcript_mode == value,
            )
        }),
        |value, this, cx| {
            this.state.input.transcript_mode = value.to_string();
            this.dispatch_desktop(DesktopCommand::UpdateInput(this.state.input.clone()));
            cx.notify();
        },
        &theme,
        cx,
    );

    let mic_chips = div().flex().flex_wrap().gap(px(8.0)).children(
        state.available_devices.iter().enumerate().map(|(i, dev)| {
            let selected = dev == &state.selected_device;
            let dev_clone = dev.clone();
            M3Chip::new(dev.clone(), selected)
                .id(SharedString::from(format!("mic-dev-{i}")))
                .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                    this.state.selected_device = dev_clone.clone();
                    this.dispatch_desktop(DesktopCommand::SelectInputDevice(dev_clone.clone()));
                    cx.notify();
                }))
        }),
    );

    div()
        .flex()
        .flex_col()
        .gap(px(16.0))
        .child(page_title("入力とマイク", &theme))
        .child(
            M3Card::new(M3CardVariant::Elevated)
                .child(section_header("ショートカットキー", &theme))
                .child(hotkey_box)
                .child(max_min_row)
                .child(worker_row),
        )
        .child(
            M3Card::new(M3CardVariant::Elevated)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(section_header("マイク", &theme))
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
            M3Card::new(M3CardVariant::Outlined)
                .child(section_header("出力の自動化", &theme))
                .child(setting_toggle_row(
                    "自動コピー",
                    None,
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
                    false,
                    &theme,
                ))
                .child(setting_toggle_row(
                    "自動貼り付け",
                    None,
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
                    false,
                    &theme,
                ))
                .child(setting_toggle_row(
                    "貼り付け失敗時の一時退避",
                    Some("入力先が非アクティブでも直前の結果を保持"),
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
                    false,
                    &theme,
                )),
        )
        .child(
            M3Card::new(M3CardVariant::Outlined)
                .child(section_header("認識エンジン詳細（Haas v1.5）", &theme))
                .child(transcript_mode_row)
                .child(setting_toggle_row(
                    "バッファ付きストリーミング",
                    Some("Haas v1.5 推論でチャンク単位の逐次デコードを使用"),
                    M3Switch::new(
                        "haas-buffered-streaming-switch",
                        state.input.haas_buffered_streaming,
                    )
                    .on_toggle(move |checked, _w, cx| {
                        stream_view.update(cx, |this, cx| {
                            this.state.input.haas_buffered_streaming = checked;
                            this.dispatch_desktop(DesktopCommand::UpdateInput(
                                this.state.input.clone(),
                            ));
                            cx.notify();
                        });
                    }),
                    false,
                    &theme,
                )),
        )
        .child(
            M3Card::new(M3CardVariant::Outlined)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(section_header("音声検出（VAD）", &theme))
                        .child(
                            M3Button::new("reset-vad", "リセット")
                                .variant(M3ButtonVariant::Text)
                                .on_click(cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                                    this.state.vad = VadSettingsState::default();
                                    this.dispatch_desktop(DesktopCommand::ResetVad);
                                    cx.notify();
                                })),
                        ),
                )
                .child(setting_toggle_row(
                    "Silero-VAD",
                    Some("環境音と発話の分離精度を向上"),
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
                    false,
                    &theme,
                ))
                .child(vad_slider_row(
                    "vad-speech-ratio",
                    "検出感度",
                    "高いほど小声に反応",
                    sensitivity_pct,
                    0.0,
                    100.0,
                    5.0,
                    "%",
                    &theme,
                    move |pct, _window, cx| {
                        sens_view.update(cx, |this, cx| {
                            this.state.vad.speech_ratio = sensitivity_pct_to_speech_ratio(pct);
                            this.dispatch_desktop(DesktopCommand::UpdateVad(
                                this.state.vad.clone(),
                            ));
                            cx.notify();
                        });
                    },
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        let cur = speech_ratio_to_sensitivity_pct(this.state.vad.speech_ratio);
                        this.state.vad.speech_ratio =
                            sensitivity_pct_to_speech_ratio((cur - 5.0).clamp(0.0, 100.0));
                        this.dispatch_desktop(DesktopCommand::UpdateVad(this.state.vad.clone()));
                        cx.notify();
                    }),
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        let cur = speech_ratio_to_sensitivity_pct(this.state.vad.speech_ratio);
                        this.state.vad.speech_ratio =
                            sensitivity_pct_to_speech_ratio((cur + 5.0).clamp(0.0, 100.0));
                        this.dispatch_desktop(DesktopCommand::UpdateVad(this.state.vad.clone()));
                        cx.notify();
                    }),
                ))
                .child(vad_slider_row(
                    "vad-min-rms",
                    "ノイズゲート",
                    "高いほど環境音を除外",
                    noise_cut_pct,
                    0.0,
                    100.0,
                    5.0,
                    "%",
                    &theme,
                    move |pct, _window, cx| {
                        noise_view.update(cx, |this, cx| {
                            this.state.vad.min_speech_rms = noise_cut_pct_to_rms(pct);
                            this.dispatch_desktop(DesktopCommand::UpdateVad(
                                this.state.vad.clone(),
                            ));
                            cx.notify();
                        });
                    },
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        let cur = rms_to_noise_cut_pct(this.state.vad.min_speech_rms);
                        this.state.vad.min_speech_rms =
                            noise_cut_pct_to_rms((cur - 5.0).clamp(0.0, 100.0));
                        this.dispatch_desktop(DesktopCommand::UpdateVad(this.state.vad.clone()));
                        cx.notify();
                    }),
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        let cur = rms_to_noise_cut_pct(this.state.vad.min_speech_rms);
                        this.state.vad.min_speech_rms =
                            noise_cut_pct_to_rms((cur + 5.0).clamp(0.0, 100.0));
                        this.dispatch_desktop(DesktopCommand::UpdateVad(this.state.vad.clone()));
                        cx.notify();
                    }),
                ))
                .child(vad_slider_row(
                    "vad-preroll",
                    "先読みバッファ",
                    "語頭欠け防止の録音余白",
                    state.vad.preroll_ms,
                    0.0,
                    600.0,
                    20.0,
                    "ms",
                    &theme,
                    move |val, _window, cx| {
                        preroll_view.update(cx, |this, cx| {
                            this.state.vad.preroll_ms = val.clamp(0.0, 600.0);
                            this.dispatch_desktop(DesktopCommand::UpdateVad(
                                this.state.vad.clone(),
                            ));
                            cx.notify();
                        });
                    },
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
                    "無音確定までの待機",
                    "発話終了とみなす無音時間（最大 10 秒）",
                    state.vad.silence_close_ms,
                    150.0,
                    10_000.0,
                    100.0,
                    "ms",
                    &theme,
                    move |val, _window, cx| {
                        silence_view.update(cx, |this, cx| {
                            this.state.vad.silence_close_ms = val.clamp(150.0, 10_000.0);
                            this.dispatch_desktop(DesktopCommand::UpdateVad(
                                this.state.vad.clone(),
                            ));
                            cx.notify();
                        });
                    },
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        this.state.vad.silence_close_ms =
                            (this.state.vad.silence_close_ms - 100.0).clamp(150.0, 10_000.0);
                        this.dispatch_desktop(DesktopCommand::UpdateVad(this.state.vad.clone()));
                        cx.notify();
                    }),
                    cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                        this.state.vad.silence_close_ms =
                            (this.state.vad.silence_close_ms + 100.0).clamp(150.0, 10_000.0);
                        this.dispatch_desktop(DesktopCommand::UpdateVad(this.state.vad.clone()));
                        cx.notify();
                    }),
                )),
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vad_sensitivity_pct_roundtrip_and_bounds() {
        assert_eq!(speech_ratio_to_sensitivity_pct(SENSITIVITY_RATIO_MAX), 0.0);
        assert_eq!(
            speech_ratio_to_sensitivity_pct(SENSITIVITY_RATIO_MIN),
            100.0
        );
        assert_eq!(sensitivity_pct_to_speech_ratio(0.0), SENSITIVITY_RATIO_MAX);
        assert_eq!(
            sensitivity_pct_to_speech_ratio(100.0),
            SENSITIVITY_RATIO_MIN
        );

        let ratio = sensitivity_pct_to_speech_ratio(50.0);
        assert!((speech_ratio_to_sensitivity_pct(ratio) - 50.0).abs() <= 1.0);
    }

    #[test]
    fn vad_noise_cut_pct_roundtrip_and_bounds() {
        assert_eq!(rms_to_noise_cut_pct(NOISE_CUT_RMS_MIN), 0.0);
        assert_eq!(rms_to_noise_cut_pct(NOISE_CUT_RMS_MAX), 100.0);
        assert_eq!(noise_cut_pct_to_rms(0.0), NOISE_CUT_RMS_MIN);
        assert_eq!(noise_cut_pct_to_rms(100.0), NOISE_CUT_RMS_MAX);

        let rms = noise_cut_pct_to_rms(60.0);
        assert!((rms_to_noise_cut_pct(rms) - 60.0).abs() <= 1.0);
    }

    #[test]
    fn transcript_mode_normalization_and_choices_are_consistent() {
        assert_eq!(normalize_transcript_mode("verbatim"), "verbatim");
        assert_eq!(normalize_transcript_mode("intended"), "intended");
        assert_eq!(normalize_transcript_mode(" INTENDED "), "intended");
        assert_eq!(normalize_transcript_mode("unknown"), "verbatim");
        assert_eq!(TRANSCRIPT_MODE_CHOICES.len(), 2);
        assert_eq!(TRANSCRIPT_MODE_CHOICES[0].0, "verbatim");
        assert_eq!(TRANSCRIPT_MODE_CHOICES[1].0, "intended");
    }
}
