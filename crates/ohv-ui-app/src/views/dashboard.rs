use gpui::{div, prelude::*, px, ClickEvent, ClipboardItem, Context, IntoElement};
use ohv_m3e_theme::{
    IconKind, M3Button, M3ButtonVariant, M3Card, M3CardVariant, M3ETheme, M3LatencyBadge,
};

use crate::shell::{AppRoute, DesktopAppShell, DesktopAppState, DesktopCommand};

fn format_ai_summary(state: &DesktopAppState) -> (String, bool) {
    let f = &state.format;
    match f.provider.as_str() {
        "local-tier0" => ("ルール整形のみ".to_string(), false),
        "openai-compat" => {
            let model = f.model.trim();
            if model.is_empty() {
                ("OpenAI 互換（未設定）".to_string(), false)
            } else {
                (model.to_string(), true)
            }
        }
        "anthropic" => {
            let model = f.model.trim();
            if model.is_empty() {
                ("Anthropic 互換（未設定）".to_string(), false)
            } else {
                (model.to_string(), true)
            }
        }
        "chatgpt" => {
            if state.chatgpt_auth.signed_in {
                let model = f.model.trim();
                let suffix = if f.fast { " · Fast" } else { "" };
                if model.is_empty() {
                    (format!("ChatGPT{suffix}"), true)
                } else {
                    (format!("ChatGPT · {model}{suffix}"), true)
                }
            } else {
                ("ChatGPT（未ログイン）".to_string(), false)
            }
        }
        _ => ("ルール整形のみ".to_string(), false),
    }
}

fn status_tile(
    id: &'static str,
    label: &'static str,
    value: String,
    active_accent: bool,
    route: AppRoute,
    theme: &M3ETheme,
    cx: &mut Context<DesktopAppShell>,
) -> impl IntoElement {
    let c = theme.colors;
    div()
        .id(id)
        .flex()
        .flex_col()
        .flex_1()
        .min_w_0()
        .overflow_hidden()
        .gap(px(4.0))
        .px(px(14.0))
        .py(px(11.0))
        .rounded(px(14.0))
        .bg(c.surface_container_low)
        .border_1()
        .border_color(c.outline_variant.opacity(0.6))
        .cursor_pointer()
        .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
            this.navigate_to(route, cx);
        }))
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(6.0))
                .child(
                    div()
                        .w(px(7.0))
                        .h(px(7.0))
                        .rounded(px(999.0))
                        .bg(if active_accent {
                            c.primary
                        } else {
                            c.outline
                        }),
                )
                .child(
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(c.on_surface_variant)
                        .child(label),
                ),
        )
        .child(
            div()
                .min_w_0()
                .truncate()
                .text_size(theme.typography.body_medium.font_size)
                .text_color(c.on_surface)
                .child(value),
        )
}

pub fn render_dashboard(
    state: &DesktopAppState,
    cx: &mut Context<DesktopAppShell>,
) -> impl IntoElement {
    let theme = M3ETheme::current(cx);
    let c = theme.colors;
    let total = state.last_vad_ms + state.last_asr_ms + state.last_format_ms + state.last_paste_ms;

    let active_model_installed = state
        .models
        .iter()
        .find(|m| m.id == state.active_model_id)
        .map(|m| m.installed)
        .unwrap_or(false);

    let active_model_name = state
        .models
        .iter()
        .find(|m| m.id == state.active_model_id)
        .map(|m| m.name.clone())
        .unwrap_or_else(|| state.active_model_id.clone());

    let asr_tile_value = if active_model_installed {
        active_model_name
    } else {
        format!("{active_model_name}（未取得）")
    };
    let (ai_tile_value, ai_active) = format_ai_summary(state);

    let rms_db = if state.live_rms > 1e-6 {
        20.0 * state.live_rms.log10()
    } else {
        -60.0
    };

    let waveform = div()
        .flex()
        .items_end()
        .justify_between()
        .h(px(56.0))
        .px(px(16.0))
        .py(px(12.0))
        .rounded(px(18.0))
        .bg(c.surface_container_lowest)
        .border_1()
        .border_color(if state.is_listening {
            c.primary.opacity(0.5)
        } else {
            c.outline_variant.opacity(0.45)
        })
        .gap(px(4.0))
        .children(state.waveform_bars.iter().map(|&level| {
            let clamped = level.clamp(0.08, 1.0);
            let h = 4.0 + clamped * 32.0;
            let bar_color = if state.is_listening && state.is_speech_detected {
                c.primary
            } else if state.is_listening {
                c.tertiary
            } else {
                c.outline_variant
            };
            div()
                .flex_1()
                .h(px(h))
                .rounded(px(999.0))
                .bg(bar_color)
        }));

    let mut action_row = div().flex().items_center().gap(px(10.0));
    if state.is_listening {
        action_row = action_row.child(
            M3Button::new("hero-cancel-btn", "キャンセル")
                .variant(M3ButtonVariant::Outlined)
                .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
                    this.cancel_listening(cx);
                })),
        );
    }
    action_row = action_row.child(
        M3Button::new(
            "hero-mic-fab",
            if state.is_recognizing {
                "変換中..."
            } else if state.is_listening {
                "確定"
            } else {
                "録音開始"
            },
        )
        .icon(IconKind::Mic)
        .variant(M3ButtonVariant::ExpressiveFab {
            active_morph: state.is_listening,
        })
        .disabled(state.is_recognizing)
        .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
            this.toggle_listening(cx);
        })),
    );

    let hero_title = if state.is_recognizing {
        "文字起こし・整形中..."
    } else if state.is_listening {
        if state.is_speech_detected {
            "音声を検出中"
        } else {
            "発話を待機中"
        }
    } else {
        "待機中"
    };

    let hero_sub = if state.is_listening {
        format!("{rms_db:.0} dB")
    } else {
        format!("ショートカット: {}", state.input.hotkey)
    };

    let hero_card = M3Card::new(M3CardVariant::Elevated)
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(16.0))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(4.0))
                        .child(
                            div()
                                .text_size(theme.typography.headline_medium.font_size)
                                .text_color(c.on_surface)
                                .child(hero_title),
                        )
                        .child(
                            div()
                                .text_size(theme.typography.label_large.font_size)
                                .text_color(c.on_surface_variant)
                                .child(hero_sub),
                        ),
                )
                .child(action_row),
        )
        .child(waveform);

    let active_config_strip = div()
        .flex()
        .gap(px(10.0))
        .child(status_tile(
            "home-tile-asr",
            "音声認識モデル",
            asr_tile_value,
            active_model_installed,
            AppRoute::Models,
            &theme,
            cx,
        ))
        .child(status_tile(
            "home-tile-ai",
            "AI 整形",
            ai_tile_value,
            ai_active,
            AppRoute::AiEdit,
            &theme,
            cx,
        ))
        .child(status_tile(
            "home-tile-mic",
            "マイク",
            state.selected_device.clone(),
            state.is_listening,
            AppRoute::Input,
            &theme,
            cx,
        ));

    let mut root = div()
        .flex()
        .flex_col()
        .gap(px(16.0))
        .child(hero_card)
        .child(active_config_strip);

    if !state.partial_transcript.is_empty() {
        root = root.child(
            M3Card::new(M3CardVariant::Filled)
                .child(
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(c.on_surface_variant)
                        .child("認識中"),
                )
                .child(
                    div()
                        .text_size(theme.typography.body_large.font_size)
                        .child(state.partial_transcript.clone()),
                ),
        );
    } else if !state.last_transcript.is_empty() {
        let copy_text = state.last_transcript.clone();
        root = root.child(
            M3Card::new(M3CardVariant::Filled)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_size(theme.typography.label_medium.font_size)
                                .text_color(c.on_surface_variant)
                                .child("直前の出力"),
                        )
                        .child(
                            M3Button::new("dashboard-copy-last", "コピー")
                                .variant(M3ButtonVariant::Tonal)
                                .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                                    cx.write_to_clipboard(ClipboardItem::new_string(
                                        copy_text.clone(),
                                    ));
                                    this.dispatch_desktop(DesktopCommand::CopyText(
                                        copy_text.clone(),
                                    ));
                                })),
                        ),
                )
                .child(
                    div()
                        .text_size(theme.typography.body_large.font_size)
                        .child(state.last_transcript.clone()),
                ),
        );
    } else if !active_model_installed {
        root = root.child(
            M3Card::new(M3CardVariant::Outlined).child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(12.0))
                    .child(
                        div()
                            .text_color(c.on_surface_variant)
                            .child("選択中の音声認識モデルが未ダウンロードです"),
                    )
                    .child(
                        M3Button::new("goto-models-btn", "モデルを取得")
                            .variant(M3ButtonVariant::Filled)
                            .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
                                this.navigate_to(AppRoute::Models, cx);
                            })),
                    ),
            ),
        );
    }

    if state.has_latency_sample {
        root = root.child(
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(px(8.0))
                .px(px(4.0))
                .child(M3LatencyBadge::new("合計", total))
                .child(M3LatencyBadge::new("VAD", state.last_vad_ms))
                .child(M3LatencyBadge::new("ASR", state.last_asr_ms))
                .child(M3LatencyBadge::new("整形", state.last_format_ms))
                .child(M3LatencyBadge::new("貼付", state.last_paste_ms)),
        );
    }

    root
}
