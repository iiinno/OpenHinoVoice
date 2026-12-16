use gpui::{div, prelude::*, px, ClickEvent, ClipboardItem, Context, IntoElement};
use ohv_m3e_theme::{
    M3Button, M3ButtonVariant, M3Card, M3CardVariant, M3Chip, M3ETheme, M3LatencyBadge,
};

use crate::shell::{AppRoute, DesktopAppShell, DesktopAppState, DesktopCommand};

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
        .map(|m| m.name.as_str())
        .unwrap_or(state.active_model_id.as_str());

    let rms_db = if state.live_rms > 1e-6 {
        20.0 * state.live_rms.log10()
    } else {
        -60.0
    };

    let waveform = div()
        .flex()
        .items_end()
        .justify_between()
        .h(px(48.0))
        .px(px(14.0))
        .py(px(8.0))
        .rounded(px(16.0))
        .bg(c.surface_container_lowest)
        .gap(px(4.0))
        .children(state.waveform_bars.iter().map(|&level| {
            let clamped = level.clamp(0.08, 1.0);
            let h = 4.0 + clamped * 28.0;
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
                "認識中..."
            } else if state.is_listening {
                "確定・認識"
            } else {
                "音声入力を開始"
            },
        )
        .variant(M3ButtonVariant::ExpressiveFab {
            active_morph: state.is_listening,
        })
        .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
            this.toggle_listening(cx);
        })),
    );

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
                        .gap(px(6.0))
                        .child(
                            div()
                                .text_size(theme.typography.title_large.font_size)
                                .child(if state.is_recognizing {
                                    "認識・高速整形を実行中..."
                                } else if state.is_listening {
                                    "マイク録音中 — 話し終えたら「確定・認識」"
                                } else {
                                    "待機中 — ボタンを押して音声入力"
                                }),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_wrap()
                                .gap(px(8.0))
                                .child(M3Chip::new(
                                    format!("モデル: {active_model_name}"),
                                    active_model_installed,
                                ))
                                .child(M3Chip::new(
                                    format!("マイク: {}", state.selected_device),
                                    state.is_listening,
                                )),
                        ),
                )
                .child(action_row),
        )
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(6.0))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(c.on_surface_variant)
                        .child(if state.is_listening {
                            if state.is_speech_detected {
                                "入力レベル（発話検出中）"
                            } else {
                                "入力レベル（無音待機）"
                            }
                        } else {
                            "ライブ入力レベル（停止中）"
                        })
                        .child(format!("{rms_db:.1} dBFS · Peak {:.2}", state.live_peak)),
                )
                .child(waveform),
        );

    let transcript_card = if !state.partial_transcript.is_empty() {
        M3Card::new(M3CardVariant::Filled)
            .child(
                div()
                    .text_size(theme.typography.label_medium.font_size)
                    .text_color(c.on_surface_variant)
                    .child("ライブ認識プレビュー"),
            )
            .child(
                div()
                    .text_size(theme.typography.body_large.font_size)
                    .child(state.partial_transcript.clone()),
            )
    } else if !state.last_transcript.is_empty() {
        let copy_text = state.last_transcript.clone();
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
                            .child("直近の確定テキスト"),
                    )
                    .child(
                        M3Button::new("dashboard-copy-last", "コピー")
                            .variant(M3ButtonVariant::Tonal)
                            .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                                cx.write_to_clipboard(ClipboardItem::new_string(copy_text.clone()));
                                this.dispatch_desktop(DesktopCommand::CopyText(copy_text.clone()));
                            })),
                    ),
            )
            .child(
                div()
                    .text_size(theme.typography.body_large.font_size)
                    .child(state.last_transcript.clone()),
            )
    } else {
        M3Card::new(M3CardVariant::Outlined).child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(12.0))
                .child(
                    div()
                        .text_color(c.on_surface_variant)
                        .child(if active_model_installed {
                            "準備完了です。「音声入力を開始」を押して話すと、実測レイテンシと認識結果がここに表示されます。"
                        } else {
                            "音声認識モデルがまだ未ダウンロードです。「モデル」タブからワンクリックで取得できます。"
                        }),
                )
                .child(
                    M3Button::new("goto-models-btn", "モデルを開く")
                        .variant(M3ButtonVariant::Tonal)
                        .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
                            this.state.route = AppRoute::Models;
                            cx.notify();
                        })),
                ),
        )
    };

    let telemetry_card = M3Card::new(M3CardVariant::Outlined).child(
        div()
            .flex()
            .flex_col()
            .gap(px(8.0))
            .child(
                div()
                    .text_size(theme.typography.label_medium.font_size)
                    .text_color(c.on_surface_variant)
                    .child("実測パイプライン・レイテンシ"),
            )
            .child(if state.has_latency_sample {
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(8.0))
                    .child(M3LatencyBadge::new("Total", total))
                    .child(M3LatencyBadge::new("VAD", state.last_vad_ms))
                    .child(M3LatencyBadge::new("ASR", state.last_asr_ms))
                    .child(M3LatencyBadge::new("整形", state.last_format_ms))
                    .child(M3LatencyBadge::new("貼付", state.last_paste_ms))
                    .into_any_element()
            } else {
                div()
                    .text_color(c.on_surface_variant)
                    .child("まだ実測データがありません（最初の音声認識完了後に実測 ms を表示）")
                    .into_any_element()
            }),
    );

    div()
        .flex()
        .flex_col()
        .gap(px(16.0))
        .child(hero_card)
        .child(transcript_card)
        .child(telemetry_card)
}
