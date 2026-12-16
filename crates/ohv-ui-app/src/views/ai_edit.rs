use gpui::{div, prelude::*, px, ClickEvent, Context, IntoElement, SharedString};
use ohv_m3e_theme::{M3Card, M3CardVariant, M3Chip, M3ETheme, M3Switch};

use crate::shell::{DesktopAppShell, DesktopAppState, DesktopCommand};

pub fn render_ai_edit(
    state: &DesktopAppState,
    cx: &mut Context<DesktopAppShell>,
) -> impl IntoElement {
    let theme = M3ETheme::current(cx);
    let f = &state.format;

    let fast_view = cx.entity();
    let save_hist_view = cx.entity();
    let offline_view = cx.entity();
    let edit_view = cx.entity();
    let usage_view = cx.entity();

    let provider_chips = div()
        .flex()
        .flex_wrap()
        .gap(px(8.0))
        .children(
            [
                ("local-tier0", "ローカル超高速 Tier-0 (<1ms)"),
                ("opencode-go", "opencode-go (DeepSeek)"),
                ("openai", "OpenAI API"),
                ("chatgpt", "ChatGPT ログイン"),
                ("custom", "OpenAI 互換 (Custom)"),
            ]
            .into_iter()
            .map(|(val, label)| {
                let selected = f.provider == val;
                M3Chip::new(label, selected)
                    .id(SharedString::from(format!("fmt-prov-{val}")))
                    .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                        this.state.format.provider = val.to_string();
                        this.dispatch_desktop(DesktopCommand::UpdateFormat(
                            this.state.format.clone(),
                        ));
                        cx.notify();
                    }))
            }),
        );

    div()
        .flex()
        .flex_col()
        .gap(px(16.0))
        .child(
            div()
                .text_size(theme.typography.title_large.font_size)
                .child("AI 整形・Edit モード・プライバシー設定"),
        )
        .child(
            M3Card::new(M3CardVariant::Elevated)
                .child(
                    div()
                        .text_size(theme.typography.title_medium.font_size)
                        .child("文章整形プロバイダ（[format]）"),
                )
                .child(provider_chips)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child("優先処理 Fast モード（OpenAI / ChatGPT）")
                        .child(M3Switch::new("fmt-fast-switch", f.fast).on_toggle(
                            move |checked, _w, cx| {
                                fast_view.update(cx, |this, cx| {
                                    this.state.format.fast = checked;
                                    this.dispatch_desktop(DesktopCommand::UpdateFormat(
                                        this.state.format.clone(),
                                    ));
                                    cx.notify();
                                });
                            },
                        )),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child("原文と整形結果のローカル履歴を保存（save_history）")
                        .child(
                            M3Switch::new("fmt-save-hist-switch", f.save_history).on_toggle(
                                move |checked, _w, cx| {
                                    save_hist_view.update(cx, |this, cx| {
                                        this.state.format.save_history = checked;
                                        this.dispatch_desktop(DesktopCommand::UpdateFormat(
                                            this.state.format.clone(),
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
                        .child("Edit モード & オフライン・ログ"),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child("Edit モード（選択中の文章を音声指示で書き換え）")
                        .child(M3Switch::new("edit-mode-switch", f.edit_mode).on_toggle(
                            move |checked, _w, cx| {
                                edit_view.update(cx, |this, cx| {
                                    this.state.format.edit_mode = checked;
                                    this.dispatch_desktop(DesktopCommand::UpdateFormat(
                                        this.state.format.clone(),
                                    ));
                                    cx.notify();
                                });
                            },
                        )),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child("完全オフラインモード（PC外への通信をすべて遮断）")
                        .child(M3Switch::new("offline-switch", f.offline).on_toggle(
                            move |checked, _w, cx| {
                                offline_view.update(cx, |this, cx| {
                                    this.state.format.offline = checked;
                                    this.dispatch_desktop(DesktopCommand::UpdateFormat(
                                        this.state.format.clone(),
                                    ));
                                    cx.notify();
                                });
                            },
                        )),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child("ローカル動作ログ（usage-log.jsonl）を記録")
                        .child(M3Switch::new("usage-log-switch", f.usage_log).on_toggle(
                            move |checked, _w, cx| {
                                usage_view.update(cx, |this, cx| {
                                    this.state.format.usage_log = checked;
                                    this.dispatch_desktop(DesktopCommand::UpdateFormat(
                                        this.state.format.clone(),
                                    ));
                                    cx.notify();
                                });
                            },
                        )),
                ),
        )
}
