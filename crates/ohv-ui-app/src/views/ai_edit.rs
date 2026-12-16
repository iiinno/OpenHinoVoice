use gpui::{div, prelude::*, px, ClickEvent, Context, IntoElement, SharedString};
use ohv_m3e_theme::{M3Card, M3CardVariant, M3Chip, M3ETheme, M3Switch};

use crate::shell::{DesktopAppShell, DesktopAppState, DesktopCommand};

fn ai_toggle_row(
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

pub fn render_ai_edit(
    state: &DesktopAppState,
    cx: &mut Context<DesktopAppShell>,
) -> impl IntoElement {
    let theme = M3ETheme::current(cx);
    let f = &state.format;

    let fast_view = cx.entity();
    let save_hist_view = cx.entity();
    let edit_view = cx.entity();
    let usage_view = cx.entity();

    let provider_chips = div()
        .flex()
        .flex_wrap()
        .gap(px(8.0))
        .children(
            [
                ("local-tier0", "ローカル高速（推奨）"),
                ("opencode-go", "opencode-go (DeepSeek)"),
                ("openai", "OpenAI API"),
                ("chatgpt", "ChatGPT アカウント"),
                ("custom", "カスタム API"),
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
                .child("文章の自動整形"),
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
                                .child("文章の整え方"),
                        )
                        .child(
                            div()
                                .text_size(theme.typography.label_medium.font_size)
                                .text_color(theme.colors.on_surface_variant)
                                .child("句読点や言い淀みを整えるエンジンを選びます"),
                        ),
                )
                .child(provider_chips)
                .child(ai_toggle_row(
                    "Fast モード",
                    "応答が速くなる代わりに、OpenAI API では料金が 2 倍、ChatGPT プランでは利用枠の消費が増えます",
                    M3Switch::new("fmt-fast-switch", f.fast).on_toggle(move |checked, _w, cx| {
                        fast_view.update(cx, |this, cx| {
                            this.state.format.fast = checked;
                            this.dispatch_desktop(DesktopCommand::UpdateFormat(
                                this.state.format.clone(),
                            ));
                            cx.notify();
                        });
                    }),
                    &theme,
                ))
                .child(ai_toggle_row(
                    "文字起こしデータとAI整形結果を保存",
                    "文字起こしデータ・整形結果・エラーをこのPC内に保存します（外部には送信しません）",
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
                    &theme,
                )),
        )
        .child(
            M3Card::new(M3CardVariant::Elevated)
                .child(
                    div()
                        .text_size(theme.typography.title_medium.font_size)
                        .child("音声編集とログ"),
                )
                .child(ai_toggle_row(
                    "音声で文章を書き換え（Edit モード）",
                    "文章を選択した状態で話しかけると、指示どおりに書き換えます",
                    M3Switch::new("edit-mode-switch", f.edit_mode).on_toggle(
                        move |checked, _w, cx| {
                            edit_view.update(cx, |this, cx| {
                                this.state.format.edit_mode = checked;
                                this.dispatch_desktop(DesktopCommand::UpdateFormat(
                                    this.state.format.clone(),
                                ));
                                cx.notify();
                            });
                        },
                    ),
                    &theme,
                ))
                .child(ai_toggle_row(
                    "動作ログをPC内に記録",
                    "不具合の原因を調べるときに使えるログをローカル保存します",
                    M3Switch::new("usage-log-switch", f.usage_log).on_toggle(
                        move |checked, _w, cx| {
                            usage_view.update(cx, |this, cx| {
                                this.state.format.usage_log = checked;
                                this.dispatch_desktop(DesktopCommand::UpdateFormat(
                                    this.state.format.clone(),
                                ));
                                cx.notify();
                            });
                        },
                    ),
                    &theme,
                )),
        )
}
