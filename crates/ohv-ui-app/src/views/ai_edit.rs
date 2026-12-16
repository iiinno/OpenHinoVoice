use gpui::{div, prelude::*, px, ClickEvent, Context, IntoElement, SharedString};
use ohv_m3e_theme::{
    M3Button, M3ButtonVariant, M3Card, M3CardVariant, M3Chip, M3ETheme, M3Switch,
};

use crate::shell::{DesktopAppShell, DesktopCommand, FormatTextField};

fn ai_toggle_row(
    title: &'static str,
    description: impl Into<SharedString>,
    control: impl IntoElement,
    dimmed: bool,
    theme: &M3ETheme,
) -> impl IntoElement {
    let title_color = if dimmed {
        theme.colors.on_surface_variant
    } else {
        theme.colors.on_surface
    };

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
                .flex_1()
                .gap(px(2.0))
                .child(
                    div()
                        .text_size(theme.typography.body_medium.font_size)
                        .text_color(title_color)
                        .child(title),
                )
                .child(
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(theme.colors.on_surface_variant)
                        .child(description.into()),
                ),
        )
        .child(control)
}

fn mask_secret(raw: &str) -> String {
    let chars: Vec<char> = raw.chars().collect();
    if chars.is_empty() {
        return String::new();
    }
    if chars.len() <= 6 {
        return "•".repeat(chars.len());
    }
    let tail: String = chars[chars.len() - 4..].iter().collect();
    format!("••••••••{tail}")
}

#[allow(clippy::too_many_arguments)]
fn editable_field_row(
    id_prefix: &'static str,
    label: &'static str,
    placeholder: &'static str,
    field: FormatTextField,
    value: &str,
    secret: bool,
    show_secret: bool,
    is_active: bool,
    theme: &M3ETheme,
    cx: &mut Context<DesktopAppShell>,
) -> impl IntoElement {
    let c = theme.colors;
    let display_text = if value.is_empty() {
        if is_active {
            "|".to_string()
        } else {
            placeholder.to_string()
        }
    } else {
        let shown = if secret && !show_secret {
            mask_secret(value)
        } else {
            value.to_string()
        };
        if is_active {
            format!("{shown}|")
        } else {
            shown
        }
    };

    let text_color = if value.is_empty() && !is_active {
        c.on_surface_variant
    } else {
        c.on_surface
    };

    let border_color = if is_active {
        c.primary
    } else {
        c.outline_variant
    };

    let mut actions = div().flex().items_center().gap(px(6.0));

    if secret {
        let toggle_label = if show_secret { "隠す" } else { "表示" };
        actions = actions.child(
            M3Button::new(format!("{id_prefix}-toggle-vis"), toggle_label)
                .variant(M3ButtonVariant::Text)
                .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
                    this.show_api_key = !this.show_api_key;
                    cx.notify();
                })),
        );
    }

    actions = actions
        .child(
            M3Button::new(format!("{id_prefix}-paste"), "貼り付け")
                .variant(M3ButtonVariant::Tonal)
                .on_click(cx.listener(move |this, _ev: &ClickEvent, window, cx| {
                    this.active_format_field = Some(field);
                    window.focus(&this.focus_handle, cx);
                    this.paste_into_format_field(field, cx);
                })),
        )
        .child(
            M3Button::new(format!("{id_prefix}-clear"), "クリア")
                .variant(M3ButtonVariant::Text)
                .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                    this.format_field_mut(field).clear();
                    this.dispatch_desktop(DesktopCommand::UpdateFormat(
                        this.state.format.clone(),
                    ));
                    cx.notify();
                })),
        );

    div()
        .flex()
        .flex_col()
        .gap(px(6.0))
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_size(theme.typography.label_large.font_size)
                        .text_color(c.on_surface)
                        .child(label),
                )
                .child(if is_active {
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(c.primary)
                        .child("入力中（Enter / Esc で確定・Ctrl+V で貼り付け）")
                } else {
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(c.on_surface_variant)
                        .child("クリックして入力")
                }),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(8.0))
                .child(
                    div()
                        .id(SharedString::from(format!("{id_prefix}-input")))
                        .flex_1()
                        .px(px(12.0))
                        .py(px(9.0))
                        .rounded(px(10.0))
                        .bg(c.surface_container_highest)
                        .border_1()
                        .border_color(border_color)
                        .cursor_pointer()
                        .text_size(theme.typography.body_medium.font_size)
                        .text_color(text_color)
                        .on_click(cx.listener(move |this, _ev: &ClickEvent, window, cx| {
                            this.active_format_field = Some(field);
                            window.focus(&this.focus_handle, cx);
                            cx.notify();
                        }))
                        .child(display_text),
                )
                .child(actions),
        )
}

pub fn render_ai_edit(
    shell: &DesktopAppShell,
    cx: &mut Context<DesktopAppShell>,
) -> impl IntoElement {
    let theme = M3ETheme::current(cx);
    let c = theme.colors;
    let f = &shell.state.format;
    let active_field = shell.active_format_field;
    let show_api_key = shell.show_api_key;
    let is_chatgpt = f.provider == "chatgpt";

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
                ("local-tier0", "内蔵高速整形のみ（オフライン）"),
                ("openai-compat", "OpenAI 互換 API（汎用）"),
                ("anthropic", "Anthropic Claude API"),
                ("chatgpt", "ChatGPT でログイン"),
            ]
            .into_iter()
            .map(|(val, label)| {
                let selected = f.provider == val;
                M3Chip::new(label, selected)
                    .id(SharedString::from(format!("fmt-prov-{val}")))
                    .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                        this.state.format.provider = val.to_string();
                        match val {
                            "anthropic" => {
                                if this.state.format.base_url.trim().is_empty()
                                    || this.state.format.base_url.contains("openai.com")
                                {
                                    this.state.format.base_url =
                                        "https://api.anthropic.com/v1".to_string();
                                }
                                if this.state.format.model.trim().is_empty()
                                    || this.state.format.model.starts_with("gpt-")
                                {
                                    this.state.format.model =
                                        "claude-3-5-haiku-latest".to_string();
                                }
                            }
                            "openai-compat" => {
                                if this.state.format.base_url.trim().is_empty()
                                    || this.state.format.base_url.contains("anthropic.com")
                                {
                                    this.state.format.base_url =
                                        "https://api.openai.com/v1".to_string();
                                }
                                if this.state.format.model.trim().is_empty() {
                                    this.state.format.model = "gpt-4o-mini".to_string();
                                }
                            }
                            _ => {}
                        }
                        this.active_format_field = None;
                        this.dispatch_desktop(DesktopCommand::UpdateFormat(
                            this.state.format.clone(),
                        ));
                        cx.notify();
                    }))
            }),
        );

    let mut format_card = M3Card::new(M3CardVariant::Elevated)
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .child(
                    div()
                        .text_size(theme.typography.title_medium.font_size)
                        .child("文章の整え方（AI 整形）"),
                )
                .child(
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(c.on_surface_variant)
                        .child("句読点・言い淀み・表記ゆれを整える接続先を選びます。OpenAI 互換 API で任意のサービスやローカル LLM サーバーに接続できます。"),
                ),
        )
        .child(provider_chips);

    match f.provider.as_str() {
        "local-tier0" => {
            format_card = format_card.child(
                div()
                    .px(px(12.0))
                    .py(px(10.0))
                    .rounded(px(10.0))
                    .bg(c.surface_container_high)
                    .text_size(theme.typography.label_medium.font_size)
                    .text_color(c.on_surface_variant)
                    .child("外部 API を使用せず、内蔵の高速ルールベース整形のみで動作します（完全オフライン・API キー不要）。"),
            );
        }
        "openai-compat" => {
            let presets = [
                (
                    "magpie",
                    "Magpie (ローカル)",
                    "http://127.0.0.1:3425/v1",
                    "auto/deepseek-v4.1-flash-1017",
                    true,
                ),
                (
                    "openai",
                    "OpenAI",
                    "https://api.openai.com/v1",
                    "gpt-4o-mini",
                    false,
                ),
                (
                    "gemini",
                    "Gemini",
                    "https://generativelanguage.googleapis.com/v1beta/openai",
                    "gemini-2.5-flash",
                    false,
                ),
                (
                    "openrouter",
                    "OpenRouter",
                    "https://openrouter.ai/api/v1",
                    "openai/gpt-4o-mini",
                    false,
                ),
                (
                    "ollama",
                    "Ollama (ローカル)",
                    "http://127.0.0.1:11434/v1",
                    "qwen2.5:7b",
                    true,
                ),
            ];

            let preset_row = div()
                .flex()
                .flex_col()
                .gap(px(6.0))
                .child(
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(c.on_surface_variant)
                        .child("プリセットからかんたん入力（Base URL・モデル名は下の欄で自由に変更できます）"),
                )
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(px(6.0))
                        .children(presets.into_iter().map(
                            |(id, label, url, model, clear_key)| {
                                let is_selected = f.base_url.trim_end_matches('/') == url;
                                M3Chip::new(label, is_selected)
                                    .id(SharedString::from(format!("fmt-preset-{id}")))
                                    .on_click(cx.listener(
                                        move |this, _ev: &ClickEvent, _w, cx| {
                                            this.state.format.provider =
                                                "openai-compat".to_string();
                                            this.state.format.base_url = url.to_string();
                                            this.state.format.model = model.to_string();
                                            if clear_key {
                                                this.state.format.api_key.clear();
                                            }
                                            this.active_format_field = None;
                                            this.dispatch_desktop(DesktopCommand::UpdateFormat(
                                                this.state.format.clone(),
                                            ));
                                            cx.notify();
                                        },
                                    ))
                            },
                        )),
                );

            format_card = format_card
                .child(preset_row)
                .child(editable_field_row(
                    "fmt-base-url",
                    "Base URL（OpenAI 互換エンドポイント）",
                    "例: https://api.openai.com/v1 または http://127.0.0.1:3425/v1",
                    FormatTextField::BaseUrl,
                    &f.base_url,
                    false,
                    true,
                    active_field == Some(FormatTextField::BaseUrl),
                    &theme,
                    cx,
                ))
                .child(editable_field_row(
                    "fmt-model",
                    "モデル名",
                    "例: gpt-4o-mini / gemini-2.5-flash / auto/deepseek-v4.1-flash-1017",
                    FormatTextField::Model,
                    &f.model,
                    false,
                    true,
                    active_field == Some(FormatTextField::Model),
                    &theme,
                    cx,
                ))
                .child(editable_field_row(
                    "fmt-api-key",
                    "API キー（ローカルサーバーの場合は空欄可）",
                    "sk-... またはローカル接続時は未入力",
                    FormatTextField::ApiKey,
                    &f.api_key,
                    true,
                    show_api_key,
                    active_field == Some(FormatTextField::ApiKey),
                    &theme,
                    cx,
                ))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(12.0))
                        .pt(px(4.0))
                        .child(
                            div()
                                .text_size(theme.typography.label_medium.font_size)
                                .text_color(c.on_surface_variant)
                                .child("設定は入力と同時に config.toml へ自動保存されます"),
                        )
                        .child(
                            M3Button::new("fmt-test-conn", "接続テスト")
                                .variant(M3ButtonVariant::Filled)
                                .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
                                    this.active_format_field = None;
                                    this.dispatch_desktop(DesktopCommand::TestFormatConnection(
                                        this.state.format.clone(),
                                    ));
                                    cx.notify();
                                })),
                        ),
                );
        }
        "anthropic" => {
            format_card = format_card
                .child(editable_field_row(
                    "fmt-anth-url",
                    "Base URL",
                    "https://api.anthropic.com/v1",
                    FormatTextField::BaseUrl,
                    &f.base_url,
                    false,
                    true,
                    active_field == Some(FormatTextField::BaseUrl),
                    &theme,
                    cx,
                ))
                .child(editable_field_row(
                    "fmt-anth-model",
                    "モデル名",
                    "例: claude-3-5-haiku-latest / claude-sonnet-4-20250514",
                    FormatTextField::Model,
                    &f.model,
                    false,
                    true,
                    active_field == Some(FormatTextField::Model),
                    &theme,
                    cx,
                ))
                .child(editable_field_row(
                    "fmt-anth-key",
                    "Anthropic API キー",
                    "sk-ant-...",
                    FormatTextField::ApiKey,
                    &f.api_key,
                    true,
                    show_api_key,
                    active_field == Some(FormatTextField::ApiKey),
                    &theme,
                    cx,
                ))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_end()
                        .pt(px(4.0))
                        .child(
                            M3Button::new("fmt-anth-test", "接続テスト")
                                .variant(M3ButtonVariant::Filled)
                                .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
                                    this.active_format_field = None;
                                    this.dispatch_desktop(DesktopCommand::TestFormatConnection(
                                        this.state.format.clone(),
                                    ));
                                    cx.notify();
                                })),
                        ),
                );
        }
        "chatgpt" => {
            format_card = format_card
                .child(
                    div()
                        .px(px(12.0))
                        .py(px(10.0))
                        .rounded(px(10.0))
                        .bg(c.surface_container_high)
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(c.on_surface_variant)
                        .child("ChatGPT アカウントでログインして整形するモードです。下の「Fast モード（ChatGPT ログイン限定）」を利用できます。"),
                )
                .child(editable_field_row(
                    "fmt-chatgpt-model",
                    "使用モデル",
                    "例: gpt-5.4-mini",
                    FormatTextField::Model,
                    &f.model,
                    false,
                    true,
                    active_field == Some(FormatTextField::Model),
                    &theme,
                    cx,
                ));
        }
        _ => {}
    }

    let fast_desc = if is_chatgpt {
        "【ChatGPT ログイン限定】応答が速くなる代わりに、ChatGPT プランの利用枠の消費が増えます。"
    } else {
        "【ChatGPT ログイン限定】この設定は「ChatGPT でログイン」選択時のみ有効です（現在のプロバイダーでは適用されません）。"
    };

    format_card = format_card.child(ai_toggle_row(
        "Fast モード（ChatGPT ログイン限定）",
        fast_desc,
        M3Switch::new("fmt-fast-switch", f.fast).on_toggle(move |checked, _w, cx| {
            fast_view.update(cx, |this, cx| {
                this.state.format.fast = checked;
                this.dispatch_desktop(DesktopCommand::UpdateFormat(
                    this.state.format.clone(),
                ));
                cx.notify();
            });
        }),
        !is_chatgpt,
        &theme,
    ));

    let voice_edit_card = M3Card::new(M3CardVariant::Elevated)
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .child(
                    div()
                        .text_size(theme.typography.title_medium.font_size)
                        .child("音声編集（Edit モード）"),
                )
                .child(
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(c.on_surface_variant)
                        .child("選択中のテキストに対して音声で書き換え指示を行う機能です"),
                ),
        )
        .child(ai_toggle_row(
            "音声で文章を書き換え（Edit モード）",
            "文章を選択した状態で話しかけると、指示どおりに書き換えます",
            M3Switch::new("edit-mode-switch", f.edit_mode).on_toggle(move |checked, _w, cx| {
                edit_view.update(cx, |this, cx| {
                    this.state.format.edit_mode = checked;
                    this.dispatch_desktop(DesktopCommand::UpdateFormat(
                        this.state.format.clone(),
                    ));
                    cx.notify();
                });
            }),
            false,
            &theme,
        ));

    let logs_card = M3Card::new(M3CardVariant::Elevated)
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .child(
                    div()
                        .text_size(theme.typography.title_medium.font_size)
                        .child("ログとデータ保存"),
                )
                .child(
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(c.on_surface_variant)
                        .child("文字起こし結果や動作ログのローカル保存を管理します（外部には送信しません）"),
                ),
        )
        .child(ai_toggle_row(
            "文字起こしデータと AI 整形結果を保存",
            "文字起こしデータ・AI 整形結果・エラーをこの PC 内に保存します",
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
            false,
            &theme,
        ))
        .child(ai_toggle_row(
            "動作ログを PC 内に記録",
            "不具合の原因を調べるときに使える動作ログをローカル保存します",
            M3Switch::new("usage-log-switch", f.usage_log).on_toggle(move |checked, _w, cx| {
                usage_view.update(cx, |this, cx| {
                    this.state.format.usage_log = checked;
                    this.dispatch_desktop(DesktopCommand::UpdateFormat(
                        this.state.format.clone(),
                    ));
                    cx.notify();
                });
            }),
            false,
            &theme,
        ));

    div()
        .flex()
        .flex_col()
        .gap(px(16.0))
        .child(
            div()
                .text_size(theme.typography.title_large.font_size)
                .child("AI 整形・音声編集・ログ"),
        )
        .child(format_card)
        .child(voice_edit_card)
        .child(logs_card)
}
