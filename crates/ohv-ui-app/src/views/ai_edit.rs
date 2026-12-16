use gpui::{div, prelude::*, px, ClickEvent, Context, IntoElement, SharedString};
use ohv_m3e_theme::{
    M3Button, M3ButtonVariant, M3Card, M3CardVariant, M3Chip, M3ETheme, M3Switch,
};

use crate::shell::{AvailableModel, DesktopAppShell, DesktopCommand, FormatTextField};

const MAX_VISIBLE_MODEL_CHIPS: usize = 20;

fn ai_toggle_row(
    title: &'static str,
    note: Option<&'static str>,
    control: impl IntoElement,
    dimmed: bool,
    theme: &M3ETheme,
) -> impl IntoElement {
    let title_color = if dimmed {
        theme.colors.on_surface_variant
    } else {
        theme.colors.on_surface
    };

    let mut left = div().flex().flex_col().flex_1().gap(px(2.0)).child(
        div()
            .text_size(theme.typography.body_medium.font_size)
            .text_color(title_color)
            .child(title),
    );
    if let Some(sub) = note {
        left = left.child(
            div()
                .text_size(theme.typography.label_medium.font_size)
                .text_color(theme.colors.on_surface_variant)
                .child(sub),
        );
    }

    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(16.0))
        .py(px(4.0))
        .child(left)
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

    let mut actions = div().flex().items_center().gap(px(4.0));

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
            M3Button::new(format!("{id_prefix}-paste"), "貼付")
                .variant(M3ButtonVariant::Tonal)
                .on_click(cx.listener(move |this, _ev: &ClickEvent, window, cx| {
                    this.active_format_field = Some(field);
                    window.focus(&this.focus_handle, cx);
                    this.paste_into_format_field(field, cx);
                })),
        )
        .child(
            M3Button::new(format!("{id_prefix}-clear"), "×")
                .variant(M3ButtonVariant::Text)
                .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                    this.format_field_mut(field).clear();
                    this.dispatch_desktop(DesktopCommand::UpdateFormat(
                        this.state.format.clone(),
                    ));
                    if matches!(field, FormatTextField::BaseUrl | FormatTextField::ApiKey) {
                        this.request_format_models(cx);
                    } else {
                        cx.notify();
                    }
                })),
        );

    let input_box = div()
        .id(SharedString::from(format!("{id_prefix}-input")))
        .flex_1()
        .px(px(12.0))
        .py(px(9.0))
        .rounded(px(10.0))
        .bg(c.surface_container_lowest)
        .border_color(if is_active { c.primary } else { c.outline_variant })
        .cursor_pointer()
        .text_size(theme.typography.body_medium.font_size)
        .text_color(text_color)
        .on_click(cx.listener(move |this, _ev: &ClickEvent, window, cx| {
            this.active_format_field = Some(field);
            window.focus(&this.focus_handle, cx);
            cx.notify();
        }))
        .child(display_text);

    let input_box = if is_active {
        input_box.border_2()
    } else {
        input_box.border_1()
    };

    div()
        .flex()
        .flex_col()
        .gap(px(5.0))
        .child(
            div()
                .text_size(theme.typography.label_large.font_size)
                .text_color(c.on_surface_variant)
                .child(label),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(8.0))
                .child(input_box)
                .child(actions),
        )
}

fn render_model_picker(
    models: &[AvailableModel],
    loading: bool,
    error: Option<&str>,
    selected_model: &str,
    theme: &M3ETheme,
    cx: &mut Context<DesktopAppShell>,
) -> impl IntoElement {
    let c = theme.colors;
    let query = selected_model.trim().to_lowercase();
    let exact_match = models.iter().any(|m| m.id == selected_model.trim());

    let filtered: Vec<&AvailableModel> = if query.is_empty() || exact_match {
        models.iter().collect()
    } else {
        let matched: Vec<&AvailableModel> = models
            .iter()
            .filter(|m| {
                m.id.to_lowercase().contains(&query) || m.label.to_lowercase().contains(&query)
            })
            .collect();
        if matched.is_empty() {
            models.iter().collect()
        } else {
            matched
        }
    };

    let status_text = if loading {
        "モデル候補を取得中...".to_string()
    } else if let Some(err) = error {
        err.to_string()
    } else if models.is_empty() {
        "モデル候補なし（/models から自動取得）".to_string()
    } else if filtered.len() < models.len() {
        format!("モデル候補 {}/{} 件", filtered.len(), models.len())
    } else {
        format!("モデル候補 {} 件", models.len())
    };

    let status_color = if error.is_some() {
        c.error
    } else {
        c.on_surface_variant
    };

    let mut container = div()
        .flex()
        .flex_col()
        .gap(px(8.0))
        .p(px(12.0))
        .rounded(px(12.0))
        .bg(c.surface_container_low)
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.0))
                .child(
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(status_color)
                        .child(status_text),
                )
                .child(
                    M3Button::new(
                        "fmt-refresh-models",
                        if loading { "取得中..." } else { "再取得" },
                    )
                    .variant(M3ButtonVariant::Text)
                    .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
                        this.active_format_field = None;
                        this.request_format_models(cx);
                    })),
                ),
        );

    if !filtered.is_empty() {
        let overflow = filtered.len().saturating_sub(MAX_VISIBLE_MODEL_CHIPS);
        let chips = div()
            .flex()
            .flex_wrap()
            .gap(px(6.0))
            .children(
                filtered
                    .into_iter()
                    .take(MAX_VISIBLE_MODEL_CHIPS)
                    .enumerate()
                    .map(|(idx, model)| {
                        let is_selected = selected_model.trim() == model.id;
                        let id_owned = model.id.clone();
                        M3Chip::new(model.label.clone(), is_selected)
                            .id(SharedString::from(format!("fmt-model-opt-{idx}")))
                            .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                                this.state.format.model = id_owned.clone();
                                this.active_format_field = None;
                                this.dispatch_desktop(DesktopCommand::UpdateFormat(
                                    this.state.format.clone(),
                                ));
                                cx.notify();
                            }))
                    }),
            );
        container = container.child(chips);

        if overflow > 0 {
            container = container.child(
                div()
                    .text_size(theme.typography.label_medium.font_size)
                    .text_color(c.on_surface_variant)
                    .child(format!("他 {overflow} 件（モデル名欄で絞込可）")),
            );
        }
    }

    container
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
    let auth = &shell.state.chatgpt_auth;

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
                ("local-tier0", "ルール整形（LLM なし）"),
                ("openai-compat", "OpenAI 互換 API"),
                ("anthropic", "Anthropic 互換 API"),
                ("chatgpt", "ChatGPT ログイン"),
            ]
            .into_iter()
            .map(|(val, label)| {
                let selected = f.provider == val;
                M3Chip::new(label, selected)
                    .id(SharedString::from(format!("fmt-prov-{val}")))
                    .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                        this.state.format.provider = val.to_string();
                        this.active_format_field = None;
                        this.dispatch_desktop(DesktopCommand::UpdateFormat(
                            this.state.format.clone(),
                        ));
                        this.request_format_models(cx);
                    }))
            }),
        );

    let mut format_card = M3Card::new(M3CardVariant::Elevated)
        .child(
            div()
                .text_size(theme.typography.title_medium.font_size)
                .child("文章整形"),
        )
        .child(provider_chips);

    match f.provider.as_str() {
        "local-tier0" => {
            format_card = format_card.child(
                div()
                    .p(px(12.0))
                    .rounded(px(12.0))
                    .bg(c.surface_container_low)
                    .text_size(theme.typography.label_medium.font_size)
                    .text_color(c.on_surface_variant)
                    .child("句読点・フィラー除去・辞書置換のみ（オフライン / 約 0.1ms）。ローカル LLM サーバーは「OpenAI 互換 API」から接続します。"),
            );
        }
        "openai-compat" => {
            format_card = format_card
                .child(editable_field_row(
                    "fmt-base-url",
                    "Base URL",
                    "https://api.example.com/v1 / http://127.0.0.1:8080/v1",
                    FormatTextField::BaseUrl,
                    &f.base_url,
                    false,
                    true,
                    active_field == Some(FormatTextField::BaseUrl),
                    &theme,
                    cx,
                ))
                .child(editable_field_row(
                    "fmt-api-key",
                    "API キー",
                    "ローカル接続で不要な場合は空欄",
                    FormatTextField::ApiKey,
                    &f.api_key,
                    true,
                    show_api_key,
                    active_field == Some(FormatTextField::ApiKey),
                    &theme,
                    cx,
                ))
                .child(editable_field_row(
                    "fmt-model",
                    "モデル",
                    "モデル名を入力または下の候補から選択",
                    FormatTextField::Model,
                    &f.model,
                    false,
                    true,
                    active_field == Some(FormatTextField::Model),
                    &theme,
                    cx,
                ))
                .child(render_model_picker(
                    &shell.state.format_models,
                    shell.state.format_models_loading,
                    shell.state.format_models_error.as_deref(),
                    &f.model,
                    &theme,
                    cx,
                ))
                .child(
                    div().flex().justify_end().pt(px(2.0)).child(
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
                    "fmt-anth-key",
                    "API キー",
                    "API キーを入力",
                    FormatTextField::ApiKey,
                    &f.api_key,
                    true,
                    show_api_key,
                    active_field == Some(FormatTextField::ApiKey),
                    &theme,
                    cx,
                ))
                .child(editable_field_row(
                    "fmt-anth-model",
                    "モデル",
                    "モデル名を入力または下の候補から選択",
                    FormatTextField::Model,
                    &f.model,
                    false,
                    true,
                    active_field == Some(FormatTextField::Model),
                    &theme,
                    cx,
                ))
                .child(render_model_picker(
                    &shell.state.format_models,
                    shell.state.format_models_loading,
                    shell.state.format_models_error.as_deref(),
                    &f.model,
                    &theme,
                    cx,
                ))
                .child(
                    div().flex().justify_end().pt(px(2.0)).child(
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
            let (badge_text, badge_bg, badge_fg) = if auth.signing_in {
                ("認証待機中", c.secondary_container, c.on_secondary_container)
            } else if auth.signed_in {
                ("ログイン済み", c.primary_container, c.on_primary_container)
            } else {
                ("未ログイン", c.surface_container_highest, c.on_surface_variant)
            };

            let mut auth_actions = div().flex().items_center().gap(px(8.0));
            if auth.signed_in {
                auth_actions = auth_actions
                    .child(
                        M3Button::new("fmt-chatgpt-test", "接続テスト")
                            .variant(M3ButtonVariant::Filled)
                            .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
                                this.active_format_field = None;
                                this.dispatch_desktop(DesktopCommand::TestFormatConnection(
                                    this.state.format.clone(),
                                ));
                                cx.notify();
                            })),
                    )
                    .child(
                        M3Button::new("fmt-chatgpt-logout", "ログアウト")
                            .variant(M3ButtonVariant::Outlined)
                            .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
                                this.dispatch_desktop(DesktopCommand::ChatGptSignOut);
                                cx.notify();
                            })),
                    );
            } else {
                auth_actions = auth_actions.child(
                    M3Button::new(
                        "fmt-chatgpt-login",
                        if auth.signing_in {
                            "ブラウザで認証中..."
                        } else {
                            "ChatGPT でログイン"
                        },
                    )
                    .variant(M3ButtonVariant::Filled)
                    .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
                        if !this.state.chatgpt_auth.signing_in {
                            this.state.chatgpt_auth.signing_in = true;
                            this.dispatch_desktop(DesktopCommand::ChatGptSignIn);
                            cx.notify();
                        }
                    })),
                );
            }

            let account_label = if auth.signed_in && !auth.email.is_empty() {
                auth.email.clone()
            } else {
                "ChatGPT アカウント".to_string()
            };

            let account_panel = div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(12.0))
                .p(px(14.0))
                .rounded(px(12.0))
                .bg(c.surface_container_low)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.0))
                        .child(
                            div()
                                .text_size(theme.typography.body_medium.font_size)
                                .text_color(c.on_surface)
                                .child(account_label),
                        )
                        .child(
                            div()
                                .px(px(10.0))
                                .py(px(3.0))
                                .rounded(px(999.0))
                                .bg(badge_bg)
                                .text_color(badge_fg)
                                .text_size(theme.typography.label_medium.font_size)
                                .child(badge_text),
                        ),
                )
                .child(auth_actions);

            format_card = format_card.child(account_panel);

            if auth.signed_in {
                format_card = format_card
                    .child(editable_field_row(
                        "fmt-chatgpt-model",
                        "モデル",
                        "下の候補から選択",
                        FormatTextField::Model,
                        &f.model,
                        false,
                        true,
                        active_field == Some(FormatTextField::Model),
                        &theme,
                        cx,
                    ))
                    .child(render_model_picker(
                        &shell.state.format_models,
                        shell.state.format_models_loading,
                        shell.state.format_models_error.as_deref(),
                        &f.model,
                        &theme,
                        cx,
                    ));
            }
        }
        _ => {}
    }

    format_card = format_card.child(ai_toggle_row(
        "Fast モード（ChatGPT ログイン限定）",
        Some(if is_chatgpt {
            "応答高速化 · プラン利用枠の消費増"
        } else {
            "ChatGPT ログイン選択時のみ有効"
        }),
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

    let voice_edit_card = M3Card::new(M3CardVariant::Outlined)
        .child(
            div()
                .text_size(theme.typography.title_medium.font_size)
                .child("音声編集"),
        )
        .child(ai_toggle_row(
            "Edit モード",
            Some("選択テキストを音声指示で書き換え"),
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

    let logs_card = M3Card::new(M3CardVariant::Outlined)
        .child(
            div()
                .text_size(theme.typography.title_medium.font_size)
                .child("ログとデータ保存"),
        )
        .child(ai_toggle_row(
            "文字起こしデータと AI 整形結果を保存",
            Some("ローカル保存のみ（外部送信なし）"),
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
            None,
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
