use gpui::{div, prelude::*, px, ClickEvent, Context, IntoElement, SharedString};
use ohv_m3e_theme::{
    M3Button, M3ButtonVariant, M3Card, M3CardVariant, M3Chip, M3ETheme, M3Switch,
};

use crate::shell::{AvailableModel, DesktopAppShell, DesktopCommand, FormatTextField};

const MAX_VISIBLE_MODEL_CHIPS: usize = 20;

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
        .py(px(10.0))
        .rounded(px(10.0))
        .bg(c.surface_container_highest)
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
        "エンドポイントからモデル候補を取得中...".to_string()
    } else if let Some(err) = error {
        err.to_string()
    } else if models.is_empty() {
        "接続先を設定すると /models から利用可能なモデル候補を自動取得します".to_string()
    } else if filtered.len() < models.len() {
        format!(
            "一致した候補: {} / {} 件（クリックして選択）",
            filtered.len(),
            models.len()
        )
    } else {
        format!("利用可能なモデル候補: {} 件（クリックして選択）", models.len())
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
        .border_1()
        .border_color(c.outline_variant)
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
                    M3Button::new("fmt-refresh-models", if loading { "取得中..." } else { "候補を再取得" })
                        .variant(M3ButtonVariant::Tonal)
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
                    .child(format!(
                        "他 {overflow} 件あります。上のモデル名欄にキーワードを入力すると絞り込めます。"
                    )),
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
                ("local-tier0", "内蔵ルール整形のみ（LLM なし）"),
                ("openai-compat", "OpenAI 互換 API（クラウド / ローカル LLM）"),
                ("anthropic", "Anthropic 互換 API"),
                ("chatgpt", "ChatGPT でログイン"),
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
                .flex()
                .flex_col()
                .gap(px(4.0))
                .child(
                    div()
                        .text_size(theme.typography.title_medium.font_size)
                        .child("文章の整え方（AI 整形）"),
                )
                .child(
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(c.on_surface_variant)
                        .child("文字起こし後の文章整形エンジンを選びます。ローカル LLM サーバーも外部 API も「OpenAI 互換 API」から共通で接続できます。"),
                ),
        )
        .child(provider_chips);

    match f.provider.as_str() {
        "local-tier0" => {
            format_card = format_card.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .p(px(14.0))
                    .rounded(px(12.0))
                    .bg(c.surface_container_low)
                    .border_1()
                    .border_color(c.outline_variant)
                    .child(
                        div()
                            .text_size(theme.typography.body_medium.font_size)
                            .text_color(c.on_surface)
                            .child("内蔵ルール整形（LLM を使わない超高速処理）"),
                    )
                    .child(
                        div()
                            .text_size(theme.typography.label_medium.font_size)
                            .text_color(c.on_surface_variant)
                            .child("句読点補完・フィラー除去・辞書置換をルールベースのみで実行します（約 0.1ms・完全オフライン・モデル不要）。"),
                    )
                    .child(
                        div()
                            .text_size(theme.typography.label_medium.font_size)
                            .text_color(c.on_surface_variant)
                            .child("※ ローカル LLM サーバーを使って AI 整形したい場合は、上の「OpenAI 互換 API（クラウド / ローカル LLM）」を選び、ローカルの Base URL を入力してください。"),
                    ),
            );
        }
        "openai-compat" => {
            format_card = format_card
                .child(editable_field_row(
                    "fmt-base-url",
                    "Base URL（OpenAI 互換エンドポイント）",
                    "例: https://api.example.com/v1 または http://127.0.0.1:8080/v1",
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
                    "API キー（ローカル LLM サーバー等で不要な場合は空欄）",
                    "API キーを入力（不要な場合は空欄）",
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
                    "モデル名（下の自動取得候補から選択、または直接入力して絞り込み）",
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
                                .child("Base URL 確定時に /models から候補を自動取得します（設定は自動保存）"),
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
                    "Base URL（空欄時は既定の Anthropic API）",
                    "例: https://api.anthropic.com/v1",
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
                    "モデル名（下の自動取得候補から選択、または直接入力）",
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
            let status_badge = if auth.signing_in {
                ("ブラウザでログイン待機中...", c.secondary_container, c.on_secondary_container)
            } else if auth.signed_in {
                ("ログイン済み", c.primary_container, c.on_primary_container)
            } else {
                ("未ログイン", c.surface_container_highest, c.on_surface_variant)
            };

            let account_detail = if auth.signing_in {
                "開いたブラウザで ChatGPT アカウントの認可を完了してください（完了すると自動で切り替わります）".to_string()
            } else if auth.signed_in {
                let email = if auth.email.is_empty() {
                    "ChatGPT アカウント".to_string()
                } else {
                    auth.email.clone()
                };
                if auth.plan_usage {
                    format!("{email} でログイン中です（ChatGPT プラン利用有効）")
                } else {
                    format!("{email} でログイン中です（プラン利用権限が未付与の場合は再ログインしてください）")
                }
            } else {
                "下のボタンを押すと既定のブラウザが開き、ChatGPT アカウントでログインできます（API キー不要）。".to_string()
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
                            .variant(M3ButtonVariant::Tonal)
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
                            "ブラウザで ChatGPT にログイン"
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

            let account_panel = div()
                .flex()
                .flex_col()
                .gap(px(10.0))
                .p(px(14.0))
                .rounded(px(12.0))
                .bg(c.surface_container_low)
                .border_1()
                .border_color(c.outline_variant)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(12.0))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.0))
                                .child(
                                    div()
                                        .text_size(theme.typography.body_medium.font_size)
                                        .text_color(c.on_surface)
                                        .child("ChatGPT アカウント連携"),
                                )
                                .child(
                                    div()
                                        .px(px(10.0))
                                        .py(px(3.0))
                                        .rounded(px(999.0))
                                        .bg(status_badge.1)
                                        .text_color(status_badge.2)
                                        .text_size(theme.typography.label_medium.font_size)
                                        .child(status_badge.0),
                                ),
                        )
                        .child(auth_actions),
                )
                .child(
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(c.on_surface_variant)
                        .child(account_detail),
                );

            format_card = format_card.child(account_panel);

            if auth.signed_in {
                format_card = format_card
                    .child(editable_field_row(
                        "fmt-chatgpt-model",
                        "使用モデル（下の自動取得候補から選択、または直接入力）",
                        "モデル名を選択",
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

    let fast_desc = if is_chatgpt {
        "【ChatGPT ログイン限定】応答を高速化する代わりに、ChatGPT プランの利用枠の消費が増えます。"
    } else {
        "【ChatGPT ログイン限定】この設定は「ChatGPT でログイン」選択時のみ有効です（現在の接続先では適用されません）。"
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
