use gpui::{div, prelude::*, px, ClickEvent, Context, IntoElement, SharedString};
use ohv_m3e_theme::{M3Button, M3ButtonVariant, M3Card, M3CardVariant, M3Chip, M3ETheme, M3Switch};

use crate::shell::{AvailableModel, DesktopAppShell, DesktopCommand, FormatTextField};
use crate::views::common::{page_title, section_header, setting_toggle_row, status_pill};

const MAX_VISIBLE_MODEL_CHIPS: usize = 20;

fn editable_field_row(
    id_prefix: &'static str,
    label: &'static str,
    field: FormatTextField,
    secret: bool,
    shell: &DesktopAppShell,
    theme: &M3ETheme,
    cx: &mut Context<DesktopAppShell>,
) -> impl IntoElement {
    let c = theme.colors;
    let show_secret = shell.show_api_key;
    let mut actions = div().flex().items_center().gap(px(4.0));

    if secret {
        let toggle_label = if show_secret { "隠す" } else { "表示" };
        actions = actions.child(
            M3Button::new(format!("{id_prefix}-toggle-vis"), toggle_label)
                .variant(M3ButtonVariant::Text)
                .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
                    this.show_api_key = !this.show_api_key;
                    let masked = !this.show_api_key;
                    this.api_key_input.update(cx, |input, cx| {
                        input.set_masked(masked, cx);
                    });
                    cx.notify();
                })),
        );
    }

    actions = actions
        .child(
            M3Button::new(format!("{id_prefix}-paste"), "貼付")
                .variant(M3ButtonVariant::Tonal)
                .on_click(cx.listener(move |this, _ev: &ClickEvent, window, cx| {
                    this.paste_into_format_field(field, window, cx);
                })),
        )
        .child(
            M3Button::new(format!("{id_prefix}-clear"), "×")
                .variant(M3ButtonVariant::Text)
                .on_click(cx.listener(move |this, _ev: &ClickEvent, window, cx| {
                    this.clear_format_field(field, window, cx);
                })),
        );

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
                .child(shell.format_input(field).clone())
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
                    .disabled(loading)
                    .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
                        this.request_format_models(cx);
                    })),
                ),
        );

    if !filtered.is_empty() {
        let overflow = filtered.len().saturating_sub(MAX_VISIBLE_MODEL_CHIPS);
        let chips = div().flex().flex_wrap().gap(px(6.0)).children(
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
                            this.model_input.update(cx, |input, cx| {
                                input.set_text_silent(id_owned.clone(), cx);
                            });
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

#[allow(clippy::too_many_arguments)]
fn append_api_provider_form(
    card: M3Card,
    url_id: &'static str,
    key_id: &'static str,
    model_id: &'static str,
    test_id: &'static str,
    shell: &DesktopAppShell,
    theme: &M3ETheme,
    cx: &mut Context<DesktopAppShell>,
) -> M3Card {
    let f = &shell.state.format;

    card.child(editable_field_row(
        url_id,
        "Base URL",
        FormatTextField::BaseUrl,
        false,
        shell,
        theme,
        cx,
    ))
    .child(editable_field_row(
        key_id,
        "API キー",
        FormatTextField::ApiKey,
        true,
        shell,
        theme,
        cx,
    ))
    .child(editable_field_row(
        model_id,
        "モデル",
        FormatTextField::Model,
        false,
        shell,
        theme,
        cx,
    ))
    .child(render_model_picker(
        &shell.state.format_models,
        shell.state.format_models_loading,
        shell.state.format_models_error.as_deref(),
        &f.model,
        theme,
        cx,
    ))
    .child(
        div().flex().justify_end().pt(px(2.0)).child(
            M3Button::new(test_id, "接続テスト")
                .variant(M3ButtonVariant::Filled)
                .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
                    this.dispatch_desktop(DesktopCommand::TestFormatConnection(
                        this.state.format.clone(),
                    ));
                    cx.notify();
                })),
        ),
    )
}

pub fn render_ai_edit(
    shell: &DesktopAppShell,
    cx: &mut Context<DesktopAppShell>,
) -> impl IntoElement {
    let theme = M3ETheme::current(cx);
    let c = theme.colors;
    let f = &shell.state.format;
    let is_chatgpt = f.provider == "chatgpt";
    let auth = &shell.state.chatgpt_auth;

    let fast_view = cx.entity();
    let save_hist_view = cx.entity();
    let edit_view = cx.entity();
    let usage_view = cx.entity();

    let provider_chips = div().flex().flex_wrap().gap(px(8.0)).children(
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
                    this.sync_format_inputs(cx);
                    this.dispatch_desktop(DesktopCommand::UpdateFormat(this.state.format.clone()));
                    this.request_format_models(cx);
                }))
        }),
    );

    let mut format_card = M3Card::new(M3CardVariant::Elevated)
        .child(section_header("文章整形", &theme))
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
            format_card = append_api_provider_form(
                format_card,
                "fmt-base-url",
                "fmt-api-key",
                "fmt-model",
                "fmt-test-conn",
                shell,
                &theme,
                cx,
            );
        }
        "anthropic" => {
            format_card = append_api_provider_form(
                format_card,
                "fmt-anth-url",
                "fmt-anth-key",
                "fmt-anth-model",
                "fmt-anth-test",
                shell,
                &theme,
                cx,
            );
        }
        "chatgpt" => {
            let (badge_text, badge_bg, badge_fg) = if auth.signing_in {
                (
                    "認証待機中",
                    c.secondary_container,
                    c.on_secondary_container,
                )
            } else if auth.signed_in {
                ("ログイン済み", c.primary_container, c.on_primary_container)
            } else {
                (
                    "未ログイン",
                    c.surface_container_highest,
                    c.on_surface_variant,
                )
            };

            let mut auth_actions = div().flex().items_center().gap(px(8.0));
            if auth.signed_in {
                auth_actions = auth_actions
                    .child(
                        M3Button::new("fmt-chatgpt-test", "接続テスト")
                            .variant(M3ButtonVariant::Filled)
                            .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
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
                    .disabled(auth.signing_in)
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
                        .child(status_pill(badge_text, badge_bg, badge_fg, &theme)),
                )
                .child(auth_actions);

            format_card = format_card.child(account_panel);

            if auth.signed_in {
                format_card = format_card
                    .child(editable_field_row(
                        "fmt-chatgpt-model",
                        "モデル",
                        FormatTextField::Model,
                        false,
                        shell,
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

    format_card = format_card.child(setting_toggle_row(
        "Fast モード（ChatGPT ログイン限定）",
        Some(if is_chatgpt {
            "応答高速化 · プラン利用枠の消費増"
        } else {
            "ChatGPT ログイン選択時のみ有効"
        }),
        M3Switch::new("fmt-fast-switch", f.fast)
            .disabled(!is_chatgpt)
            .on_toggle(move |checked, _w, cx| {
                fast_view.update(cx, |this, cx| {
                    this.state.format.fast = checked;
                    this.dispatch_desktop(DesktopCommand::UpdateFormat(this.state.format.clone()));
                    cx.notify();
                });
            }),
        !is_chatgpt,
        &theme,
    ));

    let voice_edit_card = M3Card::new(M3CardVariant::Outlined)
        .child(section_header("音声編集", &theme))
        .child(setting_toggle_row(
            "Edit モード",
            Some("選択テキストを音声指示で書き換え"),
            M3Switch::new("edit-mode-switch", f.edit_mode).on_toggle(move |checked, _w, cx| {
                edit_view.update(cx, |this, cx| {
                    this.state.format.edit_mode = checked;
                    this.dispatch_desktop(DesktopCommand::UpdateFormat(this.state.format.clone()));
                    cx.notify();
                });
            }),
            false,
            &theme,
        ));

    let logs_card = M3Card::new(M3CardVariant::Outlined)
        .child(section_header("ログとデータ保存", &theme))
        .child(setting_toggle_row(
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
        .child(setting_toggle_row(
            "動作ログを PC 内に記録",
            None,
            M3Switch::new("usage-log-switch", f.usage_log).on_toggle(move |checked, _w, cx| {
                usage_view.update(cx, |this, cx| {
                    this.state.format.usage_log = checked;
                    this.dispatch_desktop(DesktopCommand::UpdateFormat(this.state.format.clone()));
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
        .child(page_title("AI 整形・音声編集・ログ", &theme))
        .child(format_card)
        .child(voice_edit_card)
        .child(logs_card)
}

