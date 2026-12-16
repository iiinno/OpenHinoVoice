use gpui::{div, prelude::*, px, ClickEvent, Context, IntoElement, SharedString};
use ohv_m3e_theme::{M3Button, M3ButtonVariant, M3Card, M3CardVariant, M3Chip, M3ETheme};

use crate::shell::{DesktopAppShell, DesktopAppState, DesktopCommand};

pub fn render_models(
    state: &DesktopAppState,
    cx: &mut Context<DesktopAppShell>,
) -> impl IntoElement {
    let theme = M3ETheme::current(cx);
    let c = theme.colors;

    div()
        .flex()
        .flex_col()
        .gap(px(12.0))
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .child(
                    div()
                        .text_size(theme.typography.title_large.font_size)
                        .child("音声認識モデル"),
                )
                .child(
                    div()
                        .text_size(theme.typography.body_medium.font_size)
                        .text_color(c.on_surface_variant)
                        .child("ダウンロードしたモデルはお使いのPC内で動作します"),
                ),
        )
        .children(state.models.iter().map(|m| {
            let model_id = m.id.clone();
            let select_id = model_id.clone();
            let download_id = model_id.clone();
            let active = model_id == state.active_model_id;

            let mut chips = div()
                .flex()
                .flex_wrap()
                .gap(px(6.0))
                .child(M3Chip::new(m.engine_kind.clone(), false))
                .child(M3Chip::new(m.size_label.clone(), false));

            if m.recommended {
                chips = chips.child(M3Chip::new("おすすめ", true));
            }
            if m.installed {
                chips = chips.child(M3Chip::new(
                    if active { "使用中" } else { "取得済み" },
                    active,
                ));
            } else if let Some(pct) = m.downloading_pct {
                chips = chips.child(M3Chip::new(format!("ダウンロード中 {pct}%"), true));
            } else {
                chips = chips.child(M3Chip::new("未取得", false));
            }

            let action_btn = if m.installed {
                M3Button::new(
                    SharedString::from(format!("model-select-{model_id}")),
                    if active { "使用中" } else { "このモデルを使う" },
                )
                .variant(if active {
                    M3ButtonVariant::Tonal
                } else {
                    M3ButtonVariant::Filled
                })
                .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                    this.dispatch_desktop(DesktopCommand::SelectModel(select_id.clone()));
                    cx.notify();
                }))
            } else if let Some(pct) = m.downloading_pct {
                M3Button::new(
                    SharedString::from(format!("model-dl-busy-{model_id}")),
                    format!("取得中 {pct}%"),
                )
                .variant(M3ButtonVariant::Tonal)
            } else {
                M3Button::new(
                    SharedString::from(format!("model-dl-{model_id}")),
                    "ダウンロード",
                )
                .variant(M3ButtonVariant::Filled)
                .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                    this.dispatch_desktop(DesktopCommand::DownloadModel(download_id.clone()));
                    cx.notify();
                }))
            };

            let mut card = M3Card::new(if active {
                M3CardVariant::Filled
            } else {
                M3CardVariant::Outlined
            })
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(12.0))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .text_size(theme.typography.title_medium.font_size)
                                    .child(m.name.clone()),
                            )
                            .child(
                                div()
                                    .text_size(theme.typography.body_medium.font_size)
                                    .text_color(c.on_surface_variant)
                                    .child(m.description.clone()),
                            )
                            .child(chips),
                    )
                    .child(action_btn),
            );

            if let Some(pct) = m.downloading_pct {
                let ratio = (pct as f32 / 100.0).clamp(0.0, 1.0);
                card = card.child(
                    div()
                        .w_full()
                        .h(px(6.0))
                        .rounded(px(999.0))
                        .bg(c.surface_container_highest)
                        .child(
                            div()
                                .h_full()
                                .w(px(ratio * 420.0))
                                .rounded(px(999.0))
                                .bg(c.primary),
                        ),
                );
            }

            card
        }))
}
