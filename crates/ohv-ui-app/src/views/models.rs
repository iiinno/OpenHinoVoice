use gpui::{div, prelude::*, px, relative, ClickEvent, Context, IntoElement, SharedString};
use ohv_m3e_theme::{M3Button, M3ButtonVariant, M3Card, M3CardVariant, M3Chip, M3ETheme};

use crate::shell::{DesktopAppShell, DesktopAppState, DesktopCommand};
use crate::views::common::page_title;

pub fn render_models(
    state: &DesktopAppState,
    cx: &mut Context<DesktopAppShell>,
) -> impl IntoElement {
    let theme = M3ETheme::current(cx);
    let c = theme.colors;

    let mut root = div()
        .flex()
        .flex_col()
        .gap(px(12.0))
        .child(page_title("音声認識モデル", &theme));

    if state.models.is_empty() {
        return root.child(
            div()
                .py(px(24.0))
                .text_color(c.on_surface_variant)
                .child("利用可能な音声認識モデルがありません"),
        );
    }

    root = root.children(state.models.iter().map(|m| {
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
            chips = chips.child(M3Chip::new("推奨", true));
        }
        if m.installed {
            chips = chips.child(M3Chip::new(
                if active { "使用中" } else { "取得済み" },
                active,
            ));
        } else if let Some(pct) = m.downloading_pct {
            chips = chips.child(M3Chip::new(format!("{pct}%"), true));
        } else {
            chips = chips.child(M3Chip::new("未取得", false));
        }

        let action_btn = if m.installed {
            M3Button::new(
                SharedString::from(format!("model-select-{model_id}")),
                if active { "使用中" } else { "選択" },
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
                format!("{pct}%"),
            )
            .variant(M3ButtonVariant::Tonal)
            .disabled(true)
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

        let mut info_col = div()
            .flex()
            .flex_col()
            .flex_1()
            .min_w_0()
            .gap(px(6.0))
            .child(
                div()
                    .text_size(theme.typography.title_medium.font_size)
                    .child(m.name.clone()),
            );

        if !m.description.is_empty() {
            info_col = info_col.child(
                div()
                    .text_size(theme.typography.body_medium.font_size)
                    .text_color(c.on_surface_variant)
                    .child(m.description.clone()),
            );
        }
        info_col = info_col.child(chips);

        let mut card = M3Card::new(if active {
            M3CardVariant::Elevated
        } else {
            M3CardVariant::Outlined
        })
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(12.0))
                .child(info_col)
                .child(action_btn),
        );

        if let Some(pct) = m.downloading_pct {
            let ratio = (pct as f32 / 100.0).clamp(0.0, 1.0);
            card = card.child(
                div()
                    .w_full()
                    .h(px(6.0))
                    .rounded(px(999.0))
                    .overflow_hidden()
                    .bg(c.surface_container_highest)
                    .child(
                        div()
                            .h_full()
                            .w(relative(ratio))
                            .rounded(px(999.0))
                            .bg(c.primary),
                    ),
            );
        }

        card
    }));

    root
}
