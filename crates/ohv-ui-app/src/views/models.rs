use gpui::{div, prelude::*, px, ClickEvent, Context, IntoElement, SharedString};
use ohv_m3e_theme::{M3Card, M3CardVariant, M3Chip, M3ETheme};
use ohv_speech_ffi::V1_MODEL_CATALOG;

use crate::shell::{DesktopAppShell, DesktopAppState};

pub fn render_models(
    state: &DesktopAppState,
    cx: &mut Context<DesktopAppShell>,
) -> impl IntoElement {
    let theme = M3ETheme::current(cx);

    div()
        .flex()
        .flex_col()
        .gap(px(12.0))
        .child(
            div()
                .text_size(theme.typography.title_large.font_size)
                .child("モデルハブ（Haas-ja-v1.0-Ternary & speech.cpp v0.18.1）"),
        )
        .children(V1_MODEL_CATALOG.iter().map(|m| {
            let model_id: &'static str = m.id;
            let active = model_id == state.active_model_id;
            let mut chips = div()
                .flex()
                .gap(px(6.0))
                .child(M3Chip::new(format!("{:.1} MiB", m.disk_mib), active))
                .child(M3Chip::new(
                    if m.supports_keywords {
                        "辞書ヒント対応"
                    } else {
                        "超高速ネイティブ"
                    },
                    m.recommended_default,
                ));
            if active {
                chips = chips.child(M3Chip::new("使用中", true));
            }

            M3Card::new(if active {
                M3CardVariant::Filled
            } else {
                M3CardVariant::Outlined
            })
            .id(SharedString::from(format!("model-card-{model_id}")))
            .on_click(cx.listener(move |this, _ev: &ClickEvent, _window, cx| {
                if this.state.active_model_id != model_id {
                    this.state.active_model_id = model_id.to_string();
                    cx.notify();
                }
            }))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(theme.typography.title_medium.font_size)
                            .child(m.display_name),
                    )
                    .child(chips),
            )
        }))
}
