use gpui::{div, prelude::*, px, App, IntoElement};
use ohv_m3e_theme::{M3Card, M3CardVariant, M3Chip, M3ETheme};
use ohv_speech_ffi::V1_MODEL_CATALOG;

use crate::shell::DesktopAppState;

pub fn render_models(state: &DesktopAppState, cx: &App) -> impl IntoElement {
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
            let active = m.id == state.active_model_id;
            M3Card::new(if active {
                M3CardVariant::Filled
            } else {
                M3CardVariant::Outlined
            })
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
                    .child(
                        div()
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
                            )),
                    ),
            )
        }))
}
