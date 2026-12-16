use gpui::{div, prelude::*, px, App, IntoElement};
use ohv_m3e_theme::{M3Card, M3CardVariant, M3ETheme, M3LatencyBadge};

use crate::shell::DesktopAppState;

pub fn render_history(state: &DesktopAppState, cx: &App) -> impl IntoElement {
    let theme = M3ETheme::current(cx);

    let mut root = div()
        .flex()
        .flex_col()
        .gap(px(12.0))
        .child(
            div()
                .text_size(theme.typography.title_large.font_size)
                .child("音声入力履歴"),
        );

    if state.history.is_empty() {
        root = root.child(
            M3Card::new(M3CardVariant::Outlined).child(
                div()
                    .text_color(theme.colors.on_surface_variant)
                    .child("まだ入力履歴がありません。音声入力を開始するとここに即時表示されます。"),
            ),
        );
    } else {
        root = root.children(state.history.iter().map(|item| {
            M3Card::new(M3CardVariant::Elevated)
                .child(
                    div()
                        .flex()
                        .justify_between()
                        .items_center()
                        .child(
                            div()
                                .text_color(theme.colors.on_surface_variant)
                                .text_size(theme.typography.label_medium.font_size)
                                .child(format!("{} · {}", item.timestamp, item.model_id)),
                        )
                        .child(M3LatencyBadge::new("E2E", item.total_ms)),
                )
                .child(div().child(item.text.clone()))
        }));
    }

    root
}
