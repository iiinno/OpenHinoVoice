use gpui::{div, prelude::*, px, ClickEvent, ClipboardItem, Context, IntoElement, SharedString};
use ohv_m3e_theme::{
    M3Button, M3ButtonVariant, M3Card, M3CardVariant, M3Chip, M3ETheme, M3LatencyBadge,
};

use crate::shell::{DesktopAppShell, DesktopCommand, HistoryFilter};
use crate::views::common::page_title;

pub fn render_history(
    shell: &DesktopAppShell,
    cx: &mut Context<DesktopAppShell>,
) -> impl IntoElement {
    let theme = M3ETheme::current(cx);
    let filter = shell.history_filter;

    let mut filter_bar = div()
        .flex()
        .items_center()
        .gap(px(8.0))
        .child(
            M3Chip::new("すべて", filter == HistoryFilter::All)
                .id("history-filter-all")
                .on_click(cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                    if this.history_filter != HistoryFilter::All {
                        this.history_filter = HistoryFilter::All;
                        cx.notify();
                    }
                })),
        )
        .child(
            M3Chip::new("< 50ms", filter == HistoryFilter::FastUnder50Ms)
                .id("history-filter-fast")
                .on_click(cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                    if this.history_filter != HistoryFilter::FastUnder50Ms {
                        this.history_filter = HistoryFilter::FastUnder50Ms;
                        cx.notify();
                    }
                })),
        );

    if !shell.state.history.is_empty() {
        filter_bar = filter_bar.child(
            M3Button::new("history-clear-all", "クリア")
                .variant(M3ButtonVariant::Text)
                .on_click(cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                    this.dispatch_desktop(DesktopCommand::ClearHistory);
                    this.last_copied_index = None;
                    cx.notify();
                })),
        );
    }

    let mut root = div().flex().flex_col().gap(px(12.0)).child(
        div()
            .flex()
            .items_center()
            .justify_between()
            .child(page_title("履歴", &theme))
            .child(filter_bar),
    );

    if shell.state.history.is_empty() {
        root = root.child(
            div()
                .py(px(24.0))
                .text_color(theme.colors.on_surface_variant)
                .child("履歴はまだありません"),
        );
    } else {
        let filtered: Vec<(usize, _)> = shell
            .state
            .history
            .iter()
            .enumerate()
            .filter(|(_, item)| match filter {
                HistoryFilter::All => true,
                HistoryFilter::FastUnder50Ms => item.total_ms < 50.0,
            })
            .collect();

        if filtered.is_empty() {
            root = root.child(
                div()
                    .py(px(24.0))
                    .text_color(theme.colors.on_surface_variant)
                    .child("該当する履歴がありません"),
            );
        } else {
            root = root.children(filtered.into_iter().map(|(idx, item)| {
                let text_to_copy = item.text.clone();
                let is_copied = shell.last_copied_index == Some(idx);

                M3Card::new(M3CardVariant::Outlined)
                    .child(
                        div()
                            .flex()
                            .justify_between()
                            .items_center()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .text_color(theme.colors.on_surface_variant)
                                    .text_size(theme.typography.label_medium.font_size)
                                    .child(format!("{} · {}", item.timestamp, item.model_id)),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(8.0))
                                    .child(M3LatencyBadge::new("合計", item.total_ms))
                                    .child(
                                        M3Button::new(
                                            SharedString::from(format!("history-copy-{idx}")),
                                            if is_copied {
                                                "コピー済"
                                            } else {
                                                "コピー"
                                            },
                                        )
                                        .variant(M3ButtonVariant::Tonal)
                                        .on_click(
                                            cx.listener(
                                                move |this, _ev: &ClickEvent, _window, cx| {
                                                    cx.write_to_clipboard(
                                                        ClipboardItem::new_string(
                                                            text_to_copy.clone(),
                                                        ),
                                                    );
                                                    this.dispatch_desktop(
                                                        DesktopCommand::CopyText(
                                                            text_to_copy.clone(),
                                                        ),
                                                    );
                                                    this.last_copied_index = Some(idx);
                                                    cx.notify();
                                                },
                                            ),
                                        ),
                                    ),
                            ),
                    )
                    .child(div().child(item.text.clone()))
            }));
        }
    }

    root
}
