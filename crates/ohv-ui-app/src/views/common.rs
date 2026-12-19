//! Shared view layout primitives for `ohv-ui-app` settings and status screens.

use gpui::{div, prelude::*, px, ClickEvent, Context, Hsla, IntoElement, SharedString};
use ohv_m3e_theme::{M3Chip, M3ETheme};

use crate::shell::DesktopAppShell;

pub fn page_title(title: impl Into<SharedString>, theme: &M3ETheme) -> impl IntoElement {
    div()
        .text_size(theme.typography.title_large.font_size)
        .text_color(theme.colors.on_surface)
        .child(title.into())
}

pub fn section_header(title: impl Into<SharedString>, theme: &M3ETheme) -> impl IntoElement {
    div()
        .text_size(theme.typography.title_medium.font_size)
        .text_color(theme.colors.on_surface)
        .child(title.into())
}

pub fn status_pill(
    label: impl Into<SharedString>,
    bg: Hsla,
    fg: Hsla,
    theme: &M3ETheme,
) -> impl IntoElement {
    div()
        .px(px(10.0))
        .py(px(3.0))
        .rounded(px(999.0))
        .bg(bg)
        .text_color(fg)
        .text_size(theme.typography.label_medium.font_size)
        .child(label.into())
}

pub fn setting_toggle_row(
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

    let mut left = div()
        .flex()
        .flex_col()
        .flex_1()
        .min_w_0()
        .gap(px(2.0))
        .child(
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

pub fn setting_chip_row<T>(
    title: &'static str,
    id_prefix: &'static str,
    options: impl IntoIterator<Item = (SharedString, T, bool)>,
    on_select: impl Fn(T, &mut DesktopAppShell, &mut Context<DesktopAppShell>) + Clone + 'static,
    theme: &M3ETheme,
    cx: &mut Context<DesktopAppShell>,
) -> impl IntoElement
where
    T: Clone + 'static,
{
    let chips =
        div()
            .flex()
            .flex_wrap()
            .gap(px(8.0))
            .children(
                options
                    .into_iter()
                    .enumerate()
                    .map(|(idx, (label, val, selected))| {
                        let on_select = on_select.clone();
                        M3Chip::new(label, selected)
                            .id(SharedString::from(format!("{id_prefix}-{idx}")))
                            .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                                on_select(val.clone(), this, cx);
                            }))
                    }),
            );

    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(12.0))
        .pt(px(4.0))
        .child(
            div()
                .text_size(theme.typography.body_medium.font_size)
                .text_color(theme.colors.on_surface)
                .child(title),
        )
        .child(chips)
}
