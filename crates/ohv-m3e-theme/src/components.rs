//! Reusable Material 3 Expressive GPUI `RenderOnce` UI components.

use std::rc::Rc;

use gpui::{
    div, prelude::*, px, AnyElement, App, ClickEvent, ElementId, IntoElement, SharedString, Window,
};

use crate::tokens::{M3EColorScheme, M3EElevation, M3ETheme};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum M3ButtonVariant {
    Filled,
    Tonal,
    Outlined,
    Text,
    ExpressiveFab { active_morph: bool },
}

#[derive(IntoElement)]
pub struct M3Button {
    id: ElementId,
    label: SharedString,
    variant: M3ButtonVariant,
    on_click: Option<Box<dyn Fn(&ClickEvent, &mut Window, &mut App) + 'static>>,
}

impl M3Button {
    pub fn new(id: impl Into<ElementId>, label: impl Into<SharedString>) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            variant: M3ButtonVariant::Filled,
            on_click: None,
        }
    }

    pub fn variant(mut self, variant: M3ButtonVariant) -> Self {
        self.variant = variant;
        self
    }

    pub fn on_click(
        mut self,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_click = Some(Box::new(handler));
        self
    }
}

impl RenderOnce for M3Button {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let theme = M3ETheme::current(cx);
        let c = theme.colors;
        let (bg, fg, border, radius) = match self.variant {
            M3ButtonVariant::Filled => (c.primary, c.on_primary, None, theme.shapes.full),
            M3ButtonVariant::Tonal => (
                c.secondary_container,
                c.on_secondary_container,
                None,
                theme.shapes.full,
            ),
            M3ButtonVariant::Outlined => (
                c.surface,
                c.primary,
                Some(c.outline),
                theme.shapes.full,
            ),
            M3ButtonVariant::Text => (c.surface.opacity(0.0), c.primary, None, theme.shapes.full),
            M3ButtonVariant::ExpressiveFab { active_morph } => (
                if active_morph { c.tertiary } else { c.primary_container },
                if active_morph { c.on_tertiary } else { c.on_primary_container },
                None,
                if active_morph { theme.shapes.full } else { theme.shapes.large },
            ),
        };

        let hover_bg = M3EColorScheme::hover_layer(bg, fg);

        let mut el = div()
            .id(self.id)
            .flex()
            .items_center()
            .justify_center()
            .px(px(20.0))
            .py(px(10.0))
            .bg(bg)
            .hover(move |s| s.bg(hover_bg))
            .text_color(fg)
            .rounded(radius)
            .text_size(theme.typography.label_large.font_size)
            .cursor_pointer()
            .child(self.label);

        if let Some(b) = border {
            el = el.border_1().border_color(b);
        }
        if let Some(handler) = self.on_click {
            el = el.on_click(move |ev, w, cx| handler(ev, w, cx));
        }
        el
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum M3CardVariant {
    Elevated,
    Filled,
    Outlined,
}

#[derive(IntoElement)]
pub struct M3Card {
    id: Option<ElementId>,
    variant: M3CardVariant,
    children: Vec<AnyElement>,
    on_click: Option<Box<dyn Fn(&ClickEvent, &mut Window, &mut App) + 'static>>,
}

impl M3Card {
    pub fn new(variant: M3CardVariant) -> Self {
        Self {
            id: None,
            variant,
            children: Vec::new(),
            on_click: None,
        }
    }

    pub fn id(mut self, id: impl Into<ElementId>) -> Self {
        self.id = Some(id.into());
        self
    }

    pub fn child(mut self, child: impl IntoElement) -> Self {
        self.children.push(child.into_any_element());
        self
    }

    pub fn on_click(
        mut self,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_click = Some(Box::new(handler));
        self
    }
}

impl RenderOnce for M3Card {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let theme = M3ETheme::current(cx);
        let c = theme.colors;
        let hover_bg = match self.variant {
            M3CardVariant::Elevated => {
                M3EColorScheme::hover_layer(c.surface_container_low, c.on_surface)
            }
            M3CardVariant::Filled => {
                M3EColorScheme::hover_layer(c.surface_container_highest, c.on_surface)
            }
            M3CardVariant::Outlined => M3EColorScheme::hover_layer(c.surface, c.on_surface),
        };

        let mut el = div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .p(px(18.0))
            .rounded(theme.shapes.large);

        el = match self.variant {
            M3CardVariant::Elevated => el
                .bg(c.surface_container_low)
                .shadow(M3EElevation::Level1.shadows(theme.is_dark())),
            M3CardVariant::Filled => el.bg(c.surface_container_highest),
            M3CardVariant::Outlined => el
                .bg(c.surface)
                .border_1()
                .border_color(c.outline_variant),
        };

        let el = el.children(self.children);

        if let Some(id) = self.id {
            let mut interactive = el.id(id);
            if let Some(handler) = self.on_click {
                interactive = interactive
                    .cursor_pointer()
                    .hover(move |s| s.bg(hover_bg))
                    .on_click(move |ev, w, cx| handler(ev, w, cx));
            }
            interactive.into_any_element()
        } else {
            el.into_any_element()
        }
    }
}

#[derive(IntoElement)]
pub struct M3Switch {
    id: ElementId,
    checked: bool,
    on_toggle: Option<Box<dyn Fn(bool, &mut Window, &mut App) + 'static>>,
}

impl M3Switch {
    pub fn new(id: impl Into<ElementId>, checked: bool) -> Self {
        Self {
            id: id.into(),
            checked,
            on_toggle: None,
        }
    }

    pub fn on_toggle(mut self, f: impl Fn(bool, &mut Window, &mut App) + 'static) -> Self {
        self.on_toggle = Some(Box::new(f));
        self
    }
}

impl RenderOnce for M3Switch {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let theme = M3ETheme::current(cx);
        let c = theme.colors;
        let checked = self.checked;
        let thumb_size = if checked { px(24.0) } else { px(16.0) };

        let mut track = div()
            .id(self.id)
            .flex()
            .items_center()
            .w(px(52.0))
            .h(px(32.0))
            .px(px(4.0))
            .rounded(theme.shapes.full)
            .cursor_pointer()
            .bg(if checked { c.primary } else { c.surface_container_highest })
            .border_1()
            .border_color(if checked { c.primary } else { c.outline });

        track = if checked { track.justify_end() } else { track.justify_start() };
        track = track.child(
            div()
                .w(thumb_size)
                .h(thumb_size)
                .rounded(theme.shapes.full)
                .bg(if checked { c.on_primary } else { c.outline }),
        );

        if let Some(f) = self.on_toggle {
            track = track.on_click(move |_, w, cx| f(!checked, w, cx));
        }
        track
    }
}

#[derive(IntoElement)]
pub struct M3Slider {
    label: SharedString,
    value: f32,
    min: f32,
    max: f32,
    unit: SharedString,
}

impl M3Slider {
    pub fn new(
        label: impl Into<SharedString>,
        value: f32,
        min: f32,
        max: f32,
        unit: impl Into<SharedString>,
    ) -> Self {
        Self {
            label: label.into(),
            value,
            min,
            max,
            unit: unit.into(),
        }
    }
}

impl RenderOnce for M3Slider {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let theme = M3ETheme::current(cx);
        let c = theme.colors;
        let ratio = ((self.value - self.min) / (self.max - self.min).max(1e-5)).clamp(0.0, 1.0);
        let track_w = 240.0;
        let active_w = (track_w * ratio).max(4.0);

        div()
            .flex()
            .flex_col()
            .gap(px(6.0))
            .child(
                div()
                    .flex()
                    .justify_between()
                    .child(div().text_color(c.on_surface).child(self.label))
                    .child(
                        div()
                            .text_color(c.primary)
                            .text_size(theme.typography.mono_metric.font_size)
                            .child(format!("{:.1}{}", self.value, self.unit)),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .w(px(track_w))
                    .h(px(16.0))
                    .rounded(theme.shapes.full)
                    .bg(c.surface_container_highest)
                    .child(
                        div()
                            .w(px(active_w))
                            .h(px(16.0))
                            .rounded(theme.shapes.full)
                            .bg(c.primary),
                    ),
            )
    }
}

#[derive(IntoElement)]
pub struct M3SegmentedButton {
    options: Vec<SharedString>,
    selected: usize,
}

impl M3SegmentedButton {
    pub fn new(options: Vec<SharedString>, selected: usize) -> Self {
        Self { options, selected }
    }
}

impl RenderOnce for M3SegmentedButton {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let theme = M3ETheme::current(cx);
        let c = theme.colors;
        div()
            .flex()
            .gap(px(2.0))
            .p(px(2.0))
            .rounded(theme.shapes.full)
            .bg(c.surface_container_high)
            .children(self.options.into_iter().enumerate().map(|(i, label)| {
                let is_sel = i == self.selected;
                div()
                    .px(px(14.0))
                    .py(px(6.0))
                    .rounded(theme.shapes.full)
                    .bg(if is_sel { c.secondary_container } else { c.surface.opacity(0.0) })
                    .text_color(if is_sel { c.on_secondary_container } else { c.on_surface_variant })
                    .child(label)
            }))
    }
}

#[derive(IntoElement)]
pub struct M3Chip {
    id: Option<ElementId>,
    label: SharedString,
    selected: bool,
    on_click: Option<Box<dyn Fn(&ClickEvent, &mut Window, &mut App) + 'static>>,
}

impl M3Chip {
    pub fn new(label: impl Into<SharedString>, selected: bool) -> Self {
        Self {
            id: None,
            label: label.into(),
            selected,
            on_click: None,
        }
    }

    pub fn id(mut self, id: impl Into<ElementId>) -> Self {
        self.id = Some(id.into());
        self
    }

    pub fn on_click(
        mut self,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_click = Some(Box::new(handler));
        self
    }
}

impl RenderOnce for M3Chip {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let theme = M3ETheme::current(cx);
        let c = theme.colors;
        let bg = if self.selected {
            c.secondary_container
        } else {
            c.surface_container_low
        };
        let fg = if self.selected {
            c.on_secondary_container
        } else {
            c.on_surface_variant
        };
        let hover_bg = M3EColorScheme::hover_layer(bg, fg);

        let el = div()
            .px(px(12.0))
            .py(px(6.0))
            .rounded(theme.shapes.small)
            .bg(bg)
            .text_color(fg)
            .border_1()
            .border_color(if self.selected {
                c.secondary_container
            } else {
                c.outline_variant
            })
            .text_size(theme.typography.label_medium.font_size)
            .child(self.label);

        if let Some(id) = self.id {
            let mut interactive = el.id(id);
            if let Some(handler) = self.on_click {
                interactive = interactive
                    .cursor_pointer()
                    .hover(move |s| s.bg(hover_bg))
                    .on_click(move |ev, w, cx| handler(ev, w, cx));
            }
            interactive.into_any_element()
        } else {
            el.into_any_element()
        }
    }
}

#[derive(IntoElement)]
pub struct M3LatencyBadge {
    label: SharedString,
    latency_ms: f32,
}

impl M3LatencyBadge {
    pub fn new(label: impl Into<SharedString>, latency_ms: f32) -> Self {
        Self {
            label: label.into(),
            latency_ms,
        }
    }
}

impl RenderOnce for M3LatencyBadge {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let theme = M3ETheme::current(cx);
        let c = theme.colors;
        let (bg, fg) = if self.latency_ms < 30.0 {
            (c.primary_container, c.on_primary_container)
        } else if self.latency_ms <= 75.0 {
            (c.tertiary_container, c.on_tertiary_container)
        } else {
            (c.error_container, c.on_error_container)
        };
        div()
            .flex()
            .items_center()
            .gap(px(6.0))
            .px(px(10.0))
            .py(px(4.0))
            .rounded(theme.shapes.small)
            .bg(bg)
            .text_color(fg)
            .text_size(theme.typography.mono_metric.font_size)
            .child(format!("{} {:.1}ms", self.label, self.latency_ms))
    }
}

#[derive(Debug, Clone)]
pub struct M3RailDestination {
    pub id: SharedString,
    pub label: SharedString,
    pub badge: Option<SharedString>,
}

#[derive(IntoElement)]
pub struct M3NavigationRail {
    destinations: Vec<M3RailDestination>,
    selected_index: usize,
    on_select: Option<Rc<dyn Fn(usize, &mut Window, &mut App) + 'static>>,
}

impl M3NavigationRail {
    pub fn new(destinations: Vec<M3RailDestination>, selected_index: usize) -> Self {
        Self {
            destinations,
            selected_index,
            on_select: None,
        }
    }

    pub fn on_select(
        mut self,
        handler: impl Fn(usize, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_select = Some(Rc::new(handler));
        self
    }
}

impl RenderOnce for M3NavigationRail {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let theme = M3ETheme::current(cx);
        let c = theme.colors;
        let on_select = self.on_select;

        div()
            .flex()
            .flex_col()
            .items_center()
            .gap(px(12.0))
            .w(px(84.0))
            .py(px(16.0))
            .bg(c.surface_container_low)
            .border_r_1()
            .border_color(c.outline_variant)
            .children(self.destinations.into_iter().enumerate().map(|(i, d)| {
                let active = i == self.selected_index;
                let pill_bg = if active {
                    c.secondary_container
                } else {
                    c.surface.opacity(0.0)
                };
                let pill_fg = if active {
                    c.on_secondary_container
                } else {
                    c.on_surface_variant
                };
                let hover_bg = if active {
                    M3EColorScheme::hover_layer(c.secondary_container, c.on_secondary_container)
                } else {
                    M3EColorScheme::hover_layer(c.surface_container_low, c.on_surface)
                };

                let mut item = div()
                    .id(d.id)
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(px(4.0))
                    .cursor_pointer()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_center()
                            .w(px(56.0))
                            .h(px(32.0))
                            .rounded(theme.shapes.full)
                            .bg(pill_bg)
                            .hover(move |s| s.bg(hover_bg))
                            .text_color(pill_fg)
                            .text_size(theme.typography.label_medium.font_size)
                            .child(d.badge.unwrap_or_else(|| "•".into())),
                    )
                    .child(
                        div()
                            .text_size(theme.typography.label_medium.font_size)
                            .text_color(if active {
                                c.on_surface
                            } else {
                                c.on_surface_variant
                            })
                            .child(d.label),
                    );

                if let Some(ref handler) = on_select {
                    let handler = Rc::clone(handler);
                    item = item.on_click(move |_, w, cx| handler(i, w, cx));
                }

                item
            }))
    }
}
