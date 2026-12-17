//! Reusable Material 3 Expressive GPUI `RenderOnce` UI components.

use std::cell::Cell;
use std::rc::Rc;

use gpui::{
    canvas, div, prelude::*, px, AnyElement, App, Bounds, ClickEvent, ElementId, IntoElement,
    MouseButton, MouseDownEvent, MouseMoveEvent, Pixels, SharedString, Window,
};

use crate::icons::{IconKind, M3Icon};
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
    icon: Option<IconKind>,
    variant: M3ButtonVariant,
    disabled: bool,
    on_click: Option<Box<dyn Fn(&ClickEvent, &mut Window, &mut App) + 'static>>,
}

impl M3Button {
    pub fn new(id: impl Into<ElementId>, label: impl Into<SharedString>) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            icon: None,
            variant: M3ButtonVariant::Filled,
            disabled: false,
            on_click: None,
        }
    }

    pub fn icon(mut self, icon: IconKind) -> Self {
        self.icon = Some(icon);
        self
    }

    pub fn variant(mut self, variant: M3ButtonVariant) -> Self {
        self.variant = variant;
        self
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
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
        let (bg, fg, border, radius, pressed_radius, py_val, px_val) = match self.variant {
            M3ButtonVariant::Filled => (
                c.primary,
                c.on_primary,
                None,
                theme.shapes.full,
                theme.shapes.medium,
                10.0,
                20.0,
            ),
            M3ButtonVariant::Tonal => (
                c.secondary_container,
                c.on_secondary_container,
                None,
                theme.shapes.full,
                theme.shapes.medium,
                10.0,
                18.0,
            ),
            M3ButtonVariant::Outlined => (
                c.surface,
                c.primary,
                Some(c.outline),
                theme.shapes.full,
                theme.shapes.medium,
                9.0,
                18.0,
            ),
            M3ButtonVariant::Text => (
                c.surface.opacity(0.0),
                c.primary,
                None,
                theme.shapes.full,
                theme.shapes.small,
                8.0,
                14.0,
            ),
            M3ButtonVariant::ExpressiveFab { active_morph } => (
                if active_morph {
                    c.tertiary
                } else {
                    c.primary
                },
                if active_morph {
                    c.on_tertiary
                } else {
                    c.on_primary
                },
                None,
                if active_morph {
                    theme.shapes.full
                } else {
                    theme.shapes.large
                },
                theme.shapes.medium,
                13.0,
                22.0,
            ),
        };

        let hover_bg = M3EColorScheme::hover_layer(bg, fg);
        let pressed_bg = M3EColorScheme::pressed_layer(bg, fg);
        let hover_shadows = M3EElevation::Level2.shadows(theme.is_dark());

        let mut el = div()
            .id(self.id)
            .flex()
            .items_center()
            .justify_center()
            .gap(px(8.0))
            .px(px(px_val))
            .py(px(py_val))
            .bg(bg)
            .text_color(fg)
            .rounded(radius)
            .text_size(theme.typography.label_large.font_size);

        if self.disabled {
            el = el.opacity(0.38);
        } else {
            el = el
                .cursor_pointer()
                // M3E tactile hover + shape-morphing press state (no margin shift)
                .hover(move |s| s.bg(hover_bg).shadow(hover_shadows.clone()))
                .active(move |s| s.bg(pressed_bg).rounded(pressed_radius));
        }

        if matches!(self.variant, M3ButtonVariant::ExpressiveFab { .. }) && !self.disabled {
            el = el.shadow(M3EElevation::Level1.shadows(theme.is_dark()));
        }
        if let Some(b) = border {
            el = el.border_1().border_color(b);
        }
        if let Some(icon) = self.icon {
            el = el.child(M3Icon::new(icon, fg).size(19.0));
        }
        el = el.child(self.label);

        if !self.disabled {
            if let Some(handler) = self.on_click {
                el = el.on_click(move |ev, w, cx| handler(ev, w, cx));
            }
        }
        el
    }
}

/// Circular Material 3 Expressive Icon Button (40x40dp) with squircle press morphing.
#[derive(IntoElement)]
pub struct M3IconButton {
    id: ElementId,
    icon: IconKind,
    active: bool,
    disabled: bool,
    on_click: Option<Box<dyn Fn(&ClickEvent, &mut Window, &mut App) + 'static>>,
}

impl M3IconButton {
    pub fn new(id: impl Into<ElementId>, icon: IconKind) -> Self {
        Self {
            id: id.into(),
            icon,
            active: false,
            disabled: false,
            on_click: None,
        }
    }

    pub fn active(mut self, active: bool) -> Self {
        self.active = active;
        self
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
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

impl RenderOnce for M3IconButton {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let theme = M3ETheme::current(cx);
        let c = theme.colors;
        let (bg, fg, border_col) = if self.active {
            (c.primary_container, c.on_primary_container, c.primary)
        } else {
            (
                c.surface_container_high,
                c.on_surface_variant,
                c.outline_variant,
            )
        };
        let hover_bg = M3EColorScheme::hover_layer(bg, fg);
        let pressed_bg = M3EColorScheme::pressed_layer(bg, fg);

        let mut el = div()
            .id(self.id)
            .flex()
            .items_center()
            .justify_center()
            .w(px(40.0))
            .h(px(40.0))
            .rounded(if self.active {
                theme.shapes.medium
            } else {
                theme.shapes.full
            })
            .bg(bg)
            .border_1()
            .border_color(border_col)
            .child(M3Icon::new(self.icon, fg).size(22.0));

        if self.disabled {
            el = el.opacity(0.38);
        } else {
            el = el
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg))
                .active(move |s| s.bg(pressed_bg).rounded(theme.shapes.medium));
            if let Some(handler) = self.on_click {
                el = el.on_click(move |ev, w, cx| handler(ev, w, cx));
            }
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
    disabled: bool,
    on_toggle: Option<Box<dyn Fn(bool, &mut Window, &mut App) + 'static>>,
}

impl M3Switch {
    pub fn new(id: impl Into<ElementId>, checked: bool) -> Self {
        Self {
            id: id.into(),
            checked,
            disabled: false,
            on_toggle: None,
        }
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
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
        let track_bg = if checked {
            c.primary
        } else {
            c.surface_container_highest
        };
        let track_hover = M3EColorScheme::hover_layer(
            track_bg,
            if checked { c.on_primary } else { c.on_surface },
        );
        let track_pressed = M3EColorScheme::pressed_layer(
            track_bg,
            if checked { c.on_primary } else { c.on_surface },
        );

        let mut track = div()
            .id(self.id)
            .flex()
            .items_center()
            .w(px(52.0))
            .h(px(32.0))
            .px(px(4.0))
            .rounded(theme.shapes.full)
            .bg(track_bg)
            .border_1()
            .border_color(if checked { c.primary } else { c.outline });

        track = if checked {
            track.justify_end()
        } else {
            track.justify_start()
        };
        let mut thumb = div()
            .flex()
            .items_center()
            .justify_center()
            .w(thumb_size)
            .h(thumb_size)
            .rounded(theme.shapes.full)
            .bg(if checked { c.on_primary } else { c.outline });
        if checked {
            thumb = thumb.child(
                div()
                    .w(px(7.0))
                    .h(px(7.0))
                    .rounded(px(999.0))
                    .bg(c.primary),
            );
        }
        track = track.child(thumb);

        if self.disabled {
            track = track.opacity(0.38);
        } else {
            track = track
                .cursor_pointer()
                .hover(move |s| s.bg(track_hover))
                .active(move |s| s.bg(track_pressed).rounded(theme.shapes.large));
            if let Some(f) = self.on_toggle {
                track = track.on_click(move |_, w, cx| f(!checked, w, cx));
            }
        }
        track
    }
}

#[derive(IntoElement)]
pub struct M3Slider {
    id: Option<ElementId>,
    label: SharedString,
    value: f32,
    min: f32,
    max: f32,
    unit: SharedString,
    step: Option<f32>,
    integer: bool,
    on_change: Option<Rc<dyn Fn(f32, &mut Window, &mut App) + 'static>>,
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
            id: None,
            label: label.into(),
            value,
            min,
            max,
            unit: unit.into(),
            step: None,
            integer: false,
            on_change: None,
        }
    }

    pub fn id(mut self, id: impl Into<ElementId>) -> Self {
        self.id = Some(id.into());
        self
    }

    pub fn step(mut self, step: f32) -> Self {
        if step > 0.0 {
            self.step = Some(step);
        }
        self
    }

    pub fn integer(mut self, integer: bool) -> Self {
        self.integer = integer;
        self
    }

    pub fn on_change(
        mut self,
        handler: impl Fn(f32, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_change = Some(Rc::new(handler));
        self
    }
}

impl RenderOnce for M3Slider {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let theme = M3ETheme::current(cx);
        let c = theme.colors;
        let min = self.min;
        let max = self.max;
        let step = self.step;
        let span = (max - min).max(1e-5);
        let ratio = ((self.value - min) / span).clamp(0.0, 1.0);
        let track_w = 248.0_f32;
        let thumb_d = 20.0_f32;
        let active_w = (track_w * ratio).clamp(0.0, track_w);
        let thumb_left = (active_w - thumb_d * 0.5).clamp(0.0, track_w - thumb_d);

        let value_text = if self.integer {
            format!("{:.0}{}", self.value.round(), self.unit)
        } else {
            format!("{:.1}{}", self.value, self.unit)
        };

        let track_bounds: Rc<Cell<Bounds<Pixels>>> = Rc::new(Cell::new(Bounds::default()));
        let tb_paint = Rc::clone(&track_bounds);

        let compute_value = move |x: Pixels, bounds: Bounds<Pixels>| -> Option<f32> {
            let w: f32 = bounds.size.width.into();
            if w <= 1.0 {
                return None;
            }
            let rel_x: f32 = (x - bounds.origin.x).into();
            let r = (rel_x / w).clamp(0.0, 1.0);
            let mut v = min + span * r;
            if let Some(st) = step {
                v = ((v - min) / st).round() * st + min;
            }
            Some(v.clamp(min, max))
        };

        let track_id = self
            .id
            .unwrap_or_else(|| ElementId::Name(SharedString::from(format!("slider-{}", self.label))));

        let mut track_area = div()
            .id(track_id)
            .relative()
            .flex()
            .items_center()
            .w(px(track_w))
            .h(px(28.0))
            .cursor_pointer()
            .child(
                div()
                    .w(px(track_w))
                    .h(px(10.0))
                    .rounded(theme.shapes.full)
                    .bg(c.surface_container_highest)
                    .child(
                        div()
                            .w(px(active_w.max(4.0)))
                            .h(px(10.0))
                            .rounded(theme.shapes.full)
                            .bg(c.primary),
                    ),
            )
            .child(
                div()
                    .absolute()
                    .left(px(thumb_left))
                    .top(px(4.0))
                    .w(px(thumb_d))
                    .h(px(thumb_d))
                    .rounded(theme.shapes.full)
                    .bg(c.primary)
                    .border_2()
                    .border_color(c.surface)
                    .shadow(M3EElevation::Level1.shadows(theme.is_dark())),
            )
            .child(
                canvas(
                    move |bounds, _window, _cx| {
                        tb_paint.set(bounds);
                    },
                    |_bounds, _state, _window, _cx| {},
                )
                .absolute()
                .size_full(),
            );

        if let Some(handler) = self.on_change {
            let tb_down = Rc::clone(&track_bounds);
            let h_down = Rc::clone(&handler);
            track_area = track_area.on_mouse_down(
                MouseButton::Left,
                move |ev: &MouseDownEvent, window, cx| {
                    if let Some(v) = compute_value(ev.position.x, tb_down.get()) {
                        h_down(v, window, cx);
                    }
                },
            );

            let tb_move = Rc::clone(&track_bounds);
            let h_move = Rc::clone(&handler);
            track_area = track_area.on_mouse_move(move |ev: &MouseMoveEvent, window, cx| {
                if ev.pressed_button == Some(MouseButton::Left) {
                    if let Some(v) = compute_value(ev.position.x, tb_move.get()) {
                        h_move(v, window, cx);
                    }
                }
            });
        }

        div()
            .flex()
            .flex_col()
            .gap(px(4.0))
            .child(
                div()
                    .flex()
                    .justify_between()
                    .w(px(track_w))
                    .child(div().text_color(c.on_surface).child(self.label))
                    .child(
                        div()
                            .text_color(c.primary)
                            .text_size(theme.typography.mono_metric.font_size)
                            .child(value_text),
                    ),
            )
            .child(track_area)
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
    disabled: bool,
    on_click: Option<Box<dyn Fn(&ClickEvent, &mut Window, &mut App) + 'static>>,
}

impl M3Chip {
    pub fn new(label: impl Into<SharedString>, selected: bool) -> Self {
        Self {
            id: None,
            label: label.into(),
            selected,
            disabled: false,
            on_click: None,
        }
    }

    pub fn id(mut self, id: impl Into<ElementId>) -> Self {
        self.id = Some(id.into());
        self
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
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
            c.primary_container
        } else {
            c.surface_container_low
        };
        let fg = if self.selected {
            c.on_primary_container
        } else {
            c.on_surface_variant
        };
        let hover_bg = M3EColorScheme::hover_layer(bg, fg);
        let pressed_bg = M3EColorScheme::pressed_layer(bg, fg);

        // M3E toggle shape morphing: unselected = rounded rectangle (8px), selected = full pill
        let mut el = div()
            .flex()
            .items_center()
            .gap(px(6.0))
            .px(px(14.0))
            .py(px(7.0))
            .rounded(if self.selected {
                theme.shapes.full
            } else {
                theme.shapes.small
            })
            .bg(bg)
            .text_color(fg)
            .border_1()
            .border_color(if self.selected {
                c.primary
            } else {
                c.outline_variant
            })
            .text_size(theme.typography.label_medium.font_size);

        if self.selected {
            el = el.child(div().w(px(6.0)).h(px(6.0)).rounded(px(999.0)).bg(c.primary));
        }
        el = el.child(self.label);
        if self.disabled {
            el = el.opacity(0.38);
        }

        if let Some(id) = self.id {
            let mut interactive = el.id(id);
            if !self.disabled {
                if let Some(handler) = self.on_click {
                    interactive = interactive
                        .cursor_pointer()
                        .hover(move |s| s.bg(hover_bg))
                        .active(move |s| s.bg(pressed_bg).rounded(theme.shapes.medium))
                        .on_click(move |ev, w, cx| handler(ev, w, cx));
                }
            }
            interactive.into_any_element()
        } else {
            el.into_any_element()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LatencyTier {
    Fast,
    Medium,
    Slow,
}

fn classify_latency_ms(latency_ms: f32) -> LatencyTier {
    if latency_ms < 30.0 {
        LatencyTier::Fast
    } else if latency_ms <= 75.0 {
        LatencyTier::Medium
    } else {
        LatencyTier::Slow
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
        let (bg, fg) = match classify_latency_ms(self.latency_ms) {
            LatencyTier::Fast => (c.tertiary_container, c.on_tertiary_container),
            LatencyTier::Medium => (c.secondary_container, c.on_secondary_container),
            LatencyTier::Slow => (c.error_container, c.on_error_container),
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
            .font_family(theme.typography.mono_font_family)
            .text_size(theme.typography.mono_metric.font_size)
            .child(format!("{} {:.1}ms", self.label, self.latency_ms))
    }
}

#[derive(Debug, Clone)]
pub struct M3RailDestination {
    pub id: SharedString,
    pub label: SharedString,
    pub icon: IconKind,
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
            .gap(px(14.0))
            .w(px(94.0))
            .py(px(18.0))
            .bg(c.surface_container_low)
            .border_r_1()
            .border_color(c.outline_variant)
            .children(self.destinations.into_iter().enumerate().map(|(i, d)| {
                let active = i == self.selected_index;
                let pill_bg = if active {
                    c.primary_container
                } else {
                    c.surface.opacity(0.0)
                };
                let pill_fg = if active {
                    c.on_primary_container
                } else {
                    c.on_surface_variant
                };
                let hover_bg = if active {
                    M3EColorScheme::hover_layer(c.primary_container, c.on_primary_container)
                } else {
                    M3EColorScheme::hover_layer(c.surface_container_low, c.on_surface)
                };
                let pressed_bg = if active {
                    M3EColorScheme::pressed_layer(c.primary_container, c.on_primary_container)
                } else {
                    M3EColorScheme::pressed_layer(c.surface_container_low, c.on_surface)
                };

                let mut item = div()
                    .id(d.id)
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(px(5.0))
                    .cursor_pointer()
                    .child(
                        div()
                            .id(SharedString::from(format!("rail-pill-{i}")))
                            .flex()
                            .items_center()
                            .justify_center()
                            .w(px(60.0))
                            .h(px(36.0))
                            .rounded(theme.shapes.full)
                            .bg(pill_bg)
                            .hover(move |s| s.bg(hover_bg))
                            .active(move |s| s.bg(pressed_bg).rounded(theme.shapes.medium))
                            .child(M3Icon::new(d.icon, pill_fg).size(22.0)),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latency_badge_tier_classification() {
        assert_eq!(classify_latency_ms(0.0), LatencyTier::Fast);
        assert_eq!(classify_latency_ms(29.9), LatencyTier::Fast);
        assert_eq!(classify_latency_ms(30.0), LatencyTier::Medium);
        assert_eq!(classify_latency_ms(75.0), LatencyTier::Medium);
        assert_eq!(classify_latency_ms(75.1), LatencyTier::Slow);
    }
}
