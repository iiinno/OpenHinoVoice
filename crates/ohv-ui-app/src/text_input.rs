//! Reusable GPUI single-line text input with native IME (`EntityInputHandler`) support.
//!
//! Pure text-editing state transitions live in [`TextInputState`] so they can be
//! exhaustively unit-tested without a GPU or OS window. [`TextInput`] wraps the
//! state as a GPUI `Entity` implementing [`EntityInputHandler`], [`Focusable`],
//! and [`Render`].

use std::ops::Range;

use gpui::{
    div, fill, point, prelude::*, px, relative, size, App, Bounds, ClipboardItem, Context,
    CursorStyle, ElementId, ElementInputHandler, Entity, EntityInputHandler, EventEmitter,
    FocusHandle, Focusable, GlobalElementId, InspectorElementId, IntoElement, KeyDownEvent,
    LayoutId, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, PaintQuad, Pixels, Point,
    ShapedLine, SharedString, Style, TextAlign, TextRun, UTF16Selection, UnderlineStyle, Window,
};
use ohv_m3e_theme::M3ETheme;

/// Events emitted by [`TextInput`] to its parent view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TextInputEvent {
    /// Emitted when committed text changes (typing, IME commit, paste, cut, delete, clear).
    Changed(String),
    /// Emitted when the user presses Enter outside of IME composition.
    Submitted(String),
    /// Emitted when the user presses Escape outside of IME composition.
    Cancelled,
}

fn sanitize_single_line(text: &str) -> String {
    text.chars().filter(|&c| c != '\r' && c != '\n').collect()
}

fn clamp_char_boundary(text: &str, offset: usize) -> usize {
    let mut idx = offset.min(text.len());
    while idx > 0 && !text.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn mask_for_editing(content: &str) -> String {
    "•".repeat(content.chars().count())
}

fn content_offset_to_display_offset(content: &str, utf8_offset: usize, masked: bool) -> usize {
    let clamped = clamp_char_boundary(content, utf8_offset);
    if !masked {
        return clamped;
    }
    content[..clamped].chars().count() * '•'.len_utf8()
}

fn display_offset_to_content_offset(content: &str, display_offset: usize, masked: bool) -> usize {
    if !masked {
        return clamp_char_boundary(content, display_offset);
    }
    let bullet_len = '•'.len_utf8();
    let char_idx = display_offset / bullet_len;
    content
        .char_indices()
        .nth(char_idx)
        .map(|(byte_idx, _)| byte_idx)
        .unwrap_or(content.len())
}

/// Pure Rust state machine for a single-line text input with UTF-16 IME offsets.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TextInputState {
    content: String,
    /// Valid UTF-8 char-boundary range within `0..=content.len()`, always `start <= end`.
    selected_range: Range<usize>,
    /// True when the active caret sits at `selected_range.start`.
    selection_reversed: bool,
    /// Active IME preedit / marked text range in UTF-8 byte offsets.
    marked_range: Option<Range<usize>>,
}

impl TextInputState {
    pub fn new(initial: impl Into<String>) -> Self {
        let content = sanitize_single_line(&initial.into());
        let len = content.len();
        Self {
            content,
            selected_range: len..len,
            selection_reversed: false,
            marked_range: None,
        }
    }

    pub fn text(&self) -> &str {
        &self.content
    }

    pub fn selected_range(&self) -> Range<usize> {
        self.selected_range.clone()
    }

    pub fn selection_reversed(&self) -> bool {
        self.selection_reversed
    }

    pub fn marked_range(&self) -> Option<Range<usize>> {
        self.marked_range.clone()
    }

    pub fn is_composing(&self) -> bool {
        self.marked_range.is_some()
    }

    pub fn cursor_offset(&self) -> usize {
        if self.selection_reversed {
            self.selected_range.start
        } else {
            self.selected_range.end
        }
    }

    pub fn selected_text(&self) -> &str {
        &self.content[self.selected_range.clone()]
    }

    pub fn text_length_utf16(&self) -> usize {
        self.content.encode_utf16().count()
    }

    pub fn set_text(&mut self, text: impl Into<String>) {
        self.content = sanitize_single_line(&text.into());
        let len = self.content.len();
        self.selected_range = len..len;
        self.selection_reversed = false;
        self.marked_range = None;
    }

    pub fn clear(&mut self) -> bool {
        let changed = !self.content.is_empty() || self.marked_range.is_some();
        self.content.clear();
        self.selected_range = 0..0;
        self.selection_reversed = false;
        self.marked_range = None;
        changed
    }

    /// Convert a UTF-8 byte offset into a UTF-16 code-unit offset.
    pub fn offset_to_utf16(&self, utf8_offset: usize) -> usize {
        let mut utf16_offset = 0;
        let mut utf8_count = 0;
        for ch in self.content.chars() {
            if utf8_count >= utf8_offset {
                break;
            }
            utf8_count += ch.len_utf8();
            utf16_offset += ch.len_utf16();
        }
        utf16_offset
    }

    /// Convert a UTF-16 code-unit offset into a valid UTF-8 char-boundary byte offset.
    pub fn offset_from_utf16(&self, utf16_offset: usize) -> usize {
        let mut utf8_offset = 0;
        let mut utf16_count = 0;
        for ch in self.content.chars() {
            if utf16_count >= utf16_offset {
                break;
            }
            utf16_count += ch.len_utf16();
            utf8_offset += ch.len_utf8();
        }
        utf8_offset
    }

    pub fn range_to_utf16(&self, range: &Range<usize>) -> Range<usize> {
        self.offset_to_utf16(range.start)..self.offset_to_utf16(range.end)
    }

    pub fn range_from_utf16(&self, range_utf16: &Range<usize>) -> Range<usize> {
        let a = self.offset_from_utf16(range_utf16.start);
        let b = self.offset_from_utf16(range_utf16.end);
        a.min(b)..a.max(b)
    }

    pub fn previous_char_boundary(&self, offset: usize) -> usize {
        let clamped = clamp_char_boundary(&self.content, offset);
        self.content[..clamped]
            .char_indices()
            .next_back()
            .map(|(idx, _)| idx)
            .unwrap_or(0)
    }

    pub fn next_char_boundary(&self, offset: usize) -> usize {
        let clamped = clamp_char_boundary(&self.content, offset);
        self.content[clamped..]
            .chars()
            .next()
            .map(|ch| clamped + ch.len_utf8())
            .unwrap_or(self.content.len())
    }

    pub fn move_to(&mut self, utf8_offset: usize) {
        let clamped = clamp_char_boundary(&self.content, utf8_offset);
        self.selected_range = clamped..clamped;
        self.selection_reversed = false;
        self.marked_range = None;
    }

    pub fn select_to(&mut self, utf8_offset: usize) {
        let clamped = clamp_char_boundary(&self.content, utf8_offset);
        self.marked_range = None;
        if self.selection_reversed {
            self.selected_range.start = clamped;
        } else {
            self.selected_range.end = clamped;
        }
        if self.selected_range.end < self.selected_range.start {
            self.selection_reversed = !self.selection_reversed;
            self.selected_range = self.selected_range.end..self.selected_range.start;
        }
    }

    pub fn move_left(&mut self) {
        if self.selected_range.is_empty() {
            let prev = self.previous_char_boundary(self.cursor_offset());
            self.move_to(prev);
        } else {
            self.move_to(self.selected_range.start);
        }
    }

    pub fn move_right(&mut self) {
        if self.selected_range.is_empty() {
            let next = self.next_char_boundary(self.selected_range.end);
            self.move_to(next);
        } else {
            self.move_to(self.selected_range.end);
        }
    }

    pub fn select_left(&mut self) {
        let prev = self.previous_char_boundary(self.cursor_offset());
        self.select_to(prev);
    }

    pub fn select_right(&mut self) {
        let next = self.next_char_boundary(self.cursor_offset());
        self.select_to(next);
    }

    pub fn select_all(&mut self) {
        self.marked_range = None;
        self.selected_range = 0..self.content.len();
        self.selection_reversed = false;
    }

    pub fn move_home(&mut self) {
        self.move_to(0);
    }

    pub fn move_end(&mut self) {
        self.move_to(self.content.len());
    }

    pub fn backspace(&mut self) -> bool {
        if self.marked_range.is_none() && self.selected_range.is_empty() {
            let prev = self.previous_char_boundary(self.cursor_offset());
            if prev == self.cursor_offset() {
                return false;
            }
            self.select_to(prev);
        }
        self.replace_text_in_range_utf16(None, "");
        true
    }

    pub fn delete(&mut self) -> bool {
        if self.marked_range.is_none() && self.selected_range.is_empty() {
            let next = self.next_char_boundary(self.cursor_offset());
            if next == self.cursor_offset() {
                return false;
            }
            self.select_to(next);
        }
        self.replace_text_in_range_utf16(None, "");
        true
    }

    pub fn paste_text(&mut self, text: &str) -> bool {
        let sanitized = sanitize_single_line(text);
        if sanitized.is_empty() && self.selected_range.is_empty() && self.marked_range.is_none() {
            return false;
        }
        self.replace_text_in_range_utf16(None, &sanitized);
        true
    }

    pub fn copy_selected(&self) -> Option<String> {
        if self.selected_range.is_empty() {
            None
        } else {
            Some(self.selected_text().to_string())
        }
    }

    pub fn cut_selected(&mut self) -> Option<String> {
        let copied = self.copy_selected()?;
        self.replace_text_in_range_utf16(None, "");
        Some(copied)
    }

    pub fn text_for_range_utf16(&self, range_utf16: Range<usize>) -> (String, Range<usize>) {
        let range = self.range_from_utf16(&range_utf16);
        let actual = self.range_to_utf16(&range);
        (self.content[range].to_string(), actual)
    }

    pub fn selected_range_utf16(&self) -> UTF16Selection {
        UTF16Selection {
            range: self.range_to_utf16(&self.selected_range),
            reversed: self.selection_reversed,
        }
    }

    pub fn set_selected_range_utf16(&mut self, range_utf16: Range<usize>) {
        self.selected_range = self.range_from_utf16(&range_utf16);
        self.selection_reversed = false;
    }

    pub fn marked_range_utf16(&self) -> Option<Range<usize>> {
        self.marked_range
            .as_ref()
            .map(|range| self.range_to_utf16(range))
    }

    pub fn unmark_text(&mut self) -> bool {
        self.marked_range.take().is_some()
    }

    pub fn cancel_marked_text(&mut self) -> bool {
        let Some(range) = self.marked_range.take() else {
            return false;
        };
        self.content.replace_range(range.clone(), "");
        self.selected_range = range.start..range.start;
        self.selection_reversed = false;
        true
    }

    pub fn replace_text_in_range_utf16(
        &mut self,
        range_utf16: Option<Range<usize>>,
        new_text: &str,
    ) {
        let range = range_utf16
            .as_ref()
            .map(|r| self.range_from_utf16(r))
            .or_else(|| self.marked_range.clone())
            .unwrap_or_else(|| self.selected_range.clone());

        let sanitized = sanitize_single_line(new_text);
        self.content.replace_range(range.clone(), &sanitized);
        let caret = range.start + sanitized.len();
        self.selected_range = caret..caret;
        self.selection_reversed = false;
        self.marked_range = None;
    }

    pub fn replace_and_mark_text_in_range_utf16(
        &mut self,
        range_utf16: Option<Range<usize>>,
        new_text: &str,
        new_selected_range_utf16: Option<Range<usize>>,
    ) {
        let range = range_utf16
            .as_ref()
            .map(|r| self.range_from_utf16(r))
            .or_else(|| self.marked_range.clone())
            .unwrap_or_else(|| self.selected_range.clone());

        let sanitized = sanitize_single_line(new_text);
        self.content.replace_range(range.clone(), &sanitized);

        if !sanitized.is_empty() {
            self.marked_range = Some(range.start..range.start + sanitized.len());
        } else {
            self.marked_range = None;
        }

        let insertion_start_utf16 = self.offset_to_utf16(range.start);
        let inserted_len_utf16 = sanitized.encode_utf16().count();
        self.selected_range = new_selected_range_utf16
            .map(|selected| {
                let start = selected.start.min(inserted_len_utf16);
                let end = selected.end.min(inserted_len_utf16);
                let (lo, hi) = (start.min(end), start.max(end));
                self.range_from_utf16(&(insertion_start_utf16 + lo..insertion_start_utf16 + hi))
            })
            .unwrap_or_else(|| {
                let caret = range.start + sanitized.len();
                caret..caret
            });
        self.selection_reversed = false;
    }
}

/// Reusable GPUI single-line text input view supporting Japanese IME preedit,
/// UTF-16/UTF-8 safe cursor navigation, selection, and clipboard operations.
pub struct TextInput {
    focus_handle: FocusHandle,
    state: TextInputState,
    placeholder: SharedString,
    masked: bool,
    last_layout: Option<ShapedLine>,
    last_bounds: Option<Bounds<Pixels>>,
    is_selecting: bool,
}

impl EventEmitter<TextInputEvent> for TextInput {}

impl Focusable for TextInput {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl TextInput {
    pub fn new(
        initial_text: impl Into<String>,
        placeholder: impl Into<SharedString>,
        masked: bool,
        cx: &mut Context<Self>,
    ) -> Self {
        Self {
            focus_handle: cx.focus_handle(),
            state: TextInputState::new(initial_text),
            placeholder: placeholder.into(),
            masked,
            last_layout: None,
            last_bounds: None,
            is_selecting: false,
        }
    }

    pub fn text(&self) -> &str {
        self.state.text()
    }

    pub fn is_composing(&self) -> bool {
        self.state.is_composing()
    }

    pub fn set_placeholder(
        &mut self,
        placeholder: impl Into<SharedString>,
        cx: &mut Context<Self>,
    ) {
        let next = placeholder.into();
        if self.placeholder != next {
            self.placeholder = next;
            cx.notify();
        }
    }

    pub fn set_masked(&mut self, masked: bool, cx: &mut Context<Self>) {
        if self.masked != masked {
            self.masked = masked;
            self.last_layout = None;
            cx.notify();
        }
    }

    /// Replace text from external state without emitting [`TextInputEvent::Changed`].
    pub fn set_text_silent(&mut self, text: impl Into<String>, cx: &mut Context<Self>) {
        let next = sanitize_single_line(&text.into());
        if self.state.text() != next {
            self.state.set_text(next);
            cx.notify();
        }
    }

    pub fn clear(&mut self, window: &Window, cx: &mut Context<Self>) {
        if self.state.clear() {
            window.notify_text_input_changed(&self.focus_handle);
            cx.emit(TextInputEvent::Changed(String::new()));
            cx.notify();
        }
    }

    pub fn paste_from_clipboard(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(text) = cx.read_from_clipboard().and_then(|item| item.text()) {
            if self.state.paste_text(&text) {
                window.notify_text_input_changed(&self.focus_handle);
                cx.emit(TextInputEvent::Changed(self.state.text().to_string()));
                cx.notify();
            }
        }
    }

    pub fn copy_to_clipboard(&self, cx: &mut Context<Self>) {
        if self.masked {
            return;
        }
        if let Some(selected) = self.state.copy_selected() {
            cx.write_to_clipboard(ClipboardItem::new_string(selected));
        }
    }

    pub fn cut_to_clipboard(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.masked {
            return;
        }
        if let Some(cut) = self.state.cut_selected() {
            cx.write_to_clipboard(ClipboardItem::new_string(cut));
            window.notify_text_input_changed(&self.focus_handle);
            cx.emit(TextInputEvent::Changed(self.state.text().to_string()));
            cx.notify();
        }
    }

    fn index_for_mouse_position(&self, position: Point<Pixels>) -> usize {
        if self.state.text().is_empty() {
            return 0;
        }
        let (Some(bounds), Some(line)) = (self.last_bounds.as_ref(), self.last_layout.as_ref())
        else {
            return self.state.text().len();
        };
        if position.y < bounds.top() {
            return 0;
        }
        if position.y > bounds.bottom() {
            return self.state.text().len();
        }
        let display_index = line.closest_index_for_x(position.x - bounds.left());
        display_offset_to_content_offset(self.state.text(), display_index, self.masked)
    }

    fn on_mouse_down(
        &mut self,
        event: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.is_selecting = true;
        window.focus(&self.focus_handle, cx);
        window.request_virtual_keyboard();

        let index = self.index_for_mouse_position(event.position);
        if event.modifiers.shift {
            self.state.select_to(index);
        } else {
            self.state.move_to(index);
        }
        window.notify_text_selection_changed(&self.focus_handle);
        cx.notify();
    }

    fn on_mouse_up(
        &mut self,
        _event: &MouseUpEvent,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) {
        self.is_selecting = false;
    }

    fn on_mouse_move(
        &mut self,
        event: &MouseMoveEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.is_selecting {
            let index = self.index_for_mouse_position(event.position);
            self.state.select_to(index);
            window.notify_text_selection_changed(&self.focus_handle);
            cx.notify();
        }
    }

    fn on_key_down(&mut self, event: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let key = event.keystroke.key.as_str();
        let mods = &event.keystroke.modifiers;
        let primary_mod = mods.control || mods.platform;

        if primary_mod && !mods.alt {
            if key.eq_ignore_ascii_case("a") {
                self.state.select_all();
                window.notify_text_selection_changed(&self.focus_handle);
                cx.stop_propagation();
                cx.notify();
                return;
            }
            if key.eq_ignore_ascii_case("c") {
                self.copy_to_clipboard(cx);
                cx.stop_propagation();
                return;
            }
            if key.eq_ignore_ascii_case("x") {
                self.cut_to_clipboard(window, cx);
                cx.stop_propagation();
                return;
            }
            if key.eq_ignore_ascii_case("v") {
                self.paste_from_clipboard(window, cx);
                cx.stop_propagation();
                return;
            }
            if key == "backspace" || key.eq_ignore_ascii_case("u") {
                self.clear(window, cx);
                cx.stop_propagation();
                return;
            }
        }

        if primary_mod || mods.alt {
            return;
        }

        match key {
            "left" => {
                if mods.shift {
                    self.state.select_left();
                } else {
                    self.state.move_left();
                }
                window.notify_text_selection_changed(&self.focus_handle);
                cx.stop_propagation();
                cx.notify();
            }
            "right" => {
                if mods.shift {
                    self.state.select_right();
                } else {
                    self.state.move_right();
                }
                window.notify_text_selection_changed(&self.focus_handle);
                cx.stop_propagation();
                cx.notify();
            }
            "home" => {
                if mods.shift {
                    self.state.select_to(0);
                } else {
                    self.state.move_home();
                }
                window.notify_text_selection_changed(&self.focus_handle);
                cx.stop_propagation();
                cx.notify();
            }
            "end" => {
                if mods.shift {
                    self.state.select_to(self.state.text().len());
                } else {
                    self.state.move_end();
                }
                window.notify_text_selection_changed(&self.focus_handle);
                cx.stop_propagation();
                cx.notify();
            }
            "backspace" => {
                if self.state.backspace() {
                    window.notify_text_input_changed(&self.focus_handle);
                    cx.emit(TextInputEvent::Changed(self.state.text().to_string()));
                    cx.notify();
                }
                cx.stop_propagation();
            }
            "delete" => {
                if self.state.delete() {
                    window.notify_text_input_changed(&self.focus_handle);
                    cx.emit(TextInputEvent::Changed(self.state.text().to_string()));
                    cx.notify();
                }
                cx.stop_propagation();
            }
            "enter" => {
                if self.state.unmark_text() {
                    window.notify_text_input_changed(&self.focus_handle);
                    cx.emit(TextInputEvent::Changed(self.state.text().to_string()));
                    cx.notify();
                } else {
                    window.blur(cx);
                    cx.emit(TextInputEvent::Submitted(self.state.text().to_string()));
                }
                cx.stop_propagation();
            }
            "escape" => {
                if self.state.cancel_marked_text() {
                    window.notify_text_input_changed(&self.focus_handle);
                    cx.notify();
                } else {
                    window.blur(cx);
                    cx.emit(TextInputEvent::Cancelled);
                }
                cx.stop_propagation();
            }
            _ => {}
        }
    }
}

impl EntityInputHandler for TextInput {
    fn text_for_range(
        &mut self,
        range_utf16: Range<usize>,
        actual_range: &mut Option<Range<usize>>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<String> {
        let (text, actual) = self.state.text_for_range_utf16(range_utf16);
        actual_range.replace(actual);
        Some(text)
    }

    fn selected_text_range(
        &mut self,
        _ignore_disabled_input: bool,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<UTF16Selection> {
        Some(self.state.selected_range_utf16())
    }

    fn set_selected_text_range(
        &mut self,
        range_utf16: Range<usize>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.state.set_selected_range_utf16(range_utf16);
        window.notify_text_selection_changed(&self.focus_handle);
        cx.notify();
    }

    fn text_length_utf16(
        &mut self,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<usize> {
        Some(self.state.text_length_utf16())
    }

    fn marked_text_range(
        &self,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<Range<usize>> {
        self.state.marked_range_utf16()
    }

    fn unmark_text(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.state.unmark_text() {
            window.notify_text_input_changed(&self.focus_handle);
            cx.emit(TextInputEvent::Changed(self.state.text().to_string()));
            cx.notify();
        }
    }

    fn paste(&mut self, item: ClipboardItem, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(text) = item.text() {
            if self.state.paste_text(&text) {
                window.notify_text_input_changed(&self.focus_handle);
                cx.emit(TextInputEvent::Changed(self.state.text().to_string()));
                cx.notify();
            }
        }
    }

    fn replace_text_in_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        new_text: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.state
            .replace_text_in_range_utf16(range_utf16, new_text);
        window.notify_text_input_changed(&self.focus_handle);
        cx.emit(TextInputEvent::Changed(self.state.text().to_string()));
        cx.notify();
    }

    fn replace_and_mark_text_in_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        new_text: &str,
        new_selected_range_utf16: Option<Range<usize>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.state.replace_and_mark_text_in_range_utf16(
            range_utf16,
            new_text,
            new_selected_range_utf16,
        );
        window.notify_text_input_changed(&self.focus_handle);
        cx.notify();
    }

    fn bounds_for_range(
        &mut self,
        range_utf16: Range<usize>,
        bounds: Bounds<Pixels>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<Bounds<Pixels>> {
        if self.state.text().is_empty() {
            return Some(Bounds::from_corners(
                point(bounds.left(), bounds.top()),
                point(bounds.left() + px(1.0), bounds.bottom()),
            ));
        }
        let last_layout = self.last_layout.as_ref()?;
        let expected_display = if self.masked {
            mask_for_editing(self.state.text())
        } else {
            self.state.text().to_string()
        };
        if last_layout.text.as_ref() != expected_display {
            return None;
        }
        let range = self.state.range_from_utf16(&range_utf16);
        let start = content_offset_to_display_offset(self.state.text(), range.start, self.masked);
        let end = content_offset_to_display_offset(self.state.text(), range.end, self.masked);
        Some(Bounds::from_corners(
            point(bounds.left() + last_layout.x_for_index(start), bounds.top()),
            point(
                bounds.left() + last_layout.x_for_index(end),
                bounds.bottom(),
            ),
        ))
    }

    fn selection_bounds_for_range(
        &mut self,
        range_utf16: Range<usize>,
        bounds: Bounds<Pixels>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Vec<Bounds<Pixels>> {
        self.bounds_for_range(range_utf16, bounds, window, cx)
            .into_iter()
            .collect()
    }

    fn character_index_for_point(
        &mut self,
        point: Point<Pixels>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<usize> {
        let line_point = self.last_bounds?.localize(&point)?;
        let last_layout = self.last_layout.as_ref()?;
        let expected_display = if self.masked {
            mask_for_editing(self.state.text())
        } else {
            self.state.text().to_string()
        };
        if last_layout.text.as_ref() != expected_display {
            return None;
        }
        let display_index = last_layout.closest_index_for_x(line_point.x);
        let utf8_index =
            display_offset_to_content_offset(self.state.text(), display_index, self.masked);
        Some(self.state.offset_to_utf16(utf8_index))
    }
}

struct TextInputElement {
    input: Entity<TextInput>,
}

struct TextInputPrepaintState {
    line: Option<ShapedLine>,
    cursor: Option<PaintQuad>,
    selection: Option<PaintQuad>,
}

impl gpui::Element for TextInputElement {
    type RequestLayoutState = ();
    type PrepaintState = TextInputPrepaintState;

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let mut style = Style::default();
        style.size.width = relative(1.0).into();
        style.size.height = window.line_height().into();
        (window.request_layout(style, [], cx), ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Self::PrepaintState {
        let theme = M3ETheme::current(cx);
        let c = theme.colors;
        let input = self.input.read(cx);
        let raw_content = input.state.text();
        let masked = input.masked;
        let selected_range = input.state.selected_range();
        let cursor = input.state.cursor_offset();
        let marked_range = input.state.marked_range();
        let style = window.text_style();

        let (display_text, text_color, is_placeholder): (SharedString, _, bool) =
            if raw_content.is_empty() {
                (input.placeholder.clone(), c.on_surface_variant, true)
            } else if masked {
                (mask_for_editing(raw_content).into(), c.on_surface, false)
            } else {
                (raw_content.to_string().into(), c.on_surface, false)
            };

        let base_run = TextRun {
            len: display_text.len(),
            font: style.font(),
            color: text_color,
            background_color: None,
            underline: None,
            strikethrough: None,
        };

        let runs = if !is_placeholder {
            if let Some(marked) = marked_range {
                let m_start = content_offset_to_display_offset(raw_content, marked.start, masked);
                let m_end = content_offset_to_display_offset(raw_content, marked.end, masked);
                vec![
                    TextRun {
                        len: m_start,
                        ..base_run.clone()
                    },
                    TextRun {
                        len: m_end.saturating_sub(m_start),
                        underline: Some(UnderlineStyle {
                            color: Some(c.primary),
                            thickness: px(1.5),
                            wavy: false,
                        }),
                        ..base_run.clone()
                    },
                    TextRun {
                        len: display_text.len().saturating_sub(m_end),
                        ..base_run
                    },
                ]
                .into_iter()
                .filter(|run| run.len > 0)
                .collect()
            } else {
                vec![base_run]
            }
        } else {
            vec![base_run]
        };

        let font_size = style.font_size.to_pixels(window.rem_size());
        let line = window
            .text_system()
            .shape_line(display_text, font_size, &runs, None);

        let (selection, cursor_quad) = if selected_range.is_empty() || is_placeholder {
            let cursor_x = if is_placeholder {
                px(0.0)
            } else {
                let d_cursor = content_offset_to_display_offset(raw_content, cursor, masked);
                line.x_for_index(d_cursor)
            };
            (
                None,
                Some(fill(
                    Bounds::new(
                        point(bounds.left() + cursor_x, bounds.top()),
                        size(px(2.0), bounds.bottom() - bounds.top()),
                    ),
                    c.primary,
                )),
            )
        } else {
            let d_start =
                content_offset_to_display_offset(raw_content, selected_range.start, masked);
            let d_end = content_offset_to_display_offset(raw_content, selected_range.end, masked);
            (
                Some(fill(
                    Bounds::from_corners(
                        point(bounds.left() + line.x_for_index(d_start), bounds.top()),
                        point(bounds.left() + line.x_for_index(d_end), bounds.bottom()),
                    ),
                    c.primary.opacity(0.24),
                )),
                None,
            )
        };

        TextInputPrepaintState {
            line: Some(line),
            cursor: cursor_quad,
            selection,
        }
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        let focus_handle = self.input.read(cx).focus_handle.clone();
        window.handle_input(
            &focus_handle,
            ElementInputHandler::new(bounds, self.input.clone()),
            cx,
        );

        if let Some(selection) = prepaint.selection.take() {
            window.paint_quad(selection);
        }

        if let Some(line) = prepaint.line.take() {
            let _ = line.paint(
                bounds.origin,
                window.line_height(),
                TextAlign::Left,
                None,
                window,
                cx,
            );

            if focus_handle.is_focused(window) {
                if let Some(cursor) = prepaint.cursor.take() {
                    window.paint_quad(cursor);
                }
            }

            self.input.update(cx, |input, _cx| {
                input.last_layout = Some(line);
                input.last_bounds = Some(bounds);
            });
        }
    }
}

impl Render for TextInput {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = M3ETheme::current(cx);
        let c = theme.colors;
        let is_focused = self.focus_handle.is_focused(window);

        let container = div()
            .flex()
            .items_center()
            .flex_1()
            .min_w_0()
            .overflow_hidden()
            .key_context("OhvTextInput")
            .track_focus(&self.focus_handle)
            .cursor(CursorStyle::IBeam)
            .px(px(12.0))
            .py(px(9.0))
            .rounded(px(10.0))
            .bg(c.surface_container_lowest)
            .border_color(if is_focused {
                c.primary
            } else {
                c.outline_variant
            })
            .text_size(theme.typography.body_medium.font_size)
            .line_height(px(20.0))
            .on_key_down(cx.listener(Self::on_key_down))
            .on_mouse_down(MouseButton::Left, cx.listener(Self::on_mouse_down))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::on_mouse_up))
            .on_mouse_up_out(MouseButton::Left, cx.listener(Self::on_mouse_up))
            .on_mouse_move(cx.listener(Self::on_mouse_move))
            .child(TextInputElement { input: cx.entity() });

        if is_focused {
            container.border_2()
        } else {
            container.border_1()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_utf16_conversion_handles_ascii_japanese_and_surrogate_pairs() {
        // 'a' (1B, 1 UTF-16), '🙂' (4B, 2 UTF-16), '漢' (3B, 1 UTF-16), 'あ' (3B, 1 UTF-16)
        let state = TextInputState::new("a🙂漢あ");
        assert_eq!(state.text_length_utf16(), 5);

        assert_eq!(state.offset_to_utf16(0), 0);
        assert_eq!(state.offset_to_utf16(1), 1);
        assert_eq!(state.offset_to_utf16(5), 3);
        assert_eq!(state.offset_to_utf16(8), 4);
        assert_eq!(state.offset_to_utf16(11), 5);
        assert_eq!(state.offset_to_utf16(999), 5);

        assert_eq!(state.offset_from_utf16(0), 0);
        assert_eq!(state.offset_from_utf16(1), 1);
        // Mid-surrogate pair UTF-16 offset (2) advances safely to char boundary after '🙂' (5)
        assert_eq!(state.offset_from_utf16(2), 5);
        assert_eq!(state.offset_from_utf16(3), 5);
        assert_eq!(state.offset_from_utf16(4), 8);
        assert_eq!(state.offset_from_utf16(5), 11);
        assert_eq!(state.offset_from_utf16(99), 11);
    }

    #[test]
    fn cursor_movement_and_selection_respect_japanese_char_boundaries() {
        let mut state = TextInputState::new("音声入力");
        assert_eq!(state.cursor_offset(), "音声入力".len());

        state.move_left();
        assert_eq!(state.cursor_offset(), "音声入".len());
        state.move_home();
        assert_eq!(state.cursor_offset(), 0);
        state.move_left();
        assert_eq!(state.cursor_offset(), 0);

        state.select_right();
        state.select_right();
        assert_eq!(state.selected_text(), "音声");
        assert!(!state.selection_reversed());

        // Moving left with an active selection collapses to its start
        state.move_left();
        assert_eq!(state.selected_range(), 0..0);

        state.move_end();
        state.select_left();
        assert_eq!(state.selected_text(), "力");
        assert!(state.selection_reversed());

        // Moving right with an active selection collapses to its end
        state.move_right();
        assert_eq!(state.selected_range(), "音声入力".len().."音声入力".len());
    }

    #[test]
    fn ime_marked_text_update_commit_and_cancel() {
        let mut state = TextInputState::new("A🙂Z");
        // Replace '🙂' (UTF-16 range 1..3) with preedit "にほん" and caret at end of preedit
        state.replace_and_mark_text_in_range_utf16(Some(1..3), "にほん", Some(3..3));
        assert_eq!(state.text(), "AにほんZ");
        assert_eq!(state.marked_range(), Some(1..1 + "にほん".len()));
        assert_eq!(state.marked_range_utf16(), Some(1..4));
        assert_eq!(state.selected_range_utf16().range, 4..4);

        // Update preedit to "日本" with selection on "本" (relative UTF-16 1..2)
        state.replace_and_mark_text_in_range_utf16(None, "日本", Some(1..2));
        assert_eq!(state.text(), "A日本Z");
        assert_eq!(state.marked_range_utf16(), Some(1..3));
        assert_eq!(state.selected_range_utf16().range, 2..3);
        assert_eq!(state.selected_text(), "本");

        // Commit via replace_text_in_range (standard IME commit)
        state.replace_text_in_range_utf16(None, "日本語");
        assert_eq!(state.text(), "A日本語Z");
        assert_eq!(state.marked_range(), None);
        assert_eq!(state.selected_range_utf16().range, 4..4);

        // Start another preedit and cancel it
        state.replace_and_mark_text_in_range_utf16(None, "かな", None);
        assert_eq!(state.text(), "A日本語かなZ");
        assert!(state.cancel_marked_text());
        assert_eq!(state.text(), "A日本語Z");
        assert_eq!(state.marked_range(), None);
        assert_eq!(state.cursor_offset(), "A日本語".len());
    }

    #[test]
    fn selection_delete_backspace_copy_cut_and_paste_sanitize_newlines() {
        let mut state = TextInputState::new("hello世界");
        state.move_to("hello".len());
        state.select_right();
        assert_eq!(state.copy_selected().as_deref(), Some("世"));
        assert_eq!(state.cut_selected().as_deref(), Some("世"));
        assert_eq!(state.text(), "hello界");

        assert!(state.paste_text("新\r\n世"));
        assert_eq!(state.text(), "hello新世界");

        assert!(state.backspace());
        assert_eq!(state.text(), "hello新界");

        assert!(state.delete());
        assert_eq!(state.text(), "hello新");
        // Delete at end is a no-op
        assert!(!state.delete());
    }

    #[test]
    fn empty_and_boundary_cases_never_panic() {
        let mut state = TextInputState::default();
        assert_eq!(state.text(), "");
        assert_eq!(state.text_length_utf16(), 0);
        assert!(!state.backspace());
        assert!(!state.delete());
        assert_eq!(state.copy_selected(), None);
        assert_eq!(state.cut_selected(), None);
        assert!(!state.unmark_text());
        assert!(!state.cancel_marked_text());

        let (slice, actual) = state.text_for_range_utf16(0..10);
        assert_eq!(slice, "");
        assert_eq!(actual, 0..0);

        // Out-of-order UTF-16 range normalizes safely
        state.set_text("テスト");
        state.set_selected_range_utf16(3..1);
        assert_eq!(state.selected_text(), "スト");

        // Replacing marked text with empty string clears marked_range
        state.replace_and_mark_text_in_range_utf16(Some(1..3), "", Some(0..0));
        assert_eq!(state.text(), "テ");
        assert_eq!(state.marked_range(), None);
        assert_eq!(state.selected_range_utf16().range, 1..1);

        // Masked display offset round-trip with multibyte Japanese text
        let sample = "秘密キーabc";
        for (byte_idx, _) in sample.char_indices() {
            let d = content_offset_to_display_offset(sample, byte_idx, true);
            assert_eq!(display_offset_to_content_offset(sample, d, true), byte_idx);
        }
        let end_d = content_offset_to_display_offset(sample, sample.len(), true);
        assert_eq!(
            display_offset_to_content_offset(sample, end_d, true),
            sample.len()
        );
    }
}
