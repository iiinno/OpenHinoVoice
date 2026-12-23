//! Main GPUI Desktop Window Shell with M3E Navigation Rail and OpenHinoVoice v1.0 routing.

use std::time::Duration;

use gpui::{
    div, prelude::*, px, ClickEvent, Context, Entity, FocusHandle, Focusable, IntoElement,
    KeyDownEvent, Render, Subscription, Window,
};
use ohv_core::UiCommand;
use ohv_m3e_theme::{
    IconKind, M3ETheme, M3IconButton, M3NavigationRail, M3RailDestination, SpringPreset,
    SpringState, ThemeMode,
};

#[path = "hotkey.rs"]
mod hotkey;

use crate::text_input::{TextInput, TextInputEvent};
use crate::views::{ai_edit, dashboard, display, history, models, settings};
use hotkey::{format_hotkey, is_modifier_only_key};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AppRoute {
    #[default]
    Dashboard,
    Input,
    Display,
    Models,
    AiEdit,
    History,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HistoryFilter {
    #[default]
    All,
    FastUnder50Ms,
}

#[derive(Debug, Clone)]
pub struct HistoryItem {
    pub timestamp: String,
    pub text: String,
    pub total_ms: f32,
    pub model_id: String,
}

/// `[segment]` settings (PR #22 + Silero-VAD hybrid).
#[derive(Debug, Clone)]
pub struct VadSettingsState {
    pub silero_enabled: bool,
    pub preroll_ms: f32,
    pub silence_close_ms: f32,
    pub speech_ratio: f32,
    pub min_speech_rms: f32,
}

impl Default for VadSettingsState {
    fn default() -> Self {
        Self {
            silero_enabled: true,
            preroll_ms: 240.0,
            silence_close_ms: 600.0,
            speech_ratio: 1.8,
            min_speech_rms: 0.003,
        }
    }
}

/// Original OpenHinoVoice input & recording settings (`config.toml`).
#[derive(Debug, Clone)]
pub struct InputSettingsState {
    pub hotkey: String,
    pub max_recording_minutes: u32,
    pub keep_worker_minutes: u32,
    pub recovery_history: bool,
    pub auto_copy: bool,
    pub auto_paste: bool,
    /// `"verbatim"` (逐語) or `"intended"` (整文 / Haas-ja-v1.5)
    pub transcript_mode: String,
    /// Enable buffered streaming inference for Haas-ja-v1.5 native engine
    pub haas_buffered_streaming: bool,
}

impl Default for InputSettingsState {
    fn default() -> Self {
        Self {
            hotkey: "F8".to_string(),
            max_recording_minutes: 5,
            keep_worker_minutes: 0,
            recovery_history: true,
            auto_copy: true,
            auto_paste: true,
            transcript_mode: "verbatim".to_string(),
            haas_buffered_streaming: false,
        }
    }
}

/// Original OpenHinoVoice display, HUD, live caption & sound feedback settings.
#[derive(Debug, Clone)]
pub struct DisplaySettingsState {
    /// `"hinomaru"` (白地に赤い点), `"dark"` (墨・朱), `"auto"`
    pub theme: String,
    /// `"standard"`, `"compact"`, `"minimal"`
    pub hud_style: String,
    /// `"system"`, `"reduced"`, `"expressive"`
    pub feedback_motion: String,
    pub live_caption: bool,
    pub partial_caption: bool,
    /// `"top"` or `"caret"`
    pub caption_position: String,
    pub sounds: bool,
    pub volume: u8,
    /// `"classic"`, `"soft"`, `"minimal"`
    pub sound_set: String,
    pub startup_sound: bool,
}

impl Default for DisplaySettingsState {
    fn default() -> Self {
        Self {
            theme: "light".to_string(),
            hud_style: "standard".to_string(),
            feedback_motion: "system".to_string(),
            live_caption: true,
            partial_caption: true,
            caption_position: "top".to_string(),
            sounds: true,
            volume: 70,
            sound_set: "classic".to_string(),
            startup_sound: false,
        }
    }
}

/// Which text input field is currently focused in the AI formatting settings view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormatTextField {
    BaseUrl,
    Model,
    ApiKey,
}

/// Generic AI formatting `[format]` + Edit mode + logging settings.
#[derive(Debug, Clone)]
pub struct FormatSettingsState {
    /// `"local-tier0"`, `"openai-compat"`, `"anthropic"`, `"chatgpt"`
    pub provider: String,
    pub base_url: String,
    pub model: String,
    pub api_key: String,
    /// ChatGPT login only
    pub fast: bool,
    pub save_history: bool,
    pub edit_mode: bool,
    pub usage_log: bool,
}

impl Default for FormatSettingsState {
    fn default() -> Self {
        Self {
            provider: "local-tier0".to_string(),
            base_url: String::new(),
            model: String::new(),
            api_key: String::new(),
            fast: false,
            save_history: false,
            edit_mode: true,
            usage_log: false,
        }
    }
}

/// Real on-disk / downloadable model entry displayed in the Model Hub.
#[derive(Debug, Clone)]
pub struct ModelCardState {
    pub id: String,
    pub name: String,
    pub engine_kind: String,
    pub size_label: String,
    pub description: String,
    pub installed: bool,
    pub downloading_pct: Option<u8>,
    pub recommended: bool,
}

/// A model entry discovered automatically from the provider's `/models` endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AvailableModel {
    pub id: String,
    pub label: String,
}

/// Live authentication status for "Sign in with ChatGPT".
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChatGptAuthState {
    pub signed_in: bool,
    pub signing_in: bool,
    pub email: String,
    pub plan_usage: bool,
}

/// Commands emitted from the production GPUI shell to the live desktop backend.
#[derive(Debug, Clone)]
pub enum DesktopCommand {
    StartRecording,
    StopAndRecognize,
    ToggleRecording,
    CancelRecording,
    SelectInputDevice(String),
    RefreshDevices,
    SelectModel(String),
    DownloadModel(String),
    UpdateVad(VadSettingsState),
    ResetVad,
    UpdateInput(InputSettingsState),
    UpdateDisplay(DisplaySettingsState),
    UpdateFormat(FormatSettingsState),
    FetchFormatModels(FormatSettingsState),
    TestFormatConnection(FormatSettingsState),
    ChatGptSignIn,
    ChatGptSignOut,
    CopyText(String),
    ClearHistory,
    ShowMainWindow,
    QuitApp,
}

#[derive(Debug, Clone)]
pub struct DesktopAppState {
    pub route: AppRoute,
    pub is_listening: bool,
    pub is_recognizing: bool,
    pub status_label: String,
    pub active_model_id: String,
    pub live_rms: f32,
    pub live_peak: f32,
    pub is_speech_detected: bool,
    pub waveform_bars: [f32; 24],
    pub partial_transcript: String,
    pub last_transcript: String,
    pub notice_message: Option<String>,
    pub notice_is_error: bool,
    pub available_devices: Vec<String>,
    pub selected_device: String,
    pub overlay_visible: bool,
    pub has_latency_sample: bool,
    pub last_vad_ms: f32,
    pub last_asr_ms: f32,
    pub last_format_ms: f32,
    pub last_paste_ms: f32,
    pub input: InputSettingsState,
    pub display: DisplaySettingsState,
    pub format: FormatSettingsState,
    pub format_models: Vec<AvailableModel>,
    pub format_models_loading: bool,
    pub format_models_error: Option<String>,
    pub chatgpt_auth: ChatGptAuthState,
    pub vad: VadSettingsState,
    pub models: Vec<ModelCardState>,
    pub history: Vec<HistoryItem>,
}

impl Default for DesktopAppState {
    fn default() -> Self {
        Self {
            route: AppRoute::Dashboard,
            is_listening: false,
            is_recognizing: false,
            status_label: "待機中".to_string(),
            active_model_id: "haas-ja-v1.0:q4_k".to_string(),
            live_rms: 0.0,
            live_peak: 0.0,
            is_speech_detected: false,
            waveform_bars: [0.0; 24],
            partial_transcript: String::new(),
            last_transcript: String::new(),
            notice_message: None,
            notice_is_error: false,
            available_devices: vec!["システム既定のマイク".to_string()],
            selected_device: "システム既定のマイク".to_string(),
            overlay_visible: false,
            has_latency_sample: false,
            last_vad_ms: 0.0,
            last_asr_ms: 0.0,
            last_format_ms: 0.0,
            last_paste_ms: 0.0,
            input: InputSettingsState::default(),
            display: DisplaySettingsState::default(),
            format: FormatSettingsState::default(),
            format_models: Vec::new(),
            format_models_loading: false,
            format_models_error: None,
            chatgpt_auth: ChatGptAuthState::default(),
            vad: VadSettingsState::default(),
            models: Vec::new(),
            history: Vec::new(),
        }
    }
}

pub struct DesktopAppShell {
    pub state: DesktopAppState,
    pub history_filter: HistoryFilter,
    pub last_copied_index: Option<usize>,
    pub focus_handle: FocusHandle,
    pub base_url_input: Entity<TextInput>,
    pub api_key_input: Entity<TextInput>,
    pub model_input: Entity<TextInput>,
    pub recording_hotkey: bool,
    pub show_api_key: bool,
    focused_once: bool,
    notice_seq: u64,
    last_notice_seen: Option<String>,
    route_slide_spring: SpringState,
    route_alpha_spring: SpringState,
    route_animating: bool,
    _input_subscriptions: Vec<Subscription>,
    on_command: Option<Box<dyn Fn(UiCommand) + 'static>>,
    on_desktop_command: Option<Box<dyn Fn(DesktopCommand) + 'static>>,
}

impl DesktopAppShell {
    pub fn new(state: DesktopAppState, cx: &mut Context<Self>) -> Self {
        let (url_ph, key_ph, model_ph) = format_field_placeholders(&state.format.provider);
        let base_url_input =
            cx.new(|cx| TextInput::new(state.format.base_url.clone(), url_ph, false, cx));
        let api_key_input =
            cx.new(|cx| TextInput::new(state.format.api_key.clone(), key_ph, true, cx));
        let model_input =
            cx.new(|cx| TextInput::new(state.format.model.clone(), model_ph, false, cx));

        let sub_url = cx.subscribe(
            &base_url_input,
            |this, _input, event: &TextInputEvent, cx| {
                this.on_format_input_event(FormatTextField::BaseUrl, event, cx);
            },
        );
        let sub_key = cx.subscribe(
            &api_key_input,
            |this, _input, event: &TextInputEvent, cx| {
                this.on_format_input_event(FormatTextField::ApiKey, event, cx);
            },
        );
        let sub_model = cx.subscribe(&model_input, |this, _input, event: &TextInputEvent, cx| {
            this.on_format_input_event(FormatTextField::Model, event, cx);
        });

        Self {
            state,
            history_filter: HistoryFilter::All,
            last_copied_index: None,
            focus_handle: cx.focus_handle(),
            base_url_input,
            api_key_input,
            model_input,
            recording_hotkey: false,
            show_api_key: false,
            focused_once: false,
            notice_seq: 0,
            last_notice_seen: None,
            route_slide_spring: SpringState::new(0.0, SpringPreset::ExpressiveFastSpatial),
            route_alpha_spring: SpringState::new(1.0, SpringPreset::ExpressiveFastEffects),
            route_animating: false,
            _input_subscriptions: vec![sub_url, sub_key, sub_model],
            on_command: None,
            on_desktop_command: None,
        }
    }

    fn schedule_notice_dismiss(&mut self, is_error: bool, cx: &mut Context<Self>) {
        self.notice_seq = self.notice_seq.wrapping_add(1);
        let seq = self.notice_seq;
        let ttl = if is_error {
            Duration::from_secs(7)
        } else {
            Duration::from_secs(4)
        };
        cx.spawn(async move |weak, cx| {
            cx.background_executor().timer(ttl).await;
            let _ = weak.update(cx, |this, cx| {
                if this.notice_seq == seq && this.state.notice_message.is_some() {
                    this.state.notice_message = None;
                    this.state.notice_is_error = false;
                    this.last_notice_seen = None;
                    cx.notify();
                }
            });
        })
        .detach();
    }

    pub fn format_field_mut(&mut self, field: FormatTextField) -> &mut String {
        match field {
            FormatTextField::BaseUrl => &mut self.state.format.base_url,
            FormatTextField::Model => &mut self.state.format.model,
            FormatTextField::ApiKey => &mut self.state.format.api_key,
        }
    }

    pub fn format_input(&self, field: FormatTextField) -> &Entity<TextInput> {
        match field {
            FormatTextField::BaseUrl => &self.base_url_input,
            FormatTextField::Model => &self.model_input,
            FormatTextField::ApiKey => &self.api_key_input,
        }
    }

    pub fn is_format_input_focused(&self, window: &Window, cx: &Context<Self>) -> bool {
        self.base_url_input.focus_handle(cx).is_focused(window)
            || self.api_key_input.focus_handle(cx).is_focused(window)
            || self.model_input.focus_handle(cx).is_focused(window)
    }

    pub fn sync_format_inputs(&self, cx: &mut Context<Self>) {
        let (url_ph, key_ph, model_ph) = format_field_placeholders(&self.state.format.provider);
        let base_url = self.state.format.base_url.clone();
        let api_key = self.state.format.api_key.clone();
        let model = self.state.format.model.clone();
        let masked = !self.show_api_key;

        self.base_url_input.update(cx, |input, cx| {
            input.set_placeholder(url_ph, cx);
            if !input.is_composing() {
                input.set_text_silent(base_url, cx);
            }
        });
        self.api_key_input.update(cx, |input, cx| {
            input.set_placeholder(key_ph, cx);
            input.set_masked(masked, cx);
            if !input.is_composing() {
                input.set_text_silent(api_key, cx);
            }
        });
        self.model_input.update(cx, |input, cx| {
            input.set_placeholder(model_ph, cx);
            if !input.is_composing() {
                input.set_text_silent(model, cx);
            }
        });
    }

    fn on_format_input_event(
        &mut self,
        field: FormatTextField,
        event: &TextInputEvent,
        cx: &mut Context<Self>,
    ) {
        match event {
            TextInputEvent::Changed(value) => {
                *self.format_field_mut(field) = value.clone();
                self.dispatch_desktop(DesktopCommand::UpdateFormat(self.state.format.clone()));
                cx.notify();
            }
            TextInputEvent::Submitted(value) => {
                *self.format_field_mut(field) = value.clone();
                self.dispatch_desktop(DesktopCommand::UpdateFormat(self.state.format.clone()));
                if matches!(field, FormatTextField::BaseUrl | FormatTextField::ApiKey) {
                    self.request_format_models(cx);
                } else {
                    cx.notify();
                }
            }
            TextInputEvent::Cancelled => {
                self.dispatch_desktop(DesktopCommand::UpdateFormat(self.state.format.clone()));
                if matches!(field, FormatTextField::BaseUrl | FormatTextField::ApiKey) {
                    self.request_format_models(cx);
                } else {
                    cx.notify();
                }
            }
        }
    }

    pub fn request_format_models(&mut self, cx: &mut Context<Self>) {
        if self.state.format.provider == "local-tier0" {
            self.state.format_models.clear();
            self.state.format_models_loading = false;
            self.state.format_models_error = None;
            cx.notify();
            return;
        }
        if self.state.format.provider == "chatgpt" && !self.state.chatgpt_auth.signed_in {
            self.state.format_models.clear();
            self.state.format_models_loading = false;
            self.state.format_models_error = None;
            cx.notify();
            return;
        }
        if self.state.format.provider == "openai-compat"
            && self.state.format.base_url.trim().is_empty()
        {
            self.state.format_models.clear();
            self.state.format_models_loading = false;
            self.state.format_models_error = None;
            cx.notify();
            return;
        }
        self.state.format_models_loading = true;
        self.state.format_models_error = None;
        self.dispatch_desktop(DesktopCommand::FetchFormatModels(self.state.format.clone()));
        cx.notify();
    }

    pub fn paste_into_format_field(
        &mut self,
        field: FormatTextField,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let input = self.format_input(field).clone();
        let focus_handle = input.focus_handle(cx);
        window.focus(&focus_handle, cx);
        input.update(cx, |input, cx| {
            input.paste_from_clipboard(window, cx);
        });
        *self.format_field_mut(field) = input.read(cx).text().to_string();
        if matches!(field, FormatTextField::BaseUrl | FormatTextField::ApiKey) {
            self.request_format_models(cx);
        }
    }

    pub fn clear_format_field(
        &mut self,
        field: FormatTextField,
        window: &Window,
        cx: &mut Context<Self>,
    ) {
        let input = self.format_input(field).clone();
        input.update(cx, |input, cx| {
            input.clear(window, cx);
        });
        *self.format_field_mut(field) = input.read(cx).text().to_string();
        if matches!(field, FormatTextField::BaseUrl | FormatTextField::ApiKey) {
            self.request_format_models(cx);
        }
    }

    pub fn handle_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let key = event.keystroke.key.as_str();
        let mods = &event.keystroke.modifiers;

        if self.recording_hotkey {
            if key == "escape" {
                self.recording_hotkey = false;
                cx.notify();
                return;
            }
            if is_modifier_only_key(key) {
                return;
            }
            let formatted = format_hotkey(key, mods);
            if !formatted.is_empty() {
                self.state.input.hotkey = formatted;
                self.recording_hotkey = false;
                self.dispatch_desktop(DesktopCommand::UpdateInput(self.state.input.clone()));
                cx.notify();
            }
            return;
        }

        if self.is_format_input_focused(window, cx) {
            return;
        }

        if (mods.control || mods.platform) && key.eq_ignore_ascii_case("q") {
            self.dispatch_desktop(DesktopCommand::QuitApp);
            return;
        }
        if (mods.control || mods.platform) && !mods.alt && !mods.shift {
            if let Some(target_route) = route_for_digit(key) {
                self.navigate_to(target_route, cx);
                return;
            }
        }
        if key == "escape" && self.state.is_listening {
            self.cancel_listening(cx);
            return;
        }
        if key == "enter" && self.state.is_listening {
            self.confirm_listening(cx);
            return;
        }
        if !is_modifier_only_key(key) {
            let pressed = format_hotkey(key, mods);
            if !pressed.is_empty() && pressed.eq_ignore_ascii_case(&self.state.input.hotkey) {
                self.toggle_listening(cx);
            }
        }
    }

    pub fn navigate_to(&mut self, next_route: AppRoute, cx: &mut Context<Self>) {
        if self.state.route == next_route {
            return;
        }
        self.recording_hotkey = false;
        let cur_idx = route_index(self.state.route) as f32;
        let next_idx = route_index(next_route) as f32;
        let direction = if next_idx >= cur_idx { 1.0 } else { -1.0 };

        self.state.route = next_route;
        if next_route == AppRoute::AiEdit
            && self.state.format_models.is_empty()
            && !self.state.format_models_loading
        {
            self.request_format_models(cx);
        }
        // M3E Shared-Axis Y spring entry: subtle 18px slide + crisp fade-in
        self.route_slide_spring.value = direction * 18.0;
        self.route_slide_spring.velocity = 0.0;
        self.route_slide_spring.set_target(0.0);

        self.route_alpha_spring.value = 0.20;
        self.route_alpha_spring.velocity = 0.0;
        self.route_alpha_spring.set_target(1.0);

        if !self.route_animating {
            self.route_animating = true;
            cx.spawn(async move |weak, cx| loop {
                cx.background_executor()
                    .timer(Duration::from_millis(16))
                    .await;
                let mut keep_going = false;
                let _ = weak.update(cx, |this, cx| {
                    this.route_slide_spring.step(1.0 / 60.0);
                    this.route_alpha_spring.step(1.0 / 60.0);
                    let settled = this.route_slide_spring.is_settled()
                        && this.route_alpha_spring.is_settled();
                    if settled {
                        this.route_animating = false;
                    } else {
                        keep_going = true;
                    }
                    cx.notify();
                });
                if !keep_going {
                    break;
                }
            })
            .detach();
        }
        cx.notify();
    }

    pub fn with_command_handler(mut self, handler: impl Fn(UiCommand) + 'static) -> Self {
        self.on_command = Some(Box::new(handler));
        self
    }

    pub fn with_desktop_command_handler(
        mut self,
        handler: impl Fn(DesktopCommand) + 'static,
    ) -> Self {
        self.on_desktop_command = Some(Box::new(handler));
        self
    }

    pub fn dispatch_command(&self, cmd: UiCommand) {
        if let Some(ref handler) = self.on_command {
            handler(cmd);
        }
    }

    pub fn dispatch_desktop(&self, cmd: DesktopCommand) {
        if let Some(ref handler) = self.on_desktop_command {
            handler(cmd);
        }
    }

    pub fn apply_state_update(
        &mut self,
        f: impl FnOnce(&mut DesktopAppState),
        cx: &mut Context<Self>,
    ) {
        let prev_ptr = self
            .state
            .notice_message
            .as_ref()
            .map(|s| s.as_ptr() as usize);
        f(&mut self.state);
        let next_ptr = self
            .state
            .notice_message
            .as_ref()
            .map(|s| s.as_ptr() as usize);

        if self.state.notice_message.is_some() {
            if self.state.notice_message != self.last_notice_seen || next_ptr != prev_ptr {
                self.last_notice_seen = self.state.notice_message.clone();
                self.schedule_notice_dismiss(self.state.notice_is_error, cx);
            }
        } else if self.last_notice_seen.is_some() {
            self.notice_seq = self.notice_seq.wrapping_add(1);
            self.last_notice_seen = None;
        }
        self.sync_format_inputs(cx);
        cx.notify();
    }

    pub fn confirm_listening(&mut self, cx: &mut Context<Self>) {
        if self.state.is_recognizing || !self.state.is_listening {
            return;
        }
        self.dispatch_command(UiCommand::ConfirmUtterance);
        self.dispatch_desktop(DesktopCommand::StopAndRecognize);
        cx.notify();
    }

    pub fn toggle_listening(&mut self, cx: &mut Context<Self>) {
        if self.state.is_recognizing {
            return;
        }
        if self.state.is_listening {
            self.confirm_listening(cx);
        } else {
            self.dispatch_command(UiCommand::StartRecording);
            self.dispatch_desktop(DesktopCommand::StartRecording);
            cx.notify();
        }
    }

    pub fn cancel_listening(&mut self, cx: &mut Context<Self>) {
        self.dispatch_command(UiCommand::CancelSession);
        self.dispatch_desktop(DesktopCommand::CancelRecording);
        cx.notify();
    }
}

impl Render for DesktopAppShell {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if !self.focused_once {
            self.focused_once = true;
            window.focus(&self.focus_handle, cx);
        }
        let theme = M3ETheme::current(cx);
        let c = theme.colors;

        let destinations = vec![
            M3RailDestination {
                id: "dashboard".into(),
                label: "ホーム".into(),
                icon: IconKind::Mic,
            },
            M3RailDestination {
                id: "input".into(),
                label: "入力".into(),
                icon: IconKind::Keyboard,
            },
            M3RailDestination {
                id: "display".into(),
                label: "表示と音".into(),
                icon: IconKind::Display,
            },
            M3RailDestination {
                id: "models".into(),
                label: "音声認識".into(),
                icon: IconKind::AudioWave,
            },
            M3RailDestination {
                id: "ai_edit".into(),
                label: "AI整形".into(),
                icon: IconKind::Sparkle,
            },
            M3RailDestination {
                id: "history".into(),
                label: "履歴".into(),
                icon: IconKind::History,
            },
        ];

        let selected_idx = route_index(self.state.route);

        let body = match self.state.route {
            AppRoute::Dashboard => dashboard::render_dashboard(&self.state, cx).into_any_element(),
            AppRoute::Input => settings::render_settings(self, cx).into_any_element(),
            AppRoute::Display => display::render_display(&self.state, cx).into_any_element(),
            AppRoute::Models => models::render_models(&self.state, cx).into_any_element(),
            AppRoute::AiEdit => ai_edit::render_ai_edit(self, cx).into_any_element(),
            AppRoute::History => history::render_history(self, cx).into_any_element(),
        };

        let is_dark = theme.is_dark();
        let nav_view = cx.entity();
        let theme_view = cx.entity();

        let mut content_col = div()
            .id("main-content-scroll")
            .flex()
            .flex_col()
            .flex_1()
            .overflow_y_scroll()
            .p(px(24.0))
            .gap(px(16.0))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(12.0))
                            // Hinomaru red emblem dot
                            .child(
                                div()
                                    .w(px(14.0))
                                    .h(px(14.0))
                                    .rounded(px(999.0))
                                    .bg(c.primary),
                            )
                            .child(
                                div()
                                    .text_size(theme.typography.headline_medium.font_size)
                                    .child("OpenHinoVoice"),
                            )
                            .child(
                                div()
                                    .px(px(10.0))
                                    .py(px(4.0))
                                    .rounded(px(999.0))
                                    .bg(if self.state.is_listening {
                                        c.primary
                                    } else {
                                        c.surface_container_high
                                    })
                                    .text_color(if self.state.is_listening {
                                        c.on_primary
                                    } else {
                                        c.on_surface_variant
                                    })
                                    .text_size(theme.typography.label_medium.font_size)
                                    .child(format!(
                                        "{} · キー {}",
                                        self.state.status_label, self.state.input.hotkey
                                    )),
                            ),
                    )
                    .child(
                        div().flex().items_center().gap(px(10.0)).child(
                            M3IconButton::new(
                                "theme-toggle",
                                if is_dark {
                                    IconKind::Sun
                                } else {
                                    IconKind::Moon
                                },
                            )
                            .active(is_dark)
                            .on_click(move |_, _, cx| {
                                let next_dark = !is_dark;
                                let next = if next_dark {
                                    ThemeMode::Dark
                                } else {
                                    ThemeMode::Light
                                };
                                let seed = M3ETheme::current(cx).seed;
                                cx.set_global(M3ETheme::from_seed(seed, next));
                                theme_view.update(cx, |this, cx| {
                                    this.state.display.theme = if next_dark {
                                        "dark".to_string()
                                    } else {
                                        "light".to_string()
                                    };
                                    this.dispatch_desktop(DesktopCommand::UpdateDisplay(
                                        this.state.display.clone(),
                                    ));
                                    cx.notify();
                                });
                            }),
                        ),
                    ),
            );

        if let Some(ref msg) = self.state.notice_message {
            let banner_bg = if self.state.notice_is_error {
                c.error_container
            } else {
                c.inverse_surface
            };
            let banner_fg = if self.state.notice_is_error {
                c.on_error_container
            } else {
                c.inverse_on_surface
            };
            content_col = content_col.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(12.0))
                    .px(px(16.0))
                    .py(px(10.0))
                    .rounded(px(14.0))
                    .bg(banner_bg)
                    .text_color(banner_fg)
                    .child(
                        div()
                            .text_size(theme.typography.body_medium.font_size)
                            .child(msg.clone()),
                    )
                    .child(
                        div()
                            .id("dismiss-notice")
                            .px(px(8.0))
                            .py(px(4.0))
                            .rounded(px(8.0))
                            .cursor_pointer()
                            .text_size(theme.typography.label_medium.font_size)
                            .text_color(banner_fg)
                            .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
                                this.notice_seq = this.notice_seq.wrapping_add(1);
                                this.state.notice_message = None;
                                this.state.notice_is_error = false;
                                this.last_notice_seen = None;
                                cx.notify();
                            }))
                            .child("×"),
                    ),
            );
        }

        let slide_offset = self.route_slide_spring.value;
        let alpha = self.route_alpha_spring.value.clamp(0.0, 1.0);
        let animated_body = div()
            .flex()
            .flex_col()
            .w_full()
            .max_w(px(880.0))
            .opacity(alpha)
            .mt(px(slide_offset.max(0.0)))
            .mb(px((-slide_offset).max(0.0)))
            .child(body);

        content_col = content_col.child(animated_body);

        div()
            .flex()
            .size_full()
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::handle_key_down))
            .bg(c.surface)
            .text_color(c.on_surface)
            .child(M3NavigationRail::new(destinations, selected_idx).on_select(
                move |idx, _window, cx| {
                    let next_route = match idx {
                        0 => AppRoute::Dashboard,
                        1 => AppRoute::Input,
                        2 => AppRoute::Display,
                        3 => AppRoute::Models,
                        4 => AppRoute::AiEdit,
                        5 => AppRoute::History,
                        _ => AppRoute::Dashboard,
                    };
                    nav_view.update(cx, |this, cx| {
                        this.navigate_to(next_route, cx);
                    });
                },
            ))
            .child(content_col)
    }
}

fn route_for_digit(key: &str) -> Option<AppRoute> {
    match key {
        "1" => Some(AppRoute::Dashboard),
        "2" => Some(AppRoute::Input),
        "3" => Some(AppRoute::Display),
        "4" => Some(AppRoute::Models),
        "5" => Some(AppRoute::AiEdit),
        "6" => Some(AppRoute::History),
        _ => None,
    }
}

fn format_field_placeholders(provider: &str) -> (&'static str, &'static str, &'static str) {
    match provider {
        "anthropic" => (
            "https://api.anthropic.com/v1",
            "API キーを入力",
            "モデル名を入力または下の候補から選択",
        ),
        "chatgpt" => (
            "https://api.example.com/v1 / http://127.0.0.1:8080/v1",
            "API キーを入力",
            "下の候補から選択",
        ),
        _ => (
            "https://api.example.com/v1 / http://127.0.0.1:8080/v1",
            "ローカル接続で不要な場合は空欄",
            "モデル名を入力または下の候補から選択",
        ),
    }
}

fn route_index(route: AppRoute) -> usize {
    match route {
        AppRoute::Dashboard => 0,
        AppRoute::Input => 1,
        AppRoute::Display => 2,
        AppRoute::Models => 3,
        AppRoute::AiEdit => 4,
        AppRoute::History => 5,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_digit_shortcuts_match_navigation_rail_order() {
        let expected = [
            ("1", AppRoute::Dashboard, 0),
            ("2", AppRoute::Input, 1),
            ("3", AppRoute::Display, 2),
            ("4", AppRoute::Models, 3),
            ("5", AppRoute::AiEdit, 4),
            ("6", AppRoute::History, 5),
        ];
        for (digit, route, idx) in expected {
            assert_eq!(route_for_digit(digit), Some(route));
            assert_eq!(route_index(route), idx);
        }
        assert_eq!(route_for_digit("0"), None);
        assert_eq!(route_for_digit("7"), None);
    }
}
