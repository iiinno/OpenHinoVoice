//! Main GPUI Desktop Window Shell with M3E Navigation Rail and view routing.

use gpui::{div, prelude::*, px, ClickEvent, Context, IntoElement, Render, Window};
use ohv_core::UiCommand;
use ohv_m3e_theme::{
    M3Button, M3ButtonVariant, M3ETheme, M3NavigationRail, M3RailDestination, ThemeMode,
};

use crate::views::{dashboard, history, models, settings};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AppRoute {
    #[default]
    Dashboard,
    History,
    Models,
    Settings,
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
            preroll_ms: 250.0,
            silence_close_ms: 420.0,
            speech_ratio: 2.2,
            min_speech_rms: 0.008,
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

/// Commands emitted from the production GPUI shell to the live desktop backend.
#[derive(Debug, Clone)]
pub enum DesktopCommand {
    StartRecording,
    StopAndRecognize,
    CancelRecording,
    SelectInputDevice(String),
    RefreshDevices,
    SelectModel(String),
    DownloadModel(String),
    UpdateVad(VadSettingsState),
    ResetVad,
    SetAutoCopy(bool),
    SetAutoPaste(bool),
    SetDarkMode(bool),
    CopyText(String),
    ClearHistory,
    ToggleOverlayWindow,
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
    pub auto_copy: bool,
    pub auto_paste: bool,
    pub overlay_visible: bool,
    pub has_latency_sample: bool,
    pub last_vad_ms: f32,
    pub last_asr_ms: f32,
    pub last_format_ms: f32,
    pub last_paste_ms: f32,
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
            active_model_id: "speech-kotoba-whisper-v2.0-q5".to_string(),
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
            auto_copy: true,
            auto_paste: true,
            overlay_visible: false,
            has_latency_sample: false,
            last_vad_ms: 0.0,
            last_asr_ms: 0.0,
            last_format_ms: 0.0,
            last_paste_ms: 0.0,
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
    on_command: Option<Box<dyn Fn(UiCommand) + 'static>>,
    on_desktop_command: Option<Box<dyn Fn(DesktopCommand) + 'static>>,
}

impl DesktopAppShell {
    pub fn new(state: DesktopAppState) -> Self {
        Self {
            state,
            history_filter: HistoryFilter::All,
            last_copied_index: None,
            on_command: None,
            on_desktop_command: None,
        }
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
        f(&mut self.state);
        cx.notify();
    }

    pub fn toggle_listening(&mut self, cx: &mut Context<Self>) {
        if self.state.is_recognizing {
            return;
        }
        if self.state.is_listening {
            self.dispatch_command(UiCommand::ConfirmUtterance);
            self.dispatch_desktop(DesktopCommand::StopAndRecognize);
        } else {
            self.dispatch_command(UiCommand::StartRecording);
            self.dispatch_desktop(DesktopCommand::StartRecording);
        }
        cx.notify();
    }

    pub fn cancel_listening(&mut self, cx: &mut Context<Self>) {
        self.dispatch_command(UiCommand::CancelSession);
        self.dispatch_desktop(DesktopCommand::CancelRecording);
        cx.notify();
    }
}

impl Render for DesktopAppShell {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = M3ETheme::current(cx);
        let c = theme.colors;

        let destinations = vec![
            M3RailDestination {
                id: "dashboard".into(),
                label: "ホーム".into(),
                badge: Some(if self.state.is_listening { "●" } else { "○" }.into()),
            },
            M3RailDestination {
                id: "history".into(),
                label: "履歴".into(),
                badge: Some("≡".into()),
            },
            M3RailDestination {
                id: "models".into(),
                label: "モデル".into(),
                badge: Some("⚡".into()),
            },
            M3RailDestination {
                id: "settings".into(),
                label: "設定".into(),
                badge: Some("⚙".into()),
            },
        ];

        let selected_idx = match self.state.route {
            AppRoute::Dashboard => 0,
            AppRoute::History => 1,
            AppRoute::Models => 2,
            AppRoute::Settings => 3,
        };

        let body = match self.state.route {
            AppRoute::Dashboard => dashboard::render_dashboard(&self.state, cx).into_any_element(),
            AppRoute::History => history::render_history(self, cx).into_any_element(),
            AppRoute::Models => models::render_models(&self.state, cx).into_any_element(),
            AppRoute::Settings => settings::render_settings(&self.state, cx).into_any_element(),
        };

        let is_dark = theme.is_dark();
        let nav_view = cx.entity();
        let theme_view = cx.entity();

        let mut content_col = div()
            .flex()
            .flex_col()
            .flex_1()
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
                            .child(
                                div()
                                    .text_size(theme.typography.headline_medium.font_size)
                                    .child("OpenHinoVoice v1.0"),
                            )
                            .child(
                                div()
                                    .px(px(10.0))
                                    .py(px(4.0))
                                    .rounded(px(999.0))
                                    .bg(if self.state.is_listening {
                                        c.primary_container
                                    } else {
                                        c.surface_container_high
                                    })
                                    .text_color(if self.state.is_listening {
                                        c.on_primary_container
                                    } else {
                                        c.on_surface_variant
                                    })
                                    .text_size(theme.typography.label_medium.font_size)
                                    .child(self.state.status_label.clone()),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .child(
                                M3Button::new(
                                    "toggle-overlay",
                                    if self.state.overlay_visible {
                                        "オーバーレイ非表示"
                                    } else {
                                        "オーバーレイ表示"
                                    },
                                )
                                .variant(M3ButtonVariant::Outlined)
                                .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
                                    this.dispatch_desktop(DesktopCommand::ToggleOverlayWindow);
                                    cx.notify();
                                })),
                            )
                            .child(
                                M3Button::new(
                                    "theme-toggle",
                                    if is_dark { "ライト" } else { "ダーク" },
                                )
                                .variant(M3ButtonVariant::Tonal)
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
                                        this.dispatch_desktop(DesktopCommand::SetDarkMode(
                                            next_dark,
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
                c.secondary_container
            };
            let banner_fg = if self.state.notice_is_error {
                c.on_error_container
            } else {
                c.on_secondary_container
            };
            content_col = content_col.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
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
                        M3Button::new("dismiss-notice", "閉じる")
                            .variant(M3ButtonVariant::Text)
                            .on_click(cx.listener(|this, _ev: &ClickEvent, _w, cx| {
                                this.state.notice_message = None;
                                this.state.notice_is_error = false;
                                cx.notify();
                            })),
                    ),
            );
        }

        content_col = content_col.child(body);

        div()
            .flex()
            .size_full()
            .bg(c.surface)
            .text_color(c.on_surface)
            .child(
                M3NavigationRail::new(destinations, selected_idx).on_select(
                    move |idx, _window, cx| {
                        let next_route = match idx {
                            0 => AppRoute::Dashboard,
                            1 => AppRoute::History,
                            2 => AppRoute::Models,
                            3 => AppRoute::Settings,
                            _ => AppRoute::Dashboard,
                        };
                        nav_view.update(cx, |this, cx| {
                            if this.state.route != next_route {
                                this.state.route = next_route;
                                cx.notify();
                            }
                        });
                    },
                ),
            )
            .child(content_col)
    }
}
