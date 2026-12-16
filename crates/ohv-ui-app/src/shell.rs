//! Main GPUI Desktop Window Shell with M3E Navigation Rail and view routing.

use gpui::{div, prelude::*, px, Context, IntoElement, Render, Window};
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

#[derive(Debug, Clone)]
pub struct DesktopAppState {
    pub route: AppRoute,
    pub is_listening: bool,
    pub active_model_id: String,
    pub last_vad_ms: f32,
    pub last_asr_ms: f32,
    pub last_format_ms: f32,
    pub last_paste_ms: f32,
    pub vad: VadSettingsState,
    pub history: Vec<HistoryItem>,
}

impl Default for DesktopAppState {
    fn default() -> Self {
        Self {
            route: AppRoute::Dashboard,
            is_listening: false,
            active_model_id: "haas-ja-v1.0-ternary".to_string(),
            last_vad_ms: 4.2,
            last_asr_ms: 68.5,
            last_format_ms: 0.4,
            last_paste_ms: 8.1,
            vad: VadSettingsState::default(),
            history: Vec::new(),
        }
    }
}

pub struct DesktopAppShell {
    pub state: DesktopAppState,
}

impl DesktopAppShell {
    pub fn new(state: DesktopAppState) -> Self {
        Self { state }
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
                badge: Some("●".into()),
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
            AppRoute::History => history::render_history(&self.state, cx).into_any_element(),
            AppRoute::Models => models::render_models(&self.state, cx).into_any_element(),
            AppRoute::Settings => settings::render_settings(&self.state, cx).into_any_element(),
        };

        let is_dark = theme.is_dark();

        div()
            .flex()
            .size_full()
            .bg(c.surface)
            .text_color(c.on_surface)
            .child(M3NavigationRail::new(destinations, selected_idx))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .flex_1()
                    .p(px(24.0))
                    .gap(px(20.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_size(theme.typography.headline_medium.font_size)
                                    .child("OpenHinoVoice v1.0"),
                            )
                            .child(
                                M3Button::new(
                                    "theme-toggle",
                                    if is_dark { "ライト" } else { "ダーク" },
                                )
                                .variant(M3ButtonVariant::Tonal)
                                .on_click(move |_, _, cx| {
                                    let next = if is_dark {
                                        ThemeMode::Light
                                    } else {
                                        ThemeMode::Dark
                                    };
                                    let seed = M3ETheme::current(cx).seed;
                                    cx.set_global(M3ETheme::from_seed(seed, next));
                                }),
                            ),
                    )
                    .child(body),
            )
    }
}
