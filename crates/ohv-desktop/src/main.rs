//! OpenHinoVoice v1.0 native GPUI 0.3 + Material 3 Expressive desktop entry point.

mod runtime;

use gpui::{
    div, prelude::*, px, size, App, Application, Bounds, Context, Entity, IntoElement, Render,
    TitlebarOptions, Window, WindowBounds, WindowOptions,
};
use ohv_m3e_theme::M3ETheme;
use ohv_ui_app::{DesktopAppShell, DesktopAppState};
use ohv_ui_overlay::pill::{OverlayEvent, VoiceOverlayPill};

use crate::runtime::{apply_event_to_app_state, DesktopRuntime};

struct OverlayDemoHost {
    live_pill: Entity<VoiceOverlayPill>,
    committed_pill: Entity<VoiceOverlayPill>,
}

impl OverlayDemoHost {
    fn new(cx: &mut Context<Self>) -> Self {
        let live_pill = cx.new(|_cx| {
            let mut pill = VoiceOverlayPill::new();
            pill.apply_event(OverlayEvent::PartialUpdated {
                text: "聞いています — GPUI + M3E オーバーレイ確認中".to_string(),
                infer_ms: Some(18.2),
            });
            for _ in 0..120 {
                pill.tick(1.0 / 120.0, 0.052);
            }
            pill
        });

        let committed_pill = cx.new(|_cx| {
            let mut pill = VoiceOverlayPill::new();
            pill.apply_event(OverlayEvent::Committed {
                text: "OpenHinoVoice v1.0 の音声認識が完了しました。".to_string(),
                total_ms: 42.3,
            });
            for _ in 0..120 {
                pill.tick(1.0 / 120.0, 0.0);
            }
            pill
        });

        Self {
            live_pill,
            committed_pill,
        }
    }
}

impl Render for OverlayDemoHost {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = M3ETheme::current(cx);
        let c = theme.colors;

        div()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap(px(16.0))
            .size_full()
            .bg(c.surface)
            .child(self.live_pill.clone())
            .child(self.committed_pill.clone())
    }
}

fn main() {
    let overlay_demo = std::env::args().any(|arg| arg == "--overlay-demo");

    Application::new().run(move |cx: &mut App| {
        cx.set_global(M3ETheme::dark());

        if overlay_demo {
            let bounds = Bounds::centered(None, size(px(620.0), px(180.0)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("OpenHinoVoice v1.0 — Overlay Demo".into()),
                    ..Default::default()
                }),
                window_min_size: Some(size(px(480.0), px(140.0))),
                ..Default::default()
            };
            let _ = cx.open_window(options, |_window, cx| cx.new(OverlayDemoHost::new));
        } else {
            let mut rt = DesktopRuntime::new();
            rt.update_foreground_context("Code.exe", "OpenHinoVoice — GPUI");
            let mut app_state = DesktopAppState::default();
            for ev in rt.drain_events() {
                apply_event_to_app_state(&mut app_state, &ev);
            }

            let bounds = Bounds::centered(None, size(px(1080.0), px(720.0)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("OpenHinoVoice v1.0".into()),
                    ..Default::default()
                }),
                window_min_size: Some(size(px(840.0), px(560.0))),
                ..Default::default()
            };
            let _ = cx.open_window(options, |_window, cx| {
                cx.new(|_cx| DesktopAppShell::new(app_state))
            });
        }

        cx.activate(true);
    });
}
