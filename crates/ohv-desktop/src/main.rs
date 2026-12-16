//! OpenHinoVoice v1.0 native GPUI 0.3 + Material 3 Expressive desktop entry point.

mod runtime;

use gpui::{
    div, prelude::*, px, size, App, Bounds, Context, Entity, IntoElement, Render, TitlebarOptions,
    Window, WindowBounds, WindowOptions,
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

#[cfg(target_os = "linux")]
fn create_application() -> gpui::Application {
    gpui::Application::with_platform(gpui_platform_linux::current_platform(false))
}

#[cfg(target_os = "windows")]
fn create_application() -> gpui::Application {
    gpui::Application::with_platform(std::rc::Rc::new(
        gpui_platform_windows::WindowsPlatform::new(false)
            .expect("failed to initialize Windows platform"),
    ))
}

fn main() {
    let overlay_demo = std::env::args().any(|arg| arg == "--overlay-demo");

    create_application().run(move |cx: &mut App| {
        cx.set_global(M3ETheme::dark());

        cx.on_window_closed(|cx, _window_id| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();

        if overlay_demo {
            let bounds = Bounds::centered(None, size(px(620.0), px(180.0)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("OpenHinoVoice v1.0 — Overlay Demo".into()),
                    ..Default::default()
                }),
                window_min_size: Some(size(px(480.0), px(140.0))),
                app_id: Some("openhinovoice-v1".to_string()),
                ..Default::default()
            };
            let task = cx.open_window(options, |_window, cx| cx.new(OverlayDemoHost::new));
            cx.spawn(async move |cx| {
                if let Err(err) = task.await {
                    eprintln!("[ohv-desktop] open_window (overlay) failed: {err:#}");
                    let _ = cx.update(|cx| cx.quit());
                } else {
                    eprintln!("[ohv-desktop] overlay window opened");
                }
            })
            .detach();
        } else {
            let mut rt = DesktopRuntime::new();
            rt.update_foreground_context("Code.exe", "OpenHinoVoice — GPUI");
            let mut app_state = DesktopAppState::default();
            for ev in rt.drain_events() {
                apply_event_to_app_state(&mut app_state, &ev);
            }
            if app_state.history.is_empty() {
                app_state.history = vec![
                    ohv_ui_app::shell::HistoryItem {
                        timestamp: "12:28:14".to_string(),
                        text: "OpenHinoVoice v1.0 のネイティブ GPUI と M3E テーマの動作を確認しています。".to_string(),
                        total_ms: 41.8,
                        model_id: "haas-ja-v1.0-ternary".to_string(),
                    },
                    ohv_ui_app::shell::HistoryItem {
                        timestamp: "12:25:03".to_string(),
                        text: "PR #22 のプリロール 250ms と VAD 閾値調整で語頭欠けが解消しました。".to_string(),
                        total_ms: 36.4,
                        model_id: "haas-ja-v1.0-ternary".to_string(),
                    },
                    ohv_ui_app::shell::HistoryItem {
                        timestamp: "12:19:47".to_string(),
                        text: "speech.cpp v0.18.1 と FastConformer 3値量子化バックエンドの切り替えテスト完了。".to_string(),
                        total_ms: 68.2,
                        model_id: "speech-cpp-v0.18.1".to_string(),
                    },
                ];
            }

            let bounds = Bounds::centered(None, size(px(1080.0), px(720.0)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("OpenHinoVoice v1.0".into()),
                    ..Default::default()
                }),
                window_min_size: Some(size(px(840.0), px(560.0))),
                app_id: Some("openhinovoice-v1".to_string()),
                ..Default::default()
            };
            let task = cx.open_window(options, |_window, cx| {
                cx.new(|_cx| DesktopAppShell::new(app_state))
            });
            cx.spawn(async move |cx| {
                if let Err(err) = task.await {
                    eprintln!("[ohv-desktop] open_window failed: {err:#}");
                    let _ = cx.update(|cx| cx.quit());
                } else {
                    eprintln!("[ohv-desktop] main window opened");
                }
            })
            .detach();
        }

        cx.activate(true);
    });
}
