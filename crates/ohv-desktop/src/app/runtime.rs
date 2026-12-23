//! GPUI foreground event loop, main window lifecycle, and live overlay coordination.

use std::collections::HashMap;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gpui::{
    point, prelude::*, px, size, App, AsyncApp, Bounds, ClipboardItem, Pixels, TitlebarOptions,
    WindowBounds, WindowHandle, WindowId, WindowOptions,
};
use ohv_ui_app::{DesktopAppShell, DesktopAppState, DesktopCommand};
use ohv_ui_overlay::pill::{HudStyle, OverlayEvent};

use crate::app::state::{apply_updates_to_state, BackendUpdate};
use crate::overlay_host::{open_live_overlay, LiveOverlayHost, OverlayDemoHost};

pub(crate) fn main_window_options(bounds: Bounds<Pixels>) -> WindowOptions {
    WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(bounds)),
        titlebar: Some(TitlebarOptions {
            title: Some("OpenHinoVoice v1.0".into()),
            ..Default::default()
        }),
        window_min_size: Some(size(px(860.0), px(580.0))),
        app_id: Some("openhinovoice-v1".to_string()),
        ..Default::default()
    }
}

pub(crate) async fn open_main_window_async(
    cx: &mut AsyncApp,
    state: DesktopAppState,
    cmd_tx: Sender<DesktopCommand>,
) -> Option<WindowHandle<DesktopAppShell>> {
    let options = main_window_options(Bounds {
        origin: point(px(140.0), px(90.0)),
        size: size(px(1120.0), px(740.0)),
    });
    cx.open_window(options, move |_window, cx| {
        cx.new(|cx| {
            DesktopAppShell::new(state, cx).with_desktop_command_handler(move |cmd| {
                let _ = cmd_tx.send(cmd);
            })
        })
    })
    .await
    .ok()
}

pub(crate) fn run_overlay_demo(cx: &mut App) {
    cx.on_window_closed(|cx, _window_id| {
        if cx.windows().is_empty() {
            cx.quit();
        }
    })
    .detach();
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
    cx.activate(true);
}

pub(crate) struct ForegroundContext {
    pub(crate) shadow_state: DesktopAppState,
    pub(crate) ui_rx: Receiver<BackendUpdate>,
    pub(crate) cmd_tx: Sender<DesktopCommand>,
    pub(crate) main_window_id: Arc<Mutex<Option<WindowId>>>,
    pub(crate) overlay_enabled: bool,
    pub(crate) caption_position: String,
    pub(crate) hud_style: HudStyle,
}

struct OverlayController {
    enabled: bool,
    caption_position: String,
    hud_style: HudStyle,
    handle: Option<WindowHandle<LiveOverlayHost>>,
    close_at: Option<Instant>,
    animating: bool,
    latest_rms: f32,
}

impl OverlayController {
    fn new(enabled: bool, caption_position: String, hud_style: HudStyle) -> Self {
        Self {
            enabled,
            caption_position,
            hud_style,
            handle: None,
            close_at: None,
            animating: false,
            latest_rms: 0.0,
        }
    }

    async fn ensure_open(&mut self, cx: &mut AsyncApp) {
        if self.handle.is_none() {
            self.handle = open_live_overlay(cx, &self.caption_position, self.hud_style).await;
        }
    }

    fn close(&mut self, cx: &mut AsyncApp) {
        if let Some(h) = self.handle.take() {
            let _ = h.update(cx, |_, window, _| window.remove_window());
        }
        self.close_at = None;
    }

    async fn handle_update(&mut self, upd: &BackendUpdate, cx: &mut AsyncApp) {
        match upd {
            BackendUpdate::DisplayConfigChanged(display) => {
                self.enabled = display.live_caption && display.hud_style != "off";
                self.caption_position = display.caption_position.clone();
                self.hud_style = HudStyle::from_config(&display.hud_style);
                if !self.enabled {
                    self.close(cx);
                } else if let Some(h) = &self.handle {
                    let style = self.hud_style;
                    let _ = h.update(cx, |host, _window, cx| {
                        host.set_hud_style(style, cx);
                    });
                }
            }
            BackendUpdate::AudioTelemetry { rms, .. } => {
                self.latest_rms = *rms;
            }
            BackendUpdate::RecordingStarted { .. } => {
                self.latest_rms = 0.0;
                self.close_at = None;
                if self.enabled {
                    self.ensure_open(cx).await;
                    if let Some(h) = &self.handle {
                        let style = self.hud_style;
                        let _ = h.update(cx, |host, _window, cx| {
                            host.set_hud_style(style, cx);
                            host.apply_event(OverlayEvent::RecordingStarted, cx);
                        });
                    }
                }
            }
            BackendUpdate::PartialTranscript { text, infer_ms } => {
                if let Some(h) = &self.handle {
                    let ev = OverlayEvent::PartialUpdated {
                        text: text.clone(),
                        infer_ms: Some(*infer_ms),
                    };
                    let _ = h.update(cx, |host, _window, cx| {
                        host.apply_event(ev, cx);
                    });
                }
            }
            BackendUpdate::RecognizingStarted => {
                self.latest_rms = 0.0;
                self.close_at = None;
                if let Some(h) = &self.handle {
                    let _ = h.update(cx, |host, _window, cx| {
                        host.apply_event(OverlayEvent::TranscribingStarted, cx);
                    });
                }
            }
            BackendUpdate::RecordingStopped => {
                self.latest_rms = 0.0;
                self.close(cx);
            }
            BackendUpdate::UtteranceCommitted {
                item,
                copied,
                auto_paste_requested,
                ..
            } => {
                self.latest_rms = 0.0;
                // Only fall back to GPUI clipboard write if backend delivery did not
                // already copy the text, avoiding double-writes & Wayland ownership races.
                if !*copied && *auto_paste_requested {
                    let text_copy = item.text.clone();
                    let _ = cx.update(|cx| {
                        cx.write_to_clipboard(ClipboardItem::new_string(text_copy));
                    });
                }
                if self.enabled {
                    self.ensure_open(cx).await;
                    if let Some(h) = &self.handle {
                        let style = self.hud_style;
                        let ev = OverlayEvent::Committed {
                            text: item.text.clone(),
                            total_ms: item.total_ms,
                        };
                        let _ = h.update(cx, |host, _window, cx| {
                            host.set_hud_style(style, cx);
                            host.apply_event(ev, cx);
                        });
                        self.close_at = Some(Instant::now() + Duration::from_millis(2400));
                    }
                }
            }
            BackendUpdate::RecognitionFailed(msg) => {
                self.latest_rms = 0.0;
                if self.enabled {
                    self.ensure_open(cx).await;
                    if let Some(h) = &self.handle {
                        let ev = OverlayEvent::Error {
                            message: msg.clone(),
                        };
                        let _ = h.update(cx, |host, _window, cx| {
                            host.apply_event(ev, cx);
                        });
                        self.close_at = Some(Instant::now() + Duration::from_millis(3000));
                    }
                }
            }
            _ => {}
        }
    }

    fn tick(&mut self, now: Instant, dt_sec: f32, cx: &mut AsyncApp) {
        if let Some(deadline) = self.close_at {
            if now >= deadline {
                self.close(cx);
            }
        }

        if let Some(h) = &self.handle {
            let rms = self.latest_rms;
            match h.update(cx, |host, _window, cx| host.tick(dt_sec, rms, cx)) {
                Ok(still_animating) => {
                    self.animating = still_animating;
                }
                Err(_) => {
                    self.handle = None;
                    self.close_at = None;
                    self.animating = false;
                }
            }
        } else {
            self.animating = false;
        }
    }
}

fn poll_interval_for_state(overlay_animating: bool, is_listening: bool) -> Duration {
    if overlay_animating || is_listening {
        Duration::from_millis(16)
    } else {
        Duration::from_millis(50)
    }
}

pub(crate) async fn run_foreground_loop(
    cx: &mut AsyncApp,
    mut main_handle: Option<WindowHandle<DesktopAppShell>>,
    ctx: ForegroundContext,
) {
    let mut shadow_state = ctx.shadow_state;
    let ui_rx = ctx.ui_rx;
    let cmd_tx = ctx.cmd_tx;
    let main_window_id = ctx.main_window_id;
    let mut active_dl_pct: HashMap<String, u8> = HashMap::new();
    let mut overlay =
        OverlayController::new(ctx.overlay_enabled, ctx.caption_position, ctx.hud_style);
    let mut last_frame = Instant::now();

    loop {
        let poll_interval = poll_interval_for_state(overlay.animating, shadow_state.is_listening);
        cx.background_executor().timer(poll_interval).await;

        let now = Instant::now();
        let dt_sec = now.duration_since(last_frame).as_secs_f32().min(0.05);
        last_frame = now;

        let mut updates = Vec::new();
        while let Ok(u) = ui_rx.try_recv() {
            updates.push(u);
        }

        let mut should_show_main = false;
        let mut should_quit = false;

        for upd in &updates {
            match upd {
                BackendUpdate::ShowMainWindow => should_show_main = true,
                BackendUpdate::QuitApp => should_quit = true,
                _ => overlay.handle_update(upd, cx).await,
            }
        }

        if should_quit {
            overlay.close(cx);
            let _ = cx.update(|cx| cx.quit());
            return;
        }

        overlay.tick(now, dt_sec, cx);

        if !updates.is_empty() {
            let mut dl_for_shell = active_dl_pct.clone();
            apply_updates_to_state(&mut shadow_state, &updates, &mut active_dl_pct);
            if let Some(h) = &main_handle {
                let res = h.update(cx, |shell, _window, cx| {
                    shell.apply_state_update(
                        |st| apply_updates_to_state(st, &updates, &mut dl_for_shell),
                        cx,
                    );
                });
                if res.is_err() {
                    main_handle = None;
                }
            }
        }

        if should_show_main {
            let focused_existing = if let Some(h) = &main_handle {
                h.update(cx, |_, window, cx| {
                    window.activate_window();
                    cx.activate(true);
                })
                .is_ok()
            } else {
                false
            };
            if !focused_existing {
                main_handle =
                    open_main_window_async(cx, shadow_state.clone(), cmd_tx.clone()).await;
                if let Some(ref h) = main_handle {
                    if let Ok(mut guard) = main_window_id.lock() {
                        *guard = Some(h.window_id());
                    }
                    let _ = cx.update(|cx| cx.activate(true));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poll_interval_switches_between_active_and_idle() {
        assert_eq!(
            poll_interval_for_state(false, false),
            Duration::from_millis(50)
        );
        assert_eq!(
            poll_interval_for_state(true, false),
            Duration::from_millis(16)
        );
        assert_eq!(
            poll_interval_for_state(false, true),
            Duration::from_millis(16)
        );
    }
}
