//! Floating live voice overlay host (`LiveOverlayHost`) and standalone demo host
//! (`OverlayDemoHost`) rendered via GPUI LayerShell (Wayland) or PopUp fallback.

use gpui::{
    div, point, prelude::*, px, size, AsyncApp, Bounds, Context, Entity, IntoElement, Render,
    Window, WindowBackgroundAppearance, WindowBounds, WindowHandle, WindowKind, WindowOptions,
};
use ohv_m3e_theme::M3ETheme;
use ohv_ui_overlay::pill::{HudStyle, OverlayEvent, VoiceOverlayPill};

pub struct OverlayDemoHost {
    live_pill: Entity<VoiceOverlayPill>,
    committed_pill: Entity<VoiceOverlayPill>,
}

impl OverlayDemoHost {
    pub fn new(cx: &mut Context<Self>) -> Self {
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
        div()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap(px(16.0))
            .size_full()
            .bg(theme.colors.surface)
            .child(self.live_pill.clone())
            .child(self.committed_pill.clone())
    }
}

/// Live floating top/bottom-of-screen overlay pill window shown during recording and recognition.
pub struct LiveOverlayHost {
    pill: Entity<VoiceOverlayPill>,
}

impl LiveOverlayHost {
    pub fn new(hud_style: HudStyle, cx: &mut Context<Self>) -> Self {
        let pill = cx.new(|_| {
            let mut p = VoiceOverlayPill::new();
            p.set_hud_style(hud_style);
            p
        });
        Self { pill }
    }

    pub fn set_hud_style(&self, style: HudStyle, cx: &mut Context<Self>) {
        self.pill.update(cx, |p, cx| {
            p.set_hud_style(style);
            cx.notify();
        });
    }

    pub fn apply_event(&self, event: OverlayEvent, cx: &mut Context<Self>) {
        self.pill.update(cx, |p, cx| {
            p.apply_event(event);
            cx.notify();
        });
        cx.notify();
    }

    /// Advances spring physics & waveform animation only while the pill is actively animating.
    /// Returns `true` if a frame was ticked, `false` when settled (avoiding 60fps idle repaints).
    pub fn tick(&self, dt_sec: f32, rms: f32, cx: &mut Context<Self>) -> bool {
        if !self.pill.read(cx).is_animating() {
            return false;
        }
        self.pill.update(cx, |p, cx| {
            p.tick(dt_sec, rms);
            cx.notify();
        });
        true
    }
}

impl Render for LiveOverlayHost {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .flex()
            .items_center()
            .justify_center()
            .child(self.pill.clone())
    }
}

pub async fn open_live_overlay(
    cx: &mut AsyncApp,
    caption_position: &str,
    hud_style: HudStyle,
) -> Option<WindowHandle<LiveOverlayHost>> {
    #[cfg(target_os = "linux")]
    {
        use gpui::layer_shell::{Anchor, KeyboardInteractivity, Layer, LayerShellOptions};
        let anchor = if caption_position == "bottom" {
            Anchor::BOTTOM
        } else {
            Anchor::TOP
        };
        let layer_opts = WindowOptions {
            titlebar: None,
            window_bounds: Some(WindowBounds::Windowed(Bounds {
                origin: point(px(0.0), px(0.0)),
                size: size(px(580.0), px(76.0)),
            })),
            app_id: Some("openhinovoice-overlay".to_string()),
            window_background: WindowBackgroundAppearance::Transparent,
            focus: false,
            show: true,
            is_movable: false,
            is_resizable: false,
            is_minimizable: false,
            kind: WindowKind::LayerShell(LayerShellOptions {
                namespace: "openhinovoice-overlay".to_string(),
                layer: Layer::Overlay,
                anchor,
                exclusive_zone: None,
                exclusive_edge: None,
                margin: Some((px(18.0), px(0.0), px(28.0), px(0.0))),
                keyboard_interactivity: KeyboardInteractivity::None,
            }),
            ..Default::default()
        };
        match cx
            .open_window(layer_opts, move |_window, cx| {
                cx.new(|cx| LiveOverlayHost::new(hud_style, cx))
            })
            .await
        {
            Ok(handle) => return Some(handle),
            Err(err) => {
                eprintln!("[ohv-overlay] LayerShell open_window failed: {err:#}; trying PopUp");
            }
        }
    }

    let popup_y = if caption_position == "bottom" {
        px(760.0)
    } else {
        px(24.0)
    };
    let popup_opts = WindowOptions {
        titlebar: None,
        window_bounds: Some(WindowBounds::Windowed(Bounds {
            origin: point(px(360.0), popup_y),
            size: size(px(580.0), px(76.0)),
        })),
        app_id: Some("openhinovoice-overlay".to_string()),
        window_background: WindowBackgroundAppearance::Transparent,
        focus: false,
        show: true,
        is_movable: false,
        is_resizable: false,
        is_minimizable: false,
        kind: WindowKind::PopUp,
        ..Default::default()
    };
    match cx
        .open_window(popup_opts, move |_window, cx| {
            cx.new(|cx| LiveOverlayHost::new(hud_style, cx))
        })
        .await
    {
        Ok(handle) => Some(handle),
        Err(err) => {
            eprintln!("[ohv-overlay] PopUp open_window failed: {err:#}");
            None
        }
    }
}
