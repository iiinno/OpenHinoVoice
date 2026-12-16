use gpui::{div, prelude::*, px, ClickEvent, Context, IntoElement};
use ohv_m3e_theme::{M3Button, M3ButtonVariant, M3Card, M3CardVariant, M3ETheme, M3LatencyBadge};

use crate::shell::{DesktopAppShell, DesktopAppState};

pub fn render_dashboard(
    state: &DesktopAppState,
    cx: &mut Context<DesktopAppShell>,
) -> impl IntoElement {
    let theme = M3ETheme::current(cx);
    let total = state.last_vad_ms + state.last_asr_ms + state.last_format_ms + state.last_paste_ms;

    div()
        .flex()
        .flex_col()
        .gap(px(16.0))
        .child(
            M3Card::new(M3CardVariant::Elevated)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(4.0))
                                .child(
                                    div()
                                        .text_size(theme.typography.title_large.font_size)
                                        .child(if state.is_listening {
                                            "音声入力中..."
                                        } else {
                                            "待機中（ショートカットで開始）"
                                        }),
                                )
                                .child(
                                    div()
                                        .text_color(theme.colors.on_surface_variant)
                                        .child(format!("アクティブモデル: {}", state.active_model_id)),
                                ),
                        )
                        .child(
                            M3Button::new(
                                "hero-mic-fab",
                                if state.is_listening { "停止" } else { "音声入力" },
                            )
                            .variant(M3ButtonVariant::ExpressiveFab {
                                active_morph: state.is_listening,
                            })
                            .on_click(cx.listener(|this, _ev: &ClickEvent, _window, cx| {
                                this.toggle_listening(cx);
                            })),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(px(8.0))
                        .child(M3LatencyBadge::new("Total", total))
                        .child(M3LatencyBadge::new("VAD", state.last_vad_ms))
                        .child(M3LatencyBadge::new("ASR", state.last_asr_ms))
                        .child(M3LatencyBadge::new("整形", state.last_format_ms))
                        .child(M3LatencyBadge::new("貼付", state.last_paste_ms)),
                ),
        )
}
