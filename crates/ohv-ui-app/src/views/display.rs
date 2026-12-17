use gpui::{div, prelude::*, px, Context, IntoElement};
use ohv_m3e_theme::{
    M3Button, M3ButtonVariant, M3Card, M3CardVariant, M3ETheme, M3Slider, M3Switch, ThemeMode,
};

use crate::shell::{DesktopAppShell, DesktopAppState, DesktopCommand};
use crate::views::common::{page_title, section_header, setting_chip_row, setting_toggle_row};

pub fn render_display(
    state: &DesktopAppState,
    cx: &mut Context<DesktopAppShell>,
) -> impl IntoElement {
    let theme = M3ETheme::current(cx);
    let d = &state.display;

    let live_cap_view = cx.entity();
    let partial_cap_view = cx.entity();
    let sounds_view = cx.entity();
    let startup_sound_view = cx.entity();
    let vol_view = cx.entity();

    let theme_row = setting_chip_row(
        "テーマ",
        "theme-opt",
        [
            ("ライト".into(), "light", d.theme != "dark"),
            ("ダーク".into(), "dark", d.theme == "dark"),
        ],
        |val, this, cx| {
            this.state.display.theme = val.to_string();
            let mode = if val == "dark" {
                ThemeMode::Dark
            } else {
                ThemeMode::Light
            };
            let seed = M3ETheme::current(cx).seed;
            cx.set_global(M3ETheme::from_seed(seed, mode));
            this.dispatch_desktop(DesktopCommand::UpdateDisplay(this.state.display.clone()));
            cx.notify();
        },
        &theme,
        cx,
    );

    let hud_row = setting_chip_row(
        "オーバーレイサイズ",
        "hud",
        [
            ("標準".into(), "standard", d.hud_style == "standard"),
            ("コンパクト".into(), "compact", d.hud_style == "compact"),
            ("最小".into(), "minimal", d.hud_style == "minimal"),
        ],
        |val, this, cx| {
            this.state.display.hud_style = val.to_string();
            this.dispatch_desktop(DesktopCommand::UpdateDisplay(this.state.display.clone()));
            cx.notify();
        },
        &theme,
        cx,
    );

    let cap_pos_row = setting_chip_row(
        "表示位置",
        "cappos",
        [
            ("画面上端".into(), "top", d.caption_position != "bottom"),
            ("画面下端".into(), "bottom", d.caption_position == "bottom"),
        ],
        |val, this, cx| {
            this.state.display.caption_position = val.to_string();
            this.dispatch_desktop(DesktopCommand::UpdateDisplay(this.state.display.clone()));
            cx.notify();
        },
        &theme,
        cx,
    );

    let sound_set_row = setting_chip_row(
        "音色",
        "sndset",
        [
            ("クラシック".into(), "classic", d.sound_set == "classic"),
            ("ソフト".into(), "soft", d.sound_set == "soft"),
            ("ミニマル".into(), "minimal", d.sound_set == "minimal"),
        ],
        |val, this, cx| {
            this.state.display.sound_set = val.to_string();
            this.dispatch_desktop(DesktopCommand::UpdateDisplay(this.state.display.clone()));
            cx.notify();
        },
        &theme,
        cx,
    );

    div()
        .flex()
        .flex_col()
        .gap(px(16.0))
        .child(page_title("表示と音", &theme))
        .child(
            M3Card::new(M3CardVariant::Elevated)
                .child(section_header("外観・オーバーレイ", &theme))
                .child(theme_row)
                .child(hud_row)
                .child(cap_pos_row)
                .child(setting_toggle_row(
                    "リアルタイム字幕",
                    None,
                    M3Switch::new("live-caption-switch", d.live_caption).on_toggle(
                        move |checked, _w, cx| {
                            live_cap_view.update(cx, |this, cx| {
                                this.state.display.live_caption = checked;
                                this.dispatch_desktop(DesktopCommand::UpdateDisplay(
                                    this.state.display.clone(),
                                ));
                                cx.notify();
                            });
                        },
                    ),
                    false,
                    &theme,
                ))
                .child(setting_toggle_row(
                    "途中結果の逐次表示（1秒ごと）",
                    None,
                    M3Switch::new("partial-caption-switch", d.partial_caption).on_toggle(
                        move |checked, _w, cx| {
                            partial_cap_view.update(cx, |this, cx| {
                                this.state.display.partial_caption = checked;
                                this.dispatch_desktop(DesktopCommand::UpdateDisplay(
                                    this.state.display.clone(),
                                ));
                                cx.notify();
                            });
                        },
                    ),
                    false,
                    &theme,
                )),
        )
        .child(
            M3Card::new(M3CardVariant::Outlined)
                .child(section_header("効果音", &theme))
                .child(setting_toggle_row(
                    "操作音",
                    None,
                    M3Switch::new("sounds-switch", d.sounds).on_toggle(move |checked, _w, cx| {
                        sounds_view.update(cx, |this, cx| {
                            this.state.display.sounds = checked;
                            this.dispatch_desktop(DesktopCommand::UpdateDisplay(
                                this.state.display.clone(),
                            ));
                            cx.notify();
                        });
                    }),
                    false,
                    &theme,
                ))
                .child(setting_toggle_row(
                    "起動音",
                    None,
                    M3Switch::new("startup-sound-switch", d.startup_sound).on_toggle(
                        move |checked, _w, cx| {
                            startup_sound_view.update(cx, |this, cx| {
                                this.state.display.startup_sound = checked;
                                this.dispatch_desktop(DesktopCommand::UpdateDisplay(
                                    this.state.display.clone(),
                                ));
                                cx.notify();
                            });
                        },
                    ),
                    false,
                    &theme,
                ))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(12.0))
                        .pt(px(4.0))
                        .child(
                            M3Slider::new("音量", d.volume as f32, 0.0, 100.0, "%")
                                .id("vol-slider-track")
                                .step(5.0)
                                .integer(true)
                                .on_change(move |val, _window, cx| {
                                    vol_view.update(cx, |this, cx| {
                                        this.state.display.volume =
                                            val.round().clamp(0.0, 100.0) as u8;
                                        this.dispatch_desktop(DesktopCommand::UpdateDisplay(
                                            this.state.display.clone(),
                                        ));
                                        cx.notify();
                                    });
                                }),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(6.0))
                                .child(
                                    M3Button::new("vol-dec", "−")
                                        .variant(M3ButtonVariant::Tonal)
                                        .on_click(cx.listener(|this, _ev, _w, cx| {
                                            this.state.display.volume =
                                                this.state.display.volume.saturating_sub(10);
                                            this.dispatch_desktop(DesktopCommand::UpdateDisplay(
                                                this.state.display.clone(),
                                            ));
                                            cx.notify();
                                        })),
                                )
                                .child(
                                    M3Button::new("vol-inc", "+")
                                        .variant(M3ButtonVariant::Tonal)
                                        .on_click(cx.listener(|this, _ev, _w, cx| {
                                            this.state.display.volume =
                                                (this.state.display.volume + 10).min(100);
                                            this.dispatch_desktop(DesktopCommand::UpdateDisplay(
                                                this.state.display.clone(),
                                            ));
                                            cx.notify();
                                        })),
                                ),
                        ),
                )
                .child(sound_set_row),
        )
}
