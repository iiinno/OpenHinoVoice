use gpui::{div, prelude::*, px, ClickEvent, Context, IntoElement, SharedString};
use ohv_m3e_theme::{
    M3Button, M3ButtonVariant, M3Card, M3CardVariant, M3Chip, M3ETheme, M3Slider, M3Switch,
    ThemeMode,
};

use crate::shell::{DesktopAppShell, DesktopAppState, DesktopCommand};

fn display_toggle_row(
    title: &'static str,
    description: &'static str,
    control: impl IntoElement,
    theme: &M3ETheme,
) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(16.0))
        .py(px(4.0))
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .child(
                    div()
                        .text_size(theme.typography.body_medium.font_size)
                        .text_color(theme.colors.on_surface)
                        .child(title),
                )
                .child(
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(theme.colors.on_surface_variant)
                        .child(description),
                ),
        )
        .child(control)
}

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

    let theme_chips = div()
        .flex()
        .flex_wrap()
        .gap(px(8.0))
        .children(
            [("light", "ライト"), ("dark", "ダーク")]
                .into_iter()
                .map(|(val, label)| {
                    let selected = if val == "dark" {
                        d.theme == "dark"
                    } else {
                        d.theme != "dark"
                    };
                    M3Chip::new(label, selected)
                        .id(SharedString::from(format!("theme-opt-{val}")))
                        .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                            this.state.display.theme = val.to_string();
                            let mode = if val == "dark" {
                                ThemeMode::Dark
                            } else {
                                ThemeMode::Light
                            };
                            let seed = M3ETheme::current(cx).seed;
                            cx.set_global(M3ETheme::from_seed(seed, mode));
                            this.dispatch_desktop(DesktopCommand::UpdateDisplay(
                                this.state.display.clone(),
                            ));
                            cx.notify();
                        }))
                }),
        );

    let hud_chips = div()
        .flex()
        .flex_wrap()
        .gap(px(8.0))
        .children(
            [
                ("standard", "標準"),
                ("compact", "コンパクト"),
                ("minimal", "最小"),
            ]
            .into_iter()
            .map(|(val, label)| {
                let selected = d.hud_style == val;
                M3Chip::new(label, selected)
                    .id(SharedString::from(format!("hud-{val}")))
                    .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                        this.state.display.hud_style = val.to_string();
                        this.dispatch_desktop(DesktopCommand::UpdateDisplay(
                            this.state.display.clone(),
                        ));
                        cx.notify();
                    }))
            }),
        );

    let cap_pos_chips = div()
        .flex()
        .flex_wrap()
        .gap(px(8.0))
        .children(
            [("top", "画面の上端"), ("caret", "入力カーソルの近く")]
                .into_iter()
                .map(|(val, label)| {
                    let selected = d.caption_position == val;
                    M3Chip::new(label, selected)
                        .id(SharedString::from(format!("cappos-{val}")))
                        .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                            this.state.display.caption_position = val.to_string();
                            this.dispatch_desktop(DesktopCommand::UpdateDisplay(
                                this.state.display.clone(),
                            ));
                            cx.notify();
                        }))
                }),
        );

    let sound_set_chips = div()
        .flex()
        .flex_wrap()
        .gap(px(8.0))
        .children(
            [
                ("classic", "クラシック"),
                ("soft", "ソフト"),
                ("minimal", "ミニマル"),
            ]
            .into_iter()
            .map(|(val, label)| {
                let selected = d.sound_set == val;
                M3Chip::new(label, selected)
                    .id(SharedString::from(format!("sndset-{val}")))
                    .on_click(cx.listener(move |this, _ev: &ClickEvent, _w, cx| {
                        this.state.display.sound_set = val.to_string();
                        this.dispatch_desktop(DesktopCommand::UpdateDisplay(
                            this.state.display.clone(),
                        ));
                        cx.notify();
                    }))
            }),
        );

    div()
        .flex()
        .flex_col()
        .gap(px(16.0))
        .child(
            div()
                .text_size(theme.typography.title_large.font_size)
                .child("表示と効果音"),
        )
        .child(
            M3Card::new(M3CardVariant::Elevated)
                .child(
                    div()
                        .text_size(theme.typography.title_medium.font_size)
                        .child("見た目とミニウィンドウ"),
                )
                .child(
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(theme.colors.on_surface_variant)
                        .child("カラーテーマ"),
                )
                .child(theme_chips)
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .pt(px(6.0))
                        .child(
                            div()
                                .text_size(theme.typography.body_medium.font_size)
                                .child("ミニウィンドウの大きさ"),
                        )
                        .child(
                            div()
                                .text_size(theme.typography.label_medium.font_size)
                                .text_color(theme.colors.on_surface_variant)
                                .child("録音中に画面へ浮かぶ小さな表示のサイズを選びます"),
                        ),
                )
                .child(hud_chips),
        )
        .child(
            M3Card::new(M3CardVariant::Elevated)
                .child(
                    div()
                        .text_size(theme.typography.title_medium.font_size)
                        .child("録音中のリアルタイム字幕"),
                )
                .child(display_toggle_row(
                    "話している文字をリアルタイム表示",
                    "録音中のミニウィンドウに認識途中の文章を表示します",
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
                    &theme,
                ))
                .child(display_toggle_row(
                    "1秒ごとの途中結果を表示",
                    "話し終える前でもおおよその変換結果を確認できます",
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
                    &theme,
                ))
                .child(
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(theme.colors.on_surface_variant)
                        .pt(px(4.0))
                        .child("表示する場所"),
                )
                .child(cap_pos_chips),
        )
        .child(
            M3Card::new(M3CardVariant::Elevated)
                .child(
                    div()
                        .text_size(theme.typography.title_medium.font_size)
                        .child("効果音"),
                )
                .child(display_toggle_row(
                    "操作に合わせて効果音を鳴らす",
                    "録音開始・確定・エラーを音でお知らせします",
                    M3Switch::new("sounds-switch", d.sounds).on_toggle(move |checked, _w, cx| {
                        sounds_view.update(cx, |this, cx| {
                            this.state.display.sounds = checked;
                            this.dispatch_desktop(DesktopCommand::UpdateDisplay(
                                this.state.display.clone(),
                            ));
                            cx.notify();
                        });
                    }),
                    &theme,
                ))
                .child(display_toggle_row(
                    "アプリ起動時の音",
                    "OpenHinoVoice が起動したときに短い音を鳴らします",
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
                    &theme,
                ))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(12.0))
                        .pt(px(4.0))
                        .child({
                            let vol_view = cx.entity();
                            M3Slider::new("効果音の音量", d.volume as f32, 0.0, 100.0, "%")
                                .id("vol-slider-track")
                                .step(5.0)
                                .integer(true)
                                .on_change(move |val, _window, cx| {
                                    vol_view.update(cx, |this, cx| {
                                        this.state.display.volume = val.round().clamp(0.0, 100.0) as u8;
                                        this.dispatch_desktop(DesktopCommand::UpdateDisplay(
                                            this.state.display.clone(),
                                        ));
                                        cx.notify();
                                    });
                                })
                        })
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
                .child(
                    div()
                        .text_size(theme.typography.label_medium.font_size)
                        .text_color(theme.colors.on_surface_variant)
                        .pt(px(4.0))
                        .child("音色のタイプ"),
                )
                .child(sound_set_chips),
        )
}
