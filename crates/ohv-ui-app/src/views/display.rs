use gpui::{div, prelude::*, px, ClickEvent, Context, IntoElement, SharedString};
use ohv_m3e_theme::{
    M3Button, M3ButtonVariant, M3Card, M3CardVariant, M3Chip, M3ETheme, M3Slider, M3Switch,
    ThemeMode,
};

use crate::shell::{DesktopAppShell, DesktopAppState, DesktopCommand};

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
            [
                ("hinomaru", "日の丸（白地に赤）"),
                ("dark", "墨・朱（ダーク）"),
                ("auto", "システム連動"),
            ]
            .into_iter()
            .map(|(val, label)| {
                let selected = d.theme == val;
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
                ("minimal", "ミニマル"),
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
            [("top", "画面の上端 (top)"), ("caret", "入力カーソル付近 (caret)")]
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
                .child("表示・リアルタイム帯・効果音"),
        )
        .child(
            M3Card::new(M3CardVariant::Elevated)
                .child(
                    div()
                        .text_size(theme.typography.title_medium.font_size)
                        .child("テーマカラー & HUD スタイル"),
                )
                .child(theme_chips)
                .child(hud_chips),
        )
        .child(
            M3Card::new(M3CardVariant::Elevated)
                .child(
                    div()
                        .text_size(theme.typography.title_medium.font_size)
                        .child("リアルタイム字幕帯（live_caption）"),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child("話している途中の文字を帯に表示（live_caption）")
                        .child(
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
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child("1秒ごとの仮認識プレビュー（partial_caption）")
                        .child(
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
                        ),
                )
                .child(cap_pos_chips),
        )
        .child(
            M3Card::new(M3CardVariant::Elevated)
                .child(
                    div()
                        .text_size(theme.typography.title_medium.font_size)
                        .child("効果音フィードバック（sounds）"),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child("録音開始・確定・エラー時に効果音を鳴らす")
                        .child(M3Switch::new("sounds-switch", d.sounds).on_toggle(
                            move |checked, _w, cx| {
                                sounds_view.update(cx, |this, cx| {
                                    this.state.display.sounds = checked;
                                    this.dispatch_desktop(DesktopCommand::UpdateDisplay(
                                        this.state.display.clone(),
                                    ));
                                    cx.notify();
                                });
                            },
                        )),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child("起動時の効果音（startup_sound）")
                        .child(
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
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(12.0))
                        .child(M3Slider::new("音量", d.volume as f32, 0.0, 100.0, "%"))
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
                .child(sound_set_chips),
        )
}
