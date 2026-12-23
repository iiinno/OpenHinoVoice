//! OpenHinoVoice v1.0 native GPUI 0.3 + Material 3 Expressive production desktop entry point.

mod app;
mod overlay_host;

use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use gpui::{prelude::*, px, size, App, Bounds, WindowHandle, WindowId};
use ohv_desktop::asr_worker::scan_model_cards;
use ohv_desktop::audio_capture::list_input_devices;
use ohv_desktop::chatgpt_auth;
use ohv_desktop::global_hotkey;
use ohv_desktop::single_instance;
use ohv_desktop::sound::{self, SoundCue};
use ohv_desktop::storage::AppPaths;
use ohv_desktop::tray;
use ohv_m3e_theme::{M3ETheme, ThemeMode};
use ohv_ui_app::{ChatGptAuthState, DesktopAppShell, DesktopCommand};
use ohv_ui_overlay::pill::HudStyle;

use crate::app::backend::spawn_backend_thread;
use crate::app::runtime::{
    main_window_options, run_foreground_loop, run_overlay_demo, ForegroundContext,
};
use crate::app::state::{build_initial_app_state, should_prefetch_format_models, BackendUpdate};

#[cfg(target_os = "linux")]
fn create_application() -> Result<gpui::Application, String> {
    let app = gpui::Application::with_platform(gpui_platform_linux::current_platform(false))
        .with_quit_mode(gpui::QuitMode::Explicit);
    Ok(app)
}

#[cfg(target_os = "windows")]
fn create_application() -> Result<gpui::Application, String> {
    let platform = gpui_platform_windows::WindowsPlatform::new(false)
        .map_err(|err| format!("failed to initialize Windows platform: {err}"))?;
    let app = gpui::Application::with_platform(std::rc::Rc::new(platform))
        .with_quit_mode(gpui::QuitMode::Explicit);
    Ok(app)
}

fn main() {
    if std::env::args().any(|arg| arg == "--mcp") {
        let paths = AppPaths::resolve();
        if let Err(err) = ohv_desktop::mcp::run_stdio_mcp(&paths) {
            eprintln!("[ohv-mcp] {err}");
            std::process::exit(1);
        }
        return;
    }

    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        global_hotkey::emergency_unbind_recording_hotkeys();
        prev_hook(info);
    }));

    let overlay_demo = std::env::args().any(|arg| arg == "--overlay-demo");
    let start_background = std::env::args().any(|arg| arg == "--background");
    if !overlay_demo && single_instance::notify_existing_instance() {
        eprintln!("[ohv-desktop] existing instance activated");
        return;
    }

    let application = match create_application() {
        Ok(app) => app,
        Err(err) => {
            eprintln!("[ohv-desktop] {err}");
            std::process::exit(1);
        }
    };

    application.run(move |cx: &mut App| {
        let paths = AppPaths::resolve();
        let config = paths.load_config();
        if !overlay_demo {
            sound::play_for_config(&config, SoundCue::Startup);
        }
        let initial_mode = if config.is_dark_theme() {
            ThemeMode::Dark
        } else {
            ThemeMode::Light
        };
        cx.set_global(M3ETheme::from_seed(
            ohv_m3e_theme::M3EColorScheme::default_seed(),
            initial_mode,
        ));

        if overlay_demo {
            run_overlay_demo(cx);
            return;
        }

        let (cmd_tx, cmd_rx) = mpsc::channel::<DesktopCommand>();
        let (ui_tx, ui_rx) = mpsc::channel::<BackendUpdate>();

        let _single_instance = single_instance::start_single_instance(cmd_tx.clone());
        let tray = Arc::new(tray::start_tray(cmd_tx.clone(), &config.hotkey));
        let tray_active = tray.is_active();

        let main_window_id: Arc<Mutex<Option<WindowId>>> = Arc::new(Mutex::new(None));
        let main_window_id_close = Arc::clone(&main_window_id);
        cx.on_window_closed(move |cx, closed_id| {
            let mut is_main = false;
            if let Ok(mut guard) = main_window_id_close.lock() {
                if *guard == Some(closed_id) {
                    *guard = None;
                    is_main = true;
                }
            }
            // When system tray is active, closing the main window keeps voice input resident.
            if !tray_active && (is_main || cx.windows().is_empty()) {
                cx.quit();
            }
        })
        .detach();

        let initial_cg = chatgpt_auth::status();
        let initial_chatgpt_auth = ChatGptAuthState {
            signed_in: initial_cg.signed_in,
            signing_in: false,
            email: initial_cg.email,
            plan_usage: initial_cg.plan_usage,
        };
        let mut app_state = build_initial_app_state(
            &config,
            list_input_devices(),
            scan_model_cards(&paths.models_dir),
            paths.load_history(),
            initial_chatgpt_auth,
        );

        let initial_fmt_state = app_state.format.clone();
        if should_prefetch_format_models(&initial_fmt_state, app_state.chatgpt_auth.signed_in) {
            app_state.format_models_loading = true;
            let _ = cmd_tx.send(DesktopCommand::FetchFormatModels(initial_fmt_state));
        }

        let res = spawn_backend_thread(paths, cmd_tx.clone(), cmd_rx, ui_tx, Arc::clone(&tray));
        if let Err(err) = res {
            eprintln!("[ohv-desktop] {err}");
            cx.quit();
            return;
        }

        let shadow_state = app_state.clone();
        let bounds = Bounds::centered(None, size(px(1120.0), px(740.0)), cx);
        let options = main_window_options(bounds);

        let cmd_tx_main = cmd_tx.clone();
        let initial_window_task = if start_background && tray_active {
            None
        } else {
            Some(cx.open_window(options, move |_window, cx| {
                let tx = cmd_tx_main.clone();
                cx.new(|cx| {
                    DesktopAppShell::new(app_state, cx).with_desktop_command_handler(move |cmd| {
                        let _ = tx.send(cmd);
                    })
                })
            }))
        };

        let foreground_ctx = ForegroundContext {
            shadow_state,
            ui_rx,
            cmd_tx,
            main_window_id: Arc::clone(&main_window_id),
            overlay_enabled: config.live_caption && config.hud_style != "off",
            caption_position: config.caption_position.clone(),
            hud_style: HudStyle::from_config(&config.hud_style),
        };
        let main_window_id_set = Arc::clone(&main_window_id);

        cx.spawn(async move |cx| {
            let _keep_single_instance = _single_instance;
            let main_handle: Option<WindowHandle<DesktopAppShell>> = match initial_window_task {
                Some(task) => match task.await {
                    Ok(h) => {
                        if let Ok(mut guard) = main_window_id_set.lock() {
                            *guard = Some(h.window_id());
                        }
                        eprintln!("[ohv-desktop] main window opened");
                        Some(h)
                    }
                    Err(err) => {
                        eprintln!("[ohv-desktop] open_window failed: {err:#}");
                        let _ = cx.update(|cx| cx.quit());
                        return;
                    }
                },
                None => {
                    eprintln!("[ohv-desktop] started resident in system tray (--background)");
                    None
                }
            };

            run_foreground_loop(cx, main_handle, foreground_ctx).await;
        })
        .detach();

        cx.activate(true);
    });
}
