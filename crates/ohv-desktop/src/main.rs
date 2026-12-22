//! OpenHinoVoice v1.0 native GPUI 0.3 + Material 3 Expressive production desktop entry point.

mod overlay_host;

use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use gpui::{
    point, prelude::*, px, size, App, AsyncApp, Bounds, ClipboardItem, TitlebarOptions,
    WindowBounds, WindowHandle, WindowId, WindowOptions,
};
use ohv_desktop::ai_formatter;
use ohv_desktop::asr_worker::{
    download_model, find_catalog_entry, scan_model_cards, AsrEngineManager,
};
use ohv_desktop::audio_capture::{list_input_devices, LiveMicCapture};
use ohv_desktop::chatgpt_auth;
use ohv_desktop::clipboard::{copy_to_clipboard, deliver_text, save_recovery_text};
use ohv_desktop::global_hotkey::{self, GlobalHotkeyManager};
use ohv_desktop::session::{DesktopSession, SessionPhase};
use ohv_desktop::single_instance;
use ohv_desktop::sound::{self, SoundCue};
use ohv_desktop::storage::{AppPaths, DEFAULT_MIC_LABEL, DEFAULT_MODEL_ID, MAX_HISTORY_ITEMS};
use ohv_desktop::tray::{self, TrayHandle};
use ohv_m3e_theme::{M3ETheme, ThemeMode};
use ohv_ui_app::{
    AvailableModel, ChatGptAuthState, DesktopAppShell, DesktopAppState, DesktopCommand,
    DisplaySettingsState, FormatSettingsState, HistoryItem, InputSettingsState, ModelCardState,
    VadSettingsState,
};
use ohv_ui_overlay::pill::{HudStyle, OverlayEvent};
use overlay_host::{open_live_overlay, LiveOverlayHost, OverlayDemoHost};

/// Updates streamed from the real-time backend worker to the GPUI foreground loop.
enum BackendUpdate {
    AudioTelemetry {
        rms: f32,
        peak: f32,
        is_speech: bool,
    },
    RecordingStarted {
        device_name: String,
        sample_rate: u32,
    },
    PartialTranscript {
        text: String,
        infer_ms: f32,
    },
    RecognizingStarted,
    RecordingStopped,
    UtteranceCommitted {
        item: HistoryItem,
        vad_ms: f32,
        asr_ms: f32,
        format_ms: f32,
        paste_ms: f32,
        copied: bool,
        pasted: bool,
        auto_paste_requested: bool,
    },
    RecognitionFailed(String),
    InputConfigChanged(InputSettingsState),
    DisplayConfigChanged(DisplaySettingsState),
    FormatConfigChanged(FormatSettingsState),
    VadConfigChanged(VadSettingsState),
    SelectedDeviceChanged(String),
    DevicesRefreshed(Vec<String>),
    ModelsRefreshed(Vec<ModelCardState>),
    DownloadProgress {
        model_id: String,
        pct: u8,
    },
    DownloadFinished {
        model_id: String,
    },
    ActiveModelChanged(String),
    FormatModelsLoaded(Result<Vec<AvailableModel>, String>),
    ChatGptAuthUpdated(ChatGptAuthState),
    HistoryCleared,
    ShowMainWindow,
    QuitApp,
    Notice {
        message: String,
        is_error: bool,
    },
}

#[cfg(target_os = "linux")]
fn create_application() -> gpui::Application {
    gpui::Application::with_platform(gpui_platform_linux::current_platform(false))
        .with_quit_mode(gpui::QuitMode::Explicit)
}

#[cfg(target_os = "windows")]
fn create_application() -> gpui::Application {
    gpui::Application::with_platform(std::rc::Rc::new(
        gpui_platform_windows::WindowsPlatform::new(false)
            .expect("failed to initialize Windows platform"),
    ))
    .with_quit_mode(gpui::QuitMode::Explicit)
}

#[allow(clippy::too_many_arguments)]
fn begin_recording_flow(
    session: &mut DesktopSession,
    hotkey_mgr: &mut GlobalHotkeyManager,
    tray: &TrayHandle,
    ui_tx: &Sender<BackendUpdate>,
    asr_mgr: &mut AsrEngineManager,
    active_capture: &mut Option<LiveMicCapture>,
    last_partial_at: &mut Instant,
    last_partial_samples: &mut usize,
    last_asr_used: &mut Option<Instant>,
) {
    // Play start cue before opening the mic stream so the chime does not bleed into VAD onset.
    sound::play_for_config(session.config(), SoundCue::RecordingStart);
    match LiveMicCapture::start(session.config().microphone.as_deref(), session.ring()) {
        Ok(cap) => {
            session.start_recording();
            session.append_usage_log("recording_start");
            hotkey_mgr.set_recording_hotkeys_active(true);
            asr_mgr.reset_streaming();
            *last_partial_at = Instant::now();
            *last_partial_samples = 0;
            tray.set_status("録音中...", true);
            let _ = ui_tx.send(BackendUpdate::RecordingStarted {
                device_name: cap.device_name().to_string(),
                sample_rate: cap.sample_rate(),
            });
            *active_capture = Some(cap);
            // Pre-warm the local Haas model right after capture starts (mic buffers audio in ring)
            // so cold model load (~250 ms) never penalizes Stop-to-Paste latency.
            if !asr_mgr.is_loaded() {
                let model_id = session.config().active_model_id.clone();
                let models_dir = session.paths().models_dir.clone();
                if asr_mgr.ensure_loaded(&model_id, &models_dir).is_ok() && asr_mgr.is_loaded() {
                    *last_asr_used = Some(Instant::now());
                }
            }
        }
        Err(err) => {
            sound::play_for_config(session.config(), SoundCue::Error);
            let _ = ui_tx.send(BackendUpdate::Notice {
                message: err,
                is_error: true,
            });
        }
    }
}

fn finish_recognition_flow(
    session: &mut DesktopSession,
    pcm: &[f32],
    asr_mgr: &mut AsrEngineManager,
    tray: &TrayHandle,
    ui_tx: &Sender<BackendUpdate>,
    last_asr_used: &mut Option<Instant>,
) {
    tray.set_status("認識・整形中...", false);
    run_recognition_pipeline(session, pcm, asr_mgr, ui_tx);
    *last_asr_used = Some(Instant::now());
    if session.config().keep_worker_minutes == 0 {
        asr_mgr.unload();
        *last_asr_used = None;
    }
    tray.set_status(&format!("待機中 · キー {}", session.config().hotkey), false);
}

#[allow(clippy::too_many_arguments)]
fn handle_backend_command(
    cmd: DesktopCommand,
    paths: &AppPaths,
    session: &mut DesktopSession,
    asr_mgr: &mut AsrEngineManager,
    active_capture: &mut Option<LiveMicCapture>,
    hotkey_mgr: &mut GlobalHotkeyManager,
    tray: &TrayHandle,
    ui_tx: &Sender<BackendUpdate>,
    last_toggle_at: &mut Option<Instant>,
    last_partial_at: &mut Instant,
    last_partial_samples: &mut usize,
    last_asr_used: &mut Option<Instant>,
    in_flight_downloads: &Arc<Mutex<std::collections::HashSet<String>>>,
) -> bool {
    match cmd {
        DesktopCommand::StartRecording => {
            if active_capture.is_some()
                || session.phase() != SessionPhase::Idle
                || last_toggle_at.is_some_and(|t| t.elapsed() < Duration::from_millis(300))
            {
                return true;
            }
            *last_toggle_at = Some(Instant::now());
            begin_recording_flow(
                session,
                hotkey_mgr,
                tray,
                ui_tx,
                asr_mgr,
                active_capture,
                last_partial_at,
                last_partial_samples,
                last_asr_used,
            );
        }
        DesktopCommand::CancelRecording => {
            if session.phase() == SessionPhase::Idle && active_capture.is_none() {
                return true;
            }
            *active_capture = None;
            hotkey_mgr.set_recording_hotkeys_active(false);
            asr_mgr.reset_streaming();
            session.cancel_recording();
            session.append_usage_log("recording_cancelled");
            sound::play_for_config(session.config(), SoundCue::Cancel);
            tray.set_status(&format!("待機中 · キー {}", session.config().hotkey), false);
            let _ = ui_tx.send(BackendUpdate::RecordingStopped);
            let _ = ui_tx.send(BackendUpdate::Notice {
                message: "録音をキャンセルしました".to_string(),
                is_error: false,
            });
        }
        DesktopCommand::ToggleRecording => {
            if last_toggle_at.is_some_and(|t| t.elapsed() < Duration::from_millis(300)) {
                return true;
            }
            *last_toggle_at = Some(Instant::now());
            match session.phase() {
                SessionPhase::Idle if active_capture.is_none() => {
                    begin_recording_flow(
                        session,
                        hotkey_mgr,
                        tray,
                        ui_tx,
                        asr_mgr,
                        active_capture,
                        last_partial_at,
                        last_partial_samples,
                        last_asr_used,
                    );
                }
                SessionPhase::Recording => {
                    *active_capture = None;
                    hotkey_mgr.set_recording_hotkeys_active(false);
                    if let Some(pcm) = session.stop_and_take_pcm() {
                        finish_recognition_flow(session, &pcm, asr_mgr, tray, ui_tx, last_asr_used);
                    } else {
                        let _ = ui_tx.send(BackendUpdate::RecordingStopped);
                    }
                }
                _ => {}
            }
        }
        DesktopCommand::StopAndRecognize => {
            if session.phase() != SessionPhase::Recording {
                return true;
            }
            if last_toggle_at.is_some_and(|t| t.elapsed() < Duration::from_millis(200)) {
                return true;
            }
            *last_toggle_at = Some(Instant::now());
            *active_capture = None;
            hotkey_mgr.set_recording_hotkeys_active(false);
            let Some(pcm) = session.stop_and_take_pcm() else {
                let _ = ui_tx.send(BackendUpdate::RecordingStopped);
                return true;
            };
            finish_recognition_flow(session, &pcm, asr_mgr, tray, ui_tx, last_asr_used);
        }
        DesktopCommand::SelectInputDevice(dev) => {
            let _ = session.select_input_device(&dev);
            let _ = ui_tx.send(BackendUpdate::SelectedDeviceChanged(dev.clone()));
            let _ = ui_tx.send(BackendUpdate::Notice {
                message: format!("入力デバイスを「{dev}」に変更しました"),
                is_error: false,
            });
        }
        DesktopCommand::RefreshDevices => {
            let devices = list_input_devices();
            let _ = ui_tx.send(BackendUpdate::DevicesRefreshed(devices));
        }
        DesktopCommand::SelectModel(model_id) => match session.select_model(&model_id) {
            Ok(valid_id) => {
                let _ = ui_tx.send(BackendUpdate::ActiveModelChanged(valid_id.clone()));
                let _ = ui_tx.send(BackendUpdate::Notice {
                    message: format!("アクティブモデルを {valid_id} に切り替えました"),
                    is_error: false,
                });
            }
            Err(err) => {
                let _ = ui_tx.send(BackendUpdate::Notice {
                    message: err,
                    is_error: true,
                });
            }
        },
        DesktopCommand::DownloadModel(model_id) => {
            let Some(entry) = find_catalog_entry(&model_id) else {
                let _ = ui_tx.send(BackendUpdate::Notice {
                    message: format!("不明なモデル ID: {model_id}"),
                    is_error: true,
                });
                return true;
            };
            let already_running = {
                let mut guard = in_flight_downloads
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                !guard.insert(model_id.clone())
            };
            if already_running {
                let _ = ui_tx.send(BackendUpdate::Notice {
                    message: format!("{} はすでにダウンロード中です", entry.name),
                    is_error: false,
                });
                return true;
            }

            let dl_paths = paths.clone();
            let dl_tx = ui_tx.clone();
            let id_owned = model_id.clone();
            let tracker = Arc::clone(in_flight_downloads);
            thread::spawn(move || {
                let _ = dl_tx.send(BackendUpdate::Notice {
                    message: format!("{} のダウンロードを開始しました...", entry.name),
                    is_error: false,
                });
                let res = download_model(entry, &dl_paths.models_dir, |pct| {
                    let _ = dl_tx.send(BackendUpdate::DownloadProgress {
                        model_id: id_owned.clone(),
                        pct,
                    });
                });
                {
                    let mut guard = tracker.lock().unwrap_or_else(|e| e.into_inner());
                    guard.remove(&id_owned);
                }
                let _ = dl_tx.send(BackendUpdate::DownloadFinished {
                    model_id: id_owned.clone(),
                });
                let cards = scan_model_cards(&dl_paths.models_dir);
                let _ = dl_tx.send(BackendUpdate::ModelsRefreshed(cards));
                match res {
                    Ok(_) => {
                        let _ = dl_tx.send(BackendUpdate::Notice {
                            message: format!(
                                "{} のダウンロードが完了しました。「使用する」で有効化できます。",
                                entry.name
                            ),
                            is_error: false,
                        });
                    }
                    Err(err) => {
                        let _ = dl_tx.send(BackendUpdate::Notice {
                            message: err,
                            is_error: true,
                        });
                    }
                }
            });
        }
        DesktopCommand::UpdateVad(vad) => {
            let _ = session.update_vad(&vad);
            let _ = ui_tx.send(BackendUpdate::VadConfigChanged(
                session.config().vad_state(),
            ));
        }
        DesktopCommand::ResetVad => {
            let _ = session.reset_vad();
            let _ = ui_tx.send(BackendUpdate::VadConfigChanged(
                session.config().vad_state(),
            ));
            let _ = ui_tx.send(BackendUpdate::Notice {
                message: "VAD 感度を既定値に戻しました".to_string(),
                is_error: false,
            });
        }
        DesktopCommand::UpdateInput(input) => {
            let prev_hotkey = session.config().hotkey.clone();
            let _ = session.update_input(&input);
            asr_mgr.configure_from_app_config(
                &session.config().transcript_mode,
                session.config().haas_buffered_streaming,
                session.config().haas_stream_chunk_frames,
                session.config().haas_stream_right_frames,
            );
            let _ = ui_tx.send(BackendUpdate::InputConfigChanged(
                session.config().input_state(),
            ));
            if input.hotkey != prev_hotkey {
                match hotkey_mgr.update_hotkey(&input.hotkey) {
                    Ok(()) => {
                        tray.set_status(&format!("待機中 · キー {}", input.hotkey), false);
                        let _ = ui_tx.send(BackendUpdate::Notice {
                            message: format!("ショートカットを「{}」に設定しました", input.hotkey),
                            is_error: false,
                        });
                    }
                    Err(err) => {
                        let _ = ui_tx.send(BackendUpdate::Notice {
                            message: err,
                            is_error: true,
                        });
                    }
                }
            }
        }
        DesktopCommand::UpdateDisplay(display) => {
            let prev_set = session.config().sound_set.clone();
            let prev_vol = session.config().volume;
            let _ = session.update_display(&display);
            let _ = ui_tx.send(BackendUpdate::DisplayConfigChanged(
                session.config().display_state(),
            ));
            if display.sounds && (display.sound_set != prev_set || display.volume != prev_vol) {
                sound::play_cue(&display.sound_set, display.volume, SoundCue::Commit);
            }
        }
        DesktopCommand::UpdateFormat(fmt) => {
            let _ = session.update_format(&fmt);
            let _ = ui_tx.send(BackendUpdate::FormatConfigChanged(
                session.config().format_state(),
            ));
        }
        DesktopCommand::FetchFormatModels(fmt) => {
            let _ = session.update_format(&fmt);
            let _ = ui_tx.send(BackendUpdate::FormatConfigChanged(
                session.config().format_state(),
            ));
            let cfg = session.config().format.clone();
            let tx = ui_tx.clone();
            thread::spawn(move || {
                let res = ai_formatter::fetch_models(&cfg).map(|list| {
                    list.into_iter()
                        .map(|(id, label)| AvailableModel { id, label })
                        .collect()
                });
                let _ = tx.send(BackendUpdate::FormatModelsLoaded(res));
            });
        }
        DesktopCommand::TestFormatConnection(fmt) => {
            let _ = session.update_format(&fmt);
            let _ = ui_tx.send(BackendUpdate::FormatConfigChanged(
                session.config().format_state(),
            ));
            let cfg = session.config().format.clone();
            let tx = ui_tx.clone();
            let _ = tx.send(BackendUpdate::Notice {
                message: "AI 整形エンドポイントへの接続をテストしています...".to_string(),
                is_error: false,
            });
            thread::spawn(move || match ai_formatter::test_connection(&cfg) {
                Ok(msg) => {
                    let _ = tx.send(BackendUpdate::Notice {
                        message: msg,
                        is_error: false,
                    });
                }
                Err(err) => {
                    let _ = tx.send(BackendUpdate::Notice {
                        message: format!("接続テスト失敗: {err}"),
                        is_error: true,
                    });
                }
            });
        }
        DesktopCommand::ChatGptSignIn => {
            let tx = ui_tx.clone();
            let _ = tx.send(BackendUpdate::Notice {
                message: "ブラウザで ChatGPT ログインページを開きました。認証を完了してください。"
                    .to_string(),
                is_error: false,
            });
            thread::spawn(move || match chatgpt_auth::sign_in() {
                Ok(st) => {
                    let email_disp = if st.email.is_empty() {
                        "ChatGPT アカウント".to_string()
                    } else {
                        st.email.clone()
                    };
                    let _ = tx.send(BackendUpdate::ChatGptAuthUpdated(ChatGptAuthState {
                        signed_in: st.signed_in,
                        signing_in: false,
                        email: st.email,
                        plan_usage: st.plan_usage,
                    }));
                    let _ = tx.send(BackendUpdate::Notice {
                        message: format!("{email_disp} で ChatGPT にログインしました"),
                        is_error: false,
                    });
                    let res = chatgpt_auth::list_models().map(|list| {
                        list.into_iter()
                            .map(|(id, label)| AvailableModel { id, label })
                            .collect()
                    });
                    let _ = tx.send(BackendUpdate::FormatModelsLoaded(res));
                }
                Err(err) => {
                    let cur = chatgpt_auth::status();
                    let _ = tx.send(BackendUpdate::ChatGptAuthUpdated(ChatGptAuthState {
                        signed_in: cur.signed_in,
                        signing_in: false,
                        email: cur.email,
                        plan_usage: cur.plan_usage,
                    }));
                    let _ = tx.send(BackendUpdate::Notice {
                        message: format!("ChatGPT ログイン失敗: {err}"),
                        is_error: true,
                    });
                }
            });
        }
        DesktopCommand::ChatGptSignOut => {
            let tx = ui_tx.clone();
            thread::spawn(move || {
                let res = chatgpt_auth::sign_out();
                let cur = chatgpt_auth::status();
                let _ = tx.send(BackendUpdate::ChatGptAuthUpdated(ChatGptAuthState {
                    signed_in: cur.signed_in,
                    signing_in: false,
                    email: cur.email,
                    plan_usage: cur.plan_usage,
                }));
                let _ = tx.send(BackendUpdate::FormatModelsLoaded(Ok(Vec::new())));
                match res {
                    Ok(()) => {
                        let _ = tx.send(BackendUpdate::Notice {
                            message: "ChatGPT からログアウトしました".to_string(),
                            is_error: false,
                        });
                    }
                    Err(err) => {
                        let _ = tx.send(BackendUpdate::Notice {
                            message: err,
                            is_error: true,
                        });
                    }
                }
            });
        }
        DesktopCommand::CopyText(text) => {
            if let Err(err) = copy_to_clipboard(&text) {
                let _ = ui_tx.send(BackendUpdate::Notice {
                    message: err,
                    is_error: true,
                });
            }
        }
        DesktopCommand::ClearHistory => {
            let _ = session.clear_history();
            let _ = ui_tx.send(BackendUpdate::HistoryCleared);
        }
        DesktopCommand::ShowMainWindow => {
            let _ = ui_tx.send(BackendUpdate::ShowMainWindow);
        }
        DesktopCommand::QuitApp => {
            drop(active_capture.take());
            hotkey_mgr.set_recording_hotkeys_active(false);
            let _ = ui_tx.send(BackendUpdate::QuitApp);
            return false;
        }
    }
    true
}

fn spawn_backend_thread(
    paths: AppPaths,
    cmd_tx: Sender<DesktopCommand>,
    cmd_rx: Receiver<DesktopCommand>,
    ui_tx: Sender<BackendUpdate>,
    tray: Arc<TrayHandle>,
) {
    thread::Builder::new()
        .name("ohv-backend".to_string())
        .spawn(move || {
            let mut session = DesktopSession::new(paths.clone());
            let mut asr_mgr = AsrEngineManager::new();
            asr_mgr.configure_from_app_config(
                &session.config().transcript_mode,
                session.config().haas_buffered_streaming,
                session.config().haas_stream_chunk_frames,
                session.config().haas_stream_right_frames,
            );
            let mut active_capture: Option<LiveMicCapture> = None;
            let mut hotkey_mgr = GlobalHotkeyManager::start(&session.config().hotkey, cmd_tx);
            let mut last_toggle_at: Option<Instant> = None;
            let mut last_partial_at = Instant::now();
            let mut last_partial_samples: usize = 0;
            let mut last_asr_used: Option<Instant> = None;
            let in_flight_downloads =
                Arc::new(Mutex::new(std::collections::HashSet::<String>::new()));

            loop {
                // 1. When idle, block on cmd_rx with a 500ms timeout (no 50Hz busy-polling)
                if active_capture.is_none() || session.phase() != SessionPhase::Recording {
                    let keep_mins = session.config().keep_worker_minutes;
                    if asr_mgr.is_loaded() {
                        if let Some(last) = last_asr_used {
                            let ttl = if keep_mins == 0 {
                                Duration::from_secs(5)
                            } else {
                                Duration::from_secs(u64::from(keep_mins) * 60)
                            };
                            if last.elapsed() >= ttl {
                                asr_mgr.unload();
                                last_asr_used = None;
                            }
                        }
                    }

                    match cmd_rx.recv_timeout(Duration::from_millis(500)) {
                        Ok(cmd) => {
                            if !handle_backend_command(
                                cmd,
                                &paths,
                                &mut session,
                                &mut asr_mgr,
                                &mut active_capture,
                                &mut hotkey_mgr,
                                &tray,
                                &ui_tx,
                                &mut last_toggle_at,
                                &mut last_partial_at,
                                &mut last_partial_samples,
                                &mut last_asr_used,
                                &in_flight_downloads,
                            ) {
                                return;
                            }
                        }
                        Err(RecvTimeoutError::Timeout) => continue,
                        Err(RecvTimeoutError::Disconnected) => return,
                    }
                }

                // 2. Drain any additional queued UI commands without blocking audio processing
                loop {
                    let cmd = match cmd_rx.try_recv() {
                        Ok(c) => c,
                        Err(mpsc::TryRecvError::Empty) => break,
                        Err(mpsc::TryRecvError::Disconnected) => return,
                    };
                    if !handle_backend_command(
                        cmd,
                        &paths,
                        &mut session,
                        &mut asr_mgr,
                        &mut active_capture,
                        &mut hotkey_mgr,
                        &tray,
                        &ui_tx,
                        &mut last_toggle_at,
                        &mut last_partial_at,
                        &mut last_partial_samples,
                        &mut last_asr_used,
                        &in_flight_downloads,
                    ) {
                        return;
                    }
                }

                // 3. Drain real-time audio frames while recording
                if active_capture.is_some() && session.phase() == SessionPhase::Recording {
                    let step = session.drain_audio_step();
                    let had_audio = !step.telemetry.is_empty();
                    for sample in step.telemetry {
                        let _ = ui_tx.send(BackendUpdate::AudioTelemetry {
                            rms: sample.rms,
                            peak: sample.peak,
                            is_speech: sample.is_speech,
                        });
                    }
                    if let Some(utt_pcm) = step.completed_pcm {
                        active_capture = None;
                        hotkey_mgr.set_recording_hotkeys_active(false);
                        finish_recognition_flow(
                            &mut session,
                            &utt_pcm,
                            &mut asr_mgr,
                            &tray,
                            &ui_tx,
                            &mut last_asr_used,
                        );
                    } else {
                        // Streaming partial caption (~350ms interval, incremental prefix commit)
                        let cur_len = session.recorded_len();
                        if session.config().partial_caption
                            && cur_len >= 8_000
                            && cur_len.saturating_sub(last_partial_samples) >= 4_800
                            && last_partial_at.elapsed() >= Duration::from_millis(350)
                        {
                            last_partial_at = Instant::now();
                            last_partial_samples = cur_len;
                            let snap = session.recorded_pcm_snapshot(16_000 * 60);
                            let model_id = session.config().active_model_id.clone();
                            let models_dir = session.paths().models_dir.clone();
                            if let Ok(partial) =
                                asr_mgr.transcribe_partial_streaming(&model_id, &models_dir, &snap)
                            {
                                last_asr_used = Some(Instant::now());
                                let txt = partial.raw_text.trim().to_string();
                                if !txt.is_empty() {
                                    let _ = ui_tx.send(BackendUpdate::PartialTranscript {
                                        text: txt,
                                        infer_ms: partial.asr_ms,
                                    });
                                }
                            }
                        }
                        if !had_audio {
                            thread::sleep(Duration::from_millis(8));
                        }
                    }
                }
            }
        })
        .expect("failed to spawn ohv-backend thread");
}

fn run_recognition_pipeline(
    session: &mut DesktopSession,
    pcm: &[f32],
    asr_mgr: &mut AsrEngineManager,
    ui_tx: &Sender<BackendUpdate>,
) {
    if pcm.len() < 800 {
        asr_mgr.reset_streaming();
        session.abort_recognition();
        sound::play_for_config(session.config(), SoundCue::Error);
        let _ = ui_tx.send(BackendUpdate::RecognitionFailed(
            "録音時間が短すぎます（音声を検出できませんでした）".to_string(),
        ));
        return;
    }

    let _ = ui_tx.send(BackendUpdate::RecognizingStarted);
    let vad_ms = session.vad_elapsed_ms();
    let model_id = session.config().active_model_id.clone();
    let models_dir = session.paths().models_dir.clone();
    let auto_copy = session.config().auto_copy;
    let auto_paste = session.config().auto_paste;

    match asr_mgr.finalize_streaming(&model_id, &models_dir, pcm) {
        Ok(asr) => {
            if asr.raw_text.trim().is_empty() {
                session.abort_recognition();
                sound::play_for_config(session.config(), SoundCue::Error);
                let _ = ui_tx.send(BackendUpdate::RecognitionFailed(
                    "音声を認識できませんでした（マイク入力を確認してください）".to_string(),
                ));
                return;
            }
            let committed = session.commit_transcription(&asr.raw_text, vad_ms, asr.asr_ms, 0.0);
            let delivery = match deliver_text(&committed.item.text, auto_copy, auto_paste) {
                Ok(outcome) => outcome,
                Err(err) => {
                    let _ = ui_tx.send(BackendUpdate::Notice {
                        message: err,
                        is_error: true,
                    });
                    ohv_desktop::clipboard::DeliveryOutcome::default()
                }
            };
            if auto_paste && !delivery.pasted && session.config().recovery_history {
                save_recovery_text(&committed.item.text);
            }
            sound::play_for_config(session.config(), SoundCue::Commit);
            let mut item = committed.item;
            item.total_ms += delivery.latency_ms;

            let _ = ui_tx.send(BackendUpdate::UtteranceCommitted {
                item,
                vad_ms,
                asr_ms: asr.asr_ms,
                format_ms: committed.format_ms,
                paste_ms: delivery.latency_ms,
                copied: delivery.copied,
                pasted: delivery.pasted,
                auto_paste_requested: auto_paste,
            });
            if let Some(warn) = committed.format_warning {
                let _ = ui_tx.send(BackendUpdate::Notice {
                    message: warn,
                    is_error: true,
                });
            }
        }
        Err(err) => {
            session.abort_recognition();
            sound::play_for_config(session.config(), SoundCue::Error);
            let _ = ui_tx.send(BackendUpdate::RecognitionFailed(err));
        }
    }
}

fn apply_updates_to_state(
    st: &mut DesktopAppState,
    updates: &[BackendUpdate],
    active_dl_pct: &mut std::collections::HashMap<String, u8>,
) {
    for upd in updates {
        match upd {
            BackendUpdate::AudioTelemetry {
                rms,
                peak,
                is_speech,
            } => {
                st.live_rms = *rms;
                st.live_peak = *peak;
                st.is_speech_detected = *is_speech;
                st.waveform_bars.rotate_left(1);
                let norm = (*rms * 14.0).clamp(0.05, 1.0);
                st.waveform_bars[23] = norm;
            }
            BackendUpdate::RecordingStarted {
                device_name,
                sample_rate,
            } => {
                st.is_listening = true;
                st.is_recognizing = false;
                st.status_label = format!("録音中 ({}Hz)", sample_rate);
                st.partial_transcript = format!("「{device_name}」から音声を取得しています...");
                st.notice_message = None;
            }
            BackendUpdate::PartialTranscript { text, .. } => {
                st.partial_transcript = text.clone();
            }
            BackendUpdate::RecognizingStarted => {
                st.is_listening = false;
                st.is_recognizing = true;
                st.is_speech_detected = false;
                st.status_label = "認識・整形中...".to_string();
                st.partial_transcript = "ローカル認識を実行中...".to_string();
            }
            BackendUpdate::RecordingStopped => {
                st.is_listening = false;
                st.is_recognizing = false;
                st.is_speech_detected = false;
                st.live_rms = 0.0;
                st.live_peak = 0.0;
                st.waveform_bars = [0.0; 24];
                st.status_label = "待機中".to_string();
                st.partial_transcript.clear();
            }
            BackendUpdate::UtteranceCommitted {
                item,
                vad_ms,
                asr_ms,
                format_ms,
                paste_ms,
                pasted,
                auto_paste_requested,
                ..
            } => {
                st.is_listening = false;
                st.is_recognizing = false;
                st.is_speech_detected = false;
                st.live_rms = 0.0;
                st.live_peak = 0.0;
                st.waveform_bars = [0.0; 24];
                st.status_label = "待機中".to_string();
                st.partial_transcript.clear();
                st.last_transcript = item.text.clone();
                st.has_latency_sample = true;
                st.last_vad_ms = *vad_ms;
                st.last_asr_ms = *asr_ms;
                st.last_format_ms = *format_ms;
                st.last_paste_ms = *paste_ms;
                st.history.insert(0, item.clone());
                if st.history.len() > MAX_HISTORY_ITEMS {
                    st.history.truncate(MAX_HISTORY_ITEMS);
                }
                st.notice_message = Some(if *pasted {
                    format!("認識完了 ({:.0}ms) — 貼り付けました", item.total_ms)
                } else if *auto_paste_requested {
                    format!(
                        "認識完了 ({:.0}ms) — クリップボードにコピーしました（Ctrl+V で貼付）",
                        item.total_ms
                    )
                } else {
                    format!(
                        "認識完了 ({:.0}ms) — クリップボードにコピーしました",
                        item.total_ms
                    )
                });
                st.notice_is_error = false;
            }
            BackendUpdate::RecognitionFailed(msg) => {
                st.is_listening = false;
                st.is_recognizing = false;
                st.is_speech_detected = false;
                st.live_rms = 0.0;
                st.live_peak = 0.0;
                st.waveform_bars = [0.0; 24];
                st.status_label = "待機中".to_string();
                st.partial_transcript.clear();
                st.notice_message = Some(msg.clone());
                st.notice_is_error = true;
            }
            BackendUpdate::InputConfigChanged(input) => {
                st.input = input.clone();
            }
            BackendUpdate::DisplayConfigChanged(display) => {
                st.display = display.clone();
            }
            BackendUpdate::FormatConfigChanged(fmt) => {
                st.format = fmt.clone();
            }
            BackendUpdate::VadConfigChanged(vad) => {
                st.vad = vad.clone();
            }
            BackendUpdate::SelectedDeviceChanged(dev) => {
                st.selected_device = dev.clone();
            }
            BackendUpdate::DevicesRefreshed(devs) => {
                st.available_devices = devs.clone();
                if !st.available_devices.contains(&st.selected_device) {
                    st.selected_device = DEFAULT_MIC_LABEL.to_string();
                }
                st.notice_message = Some(format!(
                    "マイクデバイスを再検出しました（{}件）",
                    devs.len()
                ));
                st.notice_is_error = false;
            }
            BackendUpdate::ModelsRefreshed(cards) => {
                let mut next_cards = cards.clone();
                for c in &mut next_cards {
                    if let Some(&pct) = active_dl_pct.get(&c.id) {
                        c.downloading_pct = Some(pct);
                    }
                }
                st.models = next_cards;
            }
            BackendUpdate::DownloadProgress { model_id, pct } => {
                active_dl_pct.insert(model_id.clone(), *pct);
                if let Some(m) = st.models.iter_mut().find(|m| &m.id == model_id) {
                    m.downloading_pct = Some(*pct);
                }
            }
            BackendUpdate::DownloadFinished { model_id } => {
                active_dl_pct.remove(model_id);
                if let Some(m) = st.models.iter_mut().find(|m| &m.id == model_id) {
                    m.downloading_pct = None;
                }
            }
            BackendUpdate::ActiveModelChanged(id) => {
                st.active_model_id = id.clone();
            }
            BackendUpdate::FormatModelsLoaded(res) => {
                st.format_models_loading = false;
                match res {
                    Ok(models) => {
                        st.format_models = models.clone();
                        st.format_models_error = None;
                    }
                    Err(err) => {
                        st.format_models.clear();
                        st.format_models_error = Some(err.clone());
                    }
                }
            }
            BackendUpdate::ChatGptAuthUpdated(auth) => {
                st.chatgpt_auth = auth.clone();
            }
            BackendUpdate::HistoryCleared => {
                st.history.clear();
                st.last_transcript.clear();
                st.notice_message = Some("履歴をクリアしました".to_string());
                st.notice_is_error = false;
            }
            BackendUpdate::ShowMainWindow | BackendUpdate::QuitApp => {}
            BackendUpdate::Notice { message, is_error } => {
                st.notice_message = Some(message.clone());
                st.notice_is_error = *is_error;
            }
        }
    }
}

async fn open_main_window_async(
    cx: &mut AsyncApp,
    state: DesktopAppState,
    cmd_tx: Sender<DesktopCommand>,
) -> Option<WindowHandle<DesktopAppShell>> {
    let options = WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(Bounds {
            origin: point(px(140.0), px(90.0)),
            size: size(px(1120.0), px(740.0)),
        })),
        titlebar: Some(TitlebarOptions {
            title: Some("OpenHinoVoice v1.0".into()),
            ..Default::default()
        }),
        window_min_size: Some(size(px(860.0), px(580.0))),
        app_id: Some("openhinovoice-v1".to_string()),
        ..Default::default()
    };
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

    create_application().run(move |cx: &mut App| {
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

        let initial_devices = list_input_devices();
        let initial_models = scan_model_cards(&paths.models_dir);
        let initial_history = paths.load_history();
        let selected_device = config
            .microphone
            .clone()
            .filter(|d| initial_devices.contains(d))
            .unwrap_or_else(|| DEFAULT_MIC_LABEL.to_string());

        let active_model_id = if find_catalog_entry(&config.active_model_id).is_some() {
            config.active_model_id.clone()
        } else {
            DEFAULT_MODEL_ID.to_string()
        };

        let mut app_state = DesktopAppState::default();
        app_state.active_model_id = active_model_id;
        app_state.input = config.input_state();
        app_state.display = config.display_state();
        app_state.format = config.format_state();
        let initial_cg = chatgpt_auth::status();
        app_state.chatgpt_auth = ChatGptAuthState {
            signed_in: initial_cg.signed_in,
            signing_in: false,
            email: initial_cg.email,
            plan_usage: initial_cg.plan_usage,
        };
        app_state.vad = config.vad_state();
        app_state.available_devices = initial_devices;
        app_state.selected_device = selected_device;
        app_state.models = initial_models;
        if let Some(first) = initial_history.first() {
            app_state.last_transcript = first.text.clone();
        }
        app_state.history = initial_history;

        let initial_fmt_state = app_state.format.clone();
        let should_prefetch_models = match initial_fmt_state.provider.as_str() {
            "openai-compat" => !initial_fmt_state.base_url.trim().is_empty(),
            "anthropic" => !initial_fmt_state.api_key.trim().is_empty(),
            "chatgpt" => app_state.chatgpt_auth.signed_in,
            _ => false,
        };
        if should_prefetch_models {
            app_state.format_models_loading = true;
            let _ = cmd_tx.send(DesktopCommand::FetchFormatModels(initial_fmt_state));
        }

        spawn_backend_thread(paths, cmd_tx.clone(), cmd_rx, ui_tx, Arc::clone(&tray));

        let mut shadow_state = app_state.clone();
        let bounds = Bounds::centered(None, size(px(1120.0), px(740.0)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: Some(TitlebarOptions {
                title: Some("OpenHinoVoice v1.0".into()),
                ..Default::default()
            }),
            window_min_size: Some(size(px(860.0), px(580.0))),
            app_id: Some("openhinovoice-v1".to_string()),
            ..Default::default()
        };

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

        let initial_overlay_enabled = config.live_caption && config.hud_style != "off";
        let initial_caption_pos = config.caption_position.clone();
        let initial_hud_style = HudStyle::from_config(&config.hud_style);
        let main_window_id_set = Arc::clone(&main_window_id);
        let cmd_tx_reopen = cmd_tx.clone();

        cx.spawn(async move |cx| {
            let _keep_single_instance = _single_instance;
            let mut main_handle: Option<WindowHandle<DesktopAppShell>> = match initial_window_task {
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

            let mut active_dl_pct: std::collections::HashMap<String, u8> =
                std::collections::HashMap::new();
            let mut overlay_enabled = initial_overlay_enabled;
            let mut caption_position = initial_caption_pos;
            let mut hud_style = initial_hud_style;
            let mut overlay_handle: Option<WindowHandle<LiveOverlayHost>> = None;
            let mut overlay_close_at: Option<Instant> = None;
            let mut overlay_animating = false;
            let mut latest_rms: f32 = 0.0;
            let mut last_frame = Instant::now();

            loop {
                let poll_interval = if overlay_animating || shadow_state.is_listening {
                    Duration::from_millis(16)
                } else {
                    Duration::from_millis(50)
                };
                cx.background_executor().timer(poll_interval).await;

                let now = Instant::now();
                let dt_sec = now.duration_since(last_frame).as_secs_f32().min(0.05);
                last_frame = now;

                let mut updates = Vec::new();
                while let Ok(u) = ui_rx.try_recv() {
                    updates.push(u);
                }

                // Drive live top-of-screen overlay window, tray window reopen, and clean quit
                let mut should_show_main = false;
                let mut should_quit = false;

                for upd in &updates {
                    match upd {
                        BackendUpdate::ShowMainWindow => {
                            should_show_main = true;
                        }
                        BackendUpdate::QuitApp => {
                            should_quit = true;
                        }
                        BackendUpdate::DisplayConfigChanged(display) => {
                            overlay_enabled = display.live_caption && display.hud_style != "off";
                            caption_position = display.caption_position.clone();
                            hud_style = HudStyle::from_config(&display.hud_style);
                            if !overlay_enabled {
                                if let Some(h) = overlay_handle.take() {
                                    let _ = h.update(cx, |_, window, _| window.remove_window());
                                }
                                overlay_close_at = None;
                            } else if let Some(h) = &overlay_handle {
                                let _ = h.update(cx, |host, _window, cx| {
                                    host.set_hud_style(hud_style, cx);
                                });
                            }
                        }
                        BackendUpdate::AudioTelemetry { rms, .. } => {
                            latest_rms = *rms;
                        }
                        BackendUpdate::RecordingStarted { .. } => {
                            latest_rms = 0.0;
                            overlay_close_at = None;
                            if overlay_enabled {
                                if overlay_handle.is_none() {
                                    overlay_handle =
                                        open_live_overlay(cx, &caption_position, hud_style).await;
                                }
                                if let Some(h) = &overlay_handle {
                                    let _ = h.update(cx, |host, _window, cx| {
                                        host.set_hud_style(hud_style, cx);
                                        host.apply_event(OverlayEvent::RecordingStarted, cx);
                                    });
                                }
                            }
                        }
                        BackendUpdate::PartialTranscript { text, infer_ms } => {
                            if let Some(h) = &overlay_handle {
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
                            latest_rms = 0.0;
                            overlay_close_at = None;
                            if let Some(h) = &overlay_handle {
                                let _ = h.update(cx, |host, _window, cx| {
                                    host.apply_event(OverlayEvent::TranscribingStarted, cx);
                                });
                            }
                        }
                        BackendUpdate::RecordingStopped => {
                            latest_rms = 0.0;
                            overlay_close_at = None;
                            if let Some(h) = overlay_handle.take() {
                                let _ = h.update(cx, |_, window, _| window.remove_window());
                            }
                        }
                        BackendUpdate::UtteranceCommitted {
                            item,
                            copied,
                            auto_paste_requested,
                            ..
                        } => {
                            latest_rms = 0.0;
                            // Only fall back to GPUI clipboard write if backend delivery did not
                            // already copy the text, avoiding double-writes & Wayland ownership races.
                            if !*copied && *auto_paste_requested {
                                let text_copy = item.text.clone();
                                let _ = cx.update(|cx| {
                                    cx.write_to_clipboard(ClipboardItem::new_string(text_copy));
                                });
                            }
                            if overlay_enabled {
                                if overlay_handle.is_none() {
                                    overlay_handle =
                                        open_live_overlay(cx, &caption_position, hud_style).await;
                                }
                                if let Some(h) = &overlay_handle {
                                    let ev = OverlayEvent::Committed {
                                        text: item.text.clone(),
                                        total_ms: item.total_ms,
                                    };
                                    let _ = h.update(cx, |host, _window, cx| {
                                        host.set_hud_style(hud_style, cx);
                                        host.apply_event(ev, cx);
                                    });
                                    overlay_close_at =
                                        Some(Instant::now() + Duration::from_millis(2400));
                                }
                            }
                        }
                        BackendUpdate::RecognitionFailed(msg) => {
                            latest_rms = 0.0;
                            if overlay_enabled {
                                if overlay_handle.is_none() {
                                    overlay_handle =
                                        open_live_overlay(cx, &caption_position, hud_style).await;
                                }
                                if let Some(h) = &overlay_handle {
                                    let ev = OverlayEvent::Error {
                                        message: msg.clone(),
                                    };
                                    let _ = h.update(cx, |host, _window, cx| {
                                        host.apply_event(ev, cx);
                                    });
                                    overlay_close_at =
                                        Some(Instant::now() + Duration::from_millis(3000));
                                }
                            }
                        }
                        _ => {}
                    }
                }

                if should_quit {
                    if let Some(h) = overlay_handle.take() {
                        let _ = h.update(cx, |_, window, _| window.remove_window());
                    }
                    let _ = cx.update(|cx| cx.quit());
                    return;
                }

                // Auto-dismiss overlay after commit/error timeout
                if let Some(deadline) = overlay_close_at {
                    if now >= deadline {
                        if let Some(h) = overlay_handle.take() {
                            let _ = h.update(cx, |_, window, _| window.remove_window());
                        }
                        overlay_close_at = None;
                    }
                }

                // 60fps spring physics & reactive waveform animation tick (gated on is_animating)
                if let Some(h) = &overlay_handle {
                    match h.update(cx, |host, _window, cx| host.tick(dt_sec, latest_rms, cx)) {
                        Ok(still_animating) => {
                            overlay_animating = still_animating;
                        }
                        Err(_) => {
                            overlay_handle = None;
                            overlay_close_at = None;
                            overlay_animating = false;
                        }
                    }
                } else {
                    overlay_animating = false;
                }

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
                            open_main_window_async(cx, shadow_state.clone(), cmd_tx_reopen.clone())
                                .await;
                        if let Some(ref h) = main_handle {
                            if let Ok(mut guard) = main_window_id_set.lock() {
                                *guard = Some(h.window_id());
                            }
                            let _ = cx.update(|cx| cx.activate(true));
                        }
                    }
                }
            }
        })
        .detach();

        cx.activate(true);
    });
}
