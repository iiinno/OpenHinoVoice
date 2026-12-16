//! OpenHinoVoice v1.0 native GPUI 0.3 + Material 3 Expressive production desktop entry point.

mod asr_worker;
mod audio_capture;
mod clipboard;
mod runtime;
mod storage;

use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use gpui::{
    div, prelude::*, px, size, App, Bounds, Context, Entity, IntoElement, Render, TitlebarOptions,
    Window, WindowBounds, WindowHandle, WindowOptions,
};
use ohv_format_fast::{FastLexicon, FormatProfile, FormattingPipeline, Tier0Config};
use ohv_m3e_theme::{M3ETheme, ThemeMode};
use ohv_speech_ffi::{HybridVadConfig, HybridVadGate, VadEvent};
use ohv_ui_app::{
    DesktopAppShell, DesktopAppState, DesktopCommand, HistoryItem, ModelCardState, VadSettingsState,
};
use ohv_ui_overlay::pill::{OverlayEvent, VoiceOverlayPill};
use ohv_win_io::PcmRingBuffer;

use crate::asr_worker::{download_model, find_catalog_entry, scan_model_cards, AsrEngineManager};
use crate::audio_capture::{list_input_devices, LiveMicCapture};
use crate::clipboard::{copy_to_clipboard, deliver_text};
use crate::storage::{now_hms, AppPaths, DEFAULT_MIC_LABEL};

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
    RecognizingStarted,
    RecordingStopped,
    UtteranceCommitted {
        item: HistoryItem,
        vad_ms: f32,
        asr_ms: f32,
        format_ms: f32,
        paste_ms: f32,
    },
    DevicesRefreshed(Vec<String>),
    ModelsRefreshed(Vec<ModelCardState>),
    DownloadProgress {
        model_id: String,
        pct: u8,
    },
    ActiveModelChanged(String),
    HistoryCleared,
    Notice {
        message: String,
        is_error: bool,
    },
    ToggleOverlayRequested,
}

struct LiveOverlayHost {
    pill: Entity<VoiceOverlayPill>,
}

impl LiveOverlayHost {
    fn new(pill: Entity<VoiceOverlayPill>) -> Self {
        Self { pill }
    }
}

impl Render for LiveOverlayHost {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = M3ETheme::current(cx);
        div()
            .flex()
            .items_center()
            .justify_center()
            .size_full()
            .bg(theme.colors.surface)
            .child(self.pill.clone())
    }
}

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

fn build_vad_config(vad: &VadSettingsState) -> HybridVadConfig {
    let mut cfg = HybridVadConfig::default();
    cfg.preroll_ms = vad.preroll_ms as u32;
    cfg.silence_close_ms = vad.silence_close_ms as u32;
    cfg.speech_ratio = vad.speech_ratio;
    cfg.min_speech_rms = vad.min_speech_rms;
    cfg
}

fn spawn_backend_thread(
    paths: AppPaths,
    cmd_rx: Receiver<DesktopCommand>,
    ui_tx: Sender<BackendUpdate>,
) {
    thread::Builder::new()
        .name("ohv-backend".to_string())
        .spawn(move || {
            let mut config = paths.load_config();
            let mut history = paths.load_history();
            let ring = Arc::new(PcmRingBuffer::with_capacity_pow2(32_768));
            let mut vad_gate = HybridVadGate::new(build_vad_config(&config.vad_state()), None);
            let formatter = FormattingPipeline::new(FastLexicon::empty(), Tier0Config::default());
            let mut asr_mgr = AsrEngineManager::new();

            let mut active_capture: Option<LiveMicCapture> = None;
            let mut recorded_pcm: Vec<f32> = Vec::with_capacity(16_000 * 30);
            let mut frame_buf = [0.0f32; 160];
            let mut vad_elapsed_ms: f32 = 0.0;

            loop {
                // 1. Drain all pending UI commands without blocking audio processing
                loop {
                    let cmd = match cmd_rx.try_recv() {
                        Ok(c) => c,
                        Err(mpsc::TryRecvError::Empty) => break,
                        Err(mpsc::TryRecvError::Disconnected) => return,
                    };

                    match cmd {
                        DesktopCommand::StartRecording => {
                            if active_capture.is_some() {
                                continue;
                            }
                            recorded_pcm.clear();
                            vad_elapsed_ms = 0.0;
                            vad_gate =
                                HybridVadGate::new(build_vad_config(&config.vad_state()), None);
                            // Drain any stale samples from the ring buffer
                            while ring.pop_into(&mut frame_buf) > 0 {}

                            match LiveMicCapture::start(
                                config.microphone.as_deref(),
                                Arc::clone(&ring),
                            ) {
                                Ok(cap) => {
                                    let _ = ui_tx.send(BackendUpdate::RecordingStarted {
                                        device_name: cap.device_name().to_string(),
                                        sample_rate: cap.sample_rate(),
                                    });
                                    active_capture = Some(cap);
                                }
                                Err(err) => {
                                    let _ = ui_tx.send(BackendUpdate::Notice {
                                        message: err,
                                        is_error: true,
                                    });
                                }
                            }
                        }
                        DesktopCommand::CancelRecording => {
                            active_capture = None;
                            recorded_pcm.clear();
                            let _ = ui_tx.send(BackendUpdate::RecordingStopped);
                            let _ = ui_tx.send(BackendUpdate::Notice {
                                message: "録音をキャンセルしました".to_string(),
                                is_error: false,
                            });
                        }
                        DesktopCommand::StopAndRecognize => {
                            active_capture = None;
                            while ring.pop_into(&mut frame_buf) > 0 {
                                recorded_pcm.extend_from_slice(&frame_buf);
                            }
                            let pcm = std::mem::take(&mut recorded_pcm);
                            run_recognition_pipeline(
                                &pcm,
                                vad_elapsed_ms,
                                &config,
                                &paths,
                                &mut history,
                                &formatter,
                                &mut asr_mgr,
                                &ui_tx,
                            );
                        }
                        DesktopCommand::SelectInputDevice(dev) => {
                            config.microphone = if dev == DEFAULT_MIC_LABEL {
                                None
                            } else {
                                Some(dev.clone())
                            };
                            let _ = paths.save_config(&config);
                            let _ = ui_tx.send(BackendUpdate::Notice {
                                message: format!("入力デバイスを「{dev}」に変更しました"),
                                is_error: false,
                            });
                        }
                        DesktopCommand::RefreshDevices => {
                            let devices = list_input_devices();
                            let _ = ui_tx.send(BackendUpdate::DevicesRefreshed(devices));
                        }
                        DesktopCommand::SelectModel(model_id) => {
                            config.active_model_id = model_id.clone();
                            let _ = paths.save_config(&config);
                            let _ = ui_tx.send(BackendUpdate::ActiveModelChanged(model_id.clone()));
                            let _ = ui_tx.send(BackendUpdate::Notice {
                                message: format!("アクティブモデルを {model_id} に切り替えました"),
                                is_error: false,
                            });
                        }
                        DesktopCommand::DownloadModel(model_id) => {
                            if let Some(entry) = find_catalog_entry(&model_id) {
                                let dl_paths = paths.clone();
                                let dl_tx = ui_tx.clone();
                                let id_owned = model_id.clone();
                                thread::spawn(move || {
                                    let _ = dl_tx.send(BackendUpdate::Notice {
                                        message: format!(
                                            "{} のダウンロードを開始しました...",
                                            entry.name
                                        ),
                                        is_error: false,
                                    });
                                    let res = download_model(entry, &dl_paths.models_dir, |pct| {
                                        let _ = dl_tx.send(BackendUpdate::DownloadProgress {
                                            model_id: id_owned.clone(),
                                            pct,
                                        });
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
                        }
                        DesktopCommand::UpdateVad(vad) => {
                            config.apply_vad(&vad);
                            vad_gate = HybridVadGate::new(build_vad_config(&vad), None);
                            let _ = paths.save_config(&config);
                        }
                        DesktopCommand::ResetVad => {
                            let def = VadSettingsState::default();
                            config.apply_vad(&def);
                            vad_gate = HybridVadGate::new(build_vad_config(&def), None);
                            let _ = paths.save_config(&config);
                            let _ = ui_tx.send(BackendUpdate::Notice {
                                message: "VAD 感度を既定値に戻しました".to_string(),
                                is_error: false,
                            });
                        }
                        DesktopCommand::UpdateInput(input) => {
                            config.apply_input(&input);
                            let _ = paths.save_config(&config);
                        }
                        DesktopCommand::UpdateDisplay(display) => {
                            config.apply_display(&display);
                            let _ = paths.save_config(&config);
                        }
                        DesktopCommand::UpdateFormat(fmt) => {
                            config.apply_format(&fmt);
                            let _ = paths.save_config(&config);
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
                            history.clear();
                            let _ = paths.save_history(&history);
                            let _ = ui_tx.send(BackendUpdate::HistoryCleared);
                        }
                        DesktopCommand::ToggleOverlayWindow => {
                            let _ = ui_tx.send(BackendUpdate::ToggleOverlayRequested);
                        }
                    }
                }

                // 2. Drain real-time audio frames while recording
                if active_capture.is_some() {
                    let mut processed_any = false;
                    loop {
                        let n = ring.pop_into(&mut frame_buf);
                        if n == 0 {
                            break;
                        }
                        processed_any = true;
                        let slice = &frame_buf[..n];
                        recorded_pcm.extend_from_slice(slice);

                        let (rms, peak) = compute_level(slice);
                        let t_vad = Instant::now();
                        let mut is_speech = rms >= config.segment.min_speech_rms;
                        let mut auto_utterance: Option<Vec<f32>> = None;

                        if let Ok(events) = vad_gate.push_frame(slice) {
                            vad_elapsed_ms = t_vad.elapsed().as_secs_f32() * 1000.0;
                            for ev in events {
                                match ev {
                                    VadEvent::PreGateOnset | VadEvent::SpeechConfirmed { .. } => {
                                        is_speech = true;
                                    }
                                    VadEvent::PreGateFalseAlarm => {
                                        is_speech = false;
                                    }
                                    VadEvent::UtteranceReady { pcm, .. } => {
                                        auto_utterance = Some(pcm);
                                    }
                                }
                            }
                        }

                        let _ = ui_tx.send(BackendUpdate::AudioTelemetry {
                            rms,
                            peak,
                            is_speech,
                        });

                        if let Some(utt_pcm) = auto_utterance {
                            active_capture = None;
                            recorded_pcm.clear();
                            run_recognition_pipeline(
                                &utt_pcm,
                                vad_elapsed_ms,
                                &config,
                                &paths,
                                &mut history,
                                &formatter,
                                &mut asr_mgr,
                                &ui_tx,
                            );
                            break;
                        }
                    }
                    if !processed_any {
                        thread::sleep(Duration::from_millis(8));
                    }
                } else {
                    thread::sleep(Duration::from_millis(20));
                }
            }
        })
        .expect("failed to spawn ohv-backend thread");
}

#[allow(clippy::too_many_arguments)]
fn run_recognition_pipeline(
    pcm: &[f32],
    vad_ms: f32,
    config: &storage::AppConfig,
    paths: &AppPaths,
    history: &mut Vec<HistoryItem>,
    formatter: &FormattingPipeline,
    asr_mgr: &mut AsrEngineManager,
    ui_tx: &Sender<BackendUpdate>,
) {
    let _ = ui_tx.send(BackendUpdate::RecognizingStarted);

    match asr_mgr.transcribe(&config.active_model_id, &paths.models_dir, pcm) {
        Ok(asr) => {
            let t_fmt = Instant::now();
            let formatted = formatter.format(&asr.raw_text, FormatProfile::General);
            let format_ms = t_fmt.elapsed().as_secs_f32() * 1000.0;
            let text = if formatted.text.trim().is_empty() {
                asr.raw_text
            } else {
                formatted.text
            };

            let paste_ms = match deliver_text(&text, config.auto_copy, config.auto_paste) {
                Ok(ms) => ms,
                Err(err) => {
                    let _ = ui_tx.send(BackendUpdate::Notice {
                        message: err,
                        is_error: true,
                    });
                    0.0
                }
            };

            let total_ms = vad_ms + asr.asr_ms + format_ms + paste_ms;
            let item = HistoryItem {
                timestamp: now_hms(),
                text,
                total_ms,
                model_id: config.active_model_id.clone(),
            };
            history.insert(0, item.clone());
            let _ = paths.save_history(history);

            let _ = ui_tx.send(BackendUpdate::UtteranceCommitted {
                item,
                vad_ms,
                asr_ms: asr.asr_ms,
                format_ms,
                paste_ms,
            });
        }
        Err(err) => {
            let _ = ui_tx.send(BackendUpdate::RecordingStopped);
            let _ = ui_tx.send(BackendUpdate::Notice {
                message: err,
                is_error: true,
            });
        }
    }
}

fn compute_level(frame: &[f32]) -> (f32, f32) {
    if frame.is_empty() {
        return (0.0, 0.0);
    }
    let mut sum_sq = 0.0f32;
    let mut peak = 0.0f32;
    for &s in frame {
        let a = s.abs();
        sum_sq += s * s;
        if a > peak {
            peak = a;
        }
    }
    ((sum_sq / frame.len() as f32).sqrt(), peak)
}

fn main() {
    let overlay_demo = std::env::args().any(|arg| arg == "--overlay-demo");

    create_application().run(move |cx: &mut App| {
        let paths = AppPaths::resolve();
        let config = paths.load_config();
        let initial_mode = if config.is_dark_theme() {
            ThemeMode::Dark
        } else {
            ThemeMode::Light
        };
        cx.set_global(M3ETheme::from_seed(
            ohv_m3e_theme::M3EColorScheme::default_seed(),
            initial_mode,
        ));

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
            cx.activate(true);
            return;
        }

        let (cmd_tx, cmd_rx) = mpsc::channel::<DesktopCommand>();
        let (ui_tx, ui_rx) = mpsc::channel::<BackendUpdate>();

        let initial_devices = list_input_devices();
        let initial_models = scan_model_cards(&paths.models_dir);
        let initial_history = paths.load_history();
        let selected_device = config
            .microphone
            .clone()
            .filter(|d| initial_devices.contains(d))
            .unwrap_or_else(|| DEFAULT_MIC_LABEL.to_string());

        let mut app_state = DesktopAppState::default();
        app_state.active_model_id = config.active_model_id.clone();
        app_state.input = config.input_state();
        app_state.display = config.display_state();
        app_state.format = config.format_state();
        app_state.vad = config.vad_state();
        app_state.available_devices = initial_devices;
        app_state.selected_device = selected_device;
        app_state.models = initial_models;
        if let Some(first) = initial_history.first() {
            app_state.last_transcript = first.text.clone();
        }
        app_state.history = initial_history;

        spawn_backend_thread(paths, cmd_rx, ui_tx);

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

        let task = cx.open_window(options, move |_window, cx| {
            let tx = cmd_tx.clone();
            cx.new(|_cx| {
                DesktopAppShell::new(app_state).with_desktop_command_handler(move |cmd| {
                    let _ = tx.send(cmd);
                })
            })
        });

        cx.spawn(async move |cx| {
            let main_handle = match task.await {
                Ok(h) => {
                    eprintln!("[ohv-desktop] main window opened");
                    h
                }
                Err(err) => {
                    eprintln!("[ohv-desktop] open_window failed: {err:#}");
                    let _ = cx.update(|cx| cx.quit());
                    return;
                }
            };

            let mut overlay_win: Option<(WindowHandle<LiveOverlayHost>, Entity<VoiceOverlayPill>)> =
                None;

            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(16))
                    .await;

                let mut updates = Vec::new();
                while let Ok(u) = ui_rx.try_recv() {
                    updates.push(u);
                }

                if updates.is_empty() {
                    continue;
                }

                let mut toggle_overlay = false;
                let _ = main_handle.update(cx, |shell, _window, cx| {
                    shell.apply_state_update(
                        |st| {
                            for upd in &updates {
                                match upd {
                                    BackendUpdate::AudioTelemetry {
                                        rms,
                                        peak,
                                        is_speech,
                                    } => {
                                        st.live_rms = *rms;
                                        st.live_peak = *peak;
                                        st.is_speech_detected = *is_speech;
                                        // Shift 24-bar rolling waveform left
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
                                        st.status_label =
                                            format!("録音中 ({}Hz)", sample_rate);
                                        st.partial_transcript =
                                            format!("「{device_name}」から音声を取得しています...");
                                        st.notice_message = None;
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
                                        st.notice_message = Some(format!(
                                            "認識完了 ({:.1}ms) — クリップボードに反映しました",
                                            item.total_ms
                                        ));
                                        st.notice_is_error = false;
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
                                        st.models = cards.clone();
                                    }
                                    BackendUpdate::DownloadProgress { model_id, pct } => {
                                        if let Some(m) =
                                            st.models.iter_mut().find(|m| &m.id == model_id)
                                        {
                                            m.downloading_pct = Some(*pct);
                                        }
                                    }
                                    BackendUpdate::ActiveModelChanged(id) => {
                                        st.active_model_id = id.clone();
                                    }
                                    BackendUpdate::HistoryCleared => {
                                        st.history.clear();
                                        st.last_transcript.clear();
                                        st.notice_message =
                                            Some("履歴をクリアしました".to_string());
                                        st.notice_is_error = false;
                                    }
                                    BackendUpdate::Notice { message, is_error } => {
                                        st.notice_message = Some(message.clone());
                                        st.notice_is_error = *is_error;
                                    }
                                    BackendUpdate::ToggleOverlayRequested => {
                                        toggle_overlay = true;
                                    }
                                }
                            }
                        },
                        cx,
                    );
                });

                // Drive live overlay pill if open
                if let Some((ref win_handle, ref pill_entity)) = overlay_win {
                    let _ = win_handle.update(cx, |_host, _w, cx| {
                        pill_entity.update(cx, |pill, cx| {
                            for upd in &updates {
                                match upd {
                                    BackendUpdate::AudioTelemetry { rms, .. } => {
                                        pill.tick(1.0 / 60.0, *rms);
                                    }
                                    BackendUpdate::RecordingStarted { .. } => {
                                        pill.apply_event(OverlayEvent::PartialUpdated {
                                            text: "聞いています...".to_string(),
                                            infer_ms: None,
                                        });
                                    }
                                    BackendUpdate::UtteranceCommitted { item, .. } => {
                                        pill.apply_event(OverlayEvent::Committed {
                                            text: item.text.clone(),
                                            total_ms: item.total_ms,
                                        });
                                    }
                                    BackendUpdate::RecordingStopped => {
                                        pill.apply_event(OverlayEvent::ResetIdle);
                                    }
                                    _ => {}
                                }
                            }
                            cx.notify();
                        });
                    });
                }

                if toggle_overlay {
                    if let Some((win_handle, _)) = overlay_win.take() {
                        let _ = win_handle.update(cx, |_host, window, _cx| {
                            window.remove_window();
                        });
                        let _ = main_handle.update(cx, |shell, _w, cx| {
                            shell.apply_state_update(|st| st.overlay_visible = false, cx);
                        });
                    } else {
                        let open_res = cx.update(|cx| {
                            let bounds = Bounds::centered(None, size(px(540.0), px(96.0)), cx);
                            let options = WindowOptions {
                                window_bounds: Some(WindowBounds::Windowed(bounds)),
                                titlebar: Some(TitlebarOptions {
                                    title: Some("OpenHinoVoice Overlay".into()),
                                    ..Default::default()
                                }),
                                window_min_size: Some(size(px(360.0), px(72.0))),
                                app_id: Some("openhinovoice-v1".to_string()),
                                ..Default::default()
                            };
                            let pill_holder = std::sync::Arc::new(std::sync::Mutex::new(None));
                            let holder_clone = Arc::clone(&pill_holder);
                            let t = cx.open_window(options, move |_w, cx| {
                                let pill = cx.new(|_| VoiceOverlayPill::new());
                                *holder_clone.lock().unwrap() = Some(pill.clone());
                                cx.new(|_| LiveOverlayHost::new(pill))
                            });
                            (t, pill_holder)
                        });
                        let (t, holder) = open_res;
                        if let Ok(wh) = t.await {
                            if let Some(pill) = holder.lock().unwrap().take() {
                                overlay_win = Some((wh, pill));
                                let _ = main_handle.update(cx, |shell, _w, cx| {
                                    shell.apply_state_update(
                                        |st| st.overlay_visible = true,
                                        cx,
                                    );
                                });
                            }
                        }
                    }
                }
            }
        })
        .detach();

        cx.activate(true);
    });
}
