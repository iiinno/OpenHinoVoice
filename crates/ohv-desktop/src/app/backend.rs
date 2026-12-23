//! Real-time desktop backend worker handling recording, ASR, formatting, delivery, and settings.

use std::collections::HashSet;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use ohv_desktop::ai_formatter;
use ohv_desktop::asr_worker::{
    download_model, find_catalog_entry, scan_model_cards, AsrEngineManager,
};
use ohv_desktop::audio_capture::{list_input_devices, LiveMicCapture};
use ohv_desktop::chatgpt_auth;
use ohv_desktop::clipboard::{copy_to_clipboard, deliver_text, save_recovery_text};
use ohv_desktop::global_hotkey::GlobalHotkeyManager;
use ohv_desktop::session::{DesktopSession, SessionPhase};
use ohv_desktop::sound::{self, SoundCue};
use ohv_desktop::storage::AppPaths;
use ohv_desktop::tray::TrayHandle;
use ohv_ui_app::{AvailableModel, ChatGptAuthState, DesktopCommand};

use crate::app::state::BackendUpdate;

struct BackendWorker {
    paths: AppPaths,
    session: DesktopSession,
    asr_mgr: AsrEngineManager,
    active_capture: Option<LiveMicCapture>,
    hotkey_mgr: GlobalHotkeyManager,
    tray: Arc<TrayHandle>,
    ui_tx: Sender<BackendUpdate>,
    last_toggle_at: Option<Instant>,
    last_partial_at: Instant,
    last_partial_samples: usize,
    last_asr_used: Option<Instant>,
    in_flight_downloads: Arc<Mutex<HashSet<String>>>,
}

impl BackendWorker {
    fn new(
        paths: AppPaths,
        cmd_tx: Sender<DesktopCommand>,
        ui_tx: Sender<BackendUpdate>,
        tray: Arc<TrayHandle>,
    ) -> Self {
        let session = DesktopSession::new(paths.clone());
        let mut asr_mgr = AsrEngineManager::new();
        asr_mgr.configure_from_app_config(
            &session.config().transcript_mode,
            session.config().haas_buffered_streaming,
            session.config().haas_stream_chunk_frames,
            session.config().haas_stream_right_frames,
        );
        let hotkey_mgr = GlobalHotkeyManager::start(&session.config().hotkey, cmd_tx);

        Self {
            paths,
            session,
            asr_mgr,
            active_capture: None,
            hotkey_mgr,
            tray,
            ui_tx,
            last_toggle_at: None,
            last_partial_at: Instant::now(),
            last_partial_samples: 0,
            last_asr_used: None,
            in_flight_downloads: Arc::new(Mutex::new(HashSet::new())),
        }
    }

    fn run(mut self, cmd_rx: Receiver<DesktopCommand>) {
        loop {
            // 1. When idle, block on cmd_rx with a 500ms timeout (no 50Hz busy-polling).
            if self.active_capture.is_none() || self.session.phase() != SessionPhase::Recording {
                self.maybe_unload_idle_asr();

                match cmd_rx.recv_timeout(Duration::from_millis(500)) {
                    Ok(cmd) => {
                        if !self.handle_command(cmd) {
                            return;
                        }
                    }
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => return,
                }
            }

            // 2. Drain any additional queued UI commands without blocking audio processing.
            loop {
                let cmd = match cmd_rx.try_recv() {
                    Ok(c) => c,
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => return,
                };
                if !self.handle_command(cmd) {
                    return;
                }
            }

            // 3. Drain real-time audio frames while recording.
            if self.active_capture.is_some() && self.session.phase() == SessionPhase::Recording {
                self.poll_recording_audio();
            }
        }
    }

    fn maybe_unload_idle_asr(&mut self) {
        let keep_mins = self.session.config().keep_worker_minutes;
        if self.asr_mgr.is_loaded() {
            if let Some(last) = self.last_asr_used {
                if last.elapsed() >= idle_asr_ttl(keep_mins) {
                    self.asr_mgr.unload();
                    self.last_asr_used = None;
                }
            }
        }
    }

    fn set_idle_tray_status(&self) {
        let status = format!("待機中 · キー {}", self.session.config().hotkey);
        self.tray.set_status(&status, false);
    }

    fn within_toggle_debounce(&self, window_ms: u64) -> bool {
        is_within_debounce(self.last_toggle_at, Instant::now(), window_ms)
    }

    fn begin_recording_flow(&mut self) {
        // Play start cue before opening the mic stream so the chime does not bleed into VAD onset.
        sound::play_for_config(self.session.config(), SoundCue::RecordingStart);
        match LiveMicCapture::start(
            self.session.config().microphone.as_deref(),
            self.session.ring(),
        ) {
            Ok(cap) => {
                self.session.start_recording();
                self.session.append_usage_log("recording_start");
                self.hotkey_mgr.set_recording_hotkeys_active(true);
                self.asr_mgr.reset_streaming();
                self.last_partial_at = Instant::now();
                self.last_partial_samples = 0;
                self.tray.set_status("録音中...", true);
                let _ = self.ui_tx.send(BackendUpdate::RecordingStarted {
                    device_name: cap.device_name().to_string(),
                    sample_rate: cap.sample_rate(),
                });
                self.active_capture = Some(cap);
                // Pre-warm the local Haas model right after capture starts (mic buffers audio in
                // ring) so cold model load (~250 ms) never penalizes Stop-to-Paste latency.
                if !self.asr_mgr.is_loaded() {
                    let model_id = self.session.config().active_model_id.clone();
                    let models_dir = self.session.paths().models_dir.clone();
                    if self.asr_mgr.ensure_loaded(&model_id, &models_dir).is_ok()
                        && self.asr_mgr.is_loaded()
                    {
                        self.last_asr_used = Some(Instant::now());
                    }
                }
            }
            Err(err) => {
                sound::play_for_config(self.session.config(), SoundCue::Error);
                let _ = self.ui_tx.send(BackendUpdate::Notice {
                    message: err,
                    is_error: true,
                });
            }
        }
    }

    fn finish_recognition_flow(&mut self, pcm: &[f32]) {
        self.tray.set_status("認識・整形中...", false);
        self.run_recognition_pipeline(pcm);
        self.last_asr_used = Some(Instant::now());
        if self.session.config().keep_worker_minutes == 0 {
            self.asr_mgr.unload();
            self.last_asr_used = None;
        }
        self.set_idle_tray_status();
    }

    fn run_recognition_pipeline(&mut self, pcm: &[f32]) {
        if pcm.len() < 800 {
            self.asr_mgr.reset_streaming();
            self.session.abort_recognition();
            sound::play_for_config(self.session.config(), SoundCue::Error);
            let _ = self.ui_tx.send(BackendUpdate::RecognitionFailed(
                "録音時間が短すぎます（音声を検出できませんでした）".to_string(),
            ));
            return;
        }

        let _ = self.ui_tx.send(BackendUpdate::RecognizingStarted);
        let vad_ms = self.session.vad_elapsed_ms();
        let model_id = self.session.config().active_model_id.clone();
        let models_dir = self.session.paths().models_dir.clone();
        let auto_copy = self.session.config().auto_copy;
        let auto_paste = self.session.config().auto_paste;

        match self.asr_mgr.finalize_streaming(&model_id, &models_dir, pcm) {
            Ok(asr) => {
                if asr.raw_text.trim().is_empty() {
                    self.session.abort_recognition();
                    sound::play_for_config(self.session.config(), SoundCue::Error);
                    let _ = self.ui_tx.send(BackendUpdate::RecognitionFailed(
                        "音声を認識できませんでした（マイク入力を確認してください）".to_string(),
                    ));
                    return;
                }
                let raw = &asr.raw_text;
                let asr_ms = asr.asr_ms;
                let committed = self.session.commit_transcription(raw, vad_ms, asr_ms, 0.0);
                let delivery = match deliver_text(&committed.item.text, auto_copy, auto_paste) {
                    Ok(outcome) => outcome,
                    Err(err) => {
                        let _ = self.ui_tx.send(BackendUpdate::Notice {
                            message: err,
                            is_error: true,
                        });
                        ohv_desktop::clipboard::DeliveryOutcome::default()
                    }
                };
                if auto_paste && !delivery.pasted && self.session.config().recovery_history {
                    save_recovery_text(&committed.item.text);
                }
                sound::play_for_config(self.session.config(), SoundCue::Commit);
                let mut item = committed.item;
                item.total_ms += delivery.latency_ms;

                let _ = self.ui_tx.send(BackendUpdate::UtteranceCommitted {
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
                    let _ = self.ui_tx.send(BackendUpdate::Notice {
                        message: warn,
                        is_error: true,
                    });
                }
            }
            Err(err) => {
                self.session.abort_recognition();
                sound::play_for_config(self.session.config(), SoundCue::Error);
                let _ = self.ui_tx.send(BackendUpdate::RecognitionFailed(err));
            }
        }
    }

    fn poll_recording_audio(&mut self) {
        let step = self.session.drain_audio_step();
        let had_audio = !step.telemetry.is_empty();
        for sample in step.telemetry {
            let _ = self.ui_tx.send(BackendUpdate::AudioTelemetry {
                rms: sample.rms,
                peak: sample.peak,
                is_speech: sample.is_speech,
            });
        }
        if let Some(utt_pcm) = step.completed_pcm {
            self.active_capture = None;
            self.hotkey_mgr.set_recording_hotkeys_active(false);
            self.finish_recognition_flow(&utt_pcm);
            return;
        }

        // Streaming partial caption (~350ms interval, incremental prefix commit).
        let cur_len = self.session.recorded_len();
        if self.session.config().partial_caption
            && cur_len >= 8_000
            && cur_len.saturating_sub(self.last_partial_samples) >= 4_800
            && self.last_partial_at.elapsed() >= Duration::from_millis(350)
        {
            self.last_partial_at = Instant::now();
            self.last_partial_samples = cur_len;
            let snap = self.session.recorded_pcm_snapshot(16_000 * 60);
            let model_id = self.session.config().active_model_id.clone();
            let models_dir = self.session.paths().models_dir.clone();
            let res = self
                .asr_mgr
                .transcribe_partial_streaming(&model_id, &models_dir, &snap);
            if let Ok(partial) = res {
                self.last_asr_used = Some(Instant::now());
                let txt = partial.raw_text.trim().to_string();
                if !txt.is_empty() {
                    let _ = self.ui_tx.send(BackendUpdate::PartialTranscript {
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

    fn handle_command(&mut self, cmd: DesktopCommand) -> bool {
        match cmd {
            DesktopCommand::StartRecording => {
                if self.active_capture.is_some()
                    || self.session.phase() != SessionPhase::Idle
                    || self.within_toggle_debounce(300)
                {
                    return true;
                }
                self.last_toggle_at = Some(Instant::now());
                self.begin_recording_flow();
            }
            DesktopCommand::CancelRecording => {
                if self.session.phase() == SessionPhase::Idle && self.active_capture.is_none() {
                    return true;
                }
                self.active_capture = None;
                self.hotkey_mgr.set_recording_hotkeys_active(false);
                self.asr_mgr.reset_streaming();
                self.session.cancel_recording();
                self.session.append_usage_log("recording_cancelled");
                sound::play_for_config(self.session.config(), SoundCue::Cancel);
                self.set_idle_tray_status();
                let _ = self.ui_tx.send(BackendUpdate::RecordingStopped);
                let _ = self.ui_tx.send(BackendUpdate::Notice {
                    message: "録音をキャンセルしました".to_string(),
                    is_error: false,
                });
            }
            DesktopCommand::ToggleRecording => {
                if self.within_toggle_debounce(300) {
                    return true;
                }
                self.last_toggle_at = Some(Instant::now());
                match self.session.phase() {
                    SessionPhase::Idle if self.active_capture.is_none() => {
                        self.begin_recording_flow();
                    }
                    SessionPhase::Recording => {
                        self.active_capture = None;
                        self.hotkey_mgr.set_recording_hotkeys_active(false);
                        if let Some(pcm) = self.session.stop_and_take_pcm() {
                            self.finish_recognition_flow(&pcm);
                        } else {
                            let _ = self.ui_tx.send(BackendUpdate::RecordingStopped);
                        }
                    }
                    _ => {}
                }
            }
            DesktopCommand::StopAndRecognize => {
                if self.session.phase() != SessionPhase::Recording {
                    return true;
                }
                if self.within_toggle_debounce(200) {
                    return true;
                }
                self.last_toggle_at = Some(Instant::now());
                self.active_capture = None;
                self.hotkey_mgr.set_recording_hotkeys_active(false);
                let Some(pcm) = self.session.stop_and_take_pcm() else {
                    let _ = self.ui_tx.send(BackendUpdate::RecordingStopped);
                    return true;
                };
                self.finish_recognition_flow(&pcm);
            }
            DesktopCommand::SelectInputDevice(dev) => {
                let _ = self.session.select_input_device(&dev);
                let _ = self
                    .ui_tx
                    .send(BackendUpdate::SelectedDeviceChanged(dev.clone()));
                let _ = self.ui_tx.send(BackendUpdate::Notice {
                    message: format!("入力デバイスを「{dev}」に変更しました"),
                    is_error: false,
                });
            }
            DesktopCommand::RefreshDevices => {
                let devices = list_input_devices();
                let _ = self.ui_tx.send(BackendUpdate::DevicesRefreshed(devices));
            }
            DesktopCommand::SelectModel(model_id) => match self.session.select_model(&model_id) {
                Ok(valid_id) => {
                    let _ = self
                        .ui_tx
                        .send(BackendUpdate::ActiveModelChanged(valid_id.clone()));
                    let _ = self.ui_tx.send(BackendUpdate::Notice {
                        message: format!("アクティブモデルを {valid_id} に切り替えました"),
                        is_error: false,
                    });
                }
                Err(err) => {
                    let _ = self.ui_tx.send(BackendUpdate::Notice {
                        message: err,
                        is_error: true,
                    });
                }
            },
            DesktopCommand::DownloadModel(model_id) => {
                self.spawn_model_download(model_id);
            }
            DesktopCommand::UpdateVad(vad) => {
                let _ = self.session.update_vad(&vad);
                let _ = self.ui_tx.send(BackendUpdate::VadConfigChanged(
                    self.session.config().vad_state(),
                ));
            }
            DesktopCommand::ResetVad => {
                let _ = self.session.reset_vad();
                let _ = self.ui_tx.send(BackendUpdate::VadConfigChanged(
                    self.session.config().vad_state(),
                ));
                let _ = self.ui_tx.send(BackendUpdate::Notice {
                    message: "VAD 感度を既定値に戻しました".to_string(),
                    is_error: false,
                });
            }
            DesktopCommand::UpdateInput(input) => {
                let prev_hotkey = self.session.config().hotkey.clone();
                let _ = self.session.update_input(&input);
                self.asr_mgr.configure_from_app_config(
                    &self.session.config().transcript_mode,
                    self.session.config().haas_buffered_streaming,
                    self.session.config().haas_stream_chunk_frames,
                    self.session.config().haas_stream_right_frames,
                );
                let _ = self.ui_tx.send(BackendUpdate::InputConfigChanged(
                    self.session.config().input_state(),
                ));
                if input.hotkey != prev_hotkey {
                    match self.hotkey_mgr.update_hotkey(&input.hotkey) {
                        Ok(()) => {
                            let status = format!("待機中 · キー {}", input.hotkey);
                            self.tray.set_status(&status, false);
                            let _ = self.ui_tx.send(BackendUpdate::Notice {
                                message: format!(
                                    "ショートカットを「{}」に設定しました",
                                    input.hotkey
                                ),
                                is_error: false,
                            });
                        }
                        Err(err) => {
                            let _ = self.ui_tx.send(BackendUpdate::Notice {
                                message: err,
                                is_error: true,
                            });
                        }
                    }
                }
            }
            DesktopCommand::UpdateDisplay(display) => {
                let prev_set = self.session.config().sound_set.clone();
                let prev_vol = self.session.config().volume;
                let _ = self.session.update_display(&display);
                let _ = self.ui_tx.send(BackendUpdate::DisplayConfigChanged(
                    self.session.config().display_state(),
                ));
                if display.sounds && (display.sound_set != prev_set || display.volume != prev_vol) {
                    sound::play_cue(&display.sound_set, display.volume, SoundCue::Commit);
                }
            }
            DesktopCommand::UpdateFormat(fmt) => {
                let _ = self.session.update_format(&fmt);
                let _ = self.ui_tx.send(BackendUpdate::FormatConfigChanged(
                    self.session.config().format_state(),
                ));
            }
            DesktopCommand::FetchFormatModels(fmt) => {
                let _ = self.session.update_format(&fmt);
                let _ = self.ui_tx.send(BackendUpdate::FormatConfigChanged(
                    self.session.config().format_state(),
                ));
                let cfg = self.session.config().format.clone();
                let tx = self.ui_tx.clone();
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
                let _ = self.session.update_format(&fmt);
                let _ = self.ui_tx.send(BackendUpdate::FormatConfigChanged(
                    self.session.config().format_state(),
                ));
                let cfg = self.session.config().format.clone();
                let tx = self.ui_tx.clone();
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
                self.spawn_chatgpt_sign_in();
            }
            DesktopCommand::ChatGptSignOut => {
                self.spawn_chatgpt_sign_out();
            }
            DesktopCommand::CopyText(text) => {
                if let Err(err) = copy_to_clipboard(&text) {
                    let _ = self.ui_tx.send(BackendUpdate::Notice {
                        message: err,
                        is_error: true,
                    });
                }
            }
            DesktopCommand::ClearHistory => {
                let _ = self.session.clear_history();
                let _ = self.ui_tx.send(BackendUpdate::HistoryCleared);
            }
            DesktopCommand::ShowMainWindow => {
                let _ = self.ui_tx.send(BackendUpdate::ShowMainWindow);
            }
            DesktopCommand::QuitApp => {
                drop(self.active_capture.take());
                self.hotkey_mgr.set_recording_hotkeys_active(false);
                let _ = self.ui_tx.send(BackendUpdate::QuitApp);
                return false;
            }
        }
        true
    }

    fn spawn_model_download(&self, model_id: String) {
        let Some(entry) = find_catalog_entry(&model_id) else {
            let _ = self.ui_tx.send(BackendUpdate::Notice {
                message: format!("不明なモデル ID: {model_id}"),
                is_error: true,
            });
            return;
        };
        let already_running = {
            let mut guard = self
                .in_flight_downloads
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            !guard.insert(model_id.clone())
        };
        if already_running {
            let _ = self.ui_tx.send(BackendUpdate::Notice {
                message: format!("{} はすでにダウンロード中です", entry.name),
                is_error: false,
            });
            return;
        }

        let dl_paths = self.paths.clone();
        let dl_tx = self.ui_tx.clone();
        let id_owned = model_id;
        let tracker = Arc::clone(&self.in_flight_downloads);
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
            let _ = dl_tx.send(BackendUpdate::DownloadFinished { model_id: id_owned });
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

    fn spawn_chatgpt_sign_in(&self) {
        let tx = self.ui_tx.clone();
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

    fn spawn_chatgpt_sign_out(&self) {
        let tx = self.ui_tx.clone();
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
}

fn idle_asr_ttl(keep_worker_minutes: u32) -> Duration {
    if keep_worker_minutes == 0 {
        Duration::from_secs(5)
    } else {
        Duration::from_secs(u64::from(keep_worker_minutes) * 60)
    }
}

fn is_within_debounce(last_toggle_at: Option<Instant>, now: Instant, window_ms: u64) -> bool {
    last_toggle_at
        .is_some_and(|t| now.saturating_duration_since(t) < Duration::from_millis(window_ms))
}

pub(crate) fn spawn_backend_thread(
    paths: AppPaths,
    cmd_tx: Sender<DesktopCommand>,
    cmd_rx: Receiver<DesktopCommand>,
    ui_tx: Sender<BackendUpdate>,
    tray: Arc<TrayHandle>,
) -> Result<thread::JoinHandle<()>, String> {
    thread::Builder::new()
        .name("ohv-backend".to_string())
        .spawn(move || {
            let worker = BackendWorker::new(paths, cmd_tx, ui_tx, tray);
            worker.run(cmd_rx);
        })
        .map_err(|err| format!("failed to spawn ohv-backend thread: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_asr_ttl_uses_short_grace_when_zero() {
        assert_eq!(idle_asr_ttl(0), Duration::from_secs(5));
        assert_eq!(idle_asr_ttl(3), Duration::from_secs(180));
    }

    #[test]
    fn toggle_debounce_respects_window() {
        let t0 = Instant::now();
        assert!(!is_within_debounce(None, t0, 300));
        assert!(is_within_debounce(
            Some(t0),
            t0 + Duration::from_millis(150),
            300
        ));
        assert!(!is_within_debounce(
            Some(t0),
            t0 + Duration::from_millis(300),
            300
        ));
    }
}
