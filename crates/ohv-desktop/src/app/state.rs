//! Pure state transitions and update types shared between the backend worker and GPUI loop.

use std::collections::HashMap;

use ohv_desktop::asr_worker::find_catalog_entry;
use ohv_desktop::storage::{AppConfig, DEFAULT_MIC_LABEL, DEFAULT_MODEL_ID, MAX_HISTORY_ITEMS};
use ohv_ui_app::{
    AvailableModel, ChatGptAuthState, DesktopAppState, DisplaySettingsState, FormatSettingsState,
    HistoryItem, InputSettingsState, ModelCardState, VadSettingsState,
};

/// Updates streamed from the real-time backend worker to the GPUI foreground loop.
pub(crate) enum BackendUpdate {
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

pub(crate) fn build_initial_app_state(
    config: &AppConfig,
    initial_devices: Vec<String>,
    initial_models: Vec<ModelCardState>,
    initial_history: Vec<HistoryItem>,
    initial_chatgpt_auth: ChatGptAuthState,
) -> DesktopAppState {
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
    app_state.chatgpt_auth = initial_chatgpt_auth;
    app_state.vad = config.vad_state();
    app_state.available_devices = initial_devices;
    app_state.selected_device = selected_device;
    app_state.models = initial_models;
    if let Some(first) = initial_history.first() {
        app_state.last_transcript = first.text.clone();
    }
    app_state.history = initial_history;
    app_state
}

pub(crate) fn should_prefetch_format_models(
    fmt: &FormatSettingsState,
    chatgpt_signed_in: bool,
) -> bool {
    match fmt.provider.as_str() {
        "openai-compat" => !fmt.base_url.trim().is_empty(),
        "anthropic" => !fmt.api_key.trim().is_empty(),
        "chatgpt" => chatgpt_signed_in,
        _ => false,
    }
}

pub(crate) fn apply_updates_to_state(
    st: &mut DesktopAppState,
    updates: &[BackendUpdate],
    active_dl_pct: &mut HashMap<String, u8>,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_history_item(text: &str) -> HistoryItem {
        HistoryItem {
            timestamp: "10:00:00".to_string(),
            text: text.to_string(),
            total_ms: 42.0,
            model_id: DEFAULT_MODEL_ID.to_string(),
        }
    }

    fn sample_model_card(id: &str) -> ModelCardState {
        ModelCardState {
            id: id.to_string(),
            name: id.to_string(),
            engine_kind: "haas".to_string(),
            size_label: "100 MB".to_string(),
            description: "test".to_string(),
            installed: false,
            downloading_pct: None,
            recommended: false,
        }
    }

    #[test]
    fn prefetch_format_models_matches_provider_requirements() {
        let mut fmt = FormatSettingsState::default();
        assert!(!should_prefetch_format_models(&fmt, true));

        fmt.provider = "openai-compat".to_string();
        assert!(!should_prefetch_format_models(&fmt, false));
        fmt.base_url = "https://example.invalid/v1".to_string();
        assert!(should_prefetch_format_models(&fmt, false));

        fmt.provider = "anthropic".to_string();
        assert!(!should_prefetch_format_models(&fmt, false));
        fmt.api_key = "sk-test".to_string();
        assert!(should_prefetch_format_models(&fmt, false));

        fmt.provider = "chatgpt".to_string();
        assert!(!should_prefetch_format_models(&fmt, false));
        assert!(should_prefetch_format_models(&fmt, true));
    }

    #[test]
    fn build_initial_app_state_falls_back_for_unknown_mic_and_model() {
        let mut cfg = AppConfig::default();
        cfg.microphone = Some("Disconnected Mic".to_string());
        cfg.active_model_id = "nonexistent-model-id".to_string();

        let state = build_initial_app_state(
            &cfg,
            vec![DEFAULT_MIC_LABEL.to_string(), "USB Mic".to_string()],
            vec![sample_model_card(DEFAULT_MODEL_ID)],
            vec![sample_history_item("最初の文字起こし")],
            ChatGptAuthState::default(),
        );

        assert_eq!(state.selected_device, DEFAULT_MIC_LABEL);
        assert_eq!(state.active_model_id, DEFAULT_MODEL_ID);
        assert_eq!(state.last_transcript, "最初の文字起こし");
        assert_eq!(state.history.len(), 1);
    }

    #[test]
    fn apply_updates_tracks_recording_commit_and_download_progress() {
        let mut st = DesktopAppState::default();
        st.models = vec![sample_model_card("m1")];
        let mut active_dl = HashMap::new();

        apply_updates_to_state(
            &mut st,
            &[
                BackendUpdate::RecordingStarted {
                    device_name: "USB Mic".to_string(),
                    sample_rate: 16_000,
                },
                BackendUpdate::AudioTelemetry {
                    rms: 0.05,
                    peak: 0.1,
                    is_speech: true,
                },
                BackendUpdate::DownloadProgress {
                    model_id: "m1".to_string(),
                    pct: 64,
                },
                BackendUpdate::ModelsRefreshed(vec![sample_model_card("m1")]),
            ],
            &mut active_dl,
        );

        assert!(st.is_listening);
        assert!(st.is_speech_detected);
        assert_eq!(st.models[0].downloading_pct, Some(64));

        apply_updates_to_state(
            &mut st,
            &[
                BackendUpdate::UtteranceCommitted {
                    item: sample_history_item("こんにちは"),
                    vad_ms: 5.0,
                    asr_ms: 20.0,
                    format_ms: 1.0,
                    paste_ms: 16.0,
                    copied: true,
                    pasted: true,
                    auto_paste_requested: true,
                },
                BackendUpdate::DownloadFinished {
                    model_id: "m1".to_string(),
                },
            ],
            &mut active_dl,
        );

        assert!(!st.is_listening);
        assert_eq!(st.last_transcript, "こんにちは");
        assert_eq!(st.history.len(), 1);
        assert_eq!(st.models[0].downloading_pct, None);
        let notice = st.notice_message.as_deref().unwrap_or_default();
        assert!(notice.contains("貼り付けました"));
    }

    #[test]
    fn apply_updates_truncates_history_at_max_items() {
        let mut st = DesktopAppState::default();
        st.history = (0..MAX_HISTORY_ITEMS)
            .map(|i| sample_history_item(&format!("item-{i}")))
            .collect();
        let mut active_dl = HashMap::new();

        apply_updates_to_state(
            &mut st,
            &[BackendUpdate::UtteranceCommitted {
                item: sample_history_item("newest"),
                vad_ms: 1.0,
                asr_ms: 2.0,
                format_ms: 0.0,
                paste_ms: 3.0,
                copied: true,
                pasted: false,
                auto_paste_requested: false,
            }],
            &mut active_dl,
        );

        assert_eq!(st.history.len(), MAX_HISTORY_ITEMS);
        assert_eq!(st.history[0].text, "newest");
    }
}
