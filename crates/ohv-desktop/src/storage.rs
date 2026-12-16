//! Persistent OS-native configuration, history, and model directory management.

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use ohv_ui_app::{HistoryItem, VadSettingsState};
use serde::{Deserialize, Serialize};

pub const DEFAULT_MIC_LABEL: &str = "システム既定のマイク";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub active_model_id: String,
    pub input_device: Option<String>,
    pub dark_mode: bool,
    pub auto_copy: bool,
    pub auto_paste: bool,
    pub silero_enabled: bool,
    pub preroll_ms: f32,
    pub silence_close_ms: f32,
    pub speech_ratio: f32,
    pub min_speech_rms: f32,
}

impl Default for AppConfig {
    fn default() -> Self {
        let vad = VadSettingsState::default();
        Self {
            active_model_id: "speech-kotoba-whisper-v2.0-q5".to_string(),
            input_device: None,
            dark_mode: true,
            auto_copy: true,
            auto_paste: true,
            silero_enabled: vad.silero_enabled,
            preroll_ms: vad.preroll_ms,
            silence_close_ms: vad.silence_close_ms,
            speech_ratio: vad.speech_ratio,
            min_speech_rms: vad.min_speech_rms,
        }
    }
}

impl AppConfig {
    pub fn vad_state(&self) -> VadSettingsState {
        VadSettingsState {
            silero_enabled: self.silero_enabled,
            preroll_ms: self.preroll_ms,
            silence_close_ms: self.silence_close_ms,
            speech_ratio: self.speech_ratio,
            min_speech_rms: self.min_speech_rms,
        }
    }

    pub fn apply_vad(&mut self, vad: &VadSettingsState) {
        self.silero_enabled = vad.silero_enabled;
        self.preroll_ms = vad.preroll_ms;
        self.silence_close_ms = vad.silence_close_ms;
        self.speech_ratio = vad.speech_ratio;
        self.min_speech_rms = vad.min_speech_rms;
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistedHistoryItem {
    pub timestamp: String,
    pub text: String,
    pub total_ms: f32,
    pub model_id: String,
}

impl From<PersistedHistoryItem> for HistoryItem {
    fn from(value: PersistedHistoryItem) -> Self {
        Self {
            timestamp: value.timestamp,
            text: value.text,
            total_ms: value.total_ms,
            model_id: value.model_id,
        }
    }
}

impl From<&HistoryItem> for PersistedHistoryItem {
    fn from(value: &HistoryItem) -> Self {
        Self {
            timestamp: value.timestamp.clone(),
            text: value.text.clone(),
            total_ms: value.total_ms,
            model_id: value.model_id.clone(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct AppPaths {
    pub config_file: PathBuf,
    pub history_file: PathBuf,
    pub models_dir: PathBuf,
}

impl AppPaths {
    pub fn resolve() -> Self {
        let config_base = dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("openhinovoice");
        let data_base = dirs::data_local_dir()
            .unwrap_or_else(|| config_base.clone())
            .join("openhinovoice");
        let models_dir = data_base.join("models");

        let _ = fs::create_dir_all(&config_base);
        let _ = fs::create_dir_all(&data_base);
        let _ = fs::create_dir_all(&models_dir);

        Self {
            config_file: config_base.join("config.toml"),
            history_file: data_base.join("history.json"),
            models_dir,
        }
    }

    pub fn load_config(&self) -> AppConfig {
        fs::read_to_string(&self.config_file)
            .ok()
            .and_then(|raw| toml::from_str(&raw).ok())
            .unwrap_or_default()
    }

    pub fn save_config(&self, cfg: &AppConfig) -> Result<(), String> {
        let body = toml::to_string_pretty(cfg).map_err(|e| e.to_string())?;
        atomic_write(&self.config_file, body.as_bytes())
    }

    pub fn load_history(&self) -> Vec<HistoryItem> {
        fs::read_to_string(&self.history_file)
            .ok()
            .and_then(|raw| serde_json::from_str::<Vec<PersistedHistoryItem>>(&raw).ok())
            .map(|items| items.into_iter().map(HistoryItem::from).collect())
            .unwrap_or_default()
    }

    pub fn save_history(&self, items: &[HistoryItem]) -> Result<(), String> {
        let persisted: Vec<PersistedHistoryItem> =
            items.iter().take(200).map(PersistedHistoryItem::from).collect();
        let body = serde_json::to_string_pretty(&persisted).map_err(|e| e.to_string())?;
        atomic_write(&self.history_file, body.as_bytes())
    }
}

fn atomic_write(path: &PathBuf, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, bytes).map_err(|e| e.to_string())?;
    fs::rename(&tmp, path).map_err(|e| e.to_string())
}

/// Formats local-ish HH:MM:SS timestamp without pulling in `chrono`.
pub fn now_hms() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // Offset +09:00 JST when TZ is Asia/Tokyo or default UTC fallback.
    let tz_offset: u64 = if std::env::var("TZ")
        .map(|t| t.contains("Tokyo") || t.contains("JST"))
        .unwrap_or(true)
    {
        9 * 3600
    } else {
        0
    };
    let day_secs = (secs + tz_offset) % 86_400;
    let h = day_secs / 3600;
    let m = (day_secs % 3600) / 60;
    let s = day_secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}
