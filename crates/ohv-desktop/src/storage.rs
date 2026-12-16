//! Persistent OS-native configuration, history, and model directory management.

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use ohv_ui_app::{
    DisplaySettingsState, FormatSettingsState, HistoryItem, InputSettingsState, VadSettingsState,
};
use serde::{Deserialize, Serialize};

pub const DEFAULT_MIC_LABEL: &str = "システム既定のマイク";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SegmentConfig {
    pub preroll_ms: f32,
    pub silence_close_ms: f32,
    pub speech_ratio: f32,
    pub min_speech_rms: f32,
}

impl Default for SegmentConfig {
    fn default() -> Self {
        let vad = VadSettingsState::default();
        Self {
            preroll_ms: vad.preroll_ms,
            silence_close_ms: vad.silence_close_ms,
            speech_ratio: vad.speech_ratio,
            min_speech_rms: vad.min_speech_rms,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FormatConfig {
    pub provider: String,
    pub model: String,
    pub fast: bool,
    pub save_history: bool,
    pub offline: bool,
    pub usage_log: bool,
}

impl Default for FormatConfig {
    fn default() -> Self {
        let def = FormatSettingsState::default();
        Self {
            provider: def.provider,
            model: def.model,
            fast: def.fast,
            save_history: def.save_history,
            offline: def.offline,
            usage_log: def.usage_log,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    #[serde(alias = "model")]
    pub active_model_id: String,
    #[serde(alias = "input_device")]
    pub microphone: Option<String>,
    pub hotkey: String,
    pub max_recording_minutes: u32,
    pub keep_worker_minutes: u32,
    pub recovery_history: bool,
    pub auto_copy: bool,
    pub auto_paste: bool,
    /// `"hinomaru"` (日の丸ライト), `"dark"` (墨・朱ダーク), `"auto"`
    pub theme: String,
    pub hud_style: String,
    pub feedback_motion: String,
    pub live_caption: bool,
    pub partial_caption: bool,
    pub caption_position: String,
    pub sounds: bool,
    pub volume: u8,
    pub sound_set: String,
    pub startup_sound: bool,
    pub edit_mode: bool,
    pub silero_enabled: bool,
    pub segment: SegmentConfig,
    pub format: FormatConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        let input = InputSettingsState::default();
        let display = DisplaySettingsState::default();
        let fmt = FormatSettingsState::default();
        Self {
            active_model_id: "speech-kotoba-whisper-v2.0-q5".to_string(),
            microphone: None,
            hotkey: input.hotkey,
            max_recording_minutes: input.max_recording_minutes,
            keep_worker_minutes: input.keep_worker_minutes,
            recovery_history: input.recovery_history,
            auto_copy: input.auto_copy,
            auto_paste: input.auto_paste,
            theme: display.theme,
            hud_style: display.hud_style,
            feedback_motion: display.feedback_motion,
            live_caption: display.live_caption,
            partial_caption: display.partial_caption,
            caption_position: display.caption_position,
            sounds: display.sounds,
            volume: display.volume,
            sound_set: display.sound_set,
            startup_sound: display.startup_sound,
            edit_mode: fmt.edit_mode,
            silero_enabled: true,
            segment: SegmentConfig::default(),
            format: FormatConfig::default(),
        }
    }
}

impl AppConfig {
    pub fn is_dark_theme(&self) -> bool {
        self.theme == "dark"
    }

    pub fn vad_state(&self) -> VadSettingsState {
        VadSettingsState {
            silero_enabled: self.silero_enabled,
            preroll_ms: self.segment.preroll_ms,
            silence_close_ms: self.segment.silence_close_ms,
            speech_ratio: self.segment.speech_ratio,
            min_speech_rms: self.segment.min_speech_rms,
        }
    }

    pub fn apply_vad(&mut self, vad: &VadSettingsState) {
        self.silero_enabled = vad.silero_enabled;
        self.segment.preroll_ms = vad.preroll_ms;
        self.segment.silence_close_ms = vad.silence_close_ms;
        self.segment.speech_ratio = vad.speech_ratio;
        self.segment.min_speech_rms = vad.min_speech_rms;
    }

    pub fn input_state(&self) -> InputSettingsState {
        InputSettingsState {
            hotkey: self.hotkey.clone(),
            max_recording_minutes: self.max_recording_minutes,
            keep_worker_minutes: self.keep_worker_minutes,
            recovery_history: self.recovery_history,
            auto_copy: self.auto_copy,
            auto_paste: self.auto_paste,
        }
    }

    pub fn apply_input(&mut self, input: &InputSettingsState) {
        self.hotkey = input.hotkey.clone();
        self.max_recording_minutes = input.max_recording_minutes;
        self.keep_worker_minutes = input.keep_worker_minutes;
        self.recovery_history = input.recovery_history;
        self.auto_copy = input.auto_copy;
        self.auto_paste = input.auto_paste;
    }

    pub fn display_state(&self) -> DisplaySettingsState {
        DisplaySettingsState {
            theme: self.theme.clone(),
            hud_style: self.hud_style.clone(),
            feedback_motion: self.feedback_motion.clone(),
            live_caption: self.live_caption,
            partial_caption: self.partial_caption,
            caption_position: self.caption_position.clone(),
            sounds: self.sounds,
            volume: self.volume,
            sound_set: self.sound_set.clone(),
            startup_sound: self.startup_sound,
        }
    }

    pub fn apply_display(&mut self, display: &DisplaySettingsState) {
        self.theme = display.theme.clone();
        self.hud_style = display.hud_style.clone();
        self.feedback_motion = display.feedback_motion.clone();
        self.live_caption = display.live_caption;
        self.partial_caption = display.partial_caption;
        self.caption_position = display.caption_position.clone();
        self.sounds = display.sounds;
        self.volume = display.volume;
        self.sound_set = display.sound_set.clone();
        self.startup_sound = display.startup_sound;
    }

    pub fn format_state(&self) -> FormatSettingsState {
        FormatSettingsState {
            provider: self.format.provider.clone(),
            model: self.format.model.clone(),
            fast: self.format.fast,
            save_history: self.format.save_history,
            offline: self.format.offline,
            edit_mode: self.edit_mode,
            usage_log: self.format.usage_log,
        }
    }

    pub fn apply_format(&mut self, fmt: &FormatSettingsState) {
        self.format.provider = fmt.provider.clone();
        self.format.model = fmt.model.clone();
        self.format.fast = fmt.fast;
        self.format.save_history = fmt.save_history;
        self.format.offline = fmt.offline;
        self.edit_mode = fmt.edit_mode;
        self.format.usage_log = fmt.usage_log;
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
