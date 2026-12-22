//! Persistent OS-native configuration, history, and model directory management.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use ohv_ui_app::{
    DisplaySettingsState, FormatSettingsState, HistoryItem, InputSettingsState, VadSettingsState,
};
use serde::{Deserialize, Serialize};

use crate::asr_worker::find_catalog_entry;

pub const DEFAULT_MIC_LABEL: &str = "システム既定のマイク";
pub const DEFAULT_MODEL_ID: &str = "haas-ja-v1.0:q4_k";
pub const DEFAULT_TRANSCRIPT_MODE: &str = "verbatim";
pub const DEFAULT_STREAM_CHUNK_FRAMES: usize = 2;
pub const DEFAULT_STREAM_RIGHT_FRAMES: usize = 8;
pub const MAX_HISTORY_ITEMS: usize = 200;

fn default_transcript_mode() -> String {
    DEFAULT_TRANSCRIPT_MODE.to_string()
}

fn default_stream_chunk_frames() -> usize {
    DEFAULT_STREAM_CHUNK_FRAMES
}

fn default_stream_right_frames() -> usize {
    DEFAULT_STREAM_RIGHT_FRAMES
}

static ATOMIC_WRITE_SEQ: AtomicU64 = AtomicU64::new(0);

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
    pub base_url: String,
    pub model: String,
    pub api_key: String,
    pub fast: bool,
    pub save_history: bool,
    pub usage_log: bool,
}

impl Default for FormatConfig {
    fn default() -> Self {
        let def = FormatSettingsState::default();
        Self {
            provider: def.provider,
            base_url: def.base_url,
            model: def.model,
            api_key: def.api_key,
            fast: def.fast,
            save_history: def.save_history,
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
    /// `"light"` / `"dark"` (`"hinomaru"` accepted as light for backward compatibility)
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
    #[serde(default = "default_transcript_mode")]
    pub transcript_mode: String,
    #[serde(default)]
    pub haas_buffered_streaming: bool,
    #[serde(default = "default_stream_chunk_frames")]
    pub haas_stream_chunk_frames: usize,
    #[serde(default = "default_stream_right_frames")]
    pub haas_stream_right_frames: usize,
    pub segment: SegmentConfig,
    pub format: FormatConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        let input = InputSettingsState::default();
        let display = DisplaySettingsState::default();
        let fmt = FormatSettingsState::default();
        Self {
            active_model_id: "haas-ja-v1.0:q4_k".to_string(),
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
            transcript_mode: default_transcript_mode(),
            haas_buffered_streaming: false,
            haas_stream_chunk_frames: default_stream_chunk_frames(),
            haas_stream_right_frames: default_stream_right_frames(),
            segment: SegmentConfig::default(),
            format: FormatConfig::default(),
        }
    }
}

impl AppConfig {
    pub fn is_dark_theme(&self) -> bool {
        self.theme == "dark"
    }

    /// Clamps and normalizes all numeric, enum, and catalog fields so corrupt or
    /// hand-edited `config.toml` values never put the app in an invalid state.
    pub fn sanitize(&mut self) {
        if find_catalog_entry(&self.active_model_id).is_none() {
            self.active_model_id = DEFAULT_MODEL_ID.to_string();
        }
        if self.theme != "dark" && self.theme != "light" && self.theme != "hinomaru" {
            self.theme = "light".to_string();
        }
        self.volume = self.volume.min(100);
        self.max_recording_minutes = self.max_recording_minutes.clamp(1, 60);
        self.keep_worker_minutes = self.keep_worker_minutes.min(120);
        self.transcript_mode = match self.transcript_mode.trim().to_ascii_lowercase().as_str() {
            "intended" => "intended".to_string(),
            _ => DEFAULT_TRANSCRIPT_MODE.to_string(),
        };
        self.haas_stream_chunk_frames = self.haas_stream_chunk_frames.clamp(1, 32);
        self.haas_stream_right_frames = self.haas_stream_right_frames.min(64);

        let def_seg = SegmentConfig::default();
        self.segment.preroll_ms = if self.segment.preroll_ms.is_finite() {
            self.segment.preroll_ms.clamp(0.0, 2_000.0)
        } else {
            def_seg.preroll_ms
        };
        self.segment.silence_close_ms = if self.segment.silence_close_ms.is_finite() {
            self.segment.silence_close_ms.clamp(50.0, 15_000.0)
        } else {
            def_seg.silence_close_ms
        };
        self.segment.speech_ratio = if self.segment.speech_ratio.is_finite() {
            self.segment.speech_ratio.clamp(1.0, 10.0)
        } else {
            def_seg.speech_ratio
        };
        self.segment.min_speech_rms = if self.segment.min_speech_rms.is_finite() {
            self.segment.min_speech_rms.clamp(0.0005, 0.5)
        } else {
            def_seg.min_speech_rms
        };

        // Normalize legacy provider identifiers into the generic provider model
        self.format.base_url = self.format.base_url.trim().to_string();
        self.format.model = self.format.model.trim().to_string();
        self.format.api_key = self.format.api_key.trim().to_string();
        match self.format.provider.as_str() {
            "local-tier0" | "openai-compat" | "anthropic" | "chatgpt" => {}
            "opencode-go" | "openai" | "custom" => {
                if self.format.base_url.is_empty() && self.format.provider == "openai" {
                    self.format.base_url = "https://api.openai.com/v1".to_string();
                }
                self.format.provider = "openai-compat".to_string();
            }
            _ => {
                self.format.provider = "local-tier0".to_string();
            }
        }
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
        self.sanitize();
    }

    pub fn input_state(&self) -> InputSettingsState {
        InputSettingsState {
            hotkey: self.hotkey.clone(),
            max_recording_minutes: self.max_recording_minutes,
            keep_worker_minutes: self.keep_worker_minutes,
            recovery_history: self.recovery_history,
            auto_copy: self.auto_copy,
            auto_paste: self.auto_paste,
            transcript_mode: self.transcript_mode.clone(),
            haas_buffered_streaming: self.haas_buffered_streaming,
        }
    }

    pub fn apply_input(&mut self, input: &InputSettingsState) {
        self.hotkey = input.hotkey.clone();
        self.max_recording_minutes = input.max_recording_minutes;
        self.keep_worker_minutes = input.keep_worker_minutes;
        self.recovery_history = input.recovery_history;
        self.auto_copy = input.auto_copy;
        self.auto_paste = input.auto_paste;
        self.transcript_mode = input.transcript_mode.clone();
        self.haas_buffered_streaming = input.haas_buffered_streaming;
        self.sanitize();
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
        self.sanitize();
    }

    pub fn format_state(&self) -> FormatSettingsState {
        FormatSettingsState {
            provider: self.format.provider.clone(),
            base_url: self.format.base_url.clone(),
            model: self.format.model.clone(),
            api_key: self.format.api_key.clone(),
            fast: self.format.fast,
            save_history: self.format.save_history,
            edit_mode: self.edit_mode,
            usage_log: self.format.usage_log,
        }
    }

    pub fn apply_format(&mut self, fmt: &FormatSettingsState) {
        self.format.provider = fmt.provider.clone();
        self.format.base_url = fmt.base_url.clone();
        self.format.model = fmt.model.clone();
        self.format.api_key = fmt.api_key.clone();
        self.format.fast = fmt.fast;
        self.format.save_history = fmt.save_history;
        self.edit_mode = fmt.edit_mode;
        self.format.usage_log = fmt.usage_log;
        self.sanitize();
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchiveEntry {
    pub ts: u64,
    #[serde(default)]
    pub time: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub model: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub app: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub title: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DictionaryEntry {
    pub term: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reading: String,
    #[serde(default)]
    pub added_ts: u64,
}

pub fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Clone)]
pub struct AppPaths {
    pub config_file: PathBuf,
    pub history_file: PathBuf,
    pub archive_file: PathBuf,
    pub dictionary_file: PathBuf,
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
            archive_file: data_base.join("archive.jsonl"),
            dictionary_file: data_base.join("dictionary.json"),
            models_dir,
        }
    }

    /// Creates an isolated [`AppPaths`] rooted under `root` (for tests or portable runs).
    pub fn from_root(root: PathBuf) -> Self {
        let models_dir = root.join("models");
        let _ = fs::create_dir_all(&root);
        let _ = fs::create_dir_all(&models_dir);
        Self {
            config_file: root.join("config.toml"),
            history_file: root.join("history.json"),
            archive_file: root.join("archive.jsonl"),
            dictionary_file: root.join("dictionary.json"),
            models_dir,
        }
    }

    pub fn load_config(&self) -> AppConfig {
        let raw = match fs::read_to_string(&self.config_file) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let mut cfg = AppConfig::default();
                cfg.sanitize();
                return cfg;
            }
            Err(e) => {
                eprintln!(
                    "[ohv-storage] failed to read {}: {e}; using defaults",
                    self.config_file.display()
                );
                let mut cfg = AppConfig::default();
                cfg.sanitize();
                return cfg;
            }
        };

        let mut cfg = match toml::from_str::<AppConfig>(&raw) {
            Ok(parsed) => parsed,
            Err(err) => {
                let backup = self.config_file.with_extension("toml.bak");
                eprintln!(
                    "[ohv-storage] corrupt {} ({err}); backing up to {} and using defaults",
                    self.config_file.display(),
                    backup.display()
                );
                if let Err(copy_err) = fs::copy(&self.config_file, &backup) {
                    eprintln!("[ohv-storage] failed to write config backup: {copy_err}");
                }
                AppConfig::default()
            }
        };
        cfg.sanitize();
        cfg
    }

    pub fn save_config(&self, cfg: &AppConfig) -> Result<(), String> {
        let mut clean = cfg.clone();
        clean.sanitize();
        let body = toml::to_string_pretty(&clean).map_err(|e| e.to_string())?;
        atomic_write(&self.config_file, body.as_bytes(), true)
    }

    pub fn load_history(&self) -> Vec<HistoryItem> {
        fs::read_to_string(&self.history_file)
            .ok()
            .and_then(|raw| serde_json::from_str::<Vec<PersistedHistoryItem>>(&raw).ok())
            .map(|items| {
                items
                    .into_iter()
                    .take(MAX_HISTORY_ITEMS)
                    .map(HistoryItem::from)
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn save_history(&self, items: &[HistoryItem]) -> Result<(), String> {
        let persisted: Vec<PersistedHistoryItem> = items
            .iter()
            .take(MAX_HISTORY_ITEMS)
            .map(PersistedHistoryItem::from)
            .collect();
        let body = serde_json::to_string_pretty(&persisted).map_err(|e| e.to_string())?;
        atomic_write(&self.history_file, body.as_bytes(), false)
    }

    pub fn append_archive_entry(&self, entry: &ArchiveEntry) -> Result<(), String> {
        if entry.text.trim().is_empty() {
            return Ok(());
        }
        if let Some(parent) = self.archive_file.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let line = serde_json::to_string(entry).map_err(|e| e.to_string())?;
        let mut opts = fs::OpenOptions::new();
        opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&self.archive_file).map_err(|e| e.to_string())?;
        writeln!(file, "{line}").map_err(|e| e.to_string())?;
        file.flush().map_err(|e| e.to_string())
    }

    /// Loads dictation entries newest-first from `archive.jsonl`, falling back to
    /// `history.json` entries not yet recorded in the archive.
    pub fn load_archive_entries(&self) -> Vec<ArchiveEntry> {
        let mut entries = Vec::new();
        if let Ok(raw) = fs::read_to_string(&self.archive_file) {
            for line in raw.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(entry) = serde_json::from_str::<ArchiveEntry>(trimmed) {
                    if !entry.text.trim().is_empty() {
                        entries.push(entry);
                    }
                }
            }
        }
        if entries.is_empty() {
            for item in self.load_history() {
                if !item.text.trim().is_empty() {
                    entries.push(ArchiveEntry {
                        ts: 0,
                        time: item.timestamp,
                        text: item.text,
                        model: item.model_id,
                        app: String::new(),
                        title: String::new(),
                    });
                }
            }
        } else {
            entries.sort_by(|a, b| b.ts.cmp(&a.ts));
        }
        entries
    }

    pub fn load_dictionary(&self) -> Vec<DictionaryEntry> {
        fs::read_to_string(&self.dictionary_file)
            .ok()
            .and_then(|raw| serde_json::from_str::<Vec<DictionaryEntry>>(&raw).ok())
            .unwrap_or_default()
    }

    pub fn upsert_dictionary_term(
        &self,
        term: &str,
        reading: &str,
    ) -> Result<DictionaryEntry, String> {
        let clean_term = term.trim();
        if clean_term.is_empty() {
            return Err("term must not be empty".to_string());
        }
        let clean_reading = reading.trim();
        let entry = DictionaryEntry {
            term: clean_term.to_string(),
            reading: clean_reading.to_string(),
            added_ts: unix_now_secs(),
        };
        let mut list = self.load_dictionary();
        if let Some(existing) = list.iter_mut().find(|e| e.term == clean_term) {
            existing.reading = entry.reading.clone();
            existing.added_ts = entry.added_ts;
        } else {
            list.push(entry.clone());
        }
        let body = serde_json::to_string_pretty(&list).map_err(|e| e.to_string())?;
        atomic_write(&self.dictionary_file, body.as_bytes(), true)?;
        Ok(entry)
    }
}

fn atomic_write(path: &Path, bytes: &[u8], restricted_mode: bool) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let pid = std::process::id();
    let seq = ATOMIC_WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("ohv_state");
    let tmp = path.with_file_name(format!(".{file_name}.{pid}.{seq}.tmp"));

    let write_res = (|| -> std::io::Result<()> {
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        if restricted_mode {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        #[cfg(not(unix))]
        let _ = restricted_mode;
        let mut file = opts.open(&tmp)?;
        file.write_all(bytes)?;
        file.flush()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e.to_string());
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(e.to_string());
    }
    Ok(())
}

#[cfg(unix)]
fn local_hms_unix(unix_secs: i64) -> Option<(u32, u32, u32)> {
    use std::ffi::{c_int, c_long};

    // ISO C / POSIX guarantees tm_sec, tm_min, tm_hour are the first 3 `int` fields.
    #[repr(C)]
    struct Tm {
        tm_sec: c_int,
        tm_min: c_int,
        tm_hour: c_int,
        _pad: [c_long; 12],
    }

    extern "C" {
        fn localtime_r(timep: *const c_long, result: *mut Tm) -> *mut Tm;
    }

    let t = c_long::try_from(unix_secs).ok()?;
    let mut tm = Tm {
        tm_sec: 0,
        tm_min: 0,
        tm_hour: 0,
        _pad: [0; 12],
    };
    let ptr = unsafe { localtime_r(&t, &mut tm) };
    if ptr.is_null() {
        return None;
    }
    Some((
        tm.tm_hour.clamp(0, 23) as u32,
        tm.tm_min.clamp(0, 59) as u32,
        tm.tm_sec.clamp(0, 59) as u32,
    ))
}

fn format_hms_from_unix(unix_secs: i64, utc_offset_secs: i64) -> String {
    let day_secs = (unix_secs + utc_offset_secs).rem_euclid(86_400) as u64;
    let h = day_secs / 3600;
    let m = (day_secs % 3600) / 60;
    let s = day_secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

/// Formats local HH:MM:SS timestamp using the OS local timezone without pulling in `chrono`.
pub fn now_hms() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    #[cfg(unix)]
    if let Some((h, m, s)) = local_hms_unix(secs) {
        return format!("{h:02}:{m:02}:{s:02}");
    }
    format_hms_from_unix(secs, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_hms_handles_positive_and_negative_offsets() {
        // 2026-01-01 00:05:09 UTC
        assert_eq!(format_hms_from_unix(309, 0), "00:05:09");
        assert_eq!(format_hms_from_unix(309, 9 * 3600), "09:05:09");
        assert_eq!(format_hms_from_unix(309, -5 * 3600), "19:05:09");
    }

    #[test]
    fn corrupt_config_is_backed_up_before_default_fallback() {
        let root =
            std::env::temp_dir().join(format!("ohv_storage_corrupt_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let paths = AppPaths::from_root(root.clone());
        fs::write(&paths.config_file, "this is = [not valid toml").expect("seed corrupt");

        let cfg = paths.load_config();
        assert_eq!(cfg.active_model_id, DEFAULT_MODEL_ID);
        let backup = paths.config_file.with_extension("toml.bak");
        assert!(backup.is_file());
        assert_eq!(
            fs::read_to_string(&backup).expect("read backup"),
            "this is = [not valid toml"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn save_config_creates_0600_file() {
        use std::os::unix::fs::PermissionsExt;

        let root =
            std::env::temp_dir().join(format!("ohv_storage_mode_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let paths = AppPaths::from_root(root.clone());
        let mut cfg = AppConfig::default();
        cfg.format.api_key = "sk-test-secret".to_string();
        paths.save_config(&cfg).expect("save_config");

        let mode = fs::metadata(&paths.config_file)
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn legacy_config_defaults_v15_fields_and_sanitize_normalizes() {
        let mut cfg: AppConfig = toml::from_str(r#"active_model_id = "haas-ja-v1.5-ternary""#)
            .expect("parse legacy config");
        assert_eq!(cfg.transcript_mode, "verbatim");
        assert!(!cfg.haas_buffered_streaming);
        assert_eq!(cfg.haas_stream_chunk_frames, 2);
        assert_eq!(cfg.haas_stream_right_frames, 8);

        cfg.transcript_mode = " INTENDED ".to_string();
        cfg.haas_stream_chunk_frames = 0;
        cfg.haas_stream_right_frames = 999;
        cfg.sanitize();
        assert_eq!(cfg.transcript_mode, "intended");
        assert_eq!(cfg.haas_stream_chunk_frames, 1);
        assert_eq!(cfg.haas_stream_right_frames, 64);

        cfg.transcript_mode = "unknown".to_string();
        cfg.sanitize();
        assert_eq!(cfg.transcript_mode, "verbatim");
    }

    #[test]
    fn input_state_roundtrips_and_sanitizes_v15_settings() {
        let mut cfg = AppConfig::default();
        let mut input = cfg.input_state();
        assert_eq!(input.transcript_mode, "verbatim");
        assert!(!input.haas_buffered_streaming);

        input.transcript_mode = " INTENDED ".to_string();
        input.haas_buffered_streaming = true;
        cfg.apply_input(&input);

        let roundtrip = cfg.input_state();
        assert_eq!(roundtrip.transcript_mode, "intended");
        assert!(roundtrip.haas_buffered_streaming);

        let mut invalid = roundtrip;
        invalid.transcript_mode = "invalid-mode".to_string();
        invalid.haas_buffered_streaming = false;
        cfg.apply_input(&invalid);

        let normalized = cfg.input_state();
        assert_eq!(normalized.transcript_mode, "verbatim");
        assert!(!normalized.haas_buffered_streaming);
    }
}
