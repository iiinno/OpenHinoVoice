//! Cross-platform non-blocking sound feedback for OpenHinoVoice v1.0.
//!
//! Embeds the official 16-bit 44.1kHz mono PCM WAV cues from `assets/sounds/`
//! (`classic`, `soft`, `minimal`, `rich`), applies perceptual quadratic volume
//! scaling, and plays them asynchronously via a single persistent worker thread
//! with latest-only coalescing so rapid previews never spawn unbounded threads
//! or audio player processes.

use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;

use crate::storage::AppConfig;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoundCue {
    Startup,
    RecordingStart,
    RecordingStop,
    Commit,
    Cancel,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SoundRequest {
    sound_set: String,
    volume: u8,
    cue: SoundCue,
}

/// Latest-only coalescing slot: pushing a new request replaces any unplayed pending
/// request so rapid slider drags play only the most recent preview.
struct LatestSlot<T> {
    pending: Mutex<Option<T>>,
    cv: Condvar,
}

impl<T> LatestSlot<T> {
    fn new() -> Self {
        Self {
            pending: Mutex::new(None),
            cv: Condvar::new(),
        }
    }

    fn push(&self, item: T) {
        let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(item);
        self.cv.notify_one();
    }

    fn take_blocking(&self) -> T {
        let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(item) = guard.take() {
                return item;
            }
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    #[cfg(test)]
    fn try_take(&self) -> Option<T> {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }
}

fn sound_slot() -> &'static Arc<LatestSlot<SoundRequest>> {
    static SLOT: OnceLock<Arc<LatestSlot<SoundRequest>>> = OnceLock::new();
    SLOT.get_or_init(|| {
        let slot = Arc::new(LatestSlot::<SoundRequest>::new());
        let worker_slot = Arc::clone(&slot);
        if let Err(err) = thread::Builder::new()
            .name("ohv-sound".to_string())
            .spawn(move || loop {
                let req = worker_slot.take_blocking();
                let raw = cue_wav_bytes(&req.sound_set, req.cue);
                let wav = scale_wav(raw, req.volume);
                play_wav_blocking(&wav);
            })
        {
            eprintln!("[ohv-sound] failed to spawn sound worker thread: {err}");
        }
        slot
    })
}

fn cue_wav_bytes(sound_set: &str, cue: SoundCue) -> &'static [u8] {
    match (sound_set, cue) {
        (_, SoundCue::Error) => include_bytes!("../../../assets/sounds/error.wav"),
        ("classic", SoundCue::RecordingStart) => include_bytes!("../../../assets/sounds/start.wav"),
        ("classic", SoundCue::RecordingStop) => include_bytes!("../../../assets/sounds/stop.wav"),
        ("classic", SoundCue::Startup | SoundCue::Commit) => {
            include_bytes!("../../../assets/sounds/done.wav")
        }
        ("classic", SoundCue::Cancel) => include_bytes!("../../../assets/sounds/soft/stop.wav"),

        ("soft", SoundCue::RecordingStart) => {
            include_bytes!("../../../assets/sounds/soft/start.wav")
        }
        ("soft", SoundCue::RecordingStop | SoundCue::Cancel) => {
            include_bytes!("../../../assets/sounds/soft/stop.wav")
        }
        ("soft", SoundCue::Startup | SoundCue::Commit) => {
            include_bytes!("../../../assets/sounds/soft/done.wav")
        }

        ("rich", SoundCue::RecordingStart) => {
            include_bytes!("../../../assets/sounds/rich/start.wav")
        }
        ("rich", SoundCue::RecordingStop | SoundCue::Cancel) => {
            include_bytes!("../../../assets/sounds/rich/stop.wav")
        }
        ("rich", SoundCue::Startup | SoundCue::Commit) => {
            include_bytes!("../../../assets/sounds/rich/done.wav")
        }

        // Default / "minimal"
        (_, SoundCue::RecordingStart) => include_bytes!("../../../assets/sounds/minimal/start.wav"),
        (_, SoundCue::RecordingStop | SoundCue::Cancel) => {
            include_bytes!("../../../assets/sounds/minimal/stop.wav")
        }
        (_, SoundCue::Startup | SoundCue::Commit) => {
            include_bytes!("../../../assets/sounds/minimal/done.wav")
        }
    }
}

/// Scales 16-bit PCM WAV data using perceptual quadratic volume curve.
fn scale_wav(src: &[u8], volume: u8) -> Vec<u8> {
    let mut out = src.to_vec();
    let gain = (volume.min(100) as f32 / 100.0).powi(2);
    if let Some(range) = find_data_chunk(src) {
        let slice = &mut out[range];
        for pair in slice.chunks_exact_mut(2) {
            let sample = i16::from_le_bytes([pair[0], pair[1]]) as f32 * gain;
            let scaled = sample.round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
            pair.copy_from_slice(&scaled.to_le_bytes());
        }
    }
    out
}

fn find_data_chunk(w: &[u8]) -> Option<std::ops::Range<usize>> {
    if w.len() < 12 || &w[0..4] != b"RIFF" || &w[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    while pos.checked_add(8).is_some_and(|hdr_end| hdr_end <= w.len()) {
        let id = &w[pos..pos + 4];
        let len = u32::from_le_bytes([w[pos + 4], w[pos + 5], w[pos + 6], w[pos + 7]]) as usize;
        let start = pos + 8;
        let end = start.saturating_add(len).min(w.len());
        if id == b"data" {
            return Some(start..end);
        }
        let padded = len.checked_add(len & 1)?;
        pos = start.checked_add(padded)?;
    }
    None
}

/// Plays a sound cue according to the current user configuration (non-blocking).
pub fn play_for_config(config: &AppConfig, cue: SoundCue) {
    if !config.sounds || config.volume == 0 {
        return;
    }
    if cue == SoundCue::Startup && !config.startup_sound {
        return;
    }
    play_cue(&config.sound_set, config.volume, cue);
}

/// Plays a specific sound cue with the given set and volume (0..=100) asynchronously.
pub fn play_cue(sound_set: &str, volume: u8, cue: SoundCue) {
    if volume == 0 {
        return;
    }
    sound_slot().push(SoundRequest {
        sound_set: sound_set.to_string(),
        volume: volume.min(100),
        cue,
    });
}

#[cfg(target_os = "linux")]
fn play_wav_blocking(wav: &[u8]) {
    use std::process::{Command, Stdio};

    let pid = std::process::id();
    let dir = std::env::var_os("XDG_RUNTIME_DIR")
        .map(std::path::PathBuf::from)
        .filter(|p| p.is_dir())
        .unwrap_or_else(std::env::temp_dir);
    let tmp_path = dir.join(format!("ohv-sound-{pid}.wav"));

    if std::fs::write(&tmp_path, wav).is_err() {
        return;
    }

    let path_str = tmp_path.to_string_lossy().to_string();
    let players: &[(&str, &[&str])] = &[
        ("pw-play", &["--media-role", "Notification", &path_str]),
        ("paplay", &[&path_str]),
        ("aplay", &["-q", &path_str]),
    ];

    for (bin, args) in players {
        if let Ok(status) = Command::new(bin)
            .args(*args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
        {
            if status.success() {
                break;
            }
        }
    }

    let _ = std::fs::remove_file(&tmp_path);
}

#[cfg(target_os = "windows")]
fn play_wav_blocking(wav: &[u8]) {
    use std::process::{Command, Stdio};

    let pid = std::process::id();
    let tmp_path = std::env::temp_dir().join(format!("ohv-sound-{pid}.wav"));
    if std::fs::write(&tmp_path, wav).is_err() {
        return;
    }
    let escaped = tmp_path.to_string_lossy().replace('\'', "''");
    let script = format!("(New-Object Media.SoundPlayer '{escaped}').PlaySync()");
    let _ = Command::new("powershell")
        .args(["-NoProfile", "-WindowStyle", "Hidden", "-Command", &script])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    let _ = std::fs::remove_file(&tmp_path);
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn play_wav_blocking(_wav: &[u8]) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latest_slot_coalesces_rapid_pushes() {
        let slot = LatestSlot::new();
        slot.push(1u8);
        slot.push(2u8);
        slot.push(3u8);
        assert_eq!(slot.try_take(), Some(3u8));
        assert_eq!(slot.try_take(), None);
    }

    #[test]
    fn find_data_chunk_handles_corrupt_length_without_overflow() {
        let mut bad = Vec::new();
        bad.extend_from_slice(b"RIFF\x24\x00\x00\x00WAVE");
        bad.extend_from_slice(b"JUNK");
        bad.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(find_data_chunk(&bad), None);
    }

    #[test]
    fn scale_wav_attenuates_pcm_samples() {
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF\x24\x00\x00\x00WAVE");
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&4u32.to_le_bytes());
        wav.extend_from_slice(&1000i16.to_le_bytes());
        wav.extend_from_slice(&(-1000i16).to_le_bytes());

        let scaled = scale_wav(&wav, 50); // 0.5^2 = 0.25 -> +/-250
        let range = find_data_chunk(&scaled).expect("data chunk");
        let s0 = i16::from_le_bytes([scaled[range.start], scaled[range.start + 1]]);
        let s1 = i16::from_le_bytes([scaled[range.start + 2], scaled[range.start + 3]]);
        assert_eq!(s0, 250);
        assert_eq!(s1, -250);
    }
}
