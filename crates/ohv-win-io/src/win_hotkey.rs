//! Native Windows global hotkey manager (`RegisterHotKey` + dedicated message
//! thread) supporting user-configured toggle hotkeys, dynamic recording-only
//! `Enter` / `Escape` capture, and emergency unbinding.

use std::time::{Duration, Instant};

/// Win32 modifier bitmask values matching `MOD_ALT`, `MOD_CONTROL`, `MOD_SHIFT`, `MOD_WIN`.
pub const WIN_MOD_ALT: u32 = 0x0001;
pub const WIN_MOD_CONTROL: u32 = 0x0002;
pub const WIN_MOD_SHIFT: u32 = 0x0004;
pub const WIN_MOD_WIN: u32 = 0x0008;
pub const WIN_MOD_NOREPEAT: u32 = 0x4000;

pub const HOTKEY_ID_TOGGLE: i32 = 1;
pub const HOTKEY_ID_FINISH: i32 = 2;
pub const HOTKEY_ID_CANCEL: i32 = 3;

const ACTION_DEBOUNCE: Duration = Duration::from_millis(140);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WinHotkey {
    pub modifiers: u32,
    pub vk: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WinHotkeyEvent {
    ToggleRecording,
    StopAndRecognize,
    CancelRecording,
}

impl WinHotkeyEvent {
    pub fn from_hotkey_id(id: i32) -> Option<Self> {
        match id {
            HOTKEY_ID_TOGGLE => Some(Self::ToggleRecording),
            HOTKEY_ID_FINISH => Some(Self::StopAndRecognize),
            HOTKEY_ID_CANCEL => Some(Self::CancelRecording),
            _ => None,
        }
    }
}

/// Per-action debouncer so rapid `ToggleRecording` presses are debounced without
/// blocking an immediate `StopAndRecognize` (`Enter`) or `CancelRecording` (`Escape`).
#[derive(Debug, Default)]
pub struct WinHotkeyDebouncer {
    last_toggle: Option<Instant>,
    last_finish: Option<Instant>,
    last_cancel: Option<Instant>,
}

impl WinHotkeyDebouncer {
    pub fn should_accept(&mut self, event: WinHotkeyEvent, now: Instant) -> bool {
        let slot = match event {
            WinHotkeyEvent::ToggleRecording => &mut self.last_toggle,
            WinHotkeyEvent::StopAndRecognize => &mut self.last_finish,
            WinHotkeyEvent::CancelRecording => &mut self.last_cancel,
        };
        if let Some(prev) = *slot {
            if now.saturating_duration_since(prev) < ACTION_DEBOUNCE {
                return false;
            }
        }
        *slot = Some(now);
        true
    }
}

/// Parses a hotkey string such as `"Ctrl+Space"`, `"Alt+Shift+V"`, `"F8"`, or `"Ctrl+;"`
/// into Win32 `RegisterHotKey` modifier flags and a Virtual-Key code.
pub fn parse_hotkey_to_win_key(spec: &str) -> Option<WinHotkey> {
    let mut mods: u32 = 0;
    let mut key_part: Option<&str> = None;

    for raw in spec.split('+') {
        let tok = raw.trim();
        if tok.is_empty() {
            continue;
        }
        match tok.to_ascii_lowercase().as_str() {
            "ctrl" | "control" => mods |= WIN_MOD_CONTROL,
            "shift" => mods |= WIN_MOD_SHIFT,
            "alt" => mods |= WIN_MOD_ALT,
            "super" | "meta" | "win" | "cmd" | "command" => mods |= WIN_MOD_WIN,
            _ => key_part = Some(tok),
        }
    }

    let key = key_part?;
    let lower = key.to_ascii_lowercase();
    let vk: u32 = match lower.as_str() {
        "space" => 0x20,
        "tab" => 0x09,
        "backspace" => 0x08,
        "enter" | "return" => 0x0D,
        "escape" | "esc" => 0x1B,
        "insert" => 0x2D,
        "delete" => 0x2E,
        "pause" => 0x13,
        "home" => 0x24,
        "end" => 0x23,
        "left" => 0x25,
        "up" => 0x26,
        "right" => 0x27,
        "down" => 0x28,
        "pageup" => 0x21,
        "pagedown" => 0x22,
        "capslock" => 0x14,
        "f1" => 0x70,
        "f2" => 0x71,
        "f3" => 0x72,
        "f4" => 0x73,
        "f5" => 0x74,
        "f6" => 0x75,
        "f7" => 0x76,
        "f8" => 0x77,
        "f9" => 0x78,
        "f10" => 0x79,
        "f11" => 0x7A,
        "f12" => 0x7B,
        "f13" => 0x7C,
        "f14" => 0x7D,
        "f15" => 0x7E,
        "f16" => 0x7F,
        "f17" => 0x80,
        "f18" => 0x81,
        "f19" => 0x82,
        "f20" => 0x83,
        "f21" => 0x84,
        "f22" => 0x85,
        "f23" => 0x86,
        "f24" => 0x87,
        ";" => 0xBA,
        "=" => 0xBB,
        "," => 0xBC,
        "-" => 0xBD,
        "." => 0xBE,
        "/" => 0xBF,
        "`" => 0xC0,
        "[" => 0xDB,
        "\\" => 0xDC,
        "]" => 0xDD,
        "'" => 0xDE,
        other if other.len() == 1 => {
            let ch = other.chars().next()?;
            let upper = ch.to_ascii_uppercase();
            if upper.is_ascii_alphanumeric() {
                upper as u32
            } else {
                return None;
            }
        }
        _ => return None,
    };

    Some(WinHotkey {
        modifiers: mods,
        vk,
    })
}

#[cfg(target_os = "windows")]
mod imp {
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::mpsc::{self, Sender};
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};

    use windows::Win32::Foundation::{LPARAM, WPARAM};
    use windows::Win32::System::Threading::GetCurrentThreadId;
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        RegisterHotKey, UnregisterHotKey, HOT_KEY_MODIFIERS,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        GetMessageW, PeekMessageW, PostThreadMessageW, MSG, PM_NOREMOVE, WM_APP, WM_HOTKEY,
        WM_QUIT,
    };

    use super::{
        parse_hotkey_to_win_key, WinHotkey, WinHotkeyDebouncer, WinHotkeyEvent, HOTKEY_ID_CANCEL,
        HOTKEY_ID_FINISH, HOTKEY_ID_TOGGLE, WIN_MOD_NOREPEAT,
    };

    const VK_RETURN_CODE: u32 = 0x0D;
    const VK_ESCAPE_CODE: u32 = 0x1B;
    const WM_HOTKEY_CONTROL: u32 = WM_APP + 10;
    const WM_HOTKEY_EMERGENCY_UNBIND: u32 = WM_APP + 11;

    static ACTIVE_THREAD_ID: AtomicU32 = AtomicU32::new(0);

    enum ControlMsg {
        UpdateToggle {
            hotkey: WinHotkey,
            reply: Sender<Result<(), String>>,
        },
        SetRecordingActive(bool),
    }

    unsafe fn unbind_recording_keys() {
        let _ = UnregisterHotKey(None, HOTKEY_ID_FINISH);
        let _ = UnregisterHotKey(None, HOTKEY_ID_CANCEL);
    }

    unsafe fn bind_recording_keys() -> bool {
        let mods = HOT_KEY_MODIFIERS(WIN_MOD_NOREPEAT);
        let finish_ok = RegisterHotKey(None, HOTKEY_ID_FINISH, mods, VK_RETURN_CODE).is_ok();
        let cancel_ok = RegisterHotKey(None, HOTKEY_ID_CANCEL, mods, VK_ESCAPE_CODE).is_ok();
        finish_ok || cancel_ok
    }

    pub struct WinHotkeyManager {
        thread_id: u32,
        ctrl_tx: Option<Sender<ControlMsg>>,
        thread: Option<JoinHandle<()>>,
        active_hotkey: String,
        recording_hotkeys_active: bool,
    }

    impl WinHotkeyManager {
        pub fn start<F>(initial_hotkey: &str, on_event: F) -> Self
        where
            F: Fn(WinHotkeyEvent) + Send + 'static,
        {
            let (ready_tx, ready_rx) = mpsc::channel::<u32>();
            let (ctrl_tx, ctrl_rx) = mpsc::channel::<ControlMsg>();

            let handle = thread::Builder::new()
                .name("ohv-win-hotkey".to_string())
                .spawn(move || unsafe {
                    let mut msg = MSG::default();
                    let _ = PeekMessageW(&mut msg, None, 0, 0, PM_NOREMOVE);
                    let tid = GetCurrentThreadId();
                    ACTIVE_THREAD_ID.store(tid, Ordering::Release);
                    let _ = ready_tx.send(tid);

                    let mut debouncer = WinHotkeyDebouncer::default();
                    let mut toggle_registered = false;
                    let mut recording_registered = false;

                    while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
                        match msg.message {
                            WM_HOTKEY => {
                                let id = msg.wParam.0 as i32;
                                if let Some(ev) = WinHotkeyEvent::from_hotkey_id(id) {
                                    if debouncer.should_accept(ev, Instant::now()) {
                                        on_event(ev);
                                    }
                                }
                            }
                            WM_HOTKEY_EMERGENCY_UNBIND => {
                                if recording_registered {
                                    unbind_recording_keys();
                                    recording_registered = false;
                                }
                            }
                            WM_HOTKEY_CONTROL => {
                                while let Ok(cmd) = ctrl_rx.try_recv() {
                                    match cmd {
                                        ControlMsg::UpdateToggle { hotkey, reply } => {
                                            if toggle_registered {
                                                let _ = UnregisterHotKey(None, HOTKEY_ID_TOGGLE);
                                            }
                                            let mods = HOT_KEY_MODIFIERS(
                                                hotkey.modifiers | WIN_MOD_NOREPEAT,
                                            );
                                            let res = RegisterHotKey(
                                                None,
                                                HOTKEY_ID_TOGGLE,
                                                mods,
                                                hotkey.vk,
                                            )
                                            .map_err(|e| format!("RegisterHotKey 失敗: {e}"));
                                            toggle_registered = res.is_ok();
                                            let _ = reply.send(res);
                                        }
                                        ControlMsg::SetRecordingActive(active) => {
                                            if active {
                                                if !recording_registered {
                                                    recording_registered = bind_recording_keys();
                                                }
                                            } else if recording_registered {
                                                unbind_recording_keys();
                                                recording_registered = false;
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }

                    if recording_registered {
                        unbind_recording_keys();
                    }
                    if toggle_registered {
                        let _ = UnregisterHotKey(None, HOTKEY_ID_TOGGLE);
                    }
                    let _ = ACTIVE_THREAD_ID.compare_exchange(
                        tid,
                        0,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                })
                .ok();

            let thread_id = if handle.is_some() {
                ready_rx.recv_timeout(Duration::from_secs(2)).unwrap_or(0)
            } else {
                0
            };

            let mut mgr = Self {
                thread_id,
                ctrl_tx: if thread_id != 0 { Some(ctrl_tx) } else { None },
                thread: handle,
                active_hotkey: String::new(),
                recording_hotkeys_active: false,
            };

            if let Err(err) = mgr.update_hotkey(initial_hotkey) {
                eprintln!("[ohv-hotkey] initial Windows shortcut registration failed: {err}");
            }
            mgr
        }

        pub fn update_hotkey(&mut self, hotkey: &str) -> Result<(), String> {
            let trimmed = hotkey.trim();
            if trimmed.is_empty() || trimmed == self.active_hotkey {
                return Ok(());
            }
            let Some(parsed) = parse_hotkey_to_win_key(trimmed) else {
                return Err(format!(
                    "グローバルショートカットに未対応のキー形式です: {trimmed}"
                ));
            };
            let Some(tx) = &self.ctrl_tx else {
                return Err(
                    "Windows ホットキースレッドが起動していないため登録できません".to_string(),
                );
            };
            let (reply_tx, reply_rx) = mpsc::channel();
            tx.send(ControlMsg::UpdateToggle {
                hotkey: parsed,
                reply: reply_tx,
            })
            .map_err(|_| "Windows ホットキースレッドへの通知に失敗しました".to_string())?;
            unsafe {
                let _ = PostThreadMessageW(self.thread_id, WM_HOTKEY_CONTROL, WPARAM(0), LPARAM(0));
            }
            let result = reply_rx
                .recv_timeout(Duration::from_secs(2))
                .map_err(|_| "Windows ホットキー登録の応答がタイムアウトしました".to_string())?;
            result.map_err(|e| format!("ショートカット {trimmed} の登録に失敗しました: {e}"))?;
            self.active_hotkey = trimmed.to_string();
            Ok(())
        }

        pub fn set_recording_hotkeys_active(&mut self, active: bool) {
            if self.recording_hotkeys_active == active && active {
                return;
            }
            let Some(tx) = &self.ctrl_tx else {
                return;
            };
            if tx.send(ControlMsg::SetRecordingActive(active)).is_ok() {
                unsafe {
                    let _ =
                        PostThreadMessageW(self.thread_id, WM_HOTKEY_CONTROL, WPARAM(0), LPARAM(0));
                }
                self.recording_hotkeys_active = active;
            }
        }
    }

    impl Drop for WinHotkeyManager {
        fn drop(&mut self) {
            self.set_recording_hotkeys_active(false);
            self.ctrl_tx = None;
            if self.thread_id != 0 {
                unsafe {
                    let _ = PostThreadMessageW(self.thread_id, WM_QUIT, WPARAM(0), LPARAM(0));
                }
                self.thread_id = 0;
            }
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }

    /// Best-effort unbind of temporary recording `Enter` / `Escape` hotkeys.
    pub fn emergency_unbind_recording_hotkeys() {
        let tid = ACTIVE_THREAD_ID.load(Ordering::Acquire);
        if tid != 0 {
            unsafe {
                let _ = PostThreadMessageW(tid, WM_HOTKEY_EMERGENCY_UNBIND, WPARAM(0), LPARAM(0));
            }
        }
    }
}

#[cfg(target_os = "windows")]
pub use imp::{emergency_unbind_recording_hotkeys, WinHotkeyManager};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_common_windows_hotkeys() {
        assert_eq!(
            parse_hotkey_to_win_key("Ctrl+Space"),
            Some(WinHotkey {
                modifiers: WIN_MOD_CONTROL,
                vk: 0x20,
            })
        );
        assert_eq!(
            parse_hotkey_to_win_key("F8"),
            Some(WinHotkey {
                modifiers: 0,
                vk: 0x77,
            })
        );
        assert_eq!(
            parse_hotkey_to_win_key("Alt+Shift+V"),
            Some(WinHotkey {
                modifiers: WIN_MOD_ALT | WIN_MOD_SHIFT,
                vk: b'V' as u32,
            })
        );
        assert_eq!(
            parse_hotkey_to_win_key("Super+;"),
            Some(WinHotkey {
                modifiers: WIN_MOD_WIN,
                vk: 0xBA,
            })
        );
        assert_eq!(parse_hotkey_to_win_key("Ctrl+"), None);
        assert_eq!(parse_hotkey_to_win_key(""), None);
        assert_eq!(parse_hotkey_to_win_key("Ctrl+UnknownKey"), None);
    }

    #[test]
    fn hotkey_id_and_debouncer_isolate_actions() {
        assert_eq!(
            WinHotkeyEvent::from_hotkey_id(HOTKEY_ID_TOGGLE),
            Some(WinHotkeyEvent::ToggleRecording)
        );
        assert_eq!(
            WinHotkeyEvent::from_hotkey_id(HOTKEY_ID_FINISH),
            Some(WinHotkeyEvent::StopAndRecognize)
        );
        assert_eq!(
            WinHotkeyEvent::from_hotkey_id(HOTKEY_ID_CANCEL),
            Some(WinHotkeyEvent::CancelRecording)
        );
        assert_eq!(WinHotkeyEvent::from_hotkey_id(99), None);

        let mut d = WinHotkeyDebouncer::default();
        let t0 = Instant::now();
        assert!(d.should_accept(WinHotkeyEvent::ToggleRecording, t0));
        assert!(!d.should_accept(
            WinHotkeyEvent::ToggleRecording,
            t0 + Duration::from_millis(50)
        ));
        assert!(d.should_accept(
            WinHotkeyEvent::CancelRecording,
            t0 + Duration::from_millis(20)
        ));
        assert!(d.should_accept(
            WinHotkeyEvent::StopAndRecognize,
            t0 + Duration::from_millis(30)
        ));
        assert!(!d.should_accept(
            WinHotkeyEvent::CancelRecording,
            t0 + Duration::from_millis(80)
        ));
        assert!(d.should_accept(
            WinHotkeyEvent::ToggleRecording,
            t0 + Duration::from_millis(150)
        ));
    }
}
