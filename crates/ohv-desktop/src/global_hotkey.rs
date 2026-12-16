//! Global system-wide hotkey registration & listener.
//!
//! On KDE Plasma (Wayland / X11), registers directly with `org.kde.kglobalaccel`
//! over the session D-Bus via `gdbus` so the configured shortcut works across all
//! windows and workspaces without requiring root or `input` group privileges.

use std::sync::mpsc::Sender;

use ohv_ui_app::DesktopCommand;

#[cfg(target_os = "linux")]
mod imp {
    use std::io::{BufRead, BufReader};
    use std::process::{Child, Command, Stdio};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::Sender;
    use std::sync::{Arc, Mutex};
    use std::thread;

    use ohv_ui_app::DesktopCommand;

    const ACTION_ID: &str =
        "['openhinovoice', 'toggle_recording', 'OpenHinoVoice', '音声入力の開始・確定']";

    pub struct GlobalHotkeyManager {
        stop_flag: Arc<AtomicBool>,
        child: Arc<Mutex<Option<Child>>>,
        active_hotkey: String,
    }

    impl GlobalHotkeyManager {
        pub fn start(initial_hotkey: &str, cmd_tx: Sender<DesktopCommand>) -> Self {
            let stop_flag = Arc::new(AtomicBool::new(false));
            let child_slot: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));

            let mut mgr = Self {
                stop_flag: Arc::clone(&stop_flag),
                child: Arc::clone(&child_slot),
                active_hotkey: String::new(),
            };

            let _ = mgr.update_hotkey(initial_hotkey);

            thread::Builder::new()
                .name("ohv-global-hotkey".to_string())
                .spawn(move || {
                    let mut child = match Command::new("gdbus")
                        .args([
                            "monitor",
                            "--session",
                            "--dest",
                            "org.kde.kglobalaccel",
                            "--object-path",
                            "/component/openhinovoice",
                        ])
                        .stdout(Stdio::piped())
                        .stderr(Stdio::null())
                        .spawn()
                    {
                        Ok(c) => c,
                        Err(e) => {
                            eprintln!("[ohv-hotkey] gdbus monitor unavailable: {e}");
                            return;
                        }
                    };

                    let Some(stdout) = child.stdout.take() else {
                        let _ = child.kill();
                        return;
                    };

                    {
                        let mut guard = child_slot.lock().unwrap_or_else(|e| e.into_inner());
                        *guard = Some(child);
                    }

                    let reader = BufReader::new(stdout);
                    for line in reader.lines() {
                        if stop_flag.load(Ordering::Relaxed) {
                            break;
                        }
                        let Ok(line) = line else {
                            break;
                        };
                        if line.contains("globalShortcutPressed")
                            && line.contains("toggle_recording")
                        {
                            if cmd_tx.send(DesktopCommand::ToggleRecording).is_err() {
                                break;
                            }
                        }
                    }

                    if let Ok(mut guard) = child_slot.lock() {
                        if let Some(mut c) = guard.take() {
                            let _ = c.kill();
                            let _ = c.wait();
                        }
                    }
                })
                .ok();

            mgr
        }

        pub fn update_hotkey(&mut self, hotkey: &str) -> Result<(), String> {
            let trimmed = hotkey.trim();
            if trimmed.is_empty() || trimmed == self.active_hotkey {
                return Ok(());
            }
            let Some(qt_code) = parse_hotkey_to_qt_key(trimmed) else {
                return Err(format!("グローバルショートカットに未対応のキー形式です: {trimmed}"));
            };

            let reg = Command::new("gdbus")
                .args([
                    "call",
                    "--session",
                    "--dest",
                    "org.kde.kglobalaccel",
                    "--object-path",
                    "/kglobalaccel",
                    "--method",
                    "org.kde.KGlobalAccel.doRegister",
                    ACTION_ID,
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();

            if !matches!(reg, Ok(s) if s.success()) {
                return Err("kglobalaccel が利用できない環境です（ウィンドウフォーカス時のみショートカット有効）".to_string());
            }

            let key_arg = format!("[{qt_code}]");
            let _ = Command::new("gdbus")
                .args([
                    "call",
                    "--session",
                    "--dest",
                    "org.kde.kglobalaccel",
                    "--object-path",
                    "/kglobalaccel",
                    "--method",
                    "org.kde.KGlobalAccel.setShortcut",
                    ACTION_ID,
                    &key_arg,
                    "2",
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();

            let set = Command::new("gdbus")
                .args([
                    "call",
                    "--session",
                    "--dest",
                    "org.kde.kglobalaccel",
                    "--object-path",
                    "/kglobalaccel",
                    "--method",
                    "org.kde.KGlobalAccel.setForeignShortcut",
                    ACTION_ID,
                    &key_arg,
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();

            if matches!(set, Ok(s) if s.success()) {
                self.active_hotkey = trimmed.to_string();
                eprintln!("[ohv-hotkey] registered global shortcut: {trimmed} (qt={qt_code:#x})");
                Ok(())
            } else {
                Err(format!("ショートカット {trimmed} の登録に失敗しました"))
            }
        }
    }

    impl Drop for GlobalHotkeyManager {
        fn drop(&mut self) {
            self.stop_flag.store(true, Ordering::Relaxed);
            if let Ok(mut guard) = self.child.lock() {
                if let Some(mut c) = guard.take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
        }
    }

    /// Converts a hotkey string like `"Ctrl+Space"`, `"Alt+Shift+V"`, `"F8"`, `"Ctrl+;"`
    /// into a Qt `QKeyCombination` / `Qt::Key` integer accepted by `org.kde.kglobalaccel`.
    pub fn parse_hotkey_to_qt_key(spec: &str) -> Option<i32> {
        const QT_SHIFT: i32 = 0x0200_0000;
        const QT_CTRL: i32 = 0x0400_0000;
        const QT_ALT: i32 = 0x0800_0000;
        const QT_META: i32 = 0x1000_0000;

        let mut mods: i32 = 0;
        let mut key_part: Option<&str> = None;

        for raw in spec.split('+') {
            let tok = raw.trim();
            if tok.is_empty() {
                continue;
            }
            match tok.to_ascii_lowercase().as_str() {
                "ctrl" | "control" => mods |= QT_CTRL,
                "shift" => mods |= QT_SHIFT,
                "alt" => mods |= QT_ALT,
                "super" | "meta" | "win" | "cmd" | "command" => mods |= QT_META,
                _ => key_part = Some(tok),
            }
        }

        let key = key_part?;
        let lower = key.to_ascii_lowercase();
        let qt_key: i32 = match lower.as_str() {
            "space" => 0x20,
            "tab" => 0x0100_0001,
            "backspace" => 0x0100_0003,
            "enter" | "return" => 0x0100_0004,
            "insert" => 0x0100_0006,
            "delete" => 0x0100_0007,
            "pause" => 0x0100_0008,
            "home" => 0x0100_0010,
            "end" => 0x0100_0011,
            "left" => 0x0100_0012,
            "up" => 0x0100_0013,
            "right" => 0x0100_0014,
            "down" => 0x0100_0015,
            "pageup" => 0x0100_0016,
            "pagedown" => 0x0100_0017,
            "capslock" => 0x0100_0024,
            "f1" => 0x0100_0030,
            "f2" => 0x0100_0031,
            "f3" => 0x0100_0032,
            "f4" => 0x0100_0033,
            "f5" => 0x0100_0034,
            "f6" => 0x0100_0035,
            "f7" => 0x0100_0036,
            "f8" => 0x0100_0037,
            "f9" => 0x0100_0038,
            "f10" => 0x0100_0039,
            "f11" => 0x0100_003a,
            "f12" => 0x0100_003b,
            "f13" => 0x0100_003c,
            "f14" => 0x0100_003d,
            "f15" => 0x0100_003e,
            "f16" => 0x0100_003f,
            "f17" => 0x0100_0040,
            "f18" => 0x0100_0041,
            "f19" => 0x0100_0042,
            "f20" => 0x0100_0043,
            other if other.len() == 1 => {
                let ch = other.chars().next()?;
                let upper = ch.to_ascii_uppercase();
                if upper.is_ascii_graphic() {
                    upper as i32
                } else {
                    return None;
                }
            }
            _ => return None,
        };

        Some(mods | qt_key)
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    use std::sync::mpsc::Sender;

    use ohv_ui_app::DesktopCommand;

    pub struct GlobalHotkeyManager;

    impl GlobalHotkeyManager {
        pub fn start(_initial_hotkey: &str, _cmd_tx: Sender<DesktopCommand>) -> Self {
            Self
        }

        pub fn update_hotkey(&mut self, _hotkey: &str) -> Result<(), String> {
            Ok(())
        }
    }
}

pub use imp::GlobalHotkeyManager;

pub fn start_global_hotkey(
    initial_hotkey: &str,
    cmd_tx: Sender<DesktopCommand>,
) -> GlobalHotkeyManager {
    GlobalHotkeyManager::start(initial_hotkey, cmd_tx)
}
