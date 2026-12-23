//! Global system-wide hotkey registration & listener.
//!
//! On KDE Plasma (Wayland / X11), registers directly with `org.kde.kglobalaccel`
//! over a persistent pure-Rust `zbus` session D-Bus connection so the configured
//! shortcut delivers signals immediately (<1 ms, zero pipe buffering, zero child
//! processes) across all windows and workspaces.

use std::sync::mpsc::Sender;

use ohv_ui_app::DesktopCommand;

#[cfg(target_os = "linux")]
mod imp {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::Sender;
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    use ohv_ui_app::DesktopCommand;
    use zbus::blocking::{Connection, MessageIterator};
    use zbus::message::Type as MessageType;
    use zbus::MatchRule;

    const COMPONENT_UNIQUE: &str = "openhinovoice";
    pub(super) const ACTION_TOGGLE: &str = "toggle_recording";
    pub(super) const ACTION_FINISH: &str = "finish_recording";
    pub(super) const ACTION_CANCEL: &str = "cancel_recording";
    const COMPONENT_FRIENDLY: &str = "OpenHinoVoice";
    const COMPONENT_PATH: &str = "/component/openhinovoice";

    const QT_KEY_ESCAPE: i32 = 0x0100_0000;
    const QT_KEY_RETURN: i32 = 0x0100_0004;
    const QT_KEY_ENTER: i32 = 0x0100_0005;

    const ACTION_DEBOUNCE: Duration = Duration::from_millis(140);

    fn toggle_action_id() -> [&'static str; 4] {
        [
            COMPONENT_UNIQUE,
            ACTION_TOGGLE,
            COMPONENT_FRIENDLY,
            "音声入力の開始・確定",
        ]
    }

    fn finish_action_id() -> [&'static str; 4] {
        [
            COMPONENT_UNIQUE,
            ACTION_FINISH,
            COMPONENT_FRIENDLY,
            "録音を確定",
        ]
    }

    fn cancel_action_id() -> [&'static str; 4] {
        [
            COMPONENT_UNIQUE,
            ACTION_CANCEL,
            COMPONENT_FRIENDLY,
            "録音を中止",
        ]
    }

    /// Per-action debouncer so rapid `TOGGLE` presses are debounced without ever
    /// blocking an immediate `FINISH` (`Enter`) or `CANCEL` (`Escape`) after `TOGGLE`.
    #[derive(Debug, Default)]
    pub(super) struct HotkeyDebouncer {
        last_toggle: Option<Instant>,
        last_finish: Option<Instant>,
        last_cancel: Option<Instant>,
    }

    impl HotkeyDebouncer {
        pub(super) fn should_accept(&mut self, action: &str, now: Instant) -> bool {
            let slot = match action {
                ACTION_TOGGLE => &mut self.last_toggle,
                ACTION_FINISH => &mut self.last_finish,
                ACTION_CANCEL => &mut self.last_cancel,
                _ => return false,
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

    pub struct GlobalHotkeyManager {
        conn: Option<Connection>,
        stop_flag: Arc<AtomicBool>,
        active_hotkey: String,
        recording_hotkeys_active: bool,
    }

    impl GlobalHotkeyManager {
        pub fn start(initial_hotkey: &str, cmd_tx: Sender<DesktopCommand>) -> Self {
            let stop_flag = Arc::new(AtomicBool::new(false));
            let conn = match Connection::session() {
                Ok(c) => Some(c),
                Err(err) => {
                    eprintln!("[ohv-hotkey] failed to open session D-Bus: {err}");
                    None
                }
            };

            let mut mgr = Self {
                conn,
                stop_flag: Arc::clone(&stop_flag),
                active_hotkey: String::new(),
                recording_hotkeys_active: false,
            };

            if let Err(err) = mgr.update_hotkey(initial_hotkey) {
                eprintln!("[ohv-hotkey] initial shortcut registration failed: {err}");
            }
            // Ensure temporary recording keys (Enter / Escape) start unbound.
            mgr.set_recording_hotkeys_active(false);

            if let Some(listen_conn) = mgr.conn.clone() {
                let stop_bg = Arc::clone(&stop_flag);
                if let Err(err) = thread::Builder::new()
                    .name("ohv-global-hotkey".to_string())
                    .spawn(move || {
                        let rule = match MatchRule::builder()
                            .msg_type(MessageType::Signal)
                            .interface("org.kde.kglobalaccel.Component")
                            .and_then(|b| b.member("globalShortcutPressed"))
                            .and_then(|b| b.path(COMPONENT_PATH))
                            .map(|b| b.build())
                        {
                            Ok(r) => r,
                            Err(err) => {
                                eprintln!("[ohv-hotkey] failed to build D-Bus match rule: {err}");
                                return;
                            }
                        };

                        let iter = match MessageIterator::for_match_rule(rule, &listen_conn, None) {
                            Ok(it) => it,
                            Err(err) => {
                                eprintln!(
                                    "[ohv-hotkey] failed to subscribe to globalShortcutPressed: {err}"
                                );
                                return;
                            }
                        };

                        eprintln!("[ohv-hotkey] listening on D-Bus {COMPONENT_PATH}");
                        let mut debouncer = HotkeyDebouncer::default();

                        for msg_res in iter {
                            if stop_bg.load(Ordering::Relaxed) {
                                break;
                            }
                            let Ok(msg) = msg_res else {
                                continue;
                            };
                            let Ok((comp, shortcut, _ts)) =
                                msg.body().deserialize::<(String, String, i64)>()
                            else {
                                continue;
                            };
                            if comp != COMPONENT_UNIQUE {
                                continue;
                            }
                            let cmd = match shortcut.as_str() {
                                ACTION_TOGGLE => Some(DesktopCommand::ToggleRecording),
                                ACTION_FINISH => Some(DesktopCommand::StopAndRecognize),
                                ACTION_CANCEL => Some(DesktopCommand::CancelRecording),
                                _ => None,
                            };
                            if let Some(cmd) = cmd {
                                if !debouncer.should_accept(shortcut.as_str(), Instant::now()) {
                                    continue;
                                }
                                eprintln!("[ohv-hotkey] globalShortcutPressed ({shortcut})");
                                if cmd_tx.send(cmd).is_err() {
                                    break;
                                }
                            }
                        }
                    })
                {
                    eprintln!("[ohv-hotkey] failed to spawn listener thread: {err}");
                }
            }

            mgr
        }

        fn bind_action_keys(
            conn: &Connection,
            id: &[&str; 4],
            qt_codes: &[i32],
        ) -> Result<(), String> {
            conn.call_method(
                Some("org.kde.kglobalaccel"),
                "/kglobalaccel",
                Some("org.kde.KGlobalAccel"),
                "doRegister",
                &(id.as_slice(),),
            )
            .map_err(|e| {
                format!(
                    "kglobalaccel が利用できない環境です（ウィンドウフォーカス時のみ有効）: {e}"
                )
            })?;

            // Plasma 6 native API: setShortcutKeys + setForeignShortcutKeys (a(ai))
            let keys_v6: Vec<(Vec<i32>,)> = qt_codes.iter().map(|&c| (vec![c, 0, 0, 0],)).collect();
            if let Err(err) = conn.call_method(
                Some("org.kde.kglobalaccel"),
                "/kglobalaccel",
                Some("org.kde.KGlobalAccel"),
                "setShortcutKeys",
                &(id.as_slice(), &keys_v6, 2u32),
            ) {
                eprintln!("[ohv-hotkey] setShortcutKeys({}) note: {err}", id[1]);
            }
            let set_v6 = conn.call_method(
                Some("org.kde.kglobalaccel"),
                "/kglobalaccel",
                Some("org.kde.KGlobalAccel"),
                "setForeignShortcutKeys",
                &(id.as_slice(), &keys_v6),
            );

            if set_v6.is_err() {
                let keys_v5: Vec<i32> = qt_codes.to_vec();
                if let Err(err) = conn.call_method(
                    Some("org.kde.kglobalaccel"),
                    "/kglobalaccel",
                    Some("org.kde.KGlobalAccel"),
                    "setShortcut",
                    &(id.as_slice(), &keys_v5, 2u32),
                ) {
                    eprintln!("[ohv-hotkey] setShortcut({}) note: {err}", id[1]);
                }
                conn.call_method(
                    Some("org.kde.kglobalaccel"),
                    "/kglobalaccel",
                    Some("org.kde.KGlobalAccel"),
                    "setForeignShortcut",
                    &(id.as_slice(), &keys_v5),
                )
                .map_err(|e| format!("ショートカット登録失敗: {e}"))?;
            }
            Ok(())
        }

        /// Dynamically binds `Enter` (finish & paste) and `Escape` (cancel) ONLY while recording,
        /// and clears them immediately when idle so normal typing is never affected.
        pub fn set_recording_hotkeys_active(&mut self, active: bool) {
            if self.recording_hotkeys_active == active && active {
                return;
            }
            let Some(conn) = &self.conn else {
                return;
            };
            let finish_id = finish_action_id();
            let cancel_id = cancel_action_id();
            if active {
                let finish_ok = match Self::bind_action_keys(
                    conn,
                    &finish_id,
                    &[QT_KEY_RETURN, QT_KEY_ENTER],
                ) {
                    Ok(()) => true,
                    Err(err) => {
                        eprintln!("[ohv-hotkey] failed to bind Enter finish hotkey: {err}");
                        false
                    }
                };
                let cancel_ok = match Self::bind_action_keys(conn, &cancel_id, &[QT_KEY_ESCAPE]) {
                    Ok(()) => true,
                    Err(err) => {
                        eprintln!("[ohv-hotkey] failed to bind Escape cancel hotkey: {err}");
                        false
                    }
                };
                self.recording_hotkeys_active = finish_ok || cancel_ok;
                if self.recording_hotkeys_active {
                    eprintln!(
                        "[ohv-hotkey] bound recording keys: Enter (commit) / Escape (cancel)"
                    );
                }
            } else {
                if let Err(err) = Self::bind_action_keys(conn, &finish_id, &[]) {
                    eprintln!("[ohv-hotkey] failed to unbind Enter finish hotkey: {err}");
                }
                if let Err(err) = Self::bind_action_keys(conn, &cancel_id, &[]) {
                    eprintln!("[ohv-hotkey] failed to unbind Escape cancel hotkey: {err}");
                }
                if self.recording_hotkeys_active {
                    eprintln!("[ohv-hotkey] unbound recording keys (Enter / Escape)");
                }
                self.recording_hotkeys_active = false;
            }
        }

        pub fn update_hotkey(&mut self, hotkey: &str) -> Result<(), String> {
            let trimmed = hotkey.trim();
            if trimmed.is_empty() || trimmed == self.active_hotkey {
                return Ok(());
            }
            let Some(qt_code) = parse_hotkey_to_qt_key(trimmed) else {
                return Err(format!(
                    "グローバルショートカットに未対応のキー形式です: {trimmed}"
                ));
            };

            let Some(conn) = &self.conn else {
                return Err(
                    "セッション D-Bus に接続できないためグローバルショートカットを登録できません"
                        .to_string(),
                );
            };

            let id = toggle_action_id();
            Self::bind_action_keys(conn, &id, &[qt_code])
                .map_err(|e| format!("ショートカット {trimmed} の登録に失敗しました: {e}"))?;

            self.active_hotkey = trimmed.to_string();
            eprintln!("[ohv-hotkey] registered global shortcut: {trimmed} (qt={qt_code:#x})");
            Ok(())
        }
    }

    impl Drop for GlobalHotkeyManager {
        fn drop(&mut self) {
            self.set_recording_hotkeys_active(false);
            self.stop_flag.store(true, Ordering::Relaxed);
        }
    }

    /// Best-effort unbind of temporary global `Enter`/`Escape` recording shortcuts.
    /// Safe to invoke from panic hooks or shutdown handlers without holding a `GlobalHotkeyManager`.
    pub fn emergency_unbind_recording_hotkeys() {
        let Ok(conn) = Connection::session() else {
            return;
        };
        let finish_id = finish_action_id();
        let cancel_id = cancel_action_id();
        if let Err(err) = GlobalHotkeyManager::bind_action_keys(&conn, &finish_id, &[]) {
            eprintln!("[ohv-hotkey] emergency unbind finish failed: {err}");
        }
        if let Err(err) = GlobalHotkeyManager::bind_action_keys(&conn, &cancel_id, &[]) {
            eprintln!("[ohv-hotkey] emergency unbind cancel failed: {err}");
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

#[cfg(target_os = "windows")]
mod imp {
    use std::sync::mpsc::Sender;

    use ohv_ui_app::DesktopCommand;
    use ohv_win_io::{WinHotkeyEvent, WinHotkeyManager};

    pub struct GlobalHotkeyManager {
        inner: WinHotkeyManager,
    }

    impl GlobalHotkeyManager {
        pub fn start(initial_hotkey: &str, cmd_tx: Sender<DesktopCommand>) -> Self {
            let inner = WinHotkeyManager::start(initial_hotkey, move |event| {
                let cmd = match event {
                    WinHotkeyEvent::ToggleRecording => DesktopCommand::ToggleRecording,
                    WinHotkeyEvent::StopAndRecognize => DesktopCommand::StopAndRecognize,
                    WinHotkeyEvent::CancelRecording => DesktopCommand::CancelRecording,
                };
                let _ = cmd_tx.send(cmd);
            });
            Self { inner }
        }

        pub fn update_hotkey(&mut self, hotkey: &str) -> Result<(), String> {
            self.inner.update_hotkey(hotkey)
        }

        pub fn set_recording_hotkeys_active(&mut self, active: bool) {
            self.inner.set_recording_hotkeys_active(active);
        }
    }

    pub fn emergency_unbind_recording_hotkeys() {
        ohv_win_io::emergency_unbind_recording_hotkeys();
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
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

        pub fn set_recording_hotkeys_active(&mut self, _active: bool) {}
    }

    pub fn emergency_unbind_recording_hotkeys() {}
}

pub use imp::{emergency_unbind_recording_hotkeys, GlobalHotkeyManager};

pub fn start_global_hotkey(
    initial_hotkey: &str,
    cmd_tx: Sender<DesktopCommand>,
) -> GlobalHotkeyManager {
    GlobalHotkeyManager::start(initial_hotkey, cmd_tx)
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::time::{Duration, Instant};

    use super::imp::{
        parse_hotkey_to_qt_key, HotkeyDebouncer, ACTION_CANCEL, ACTION_FINISH, ACTION_TOGGLE,
    };

    #[test]
    fn toggle_debounce_does_not_block_cancel_or_finish() {
        let mut d = HotkeyDebouncer::default();
        let t0 = Instant::now();
        assert!(d.should_accept(ACTION_TOGGLE, t0));
        // Repeated toggle within 140ms is dropped.
        assert!(!d.should_accept(ACTION_TOGGLE, t0 + Duration::from_millis(50)));
        // Immediate cancel or finish right after toggle MUST be accepted.
        assert!(d.should_accept(ACTION_CANCEL, t0 + Duration::from_millis(20)));
        assert!(d.should_accept(ACTION_FINISH, t0 + Duration::from_millis(30)));
        // Repeated cancel within 140ms is debounced.
        assert!(!d.should_accept(ACTION_CANCEL, t0 + Duration::from_millis(80)));
        // Toggle after 140ms is accepted again.
        assert!(d.should_accept(ACTION_TOGGLE, t0 + Duration::from_millis(150)));
    }

    #[test]
    fn parses_common_hotkeys() {
        assert_eq!(parse_hotkey_to_qt_key("Ctrl+Space"), Some(0x0400_0020));
        assert_eq!(parse_hotkey_to_qt_key("F8"), Some(0x0100_0037));
        assert_eq!(parse_hotkey_to_qt_key("Alt+Shift+V"), Some(0x0a00_0056));
        assert_eq!(parse_hotkey_to_qt_key("Ctrl+"), None);
    }
}
