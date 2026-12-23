//! Native KDE Plasma / Freedesktop `StatusNotifierItem` + `com.canonical.dbusmenu`
//! system tray icon using pure-Rust `zbus` (no C `libdbus` dependency).

use std::sync::mpsc::Sender;

use ohv_ui_app::DesktopCommand;

#[cfg(target_os = "linux")]
mod imp {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::mpsc::{self, Sender};
    use std::sync::{Arc, Mutex};
    use std::thread;

    use ohv_ui_app::DesktopCommand;
    use zbus::blocking::connection::Builder;
    use zbus::interface;
    use zbus::zvariant::{ObjectPath, OwnedObjectPath, OwnedValue, Str, Value};

    const MENU_TOGGLE: i32 = 1;
    const MENU_SHOW: i32 = 2;
    const MENU_SEP: i32 = 3;
    const MENU_QUIT: i32 = 4;

    #[derive(Clone)]
    struct SharedTrayState {
        status_tooltip: Arc<Mutex<String>>,
        recording: Arc<Mutex<bool>>,
        menu_revision: Arc<AtomicU32>,
    }

    struct StatusNotifierItem {
        cmd_tx: Sender<DesktopCommand>,
        state: SharedTrayState,
    }

    #[interface(name = "org.kde.StatusNotifierItem")]
    impl StatusNotifierItem {
        #[zbus(property)]
        fn category(&self) -> &'static str {
            "ApplicationStatus"
        }

        #[zbus(property)]
        fn id(&self) -> &'static str {
            "openhinovoice"
        }

        #[zbus(property)]
        fn title(&self) -> &'static str {
            "OpenHinoVoice"
        }

        #[zbus(property)]
        fn status(&self) -> &'static str {
            "Active"
        }

        #[zbus(property)]
        fn window_id(&self) -> i32 {
            0
        }

        #[zbus(property)]
        fn icon_name(&self) -> &'static str {
            "openhinovoice"
        }

        #[zbus(property)]
        fn icon_theme_path(&self) -> String {
            dirs::data_local_dir()
                .map(|d| d.join("icons").to_string_lossy().to_string())
                .unwrap_or_default()
        }

        #[zbus(property)]
        fn item_is_menu(&self) -> bool {
            false
        }

        #[zbus(property)]
        fn menu(&self) -> OwnedObjectPath {
            ObjectPath::from_static_str_unchecked("/MenuBar").into()
        }

        #[zbus(property)]
        fn tool_tip(&self) -> (String, Vec<(i32, i32, Vec<u8>)>, String, String) {
            let desc = self
                .state
                .status_tooltip
                .lock()
                .map(|g| g.clone())
                .unwrap_or_else(|_| "待機中".to_string());
            (
                "openhinovoice".to_string(),
                Vec::new(),
                "OpenHinoVoice".to_string(),
                desc,
            )
        }

        fn activate(&self, _x: i32, _y: i32) {
            let _ = self.cmd_tx.send(DesktopCommand::ShowMainWindow);
        }

        fn secondary_activate(&self, _x: i32, _y: i32) {
            let _ = self.cmd_tx.send(DesktopCommand::ToggleRecording);
        }

        fn context_menu(&self, _x: i32, _y: i32) {
            let _ = self.cmd_tx.send(DesktopCommand::ShowMainWindow);
        }

        fn scroll(&self, _delta: i32, _orientation: &str) {}
    }

    struct TrayMenu {
        cmd_tx: Sender<DesktopCommand>,
        state: SharedTrayState,
    }

    type MenuProps = HashMap<String, OwnedValue>;
    type MenuItem = (i32, MenuProps, Vec<OwnedValue>);

    pub(super) fn prop_str(val: &str) -> OwnedValue {
        OwnedValue::from(Str::from(val.to_owned()))
    }

    pub(super) fn prop_bool(val: bool) -> OwnedValue {
        OwnedValue::from(val)
    }

    pub(super) fn make_item(id: i32, label: &str) -> Option<OwnedValue> {
        let mut props: MenuProps = HashMap::new();
        props.insert("label".to_string(), prop_str(label));
        props.insert("enabled".to_string(), prop_bool(true));
        props.insert("visible".to_string(), prop_bool(true));
        let tuple: (i32, MenuProps, Vec<OwnedValue>) = (id, props, Vec::new());
        Value::from(tuple).try_to_owned().ok()
    }

    pub(super) fn make_sep(id: i32) -> Option<OwnedValue> {
        let mut props: MenuProps = HashMap::new();
        props.insert("type".to_string(), prop_str("separator"));
        props.insert("visible".to_string(), prop_bool(true));
        let tuple: (i32, MenuProps, Vec<OwnedValue>) = (id, props, Vec::new());
        Value::from(tuple).try_to_owned().ok()
    }

    #[interface(name = "com.canonical.dbusmenu")]
    impl TrayMenu {
        #[zbus(property)]
        fn version(&self) -> u32 {
            3
        }

        #[zbus(property)]
        fn status(&self) -> &'static str {
            "normal"
        }

        fn get_layout(
            &self,
            _parent_id: i32,
            _recursion_depth: i32,
            _property_names: Vec<String>,
        ) -> (u32, MenuItem) {
            let is_rec = self.state.recording.lock().map(|g| *g).unwrap_or(false);
            let rev = self.state.menu_revision.load(Ordering::Relaxed);
            let toggle_label = if is_rec {
                "録音を確定して文字起こし"
            } else {
                "音声入力を開始"
            };
            let mut root_props: MenuProps = HashMap::new();
            root_props.insert("children-display".to_string(), prop_str("submenu"));
            let children: Vec<OwnedValue> = [
                make_item(MENU_TOGGLE, toggle_label),
                make_item(MENU_SHOW, "OpenHinoVoice を開く"),
                make_sep(MENU_SEP),
                make_item(MENU_QUIT, "終了"),
            ]
            .into_iter()
            .flatten()
            .collect();
            (rev, (0, root_props, children))
        }

        fn get_group_properties(
            &self,
            _ids: Vec<i32>,
            _property_names: Vec<String>,
        ) -> Vec<(i32, MenuProps)> {
            Vec::new()
        }

        fn event(&self, id: i32, event_id: &str, _data: Value<'_>, _timestamp: u32) {
            if event_id != "clicked" {
                return;
            }
            match id {
                MENU_TOGGLE => {
                    let _ = self.cmd_tx.send(DesktopCommand::ToggleRecording);
                }
                MENU_SHOW => {
                    let _ = self.cmd_tx.send(DesktopCommand::ShowMainWindow);
                }
                MENU_QUIT => {
                    let _ = self.cmd_tx.send(DesktopCommand::QuitApp);
                }
                _ => {}
            }
        }

        fn about_to_show(&self, _id: i32) -> bool {
            false
        }
    }

    pub struct TrayHandle {
        state: SharedTrayState,
        notify_tx: Option<Sender<u32>>,
        active: bool,
    }

    impl TrayHandle {
        pub fn start(cmd_tx: Sender<DesktopCommand>, initial_hotkey: &str) -> Self {
            let state = SharedTrayState {
                status_tooltip: Arc::new(Mutex::new(format!("待機中 · キー {initial_hotkey}"))),
                recording: Arc::new(Mutex::new(false)),
                menu_revision: Arc::new(AtomicU32::new(1)),
            };

            let (ready_tx, ready_rx) = mpsc::channel::<bool>();
            let (notify_tx, notify_rx) = mpsc::channel::<u32>();
            let state_bg = state.clone();

            let spawn_ok = thread::Builder::new()
                .name("ohv-tray".to_string())
                .spawn(move || {
                    let sni = StatusNotifierItem {
                        cmd_tx: cmd_tx.clone(),
                        state: state_bg.clone(),
                    };
                    let menu = TrayMenu {
                        cmd_tx,
                        state: state_bg,
                    };

                    let conn_res = Builder::session()
                        .and_then(|b| b.serve_at("/StatusNotifierItem", sni))
                        .and_then(|b| b.serve_at("/MenuBar", menu))
                        .and_then(|b| b.build());

                    let Ok(conn) = conn_res else {
                        let _ = ready_tx.send(false);
                        return;
                    };

                    let unique_name = conn
                        .unique_name()
                        .map(|n| n.as_str().to_string())
                        .unwrap_or_default();

                    let registered = conn
                        .call_method(
                            Some("org.kde.StatusNotifierWatcher"),
                            "/StatusNotifierWatcher",
                            Some("org.kde.StatusNotifierWatcher"),
                            "RegisterStatusNotifierItem",
                            &(unique_name.as_str(),),
                        )
                        .is_ok();

                    let _ = ready_tx.send(registered);
                    if !registered {
                        return;
                    }

                    // Keep the D-Bus connection alive and emit change signals on status updates.
                    for rev in notify_rx {
                        let _ = conn.emit_signal(
                            None::<&str>,
                            "/StatusNotifierItem",
                            "org.kde.StatusNotifierItem",
                            "NewToolTip",
                            &(),
                        );
                        let _ = conn.emit_signal(
                            None::<&str>,
                            "/StatusNotifierItem",
                            "org.kde.StatusNotifierItem",
                            "NewStatus",
                            &("Active",),
                        );
                        let _ = conn.emit_signal(
                            None::<&str>,
                            "/MenuBar",
                            "com.canonical.dbusmenu",
                            "LayoutUpdated",
                            &(rev, 0i32),
                        );
                    }
                })
                .is_ok();

            let active = spawn_ok
                && ready_rx
                    .recv_timeout(std::time::Duration::from_secs(2))
                    .unwrap_or(false);
            if active {
                eprintln!("[ohv-tray] StatusNotifierItem registered");
            }
            Self {
                state,
                notify_tx: if active { Some(notify_tx) } else { None },
                active,
            }
        }

        pub fn is_active(&self) -> bool {
            self.active
        }

        pub fn set_status(&self, tooltip: &str, is_recording: bool) {
            if let Ok(mut g) = self.state.status_tooltip.lock() {
                *g = tooltip.to_string();
            }
            if let Ok(mut g) = self.state.recording.lock() {
                *g = is_recording;
            }
            let rev = self.state.menu_revision.fetch_add(1, Ordering::Relaxed) + 1;
            if let Some(ref tx) = self.notify_tx {
                let _ = tx.send(rev);
            }
        }
    }
}

#[cfg(target_os = "windows")]
mod imp {
    use std::sync::mpsc::Sender;

    use ohv_ui_app::DesktopCommand;
    use ohv_win_io::{WinTrayEvent, WinTrayHandle};

    pub struct TrayHandle {
        inner: WinTrayHandle,
    }

    impl TrayHandle {
        pub fn start(cmd_tx: Sender<DesktopCommand>, initial_hotkey: &str) -> Self {
            let inner = WinTrayHandle::start(
                move |event| {
                    let cmd = match event {
                        WinTrayEvent::ToggleRecording => DesktopCommand::ToggleRecording,
                        WinTrayEvent::ShowMainWindow => DesktopCommand::ShowMainWindow,
                        WinTrayEvent::QuitApp => DesktopCommand::QuitApp,
                    };
                    let _ = cmd_tx.send(cmd);
                },
                initial_hotkey,
            );
            if inner.is_active() {
                eprintln!("[ohv-tray] Windows Shell_NotifyIconW registered");
            }
            Self { inner }
        }

        pub fn is_active(&self) -> bool {
            self.inner.is_active()
        }

        pub fn set_status(&self, tooltip: &str, is_recording: bool) {
            self.inner.set_status(tooltip, is_recording);
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
mod imp {
    use ohv_ui_app::DesktopCommand;
    use std::sync::mpsc::Sender;

    pub struct TrayHandle;

    impl TrayHandle {
        pub fn start(_cmd_tx: Sender<DesktopCommand>, _initial_hotkey: &str) -> Self {
            Self
        }

        pub fn is_active(&self) -> bool {
            false
        }

        pub fn set_status(&self, _tooltip: &str, _is_recording: bool) {}
    }
}

pub use imp::TrayHandle;

pub fn start_tray(cmd_tx: Sender<DesktopCommand>, initial_hotkey: &str) -> TrayHandle {
    TrayHandle::start(cmd_tx, initial_hotkey)
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::imp::{make_item, make_sep, prop_bool, prop_str};

    #[test]
    fn dbusmenu_helpers_construct_values_without_panicking() {
        let _s = prop_str("音声入力を開始");
        let _b = prop_bool(true);
        assert!(make_item(1, "テスト").is_some());
        assert!(make_sep(3).is_some());
    }
}
