//! Native Linux Wayland auto-paste (`Ctrl+V`) via `org.freedesktop.portal.RemoteDesktop` v2.
//!
//! Works out-of-the-box on KDE Plasma 6 and GNOME Wayland without requiring root,
//! `uinput`, `ydotool`, or `wtype`. Uses `persist_mode = 2` and persists the portal
//! `restore_token` in `~/.config/openhinovoice/portal_restore_token` so after a
//! single system approval, future sessions restore silently with zero popups.

#[cfg(target_os = "linux")]
mod imp {
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::mpsc::{self, Sender};
    use std::sync::OnceLock;
    use std::thread;
    use std::time::Duration;

    use zbus::blocking::{Connection, MessageIterator};
    use zbus::zvariant::{ObjectPath, OwnedObjectPath, OwnedValue, Value};
    use zbus::MatchRule;

    const PORTAL_DEST: &str = "org.freedesktop.portal.Desktop";
    const PORTAL_PATH: &str = "/org/freedesktop/portal/desktop";
    const PORTAL_IFACE: &str = "org.freedesktop.portal.RemoteDesktop";

    // Linux input-event-codes.h keycodes (evdev)
    const KEY_LEFTCTRL: i32 = 29;
    const KEY_V: i32 = 47;

    static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

    enum PasteMsg {
        PasteCtrlV(Sender<Result<(), String>>),
    }

    struct PortalClient {
        conn: Connection,
        session_handle: Option<OwnedObjectPath>,
    }

    fn token_path() -> PathBuf {
        dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("openhinovoice")
            .join("portal_restore_token")
    }

    fn load_restore_token() -> Option<String> {
        std::fs::read_to_string(token_path())
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }

    fn save_restore_token(token: &str) {
        let path = token_path();
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if std::fs::write(&path, token).is_ok() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
            }
        }
    }

    impl PortalClient {
        fn new() -> Result<Self, String> {
            let conn = Connection::session().map_err(|e| format!("D-Bus 接続失敗: {e}"))?;
            Ok(Self {
                conn,
                session_handle: None,
            })
        }

        fn next_token(&self, prefix: &str) -> String {
            let n = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
            format!("ohv_{prefix}_{}_{}", std::process::id(), n)
        }

        fn expected_request_path(&self, token: &str) -> String {
            let unique = self
                .conn
                .unique_name()
                .map(|n| n.as_str().trim_start_matches(':').replace('.', "_"))
                .unwrap_or_else(|| "0".to_string());
            format!("/org/freedesktop/portal/desktop/request/{unique}/{token}")
        }

        fn call_portal_request(
            &self,
            method: &str,
            handle_token: &str,
            call_fn: impl FnOnce(&Connection) -> zbus::Result<OwnedObjectPath>,
        ) -> Result<HashMap<String, OwnedValue>, String> {
            let req_path_str = self.expected_request_path(handle_token);
            let req_path = ObjectPath::try_from(req_path_str.as_str())
                .map_err(|e| format!("不正なリクエストパス: {e}"))?;

            let rule = MatchRule::builder()
                .msg_type(zbus::message::Type::Signal)
                .sender(PORTAL_DEST)
                .map_err(|e| e.to_string())?
                .interface("org.freedesktop.portal.Request")
                .map_err(|e| e.to_string())?
                .member("Response")
                .map_err(|e| e.to_string())?
                .path(req_path)
                .map_err(|e| e.to_string())?
                .build();

            let mut iter = MessageIterator::for_match_rule(rule, &self.conn, Some(4))
                .map_err(|e| format!("ポータル応答待機エラー: {e}"))?;

            let _actual_path = call_fn(&self.conn)
                .map_err(|e| format!("RemoteDesktop.{method} 失敗: {e}"))?;

            for msg_res in &mut iter {
                let msg = msg_res.map_err(|e| format!("D-Bus 受信エラー: {e}"))?;
                let (code, results): (u32, HashMap<String, OwnedValue>) = msg
                    .body()
                    .deserialize()
                    .map_err(|e| format!("ポータル応答解析エラー: {e}"))?;
                if code == 0 {
                    return Ok(results);
                } else {
                    return Err(format!("ポータル権限が拒否されました (code={code})"));
                }
            }

            Err(format!("RemoteDesktop.{method} の応答が得られませんでした"))
        }

        fn ensure_session(&mut self) -> Result<OwnedObjectPath, String> {
            if let Some(ref handle) = self.session_handle {
                return Ok(handle.clone());
            }

            // 1. CreateSession
            let create_tok = self.next_token("create");
            let session_tok = self.next_token("sess");
            let mut create_opts: HashMap<&str, Value<'_>> = HashMap::new();
            create_opts.insert("handle_token", Value::from(create_tok.as_str()));
            create_opts.insert("session_handle_token", Value::from(session_tok.as_str()));

            let res = self.call_portal_request("CreateSession", &create_tok, |conn| {
                let reply = conn.call_method(
                    Some(PORTAL_DEST),
                    PORTAL_PATH,
                    Some(PORTAL_IFACE),
                    "CreateSession",
                    &(create_opts,),
                )?;
                reply.body().deserialize()
            })?;

            let sess_str: String = res
                .get("session_handle")
                .and_then(|v| v.downcast_ref::<String>().ok())
                .ok_or_else(|| "session_handle が取得できませんでした".to_string())?;
            let sess_path: OwnedObjectPath = ObjectPath::try_from(sess_str.as_str())
                .map_err(|e| format!("不正な session_handle: {e}"))?
                .into();

            // 2. SelectDevices (Keyboard only, persist_mode = 2)
            let sel_tok = self.next_token("select");
            let saved_token = load_restore_token();
            let mut sel_opts: HashMap<&str, Value<'_>> = HashMap::new();
            sel_opts.insert("handle_token", Value::from(sel_tok.as_str()));
            sel_opts.insert("types", Value::from(1u32)); // 1 = KEYBOARD
            sel_opts.insert("persist_mode", Value::from(2u32)); // 2 = persist until revoked
            if let Some(ref rt) = saved_token {
                sel_opts.insert("restore_token", Value::from(rt.as_str()));
            }

            self.call_portal_request("SelectDevices", &sel_tok, |conn| {
                let reply = conn.call_method(
                    Some(PORTAL_DEST),
                    PORTAL_PATH,
                    Some(PORTAL_IFACE),
                    "SelectDevices",
                    &(sess_path.as_ref(), sel_opts),
                )?;
                reply.body().deserialize()
            })?;

            // 3. Start
            let start_tok = self.next_token("start");
            let mut start_opts: HashMap<&str, Value<'_>> = HashMap::new();
            start_opts.insert("handle_token", Value::from(start_tok.as_str()));

            let start_res = self.call_portal_request("Start", &start_tok, |conn| {
                let reply = conn.call_method(
                    Some(PORTAL_DEST),
                    PORTAL_PATH,
                    Some(PORTAL_IFACE),
                    "Start",
                    &(sess_path.as_ref(), "", start_opts),
                )?;
                reply.body().deserialize()
            })?;

            if let Some(Ok(new_token)) = start_res
                .get("restore_token")
                .map(|v| v.downcast_ref::<String>())
            {
                if !new_token.is_empty() {
                    save_restore_token(&new_token);
                }
            }

            self.session_handle = Some(sess_path.clone());
            eprintln!("[ohv-paste] RemoteDesktop portal keyboard session ready");
            Ok(sess_path)
        }

        fn send_key(&self, sess: &OwnedObjectPath, keycode: i32, state: u32) -> Result<(), String> {
            let empty: HashMap<&str, Value<'_>> = HashMap::new();
            self.conn
                .call_method(
                    Some(PORTAL_DEST),
                    PORTAL_PATH,
                    Some(PORTAL_IFACE),
                    "NotifyKeyboardKeycode",
                    &(sess.as_ref(), empty, keycode, state),
                )
                .map(|_| ())
                .map_err(|e| format!("キー送出失敗: {e}"))
        }

        fn paste_ctrl_v(&mut self) -> Result<(), String> {
            let sess = self.ensure_session()?;
            let res = (|| {
                self.send_key(&sess, KEY_LEFTCTRL, 1)?;
                thread::sleep(Duration::from_millis(16));
                self.send_key(&sess, KEY_V, 1)?;
                thread::sleep(Duration::from_millis(24));
                self.send_key(&sess, KEY_V, 0)?;
                thread::sleep(Duration::from_millis(16));
                self.send_key(&sess, KEY_LEFTCTRL, 0)?;
                Ok(())
            })();
            if res.is_err() {
                // Drop stale session so next call cleanly reconnects.
                self.session_handle = None;
            }
            res
        }
    }

    fn worker_tx() -> &'static Sender<PasteMsg> {
        static TX: OnceLock<Sender<PasteMsg>> = OnceLock::new();
        TX.get_or_init(|| {
            let (tx, rx) = mpsc::channel::<PasteMsg>();
            thread::Builder::new()
                .name("ohv-wayland-paste".to_string())
                .spawn(move || {
                    let mut client: Option<PortalClient> = None;
                    for msg in rx {
                        match msg {
                            PasteMsg::PasteCtrlV(reply_tx) => {
                                if client.is_none() {
                                    match PortalClient::new() {
                                        Ok(c) => client = Some(c),
                                        Err(e) => {
                                            let _ = reply_tx.send(Err(e));
                                            continue;
                                        }
                                    }
                                }
                                let res = client.as_mut().unwrap().paste_ctrl_v();
                                let _ = reply_tx.send(res);
                            }
                        }
                    }
                })
                .ok();
            tx
        })
    }

    /// Sends `Ctrl+V` to the currently focused Wayland window via XDG RemoteDesktop Portal.
    pub fn paste_ctrl_v() -> Result<(), String> {
        let (reply_tx, reply_rx) = mpsc::channel();
        worker_tx()
            .send(PasteMsg::PasteCtrlV(reply_tx))
            .map_err(|_| "自動貼付ワーカーに接続できません".to_string())?;
        reply_rx
            .recv_timeout(Duration::from_secs(30))
            .map_err(|_| "自動貼付がタイムアウトしました".to_string())?
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    pub fn paste_ctrl_v() -> Result<(), String> {
        Err("not supported on this platform".to_string())
    }
}

pub use imp::paste_ctrl_v;
