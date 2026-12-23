//! Native Linux Wayland auto-paste (`Ctrl+V`) via `org.freedesktop.portal.RemoteDesktop` v2.
//!
//! Works out-of-the-box on KDE Plasma 6 and GNOME Wayland without requiring root,
//! `uinput`, `ydotool`, or `wtype`. Uses `persist_mode = 2` and persists the portal
//! `restore_token` in `~/.config/openhinovoice/portal_restore_token` so after a
//! single system approval, future sessions restore silently with zero popups.

#[cfg(target_os = "linux")]
mod imp {
    use std::collections::HashMap;
    use std::io::Write;
    use std::path::{Path, PathBuf};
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

    /// Bounded timeout for a single XDG Portal Request `Response` signal.
    const PORTAL_RESPONSE_TIMEOUT: Duration = Duration::from_secs(15);

    // Linux input-event-codes.h keycodes (evdev)
    const KEY_LEFTCTRL: i32 = 29;
    const KEY_V: i32 = 47;

    static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

    enum PasteMsg {
        PasteCtrlV(Sender<Result<(), String>>),
    }

    #[derive(Debug)]
    enum PortalRequestError {
        Rejected(u32),
        TimedOut(String),
        Other(String),
    }

    impl PortalRequestError {
        fn into_message(self) -> String {
            match self {
                Self::Rejected(code) => format!("ポータル権限が拒否されました (code={code})"),
                Self::TimedOut(msg) | Self::Other(msg) => msg,
            }
        }

        fn is_timeout(&self) -> bool {
            matches!(self, Self::TimedOut(_))
        }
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

    pub(super) fn write_restricted_file(path: &Path, content: &[u8]) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let seq = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("portal_token");
        let tmp = path.with_file_name(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));

        let write_res = (|| -> std::io::Result<()> {
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create(true).truncate(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut file = opts.open(&tmp)?;
            file.write_all(content)?;
            file.flush()?;
            Ok(())
        })();

        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&tmp);
            return Err(e.to_string());
        }
        if let Err(e) = std::fs::rename(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e.to_string());
        }
        Ok(())
    }

    fn save_restore_token(token: &str) {
        let path = token_path();
        if let Err(err) = write_restricted_file(&path, token.as_bytes()) {
            eprintln!("[ohv-paste] failed to save restore_token: {err}");
        }
    }

    fn delete_restore_token() {
        let path = token_path();
        match std::fs::remove_file(&path) {
            Ok(()) => eprintln!("[ohv-paste] removed revoked portal restore_token"),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => eprintln!("[ohv-paste] failed to remove restore_token: {e}"),
        }
    }

    pub(super) fn response_path_matches(msg_path: Option<&str>, expected_path: &str) -> bool {
        msg_path == Some(expected_path)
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

        fn call_portal_request(
            &self,
            method: &str,
            call_fn: impl FnOnce(&Connection) -> zbus::Result<OwnedObjectPath>,
        ) -> Result<HashMap<String, OwnedValue>, PortalRequestError> {
            // Subscribe to all Portal Request Response signals before issuing the method call
            // so we never miss the signal even if the portal returns a request path that differs
            // from the predicted handle_token path.
            let rule = MatchRule::builder()
                .msg_type(zbus::message::Type::Signal)
                .sender(PORTAL_DEST)
                .map_err(|e| PortalRequestError::Other(e.to_string()))?
                .interface("org.freedesktop.portal.Request")
                .map_err(|e| PortalRequestError::Other(e.to_string()))?
                .member("Response")
                .map_err(|e| PortalRequestError::Other(e.to_string()))?
                .build();

            let iter = MessageIterator::for_match_rule(rule, &self.conn, Some(16))
                .map_err(|e| PortalRequestError::Other(format!("ポータル応答待機エラー: {e}")))?;

            let actual_path = call_fn(&self.conn).map_err(|e| {
                PortalRequestError::Other(format!("RemoteDesktop.{method} 失敗: {e}"))
            })?;
            let expected_path = actual_path.as_str().to_string();

            let (resp_tx, resp_rx) =
                mpsc::channel::<Result<(u32, HashMap<String, OwnedValue>), String>>();
            let _ = thread::Builder::new()
                .name("ohv-portal-wait".to_string())
                .spawn(move || {
                    for msg_res in iter {
                        let msg = match msg_res {
                            Ok(m) => m,
                            Err(e) => {
                                let _ = resp_tx.send(Err(format!("D-Bus 受信エラー: {e}")));
                                return;
                            }
                        };
                        let header = msg.header();
                        let path_opt = header.path();
                        let msg_path = path_opt.as_ref().map(|p| p.as_str());
                        if !response_path_matches(msg_path, &expected_path) {
                            continue;
                        }
                        match msg
                            .body()
                            .deserialize::<(u32, HashMap<String, OwnedValue>)>()
                        {
                            Ok(parsed) => {
                                let _ = resp_tx.send(Ok(parsed));
                                return;
                            }
                            Err(e) => {
                                let _ = resp_tx.send(Err(format!("ポータル応答解析エラー: {e}")));
                                return;
                            }
                        }
                    }
                    let _ = resp_tx.send(Err("ポータル応答ストリームが終了しました".to_string()));
                });

            match resp_rx.recv_timeout(PORTAL_RESPONSE_TIMEOUT) {
                Ok(Ok((0, results))) => Ok(results),
                Ok(Ok((code, _))) => Err(PortalRequestError::Rejected(code)),
                Ok(Err(e)) => Err(PortalRequestError::Other(e)),
                Err(_) => Err(PortalRequestError::TimedOut(format!(
                    "RemoteDesktop.{method} がタイムアウトしました ({}秒)",
                    PORTAL_RESPONSE_TIMEOUT.as_secs()
                ))),
            }
        }

        fn ensure_session(&mut self) -> Result<OwnedObjectPath, PortalRequestError> {
            if let Some(ref handle) = self.session_handle {
                return Ok(handle.clone());
            }

            // 1. CreateSession
            let create_tok = self.next_token("create");
            let session_tok = self.next_token("sess");
            let mut create_opts: HashMap<&str, Value<'_>> = HashMap::new();
            create_opts.insert("handle_token", Value::from(create_tok.as_str()));
            create_opts.insert("session_handle_token", Value::from(session_tok.as_str()));

            let res = self.call_portal_request("CreateSession", |conn| {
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
                .ok_or_else(|| {
                    PortalRequestError::Other("session_handle が取得できませんでした".to_string())
                })?;
            let sess_path: OwnedObjectPath = ObjectPath::try_from(sess_str.as_str())
                .map_err(|e| PortalRequestError::Other(format!("不正な session_handle: {e}")))?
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

            if let Err(err) = self.call_portal_request("SelectDevices", |conn| {
                let reply = conn.call_method(
                    Some(PORTAL_DEST),
                    PORTAL_PATH,
                    Some(PORTAL_IFACE),
                    "SelectDevices",
                    &(sess_path.as_ref(), sel_opts),
                )?;
                reply.body().deserialize()
            }) {
                if matches!(err, PortalRequestError::Rejected(_)) && saved_token.is_some() {
                    delete_restore_token();
                }
                return Err(err);
            }

            // 3. Start
            let start_tok = self.next_token("start");
            let mut start_opts: HashMap<&str, Value<'_>> = HashMap::new();
            start_opts.insert("handle_token", Value::from(start_tok.as_str()));

            let start_res = match self.call_portal_request("Start", |conn| {
                let reply = conn.call_method(
                    Some(PORTAL_DEST),
                    PORTAL_PATH,
                    Some(PORTAL_IFACE),
                    "Start",
                    &(sess_path.as_ref(), "", start_opts),
                )?;
                reply.body().deserialize()
            }) {
                Ok(r) => r,
                Err(err) => {
                    if matches!(err, PortalRequestError::Rejected(_)) {
                        delete_restore_token();
                    }
                    return Err(err);
                }
            };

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

        /// Injects `Ctrl+V` and returns `(result, timed_out)`.
        /// Guarantees `KEY_V` and `KEY_LEFTCTRL` release on any intermediate failure.
        fn paste_ctrl_v(&mut self) -> (Result<(), String>, bool) {
            let sess = match self.ensure_session() {
                Ok(s) => s,
                Err(err) => {
                    let timed_out = err.is_timeout();
                    self.session_handle = None;
                    return (Err(err.into_message()), timed_out);
                }
            };

            let mut ctrl_down = false;
            let mut v_down = false;
            let res = (|| -> Result<(), String> {
                self.send_key(&sess, KEY_LEFTCTRL, 1)?;
                ctrl_down = true;
                thread::sleep(Duration::from_millis(16));
                self.send_key(&sess, KEY_V, 1)?;
                v_down = true;
                thread::sleep(Duration::from_millis(24));
                self.send_key(&sess, KEY_V, 0)?;
                v_down = false;
                thread::sleep(Duration::from_millis(16));
                self.send_key(&sess, KEY_LEFTCTRL, 0)?;
                ctrl_down = false;
                Ok(())
            })();

            // Always release held keys so a mid-sequence failure never leaves Ctrl stuck.
            if v_down {
                if let Err(err) = self.send_key(&sess, KEY_V, 0) {
                    eprintln!("[ohv-paste] cleanup KEY_V release failed: {err}");
                }
            }
            if ctrl_down {
                if let Err(err) = self.send_key(&sess, KEY_LEFTCTRL, 0) {
                    eprintln!("[ohv-paste] cleanup KEY_LEFTCTRL release failed: {err}");
                }
            }

            if res.is_err() {
                // Drop stale session so next call cleanly reconnects.
                self.session_handle = None;
            }
            (res, false)
        }
    }

    fn worker_tx() -> &'static Sender<PasteMsg> {
        static TX: OnceLock<Sender<PasteMsg>> = OnceLock::new();
        TX.get_or_init(|| {
            let (tx, rx) = mpsc::channel::<PasteMsg>();
            let _ = thread::Builder::new()
                .name("ohv-wayland-paste".to_string())
                .spawn(move || {
                    let mut client: Option<PortalClient> = None;
                    for msg in rx {
                        match msg {
                            PasteMsg::PasteCtrlV(reply_tx) => {
                                let c = match client.as_mut() {
                                    Some(existing) => existing,
                                    None => match PortalClient::new() {
                                        Ok(new_client) => client.insert(new_client),
                                        Err(e) => {
                                            let _ = reply_tx.send(Err(e));
                                            continue;
                                        }
                                    },
                                };
                                let (res, timed_out) = c.paste_ctrl_v();
                                if timed_out {
                                    // Drop the D-Bus connection so any stuck Response watcher exits.
                                    client = None;
                                }
                                let _ = reply_tx.send(res);
                            }
                        }
                    }
                });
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
            .recv_timeout(Duration::from_secs(20))
            .map_err(|_| "自動貼付がタイムアウトしました".to_string())?
    }
}

#[cfg(target_os = "windows")]
mod imp {
    /// Sends `Ctrl+V` to the currently focused Windows window via `ohv-win-io`.
    pub fn paste_ctrl_v() -> Result<(), String> {
        ohv_win_io::send_ctrl_v()
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
mod imp {
    pub fn paste_ctrl_v() -> Result<(), String> {
        Err("not supported on this platform".to_string())
    }
}

pub use imp::paste_ctrl_v;

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::imp::{response_path_matches, write_restricted_file};
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn response_path_matching_requires_exact_object_path() {
        let expected = "/org/freedesktop/portal/desktop/request/1_42/ohv_start_1_2";
        assert!(response_path_matches(Some(expected), expected));
        assert!(!response_path_matches(
            Some("/org/freedesktop/portal/desktop/request/1_42/other"),
            expected
        ));
        assert!(!response_path_matches(None, expected));
    }

    #[test]
    fn write_restricted_file_sets_0600_mode() {
        let dir =
            std::env::temp_dir().join(format!("ohv_wayland_paste_test_{}", std::process::id()));
        let path = dir.join("portal_restore_token");
        write_restricted_file(&path, b"secret-token-123").expect("write token");
        let meta = std::fs::metadata(&path).expect("metadata");
        assert_eq!(meta.permissions().mode() & 0o777, 0o600);
        assert_eq!(
            std::fs::read_to_string(&path).expect("read"),
            "secret-token-123"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
