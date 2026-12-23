//! Single-instance guard using a per-user Unix domain socket (Linux) or authenticated
//! loopback TCP endpoint (Windows) so launching OpenHinoVoice a second time brings the
//! running window to front instead of spawning duplicate background instances.

use std::sync::mpsc::Sender;

use ohv_ui_app::DesktopCommand;

#[cfg(target_os = "linux")]
mod imp {
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::PathBuf;
    use std::sync::mpsc::Sender;
    use std::thread;
    use std::time::Duration;

    use ohv_ui_app::DesktopCommand;

    pub fn socket_path() -> PathBuf {
        let dir = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .filter(|p| p.is_dir())
            .unwrap_or_else(std::env::temp_dir);
        dir.join("openhinovoice-v1.sock")
    }

    /// Returns `true` if another instance is already running (and was asked to show its window).
    pub fn notify_existing_instance() -> bool {
        let path = socket_path();
        if let Ok(mut stream) = UnixStream::connect(&path) {
            let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
            let _ = stream.write_all(b"SHOW\n");
            let _ = stream.flush();
            return true;
        }
        false
    }

    pub struct SingleInstanceGuard {
        path: PathBuf,
    }

    impl SingleInstanceGuard {
        pub fn bind(cmd_tx: Sender<DesktopCommand>) -> Option<Self> {
            let path = socket_path();
            let _ = std::fs::remove_file(&path);
            let listener = UnixListener::bind(&path).ok()?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
            }
            thread::Builder::new()
                .name("ohv-single-instance".to_string())
                .spawn(move || {
                    for stream in listener.incoming().flatten() {
                        let reader = BufReader::new(stream);
                        for line in reader.lines().map_while(Result::ok) {
                            match line.trim() {
                                "SHOW" => {
                                    let _ = cmd_tx.send(DesktopCommand::ShowMainWindow);
                                }
                                "TOGGLE" => {
                                    let _ = cmd_tx.send(DesktopCommand::ToggleRecording);
                                }
                                "QUIT" => {
                                    let _ = cmd_tx.send(DesktopCommand::QuitApp);
                                }
                                _ => {}
                            }
                        }
                    }
                })
                .ok();
            Some(Self { path })
        }
    }

    impl Drop for SingleInstanceGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

#[cfg(any(target_os = "windows", test))]
mod ipc_proto {
    pub fn format_endpoint_file(port: u16, token: &str) -> String {
        format!("{port}\n{token}\n")
    }

    pub fn parse_endpoint_file(raw: &str) -> Option<(u16, String)> {
        let mut lines = raw.lines();
        let port = lines.next()?.trim().parse::<u16>().ok()?;
        if port == 0 {
            return None;
        }
        let token = lines.next()?.trim();
        if token.is_empty() {
            return None;
        }
        Some((port, token.to_string()))
    }

    pub fn format_command(token: &str, cmd: &str) -> String {
        format!("OHV1:{token}:{cmd}\n")
    }

    pub fn parse_command<'a>(line: &'a str, expected_token: &str) -> Option<&'a str> {
        let rest = line.trim().strip_prefix("OHV1:")?;
        let (token, cmd) = rest.split_once(':')?;
        if token != expected_token || cmd.is_empty() {
            return None;
        }
        Some(cmd)
    }
}

#[cfg(target_os = "windows")]
mod imp {
    use std::io::{BufRead, BufReader, Write};
    use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
    use std::path::PathBuf;
    use std::sync::mpsc::Sender;
    use std::thread;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use ohv_ui_app::DesktopCommand;

    use super::ipc_proto::{
        format_command, format_endpoint_file, parse_command, parse_endpoint_file,
    };

    fn endpoint_path() -> PathBuf {
        let base = dirs::data_local_dir().unwrap_or_else(std::env::temp_dir);
        base.join("openhinovoice").join("instance-v1.port")
    }

    fn generate_token() -> String {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        format!("{}-{nanos:x}", std::process::id())
    }

    /// Returns `true` if another instance is already running (and was asked to show its window).
    pub fn notify_existing_instance() -> bool {
        let Ok(raw) = std::fs::read_to_string(endpoint_path()) else {
            return false;
        };
        let Some((port, token)) = parse_endpoint_file(&raw) else {
            return false;
        };
        let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
        let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(300)) else {
            return false;
        };
        let _ = stream.set_write_timeout(Some(Duration::from_millis(300)));
        let _ = stream.set_read_timeout(Some(Duration::from_millis(300)));
        let msg = format_command(&token, "SHOW");
        if stream.write_all(msg.as_bytes()).is_err() {
            return false;
        }
        let _ = stream.flush();
        let mut ack = String::new();
        let mut reader = BufReader::new(stream);
        reader.read_line(&mut ack).is_ok() && ack.trim() == "OK"
    }

    pub struct SingleInstanceGuard {
        path: PathBuf,
        expected_content: String,
    }

    impl SingleInstanceGuard {
        pub fn bind(cmd_tx: Sender<DesktopCommand>) -> Option<Self> {
            let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).ok()?;
            let port = listener.local_addr().ok()?.port();
            let token = generate_token();
            let content = format_endpoint_file(port, &token);
            let path = endpoint_path();
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            std::fs::write(&path, &content).ok()?;

            thread::Builder::new()
                .name("ohv-single-instance".to_string())
                .spawn(move || {
                    for stream in listener.incoming().flatten() {
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(1)));
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
                        let Ok(mut writer) = stream.try_clone() else {
                            continue;
                        };
                        let reader = BufReader::new(stream);
                        for line in reader.lines().map_while(Result::ok) {
                            let Some(cmd) = parse_command(&line, &token) else {
                                continue;
                            };
                            match cmd {
                                "SHOW" => {
                                    let _ = cmd_tx.send(DesktopCommand::ShowMainWindow);
                                    let _ = writer.write_all(b"OK\n");
                                }
                                "TOGGLE" => {
                                    let _ = cmd_tx.send(DesktopCommand::ToggleRecording);
                                    let _ = writer.write_all(b"OK\n");
                                }
                                "QUIT" => {
                                    let _ = cmd_tx.send(DesktopCommand::QuitApp);
                                    let _ = writer.write_all(b"OK\n");
                                }
                                _ => {}
                            }
                            let _ = writer.flush();
                        }
                    }
                })
                .ok();

            Some(Self {
                path,
                expected_content: content,
            })
        }
    }

    impl Drop for SingleInstanceGuard {
        fn drop(&mut self) {
            if let Ok(current) = std::fs::read_to_string(&self.path) {
                if current == self.expected_content {
                    let _ = std::fs::remove_file(&self.path);
                }
            }
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
mod imp {
    use ohv_ui_app::DesktopCommand;
    use std::sync::mpsc::Sender;

    pub fn notify_existing_instance() -> bool {
        false
    }

    pub struct SingleInstanceGuard;

    impl SingleInstanceGuard {
        pub fn bind(_cmd_tx: Sender<DesktopCommand>) -> Option<Self> {
            Some(Self)
        }
    }
}

pub use imp::{notify_existing_instance, SingleInstanceGuard};

pub fn start_single_instance(cmd_tx: Sender<DesktopCommand>) -> Option<SingleInstanceGuard> {
    SingleInstanceGuard::bind(cmd_tx)
}

#[cfg(test)]
mod tests {
    use super::ipc_proto::*;

    #[test]
    fn endpoint_file_roundtrip_and_rejects_invalid() {
        let encoded = format_endpoint_file(49152, "1234-abcd");
        assert_eq!(
            parse_endpoint_file(&encoded),
            Some((49152, "1234-abcd".to_string()))
        );
        assert_eq!(parse_endpoint_file("0\ntok\n"), None);
        assert_eq!(parse_endpoint_file("49152\n\n"), None);
        assert_eq!(parse_endpoint_file("not-a-port\ntok\n"), None);
    }

    #[test]
    fn command_line_authenticates_token() {
        let line = format_command("secret-tok", "SHOW");
        assert_eq!(parse_command(&line, "secret-tok"), Some("SHOW"));
        assert_eq!(parse_command(&line, "wrong-tok"), None);
        assert_eq!(parse_command("SHOW\n", "secret-tok"), None);
    }
}
