//! Single-instance guard using a per-user Unix domain socket (Linux) so launching
//! OpenHinoVoice a second time brings the running window to front instead of spawning
//! duplicate background instances.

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

#[cfg(not(target_os = "linux"))]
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
