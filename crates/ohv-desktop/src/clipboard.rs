//! Cross-platform clipboard copy and auto-paste delivery.

use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, Default)]
pub struct DeliveryOutcome {
    pub latency_ms: f32,
    pub copied: bool,
    pub pasted: bool,
}

#[cfg(target_os = "linux")]
pub fn copy_to_clipboard(text: &str) -> Result<(), String> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let mut last_err = String::new();

    // 1. Wayland standard wl-copy (if installed)
    match Command::new("wl-copy")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(mut child) => {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
            }
            if let Ok(status) = child.wait() {
                if status.success() {
                    return Ok(());
                }
            }
        }
        Err(e) => last_err = format!("wl-copy: {e}"),
    }

    // 2. KDE Plasma native Klipper D-Bus (qdbus6 / qdbus)
    for bin in ["qdbus6", "qdbus"] {
        match Command::new(bin)
            .args(["org.kde.klipper", "/klipper", "setClipboardContents", text])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
        {
            Ok(status) if status.success() => return Ok(()),
            Ok(status) => last_err = format!("{bin} klipper exit={status}"),
            Err(e) => last_err = format!("{bin}: {e}"),
        }
    }

    // 3. X11 / XWayland fallbacks
    let x_candidates: &[(&str, &[&str])] = &[
        ("xclip", &["-selection", "clipboard"]),
        ("xsel", &["--clipboard", "--input"]),
    ];
    for (bin, args) in x_candidates {
        match Command::new(bin)
            .args(*args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(mut child) => {
                if let Some(mut stdin) = child.stdin.take() {
                    let _ = stdin.write_all(text.as_bytes());
                }
                if let Ok(status) = child.wait() {
                    if status.success() {
                        return Ok(());
                    }
                }
            }
            Err(e) => last_err = format!("{bin}: {e}"),
        }
    }

    Err(format!("クリップボードへのコピーに失敗: {last_err}"))
}

#[cfg(target_os = "linux")]
fn try_auto_paste_linux() -> bool {
    use std::io::Write;
    use std::process::{Command, Stdio};

    // Yield briefly so Klipper / Wayland clipboard owner settles before Ctrl+V is injected.
    std::thread::sleep(Duration::from_millis(55));

    // On Wayland, prefer native XDG RemoteDesktop Portal first (works on KDE Plasma 6 & GNOME
    // without external binaries and avoids XWayland-only tools returning false success).
    if std::env::var_os("WAYLAND_DISPLAY").is_some() {
        match crate::wayland_paste::paste_ctrl_v() {
            Ok(()) => {
                eprintln!("[ohv-paste] Ctrl+V sent via RemoteDesktop portal");
                return true;
            }
            Err(err) => {
                eprintln!("[ohv-paste] RemoteDesktop portal unavailable: {err}");
            }
        }
    }

    let direct_cmds: &[(&str, &[&str])] = &[
        ("wtype", &["-M", "ctrl", "-k", "v", "-m", "ctrl"]),
        ("ydotool", &["key", "29:1", "47:1", "47:0", "29:0"]),
        ("xdotool", &["key", "--clearmodifiers", "ctrl+v"]),
    ];
    for (bin, args) in direct_cmds {
        if let Ok(status) = Command::new(bin)
            .args(*args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
        {
            if status.success() {
                return true;
            }
        }
    }

    if let Ok(mut child) = Command::new("dotool")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(b"key ctrl+v\n");
        }
        if let Ok(status) = child.wait() {
            if status.success() {
                return true;
            }
        }
    }

    if std::env::var_os("WAYLAND_DISPLAY").is_none()
        && crate::wayland_paste::paste_ctrl_v().is_ok()
    {
        return true;
    }

    false
}

/// Saves the last transcript to a local recovery file when paste could not be injected.
pub fn save_recovery_text(text: &str) {
    let dir = dirs::data_local_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join("openhinovoice");
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join("recovery_last.txt"), text);
}

#[cfg(target_os = "windows")]
pub fn copy_to_clipboard(text: &str) -> Result<(), String> {
    let injector = ohv_win_io::FastInjector::default();
    injector
        .inject(text)
        .map(|_| ())
        .map_err(|e| format!("Windows クリップボード/貼付に失敗: {e:?}"))
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub fn copy_to_clipboard(_text: &str) -> Result<(), String> {
    Ok(())
}

/// Copies and optionally auto-pastes formatted text, returning delivery outcome and latency in ms.
pub fn deliver_text(
    text: &str,
    auto_copy: bool,
    auto_paste: bool,
) -> Result<DeliveryOutcome, String> {
    if !auto_copy && !auto_paste {
        return Ok(DeliveryOutcome::default());
    }
    let t0 = Instant::now();
    #[cfg(target_os = "windows")]
    if auto_paste {
        let injector = ohv_win_io::FastInjector::default();
        injector
            .inject(text)
            .map_err(|e| format!("自動貼付に失敗: {e:?}"))?;
        return Ok(DeliveryOutcome {
            latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
            copied: true,
            pasted: true,
        });
    }

    copy_to_clipboard(text)?;
    let mut pasted = false;
    #[cfg(target_os = "linux")]
    if auto_paste {
        pasted = try_auto_paste_linux();
    }

    Ok(DeliveryOutcome {
        latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
        copied: true,
        pasted,
    })
}
