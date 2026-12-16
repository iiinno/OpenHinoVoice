//! Cross-platform clipboard copy and Windows fast paste injection.

use std::time::Instant;

#[cfg(target_os = "linux")]
pub fn copy_to_clipboard(text: &str) -> Result<(), String> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let candidates: &[(&str, &[&str])] = &[
        ("wl-copy", &[]),
        ("xclip", &["-selection", "clipboard"]),
        ("xsel", &["--clipboard", "--input"]),
    ];

    let mut last_err = String::new();
    for (bin, args) in candidates {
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

/// Copies (and on Windows optionally auto-pastes) formatted text, returning actual latency in ms.
pub fn deliver_text(text: &str, auto_copy: bool, auto_paste: bool) -> Result<f32, String> {
    if !auto_copy && !auto_paste {
        return Ok(0.0);
    }
    let t0 = Instant::now();
    #[cfg(target_os = "windows")]
    if auto_paste {
        let injector = ohv_win_io::FastInjector::default();
        injector
            .inject(text)
            .map_err(|e| format!("自動貼付に失敗: {e:?}"))?;
        return Ok(t0.elapsed().as_secs_f32() * 1000.0);
    }
    if auto_copy {
        copy_to_clipboard(text)?;
    }
    Ok(t0.elapsed().as_secs_f32() * 1000.0)
}
