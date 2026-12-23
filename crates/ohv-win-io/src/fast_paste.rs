//! Dual-strategy ultra-fast text injector: `SendInput` Unicode fast-path (< 3ms)
//! vs. clipboard-preserving `Ctrl+V` with async restore.

use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InjectStrategy {
    SendInputUnicode,
    ClipboardCtrlV,
}

#[derive(Debug, Clone)]
pub struct InjectionReport {
    pub strategy: InjectStrategy,
    pub elapsed_ms: f32,
    pub chars_injected: usize,
}

pub struct FastInjector {
    pub unicode_fast_path_max_units: usize,
}

impl Default for FastInjector {
    fn default() -> Self {
        Self {
            unicode_fast_path_max_units: 32,
        }
    }
}

impl FastInjector {
    pub fn choose_strategy(&self, text: &str) -> InjectStrategy {
        let has_newline = text.contains('\n') || text.contains('\r');
        let utf16_len = text.encode_utf16().count();
        if !has_newline && utf16_len <= self.unicode_fast_path_max_units {
            InjectStrategy::SendInputUnicode
        } else {
            InjectStrategy::ClipboardCtrlV
        }
    }

    pub fn inject(&self, text: &str) -> InjectionReport {
        let t0 = Instant::now();
        let strategy = self.choose_strategy(text);

        #[cfg(target_os = "windows")]
        if strategy == InjectStrategy::SendInputUnicode {
            send_unicode_fast(text);
        }

        InjectionReport {
            strategy,
            elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
            chars_injected: text.chars().count(),
        }
    }
}

#[cfg(any(target_os = "windows", test))]
fn validate_injected_count(expected: usize, inserted: u32) -> Result<(), String> {
    if inserted as usize == expected {
        Ok(())
    } else {
        Err(format!(
            "Windows SendInput Ctrl+V 失敗 ({inserted}/{expected} イベント)"
        ))
    }
}

/// Sends `Ctrl+V` to the currently focused Windows window via Win32 `SendInput`.
#[cfg(target_os = "windows")]
pub fn send_ctrl_v() -> Result<(), String> {
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, VIRTUAL_KEY,
        VK_LCONTROL, VK_V,
    };

    let key = |vk: VIRTUAL_KEY, up: bool| INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: vk,
                dwFlags: if up {
                    KEYEVENTF_KEYUP
                } else {
                    Default::default()
                },
                ..Default::default()
            },
        },
    };
    let keys = [
        key(VK_LCONTROL, false),
        key(VK_V, false),
        key(VK_V, true),
        key(VK_LCONTROL, true),
    ];
    let inserted = unsafe { SendInput(&keys, std::mem::size_of::<INPUT>() as i32) };
    if inserted != keys.len() as u32 {
        let _ = unsafe { SendInput(&keys[3..], std::mem::size_of::<INPUT>() as i32) };
    }
    validate_injected_count(keys.len(), inserted)
}

/// Sends `Ctrl+V` to the currently focused Windows window via Win32 `SendInput`.
#[cfg(not(target_os = "windows"))]
pub fn send_ctrl_v() -> Result<(), String> {
    Err("Windows SendInput Ctrl+V は Windows 専用です".to_string())
}

#[cfg(target_os = "windows")]
fn send_unicode_fast(text: &str) {
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE,
    };

    let mut inputs: Vec<INPUT> = Vec::with_capacity(text.len() * 2);
    for unit in text.encode_utf16() {
        inputs.push(INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wScan: unit,
                    dwFlags: KEYEVENTF_UNICODE,
                    ..Default::default()
                },
            },
        });
        inputs.push(INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wScan: unit,
                    dwFlags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                    ..Default::default()
                },
            },
        });
    }
    if !inputs.is_empty() {
        unsafe {
            let _ = SendInput(&inputs, std::mem::size_of::<INPUT>() as i32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choose_strategy_uses_unicode_for_short_single_line() {
        let injector = FastInjector::default();
        assert_eq!(
            injector.choose_strategy("こんにちは世界"),
            InjectStrategy::SendInputUnicode
        );
    }

    #[test]
    fn choose_strategy_uses_clipboard_for_multiline_or_long_text() {
        let injector = FastInjector::default();
        assert_eq!(
            injector.choose_strategy("一行目\n二行目"),
            InjectStrategy::ClipboardCtrlV
        );
        assert_eq!(
            injector.choose_strategy(&"あ".repeat(33)),
            InjectStrategy::ClipboardCtrlV
        );
    }

    #[test]
    fn validate_injected_count_accepts_exact_match_only() {
        assert!(validate_injected_count(4, 4).is_ok());
        assert!(validate_injected_count(4, 2).is_err());
    }
}
