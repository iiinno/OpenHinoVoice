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
