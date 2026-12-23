//! Windows ultra-low-latency audio ring, fast text injection, and 0ms active-app context cache.

pub mod audio_ring;
pub mod context_cache;
pub mod fast_paste;
pub mod win_clipboard;
#[cfg(all(test, target_os = "windows"))]
mod win_edit_e2e;
pub mod win_hotkey;
pub mod win_tray;

pub use audio_ring::{PcmRingBuffer, StreamingDownsampler16k};
pub use context_cache::{ActiveAppContext, AppProfile, ForegroundContextCache};
pub use fast_paste::{send_ctrl_v, FastInjector, InjectStrategy, InjectionReport};
pub use win_clipboard::{
    clipboard_sequence_number, decode_utf16_nul, encode_utf16_nul, read_clipboard_text,
    restore_clipboard_if_unchanged, should_restore_clipboard, write_clipboard_text,
    write_clipboard_text_with_snapshot, ClipboardTextSnapshot, ClipboardWriteReceipt,
    RestoreOutcome, CF_UNICODETEXT_FORMAT, CLIPBOARD_PASTE_SETTLE_MS, CLIPBOARD_RESTORE_DELAY_MS,
};
#[cfg(target_os = "windows")]
pub use win_hotkey::{emergency_unbind_recording_hotkeys, WinHotkeyManager};
pub use win_hotkey::{
    parse_hotkey_to_win_key, WinHotkey, WinHotkeyDebouncer, WinHotkeyEvent, HOTKEY_ID_CANCEL,
    HOTKEY_ID_FINISH, HOTKEY_ID_TOGGLE, WIN_MOD_ALT, WIN_MOD_CONTROL, WIN_MOD_NOREPEAT,
    WIN_MOD_SHIFT, WIN_MOD_WIN,
};
#[cfg(target_os = "windows")]
pub use win_tray::WinTrayHandle;
pub use win_tray::{
    encode_tooltip_utf16, menu_command_to_event, toggle_menu_label, tray_mouse_event_action,
    TrayMouseAction, WinTrayEvent,
};
