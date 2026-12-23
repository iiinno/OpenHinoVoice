//! Native Windows clipboard read/write and sequence-guarded restore contract.
//!
//! Uses Win32 `OpenClipboard` / `EmptyClipboard` / `SetClipboardData` / `GetClipboardData` /
//! `GetClipboardSequenceNumber` directly without spawning `powershell.exe`.

/// Win32 `CF_UNICODETEXT` clipboard format identifier.
pub const CF_UNICODETEXT_FORMAT: u32 = 13;

/// Maximum retry attempts when another process temporarily holds the clipboard lock.
pub const CLIPBOARD_OPEN_MAX_ATTEMPTS: usize = 8;

/// Delay between `OpenClipboard` retries in milliseconds.
pub const CLIPBOARD_OPEN_RETRY_MS: u64 = 15;

/// Short settle delay after clipboard write before injecting `Ctrl+V`.
pub const CLIPBOARD_PASTE_SETTLE_MS: u64 = 40;

/// Delay after `Ctrl+V` before restoring the previous clipboard so the target app can read it.
pub const CLIPBOARD_RESTORE_DELAY_MS: u64 = 120;

/// Upper bound on UTF-16 clipboard text snapshot size (16 MiB).
pub const MAX_SNAPSHOT_TEXT_BYTES: usize = 16 * 1024 * 1024;

/// Captured UTF-16 text state of the clipboard prior to a temporary paste write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipboardTextSnapshot {
    pub before_sequence: u32,
    pub previous_text: Option<String>,
}

/// Sequence numbers observed before and after a native clipboard write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClipboardWriteReceipt {
    pub before_sequence: u32,
    pub written_sequence: u32,
}

impl ClipboardWriteReceipt {
    /// Returns `true` only if the clipboard still reflects our write and has not been modified
    /// by another application.
    pub fn can_restore(&self, current_sequence: u32) -> bool {
        should_restore_clipboard(
            self.before_sequence,
            self.written_sequence,
            current_sequence,
        )
    }
}

/// Result of attempting to restore a previously captured clipboard snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestoreOutcome {
    Restored,
    SkippedChanged,
    SkippedNoPrevious,
}

/// Encodes a Rust string into a NUL-terminated UTF-16 buffer suitable for `CF_UNICODETEXT`.
pub fn encode_utf16_nul(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Decodes a NUL-terminated UTF-16 buffer from `CF_UNICODETEXT` into a Rust `String`.
pub fn decode_utf16_nul(units: &[u16]) -> String {
    let end = units.iter().position(|&u| u == 0).unwrap_or(units.len());
    String::from_utf16_lossy(&units[..end])
}

/// Sequence-number restore contract: restore only when our write advanced the clipboard sequence
/// and no subsequent update has occurred.
pub fn should_restore_clipboard(before_seq: u32, written_seq: u32, current_seq: u32) -> bool {
    written_seq != 0 && written_seq != before_seq && written_seq == current_seq
}

#[cfg(target_os = "windows")]
mod imp {
    use std::ffi::c_void;
    use std::ptr;
    use std::thread;
    use std::time::Duration;

    use super::{
        decode_utf16_nul, encode_utf16_nul, ClipboardTextSnapshot, ClipboardWriteReceipt,
        RestoreOutcome, CF_UNICODETEXT_FORMAT, CLIPBOARD_OPEN_MAX_ATTEMPTS,
        CLIPBOARD_OPEN_RETRY_MS, MAX_SNAPSHOT_TEXT_BYTES,
    };

    const GMEM_MOVEABLE: u32 = 0x0002;

    #[link(name = "user32")]
    extern "system" {
        fn OpenClipboard(hwnd: *mut c_void) -> i32;
        fn CloseClipboard() -> i32;
        fn EmptyClipboard() -> i32;
        fn SetClipboardData(format: u32, mem: *mut c_void) -> *mut c_void;
        fn GetClipboardData(format: u32) -> *mut c_void;
        fn GetClipboardSequenceNumber() -> u32;
        fn IsClipboardFormatAvailable(format: u32) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalAlloc(flags: u32, bytes: usize) -> *mut c_void;
        fn GlobalLock(mem: *mut c_void) -> *mut c_void;
        fn GlobalUnlock(mem: *mut c_void) -> i32;
        fn GlobalFree(mem: *mut c_void) -> *mut c_void;
        fn GlobalSize(mem: *mut c_void) -> usize;
    }

    struct OpenedClipboard;

    impl OpenedClipboard {
        fn open() -> Result<Self, String> {
            for attempt in 0..CLIPBOARD_OPEN_MAX_ATTEMPTS {
                if unsafe { OpenClipboard(ptr::null_mut()) } != 0 {
                    return Ok(Self);
                }
                if attempt + 1 < CLIPBOARD_OPEN_MAX_ATTEMPTS {
                    thread::sleep(Duration::from_millis(CLIPBOARD_OPEN_RETRY_MS));
                }
            }
            Err("Windows クリップボードが使用中のため開けません".to_string())
        }
    }

    impl Drop for OpenedClipboard {
        fn drop(&mut self) {
            unsafe {
                CloseClipboard();
            }
        }
    }

    struct GlobalMem(*mut c_void);

    impl GlobalMem {
        fn from_utf16(units: &[u16]) -> Result<Self, String> {
            let bytes = units
                .len()
                .checked_mul(std::mem::size_of::<u16>())
                .ok_or_else(|| "クリップボード用テキストが大きすぎます".to_string())?;
            if bytes == 0 {
                return Err("クリップボード用メモリサイズが不正です".to_string());
            }
            let handle = unsafe { GlobalAlloc(GMEM_MOVEABLE, bytes) };
            if handle.is_null() {
                return Err("クリップボード用メモリを確保できません".to_string());
            }
            let mem = Self(handle);
            unsafe {
                let dst = GlobalLock(mem.0) as *mut u16;
                if dst.is_null() {
                    return Err("クリップボード用メモリをロックできません".to_string());
                }
                ptr::copy_nonoverlapping(units.as_ptr(), dst, units.len());
                GlobalUnlock(mem.0);
            }
            Ok(mem)
        }
    }

    impl Drop for GlobalMem {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    GlobalFree(self.0);
                }
            }
        }
    }

    fn read_clipboard_text_locked(_guard: &OpenedClipboard) -> Result<Option<String>, String> {
        unsafe {
            if IsClipboardFormatAvailable(CF_UNICODETEXT_FORMAT) == 0 {
                return Ok(None);
            }
            let handle = GetClipboardData(CF_UNICODETEXT_FORMAT);
            if handle.is_null() {
                return Ok(None);
            }
            let bytes = GlobalSize(handle);
            if bytes < std::mem::size_of::<u16>() || bytes > MAX_SNAPSHOT_TEXT_BYTES {
                return Ok(None);
            }
            let ptr = GlobalLock(handle) as *const u16;
            if ptr.is_null() {
                return Err("クリップボードのテキストをロックできません".to_string());
            }
            let units = std::slice::from_raw_parts(ptr, bytes / std::mem::size_of::<u16>());
            let text = decode_utf16_nul(units);
            GlobalUnlock(handle);
            Ok(Some(text))
        }
    }

    pub fn clipboard_sequence_number() -> u32 {
        unsafe { GetClipboardSequenceNumber() }
    }

    pub fn read_clipboard_text() -> Result<Option<String>, String> {
        let guard = OpenedClipboard::open()?;
        read_clipboard_text_locked(&guard)
    }

    pub fn write_clipboard_text(text: &str) -> Result<ClipboardWriteReceipt, String> {
        let utf16 = encode_utf16_nul(text);
        let mut mem = GlobalMem::from_utf16(&utf16)?;

        let before_sequence;
        {
            let _guard = OpenedClipboard::open()?;
            before_sequence = unsafe { GetClipboardSequenceNumber() };
            if unsafe { EmptyClipboard() } == 0 {
                return Err("クリップボードを空にできません".to_string());
            }
            if unsafe { SetClipboardData(CF_UNICODETEXT_FORMAT, mem.0) }.is_null() {
                return Err("クリップボードへテキストを書き込めません".to_string());
            }
            // Ownership transferred to Windows; do not free on drop.
            mem.0 = ptr::null_mut();
        }
        let written_sequence = unsafe { GetClipboardSequenceNumber() };
        Ok(ClipboardWriteReceipt {
            before_sequence,
            written_sequence,
        })
    }

    pub fn write_clipboard_text_with_snapshot(
        text: &str,
    ) -> Result<(ClipboardTextSnapshot, ClipboardWriteReceipt), String> {
        let utf16 = encode_utf16_nul(text);
        let mut mem = GlobalMem::from_utf16(&utf16)?;

        let before_sequence;
        let previous_text;
        {
            let guard = OpenedClipboard::open()?;
            before_sequence = unsafe { GetClipboardSequenceNumber() };
            previous_text = read_clipboard_text_locked(&guard)?;
            if unsafe { EmptyClipboard() } == 0 {
                return Err("クリップボードを空にできません".to_string());
            }
            if unsafe { SetClipboardData(CF_UNICODETEXT_FORMAT, mem.0) }.is_null() {
                return Err("クリップボードへテキストを書き込めません".to_string());
            }
            mem.0 = ptr::null_mut();
        }
        let written_sequence = unsafe { GetClipboardSequenceNumber() };
        Ok((
            ClipboardTextSnapshot {
                before_sequence,
                previous_text,
            },
            ClipboardWriteReceipt {
                before_sequence,
                written_sequence,
            },
        ))
    }

    pub fn restore_clipboard_if_unchanged(
        snapshot: &ClipboardTextSnapshot,
        receipt: &ClipboardWriteReceipt,
    ) -> Result<RestoreOutcome, String> {
        let current = unsafe { GetClipboardSequenceNumber() };
        if !receipt.can_restore(current) {
            return Ok(RestoreOutcome::SkippedChanged);
        }
        let Some(prev) = snapshot.previous_text.as_deref() else {
            return Ok(RestoreOutcome::SkippedNoPrevious);
        };
        let utf16 = encode_utf16_nul(prev);
        let mut mem = GlobalMem::from_utf16(&utf16)?;

        let _guard = OpenedClipboard::open()?;
        let locked_current = unsafe { GetClipboardSequenceNumber() };
        if !receipt.can_restore(locked_current) {
            return Ok(RestoreOutcome::SkippedChanged);
        }
        if unsafe { EmptyClipboard() } == 0 {
            return Err("元のクリップボードを復元する準備ができません".to_string());
        }
        if unsafe { SetClipboardData(CF_UNICODETEXT_FORMAT, mem.0) }.is_null() {
            return Err("元のクリップボードを復元できません".to_string());
        }
        mem.0 = ptr::null_mut();
        Ok(RestoreOutcome::Restored)
    }
}

/// Returns the current Win32 clipboard sequence number (`0` on non-Windows platforms).
#[cfg(target_os = "windows")]
pub fn clipboard_sequence_number() -> u32 {
    imp::clipboard_sequence_number()
}

/// Returns the current Win32 clipboard sequence number (`0` on non-Windows platforms).
#[cfg(not(target_os = "windows"))]
pub fn clipboard_sequence_number() -> u32 {
    0
}

/// Reads UTF-16 text (`CF_UNICODETEXT`) from the Windows clipboard.
#[cfg(target_os = "windows")]
pub fn read_clipboard_text() -> Result<Option<String>, String> {
    imp::read_clipboard_text()
}

/// Reads UTF-16 text (`CF_UNICODETEXT`) from the Windows clipboard.
#[cfg(not(target_os = "windows"))]
pub fn read_clipboard_text() -> Result<Option<String>, String> {
    Err("Windows ネイティブクリップボードは Windows 専用です".to_string())
}

/// Writes UTF-16 text (`CF_UNICODETEXT`) to the Windows clipboard via Win32 APIs.
#[cfg(target_os = "windows")]
pub fn write_clipboard_text(text: &str) -> Result<ClipboardWriteReceipt, String> {
    imp::write_clipboard_text(text)
}

/// Writes UTF-16 text (`CF_UNICODETEXT`) to the Windows clipboard via Win32 APIs.
#[cfg(not(target_os = "windows"))]
pub fn write_clipboard_text(_text: &str) -> Result<ClipboardWriteReceipt, String> {
    Err("Windows ネイティブクリップボードは Windows 専用です".to_string())
}

/// Captures the current clipboard text and writes replacement text atomically under the clipboard
/// lock, returning both the snapshot and sequence receipt for later conditional restore.
#[cfg(target_os = "windows")]
pub fn write_clipboard_text_with_snapshot(
    text: &str,
) -> Result<(ClipboardTextSnapshot, ClipboardWriteReceipt), String> {
    imp::write_clipboard_text_with_snapshot(text)
}

/// Captures the current clipboard text and writes replacement text atomically under the clipboard
/// lock, returning both the snapshot and sequence receipt for later conditional restore.
#[cfg(not(target_os = "windows"))]
pub fn write_clipboard_text_with_snapshot(
    _text: &str,
) -> Result<(ClipboardTextSnapshot, ClipboardWriteReceipt), String> {
    Err("Windows ネイティブクリップボードは Windows 専用です".to_string())
}

/// Restores `snapshot` only if the Windows clipboard sequence number still matches `receipt`.
#[cfg(target_os = "windows")]
pub fn restore_clipboard_if_unchanged(
    snapshot: &ClipboardTextSnapshot,
    receipt: &ClipboardWriteReceipt,
) -> Result<RestoreOutcome, String> {
    imp::restore_clipboard_if_unchanged(snapshot, receipt)
}

/// Restores `snapshot` only if the Windows clipboard sequence number still matches `receipt`.
#[cfg(not(target_os = "windows"))]
pub fn restore_clipboard_if_unchanged(
    _snapshot: &ClipboardTextSnapshot,
    _receipt: &ClipboardWriteReceipt,
) -> Result<RestoreOutcome, String> {
    Err("Windows ネイティブクリップボードは Windows 専用です".to_string())
}

#[cfg(all(test, target_os = "windows"))]
pub(crate) fn clipboard_test_guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf16_nul_round_trip_handles_japanese_emoji_and_empty() {
        for sample in [
            "",
            "hello",
            "日本語の音声入力テスト",
            "改行\r\nと絵文字🎙️✨",
        ] {
            let encoded = encode_utf16_nul(sample);
            assert_eq!(encoded.last().copied(), Some(0));
            assert_eq!(decode_utf16_nul(&encoded), sample);
        }
    }

    #[test]
    fn decode_utf16_nul_stops_at_first_terminator() {
        let mut units = encode_utf16_nul("前半");
        units.extend("後半".encode_utf16());
        units.push(0);
        assert_eq!(decode_utf16_nul(&units), "前半");
    }

    #[test]
    fn restore_contract_requires_unchanged_nonzero_sequence_advance() {
        assert!(should_restore_clipboard(10, 12, 12));
        assert!(should_restore_clipboard(u32::MAX, 1, 1));
        assert!(!should_restore_clipboard(10, 12, 13));
        assert!(!should_restore_clipboard(10, 10, 10));
        assert!(!should_restore_clipboard(10, 0, 0));

        let receipt = ClipboardWriteReceipt {
            before_sequence: 100,
            written_sequence: 102,
        };
        assert!(receipt.can_restore(102));
        assert!(!receipt.can_restore(103));
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn win32_clipboard_write_read_and_restore_contract() {
        let _lock = clipboard_test_guard();
        let original = "ohv-win-io-original-元のテキスト";
        let replacement = "ohv-win-io-replacement-貼り付けテキスト";
        let external = "ohv-win-io-external-外部更新";

        write_clipboard_text(original).expect("seed original clipboard");
        assert_eq!(
            read_clipboard_text().expect("read seeded clipboard"),
            Some(original.to_string())
        );

        let (snapshot, receipt) =
            write_clipboard_text_with_snapshot(replacement).expect("write with snapshot");
        assert_eq!(snapshot.previous_text.as_deref(), Some(original));
        assert_ne!(receipt.written_sequence, 0);
        assert_ne!(receipt.written_sequence, receipt.before_sequence);
        assert_eq!(
            read_clipboard_text().expect("read replacement clipboard"),
            Some(replacement.to_string())
        );

        let outcome =
            restore_clipboard_if_unchanged(&snapshot, &receipt).expect("restore unchanged");
        assert_eq!(outcome, RestoreOutcome::Restored);
        assert_eq!(
            read_clipboard_text().expect("read restored clipboard"),
            Some(original.to_string())
        );

        let (snapshot2, receipt2) =
            write_clipboard_text_with_snapshot(replacement).expect("second write with snapshot");
        write_clipboard_text(external).expect("simulate external clipboard update");
        let outcome2 =
            restore_clipboard_if_unchanged(&snapshot2, &receipt2).expect("skip changed restore");
        assert_eq!(outcome2, RestoreOutcome::SkippedChanged);
        assert_eq!(
            read_clipboard_text().expect("preserve external clipboard"),
            Some(external.to_string())
        );
    }
}
