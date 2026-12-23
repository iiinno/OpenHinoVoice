//! Deterministic Windows real EDIT paste regression tests.
//!
//! Creates an isolated top-level + `EDIT` child window on a dedicated UI thread,
//! writes Japanese text via `write_clipboard_text_with_snapshot`, injects `Ctrl+V`
//! via `send_ctrl_v()`, polls `WM_GETTEXT` with a deadline (no fixed sleep), and
//! verifies `restore_clipboard_if_unchanged` under both unchanged and externally
//! modified clipboard states.

use std::ffi::c_void;
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::Input::KeyboardAndMouse::SetFocus;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DestroyWindow, DispatchMessageW, GetForegroundWindow, GetMessageW,
    GetWindowThreadProcessId, PostThreadMessageW, SendMessageTimeoutW, SendMessageW,
    SetForegroundWindow, ShowWindow, TranslateMessage, MSG, SMTO_ABORTIFHUNG, SW_SHOW,
    WINDOW_EX_STYLE, WINDOW_STYLE, WM_GETTEXT, WM_QUIT, WS_CHILD, WS_OVERLAPPEDWINDOW, WS_VISIBLE,
};

use crate::fast_paste::send_ctrl_v;
use crate::win_clipboard::{
    encode_utf16_nul, read_clipboard_text, restore_clipboard_if_unchanged, write_clipboard_text,
    write_clipboard_text_with_snapshot, RestoreOutcome,
};

const EM_SETSEL: u32 = 0x00B1;
const ES_MULTILINE_STYLE: u32 = 0x0004;
const ES_AUTOVSCROLL_STYLE: u32 = 0x0040;
const ES_AUTOHSCROLL_STYLE: u32 = 0x0080;

const POLL_INTERVAL: Duration = Duration::from_millis(5);
const FOCUS_DEADLINE: Duration = Duration::from_secs(3);
const PASTE_DEADLINE: Duration = Duration::from_secs(5);

#[link(name = "user32")]
extern "system" {
    fn AttachThreadInput(id_attach: u32, id_attach_to: u32, f_attach: i32) -> i32;
}

struct ReadyHandles {
    top: isize,
    edit: isize,
    thread_id: u32,
}

struct TestEditWindow {
    top: HWND,
    edit: HWND,
    thread_id: u32,
    ui_thread: Option<JoinHandle<()>>,
}

fn focus_window_with_retry(
    top: HWND,
    edit: HWND,
    ui_tid: u32,
    caret_utf16: usize,
) -> Result<(), String> {
    let deadline = Instant::now() + FOCUS_DEADLINE;
    loop {
        unsafe {
            let _ = ShowWindow(top, SW_SHOW);
            let _ = SetForegroundWindow(top);
            let fg = GetForegroundWindow();
            if fg != top {
                let fg_tid = GetWindowThreadProcessId(fg, None);
                if fg_tid != 0 && fg_tid != ui_tid {
                    let attached = AttachThreadInput(fg_tid, ui_tid, 1) != 0;
                    let _ = SetForegroundWindow(top);
                    if attached {
                        let _ = AttachThreadInput(fg_tid, ui_tid, 0);
                    }
                }
            }
            let _ = SetFocus(edit);
            SendMessageW(
                edit,
                EM_SETSEL,
                WPARAM(caret_utf16),
                LPARAM(caret_utf16 as isize),
            );
            if GetForegroundWindow() == top {
                return Ok(());
            }
        }
        if Instant::now() >= deadline {
            let fg = unsafe { GetForegroundWindow() };
            return Err(format!(
                "EDIT フォーカス失敗 (fg={fg:?}, top={top:?}, edit={edit:?}, tid={ui_tid})"
            ));
        }
        thread::sleep(POLL_INTERVAL);
    }
}

impl TestEditWindow {
    fn spawn(initial_text: &str) -> Result<Self, String> {
        let initial = initial_text.to_string();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<ReadyHandles, String>>();

        let handle = thread::spawn(move || {
            let init_result = (|| -> Result<(HWND, ReadyHandles), String> {
                let instance = unsafe {
                    let hmod = GetModuleHandleW(None)
                        .map_err(|e| format!("GetModuleHandleW 失敗: {e}"))?;
                    HINSTANCE(hmod.0)
                };
                let top = unsafe {
                    CreateWindowExW(
                        WINDOW_EX_STYLE::default(),
                        w!("STATIC"),
                        w!("ohv-win-io EDIT paste test"),
                        WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                        100,
                        100,
                        640,
                        240,
                        None,
                        None,
                        instance,
                        None,
                    )
                    .map_err(|e| format!("CreateWindowExW(STATIC) 失敗: {e}"))?
                };
                let initial_utf16 = encode_utf16_nul(&initial);
                let edit_flags = ES_MULTILINE_STYLE | ES_AUTOVSCROLL_STYLE | ES_AUTOHSCROLL_STYLE;
                let edit_style = WS_CHILD | WS_VISIBLE | WINDOW_STYLE(edit_flags);
                let edit = match unsafe {
                    CreateWindowExW(
                        WINDOW_EX_STYLE::default(),
                        w!("EDIT"),
                        PCWSTR(initial_utf16.as_ptr()),
                        edit_style,
                        8,
                        8,
                        600,
                        180,
                        top,
                        None,
                        instance,
                        None,
                    )
                } {
                    Ok(hwnd) => hwnd,
                    Err(e) => {
                        let _ = unsafe { DestroyWindow(top) };
                        return Err(format!("CreateWindowExW(EDIT) 失敗: {e}"));
                    }
                };
                let ui_tid = unsafe { GetCurrentThreadId() };
                let caret = initial.encode_utf16().count();
                if let Err(err) = focus_window_with_retry(top, edit, ui_tid, caret) {
                    let _ = unsafe { DestroyWindow(top) };
                    return Err(err);
                }
                Ok((
                    top,
                    ReadyHandles {
                        top: top.0 as isize,
                        edit: edit.0 as isize,
                        thread_id: ui_tid,
                    },
                ))
            })();

            let (top, ready) = match init_result {
                Ok(pair) => pair,
                Err(err) => {
                    let _ = ready_tx.send(Err(err));
                    return;
                }
            };
            if ready_tx.send(Ok(ready)).is_err() {
                let _ = unsafe { DestroyWindow(top) };
                return;
            }

            let mut msg = MSG::default();
            loop {
                let status = unsafe { GetMessageW(&mut msg, None, 0, 0).0 };
                if status <= 0 {
                    break;
                }
                unsafe {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
            let _ = unsafe { DestroyWindow(top) };
        });

        let ready = ready_rx
            .recv_timeout(Duration::from_secs(5))
            .map_err(|e| format!("EDIT ウィンドウ起動待機タイムアウト: {e}"))??;

        Ok(Self {
            top: HWND(ready.top as *mut c_void),
            edit: HWND(ready.edit as *mut c_void),
            thread_id: ready.thread_id,
            ui_thread: Some(handle),
        })
    }

    fn read_text(&self) -> Result<String, String> {
        let mut buf = [0u16; 4096];
        let mut length = 0usize;
        let res = unsafe {
            SendMessageTimeoutW(
                self.edit,
                WM_GETTEXT,
                WPARAM(buf.len()),
                LPARAM(buf.as_mut_ptr() as isize),
                SMTO_ABORTIFHUNG,
                1000,
                Some(&mut length),
            )
        };
        if res.0 == 0 {
            return Err("EDIT への WM_GETTEXT が応答しませんでした".to_string());
        }
        if length >= buf.len() {
            return Err(format!("WM_GETTEXT 返却長が不正です: {length}"));
        }
        String::from_utf16(&buf[..length]).map_err(|e| format!("UTF-16 復号失敗: {e}"))
    }

    fn wait_for_text(&self, expected: &str, timeout: Duration) -> Result<String, String> {
        let deadline = Instant::now() + timeout;
        let mut last_observed = String::new();
        loop {
            match self.read_text() {
                Ok(text) => {
                    if text == expected {
                        return Ok(text);
                    }
                    last_observed = text;
                }
                Err(err) => last_observed = format!("<read_err: {err}>"),
            }
            if Instant::now() >= deadline {
                let fg = unsafe { GetForegroundWindow() };
                let top = self.top;
                return Err(format!(
                    "EDIT 不一致: exp={expected:?}, obs={last_observed:?}, fg={fg:?}, top={top:?}"
                ));
            }
            thread::sleep(POLL_INTERVAL);
        }
    }
}

impl Drop for TestEditWindow {
    fn drop(&mut self) {
        let _ = unsafe { PostThreadMessageW(self.thread_id, WM_QUIT, WPARAM(0), LPARAM(0)) };
        if let Some(handle) = self.ui_thread.take() {
            let _ = handle.join();
        }
    }
}

#[test]
fn win32_edit_ctrl_v_paste_japanese_and_restore_clipboard() {
    let _lock = crate::win_clipboard::clipboard_test_guard();
    let original = "ohv-edit-e2e-元クリップボード";
    let pasted = "音声入力テスト😀日本語";

    write_clipboard_text(original).expect("seed original clipboard");
    let window = TestEditWindow::spawn("前置き:").expect("spawn isolated EDIT target");
    assert_eq!(
        window.read_text().expect("read initial EDIT text"),
        "前置き:"
    );

    let (snapshot, receipt) =
        write_clipboard_text_with_snapshot(pasted).expect("write pasted text with snapshot");
    assert_eq!(snapshot.previous_text.as_deref(), Some(original));
    assert_ne!(receipt.written_sequence, 0);
    assert_ne!(receipt.written_sequence, receipt.before_sequence);

    send_ctrl_v().expect("send Ctrl+V via Win32 SendInput");

    let expected = format!("前置き:{pasted}");
    let observed = window
        .wait_for_text(&expected, PASTE_DEADLINE)
        .expect("EDIT text must match pasted Japanese string before deadline");
    assert_eq!(observed, expected);

    let outcome =
        restore_clipboard_if_unchanged(&snapshot, &receipt).expect("restore unchanged clipboard");
    assert_eq!(outcome, RestoreOutcome::Restored);
    assert_eq!(
        read_clipboard_text().expect("read restored clipboard"),
        Some(original.to_string())
    );
}

#[test]
fn win32_edit_paste_skips_restore_when_clipboard_changed_externally() {
    let _lock = crate::win_clipboard::clipboard_test_guard();
    let original = "ohv-edit-e2e-初期値";
    let pasted = "貼り付け本文テスト";
    let external = "外部アプリが上書きした値";

    write_clipboard_text(original).expect("seed initial clipboard");
    let window = TestEditWindow::spawn("冒頭:").expect("spawn isolated EDIT target");

    let (snapshot, receipt) =
        write_clipboard_text_with_snapshot(pasted).expect("write pasted text with snapshot");
    send_ctrl_v().expect("send Ctrl+V via Win32 SendInput");

    let expected = format!("冒頭:{pasted}");
    window
        .wait_for_text(&expected, PASTE_DEADLINE)
        .expect("EDIT text must receive pasted content");

    write_clipboard_text(external).expect("simulate external clipboard update");
    let outcome = restore_clipboard_if_unchanged(&snapshot, &receipt)
        .expect("restore must not overwrite external clipboard update");
    assert_eq!(outcome, RestoreOutcome::SkippedChanged);
    assert_eq!(
        read_clipboard_text().expect("read externally updated clipboard"),
        Some(external.to_string())
    );
}
