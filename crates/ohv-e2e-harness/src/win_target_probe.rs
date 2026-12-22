//! Real Windows OS target probe:
//! 1. Creates a real Win32 EDIT window and focuses it.
//! 2. Plants a sentinel in the real Windows clipboard.
//! 3. Spawns a dummy topmost overlay with `apply_windows_overlay_style` and proves ZERO focus stealing.
//! 4. Injects real Japanese text via `FastInjector::default().inject(...)` and verifies `GetWindowTextW`.
//! 5. Verifies the Windows clipboard sentinel was NOT corrupted.

use crate::ProbeResult;
#[cfg(not(target_os = "windows"))]
use crate::ProbeStatus;

#[cfg(not(target_os = "windows"))]
pub fn run_win_target_probes() -> Vec<ProbeResult> {
    vec![ProbeResult {
        name: "win32_focus_inject_clipboard",
        status: ProbeStatus::Skip,
        elapsed_ms: 0.0,
        detail: "non-Windows host (run scripts/e2e_smoke.ps1 on Windows)".into(),
    }]
}

#[cfg(target_os = "windows")]
pub fn run_win_target_probes() -> Vec<ProbeResult> {
    vec![imp::run_real_win32_probe()]
}

#[cfg(target_os = "windows")]
mod imp {
    use std::ffi::c_void;
    use std::time::{Duration, Instant};

    use ohv_ui_overlay::win_layer::{apply_windows_overlay_style, OverlayWindowStyle};
    use ohv_win_io::{FastInjector, InjectStrategy};
    use windows::core::{w, PCWSTR};
    use windows::Win32::Foundation::{
        GlobalFree, HANDLE, HGLOBAL, HINSTANCE, HWND, LPARAM, LRESULT, WPARAM,
    };
    use windows::Win32::System::DataExchange::{
        CloseClipboard, EmptyClipboard, GetClipboardData, OpenClipboard, SetClipboardData,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::System::Memory::{GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE};
    use windows::Win32::UI::Input::KeyboardAndMouse::SetFocus;
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetForegroundWindow,
        GetWindowLongW, GetWindowTextLengthW, GetWindowTextW, PeekMessageW, RegisterClassW,
        SetForegroundWindow, ShowWindow, TranslateMessage, UnregisterClassW, ES_AUTOHSCROLL,
        ES_LEFT, GWL_EXSTYLE, HMENU, MSG, PM_REMOVE, SW_SHOW, SW_SHOWNOACTIVATE, WINDOW_EX_STYLE,
        WINDOW_STYLE, WNDCLASSW, WS_EX_NOACTIVATE, WS_EX_TOPMOST, WS_OVERLAPPEDWINDOW, WS_POPUP,
        WS_VISIBLE,
    };

    use crate::{ProbeResult, ProbeStatus};

    const CF_UNICODETEXT: u32 = 13;
    const CLIPBOARD_SENTINEL: &str = "OHV_CLIPBOARD_SENTINEL_2026";
    const INJECT_TEXT: &str = "OpenHinoVoice実機テスト成功";
    const OVERLAY_CLASS: PCWSTR = w!("OHV_E2E_OVERLAY_PROBE");

    unsafe extern "system" fn overlay_wndproc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        DefWindowProcW(hwnd, msg, wparam, lparam)
    }

    pub fn run_real_win32_probe() -> ProbeResult {
        let name = "win32_focus_inject_clipboard";
        let t0 = Instant::now();

        match execute_probe() {
            Ok(detail) => ProbeResult {
                name,
                status: ProbeStatus::Pass,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail,
            },
            Err(err) => ProbeResult {
                name,
                status: ProbeStatus::Fail,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: err,
            },
        }
    }

    fn execute_probe() -> Result<String, String> {
        let hinst = unsafe {
            let hmod = GetModuleHandleW(None).map_err(|e| format!("GetModuleHandleW: {e}"))?;
            HINSTANCE(hmod.0)
        };

        // 1. Create a real primitive Win32 top-level EDIT window with empty initial text.
        let edit_style = WINDOW_STYLE(
            WS_OVERLAPPEDWINDOW.0 | WS_VISIBLE.0 | ES_LEFT as u32 | ES_AUTOHSCROLL as u32,
        );
        let edit_hwnd = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("EDIT"),
                w!(""),
                edit_style,
                120,
                120,
                520,
                120,
                HWND::default(),
                HMENU::default(),
                hinst,
                None,
            )
            .map_err(|e| format!("CreateWindowExW(EDIT) failed: {e}"))?
        };

        // Ensure cleanup even on error via RAII guard.
        let _edit_guard = WindowGuard(edit_hwnd);

        unsafe {
            let _ = ShowWindow(edit_hwnd, SW_SHOW);
            let _ = SetForegroundWindow(edit_hwnd);
            let _ = SetFocus(edit_hwnd);
        }
        pump_messages(Duration::from_millis(40));

        let fg_before = unsafe { GetForegroundWindow() };
        if fg_before != edit_hwnd {
            return Err(format!(
                "could not focus EDIT target (fg={:?}, edit={:?}); run in an interactive desktop session",
                fg_before, edit_hwnd
            ));
        }

        // 2. Write sentinel string to the real Windows clipboard.
        write_clipboard_utf16(CLIPBOARD_SENTINEL)?;

        // 3. Create dummy topmost overlay and apply real `apply_windows_overlay_style`.
        let wc = WNDCLASSW {
            lpfnWndProc: Some(overlay_wndproc),
            hInstance: hinst,
            lpszClassName: OVERLAY_CLASS,
            ..Default::default()
        };
        let atom = unsafe { RegisterClassW(&wc) };
        if atom == 0 {
            return Err("RegisterClassW(OHV_E2E_OVERLAY_PROBE) failed".into());
        }
        let _class_guard = ClassGuard(OVERLAY_CLASS, hinst);

        let overlay_hwnd = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                OVERLAY_CLASS,
                w!("OHV Overlay Probe"),
                WS_POPUP,
                160,
                260,
                280,
                56,
                HWND::default(),
                HMENU::default(),
                hinst,
                None,
            )
            .map_err(|e| format!("CreateWindowExW(overlay) failed: {e}"))?
        };
        let _overlay_guard = WindowGuard(overlay_hwnd);

        apply_windows_overlay_style(overlay_hwnd.0 as isize, OverlayWindowStyle::default());
        unsafe {
            let _ = ShowWindow(overlay_hwnd, SW_SHOWNOACTIVATE);
        }
        pump_messages(Duration::from_millis(40));

        let ex_style = unsafe { GetWindowLongW(overlay_hwnd, GWL_EXSTYLE) as u32 };
        let has_noactivate = (ex_style & WS_EX_NOACTIVATE.0) != 0;
        let has_topmost = (ex_style & WS_EX_TOPMOST.0) != 0;
        if !has_noactivate || !has_topmost {
            return Err(format!(
                "overlay style missing flags (noactivate={has_noactivate}, topmost={has_topmost})"
            ));
        }

        let fg_after_overlay = unsafe { GetForegroundWindow() };
        if fg_after_overlay != edit_hwnd {
            return Err(format!(
                "overlay stole focus! fg={:?} != edit={:?}",
                fg_after_overlay, edit_hwnd
            ));
        }

        // 4. Inject real Japanese text via FastInjector and read back from the OS EDIT control.
        let report = FastInjector::default().inject(INJECT_TEXT);
        if report.strategy != InjectStrategy::SendInputUnicode {
            return Err(format!(
                "expected SendInputUnicode fast-path, got {:?}",
                report.strategy
            ));
        }
        pump_messages(Duration::from_millis(80));

        let landed = read_window_text(edit_hwnd);
        if landed != INJECT_TEXT {
            return Err(format!(
                "EDIT text mismatch: got {:?}, expected {:?}",
                landed, INJECT_TEXT
            ));
        }

        // 5. Verify clipboard sentinel was NOT corrupted.
        let clip_after = read_clipboard_utf16()?;
        if clip_after != CLIPBOARD_SENTINEL {
            return Err(format!(
                "clipboard sentinel corrupted: got {:?}, expected {:?}",
                clip_after, CLIPBOARD_SENTINEL
            ));
        }

        Ok(format!(
            "focus=OK, inject={:.2}ms ({} chars), clipboard=intact",
            report.elapsed_ms, report.chars_injected
        ))
    }

    fn pump_messages(duration: Duration) {
        let deadline = Instant::now() + duration;
        let mut msg = MSG::default();
        while Instant::now() < deadline {
            let mut processed = false;
            unsafe {
                while PeekMessageW(&mut msg, HWND::default(), 0, 0, PM_REMOVE).as_bool() {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                    processed = true;
                }
            }
            if !processed {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    fn read_window_text(hwnd: HWND) -> String {
        unsafe {
            let len = GetWindowTextLengthW(hwnd);
            if len <= 0 {
                return String::new();
            }
            let mut buf = vec![0u16; (len as usize) + 1];
            let copied = GetWindowTextW(hwnd, &mut buf);
            if copied <= 0 {
                return String::new();
            }
            String::from_utf16_lossy(&buf[..copied as usize])
        }
    }

    fn write_clipboard_utf16(text: &str) -> Result<(), String> {
        let utf16: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
        let byte_len = utf16.len() * std::mem::size_of::<u16>();

        unsafe {
            OpenClipboard(HWND::default()).map_err(|e| format!("OpenClipboard(write): {e}"))?;
            let result = (|| -> Result<(), String> {
                EmptyClipboard().map_err(|e| format!("EmptyClipboard: {e}"))?;
                let hmem = GlobalAlloc(GMEM_MOVEABLE, byte_len)
                    .map_err(|e| format!("GlobalAlloc: {e}"))?;
                let ptr = GlobalLock(hmem) as *mut u16;
                if ptr.is_null() {
                    let _ = GlobalFree(hmem);
                    return Err("GlobalLock(write) returned null".into());
                }
                std::ptr::copy_nonoverlapping(utf16.as_ptr(), ptr, utf16.len());
                let _ = GlobalUnlock(hmem);

                if let Err(e) = SetClipboardData(CF_UNICODETEXT, HANDLE(hmem.0)) {
                    let _ = GlobalFree(hmem);
                    return Err(format!("SetClipboardData: {e}"));
                }
                Ok(())
            })();
            let _ = CloseClipboard();
            result
        }
    }

    fn read_clipboard_utf16() -> Result<String, String> {
        unsafe {
            OpenClipboard(HWND::default()).map_err(|e| format!("OpenClipboard(read): {e}"))?;
            let result = (|| -> Result<String, String> {
                let handle = GetClipboardData(CF_UNICODETEXT)
                    .map_err(|e| format!("GetClipboardData: {e}"))?;
                let hglobal = HGLOBAL(handle.0 as *mut c_void);
                let ptr = GlobalLock(hglobal) as *const u16;
                if ptr.is_null() {
                    return Err("GlobalLock(read) returned null".into());
                }
                let mut len = 0usize;
                while len < 65_536 && *ptr.add(len) != 0 {
                    len += 1;
                }
                let slice = std::slice::from_raw_parts(ptr, len);
                let text = String::from_utf16_lossy(slice);
                let _ = GlobalUnlock(hglobal);
                Ok(text)
            })();
            let _ = CloseClipboard();
            result
        }
    }

    struct WindowGuard(HWND);
    impl Drop for WindowGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = DestroyWindow(self.0);
            }
        }
    }

    struct ClassGuard(PCWSTR, HINSTANCE);
    impl Drop for ClassGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = UnregisterClassW(self.0, self.1);
            }
        }
    }
}
