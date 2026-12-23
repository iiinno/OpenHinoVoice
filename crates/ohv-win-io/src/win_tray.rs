//! Native Windows system tray icon (`Shell_NotifyIconW`) with hidden message
//! window, dynamic tooltip updates, and right-click `TrackPopupMenu`.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WinTrayEvent {
    ToggleRecording,
    ShowMainWindow,
    QuitApp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayMouseAction {
    ShowMainWindow,
    ToggleRecording,
    ShowContextMenu,
    Ignore,
}

pub const CMD_TOGGLE: usize = 1001;
pub const CMD_SHOW: usize = 1002;
pub const CMD_QUIT: usize = 1003;

const WM_LBUTTONUP_RAW: u32 = 0x0202;
const WM_LBUTTONDBLCLK_RAW: u32 = 0x0203;
const WM_RBUTTONUP_RAW: u32 = 0x0205;
const WM_MBUTTONUP_RAW: u32 = 0x0208;
const WM_CONTEXTMENU_RAW: u32 = 0x007B;

/// Formats a tooltip into a null-terminated 128-unit UTF-16 buffer for `NOTIFYICONDATAW::szTip`.
pub fn encode_tooltip_utf16(tooltip: &str) -> [u16; 128] {
    let trimmed = tooltip.trim();
    let full = if trimmed.is_empty() {
        "OpenHinoVoice".to_string()
    } else if trimmed.starts_with("OpenHinoVoice") {
        trimmed.to_string()
    } else {
        format!("OpenHinoVoice - {trimmed}")
    };
    let mut buf = [0u16; 128];
    let mut len = 0usize;
    let mut tmp = [0u16; 2];
    for ch in full.chars() {
        let encoded = ch.encode_utf16(&mut tmp);
        if len + encoded.len() > 127 {
            break;
        }
        buf[len..len + encoded.len()].copy_from_slice(encoded);
        len += encoded.len();
    }
    buf
}

/// Returns the tray context menu label for the recording toggle item.
pub fn toggle_menu_label(is_recording: bool) -> &'static str {
    if is_recording {
        "録音を確定して文字起こし"
    } else {
        "音声入力を開始"
    }
}

/// Maps a Win32 popup menu command ID to a `WinTrayEvent`.
pub fn menu_command_to_event(cmd_id: usize) -> Option<WinTrayEvent> {
    match cmd_id {
        CMD_TOGGLE => Some(WinTrayEvent::ToggleRecording),
        CMD_SHOW => Some(WinTrayEvent::ShowMainWindow),
        CMD_QUIT => Some(WinTrayEvent::QuitApp),
        _ => None,
    }
}

/// Classifies a `WM_TRAY` mouse event into a high-level tray action.
pub fn tray_mouse_event_action(event_msg: u32) -> TrayMouseAction {
    match event_msg {
        WM_LBUTTONUP_RAW | WM_LBUTTONDBLCLK_RAW => TrayMouseAction::ShowMainWindow,
        WM_MBUTTONUP_RAW => TrayMouseAction::ToggleRecording,
        WM_RBUTTONUP_RAW | WM_CONTEXTMENU_RAW => TrayMouseAction::ShowContextMenu,
        _ => TrayMouseAction::Ignore,
    }
}

#[cfg(target_os = "windows")]
mod imp {
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicIsize, Ordering};
    use std::sync::mpsc;
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    use windows::core::PCWSTR;
    use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, POINT, WPARAM};
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::Shell::{
        Shell_NotifyIconW, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY,
        NOTIFYICONDATAW,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        AppendMenuW, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyMenu, DestroyWindow,
        DispatchMessageW, GetCursorPos, GetMessageW, LoadIconW, PostMessageW, PostQuitMessage,
        RegisterClassW, RegisterWindowMessageW, SetForegroundWindow, TrackPopupMenu,
        TranslateMessage, HICON, IDI_APPLICATION, MF_SEPARATOR, MF_STRING, MSG, TPM_RETURNCMD,
        TPM_RIGHTBUTTON, WM_APP, WNDCLASSW, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_POPUP,
    };

    use super::{
        encode_tooltip_utf16, menu_command_to_event, toggle_menu_label, tray_mouse_event_action,
        TrayMouseAction, WinTrayEvent, CMD_QUIT, CMD_SHOW, CMD_TOGGLE,
    };

    const TRAY_ICON_ID: u32 = 1;
    const WM_TRAY: u32 = WM_APP + 1;
    const WM_TRAY_UPDATE: u32 = WM_APP + 2;
    const WM_TRAY_SHUTDOWN: u32 = WM_APP + 3;

    #[derive(Clone)]
    struct SharedState {
        tooltip: Arc<Mutex<String>>,
        recording: Arc<Mutex<bool>>,
    }

    struct WndContext {
        shared: SharedState,
        on_event: Box<dyn Fn(WinTrayEvent) + Send + 'static>,
        icon: HICON,
        taskbar_created_msg: u32,
    }

    thread_local! {
        static WND_CTX: RefCell<Option<WndContext>> = const { RefCell::new(None) };
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    unsafe fn make_notify_data(hwnd: HWND, icon: HICON, tooltip: &str) -> NOTIFYICONDATAW {
        NOTIFYICONDATAW {
            cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
            hWnd: hwnd,
            uID: TRAY_ICON_ID,
            uFlags: NIF_ICON | NIF_MESSAGE | NIF_TIP,
            uCallbackMessage: WM_TRAY,
            hIcon: icon,
            szTip: encode_tooltip_utf16(tooltip),
            ..Default::default()
        }
    }

    unsafe fn update_tooltip(hwnd: HWND, icon: HICON, tooltip: &str) {
        let data = make_notify_data(hwnd, icon, tooltip);
        let _ = Shell_NotifyIconW(NIM_MODIFY, &data);
    }

    unsafe fn add_icon(hwnd: HWND, icon: HICON, tooltip: &str) -> bool {
        let data = make_notify_data(hwnd, icon, tooltip);
        Shell_NotifyIconW(NIM_ADD, &data).as_bool()
    }

    unsafe fn delete_icon(hwnd: HWND) {
        let data = NOTIFYICONDATAW {
            cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
            hWnd: hwnd,
            uID: TRAY_ICON_ID,
            ..Default::default()
        };
        let _ = Shell_NotifyIconW(NIM_DELETE, &data);
    }

    unsafe fn show_context_menu(hwnd: HWND, is_recording: bool) -> Option<WinTrayEvent> {
        let Ok(menu) = CreatePopupMenu() else {
            return None;
        };
        let toggle = to_wide(toggle_menu_label(is_recording));
        let show = to_wide("OpenHinoVoice を開く");
        let quit = to_wide("終了");
        let _ = AppendMenuW(menu, MF_STRING, CMD_TOGGLE, PCWSTR(toggle.as_ptr()));
        let _ = AppendMenuW(menu, MF_STRING, CMD_SHOW, PCWSTR(show.as_ptr()));
        let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
        let _ = AppendMenuW(menu, MF_STRING, CMD_QUIT, PCWSTR(quit.as_ptr()));

        let mut pt = POINT::default();
        let _ = GetCursorPos(&mut pt);
        let _ = SetForegroundWindow(hwnd);
        let cmd = TrackPopupMenu(
            menu,
            TPM_RETURNCMD | TPM_RIGHTBUTTON,
            pt.x,
            pt.y,
            0,
            hwnd,
            None,
        );
        let _ = DestroyMenu(menu);
        menu_command_to_event(cmd.0 as usize)
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if msg == WM_TRAY_SHUTDOWN {
            PostQuitMessage(0);
            return LRESULT(0);
        }

        let handled = WND_CTX.with(|cell| {
            let borrow = cell.borrow();
            let Some(ctx) = borrow.as_ref() else {
                return false;
            };

            if ctx.taskbar_created_msg != 0 && msg == ctx.taskbar_created_msg {
                let tip = ctx
                    .shared
                    .tooltip
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                let _ = add_icon(hwnd, ctx.icon, &tip);
                return true;
            }

            if msg == WM_TRAY_UPDATE {
                let tip = ctx
                    .shared
                    .tooltip
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                update_tooltip(hwnd, ctx.icon, &tip);
                return true;
            }

            if msg == WM_TRAY {
                let event = (lparam.0 as u32) & 0xFFFF;
                match tray_mouse_event_action(event) {
                    TrayMouseAction::ShowMainWindow => {
                        (ctx.on_event)(WinTrayEvent::ShowMainWindow);
                    }
                    TrayMouseAction::ToggleRecording => {
                        (ctx.on_event)(WinTrayEvent::ToggleRecording);
                    }
                    TrayMouseAction::ShowContextMenu => {
                        let is_rec = ctx.shared.recording.lock().map(|g| *g).unwrap_or(false);
                        if let Some(ev) = show_context_menu(hwnd, is_rec) {
                            (ctx.on_event)(ev);
                        }
                    }
                    TrayMouseAction::Ignore => {}
                }
                return true;
            }

            false
        });

        if handled {
            LRESULT(0)
        } else {
            DefWindowProcW(hwnd, msg, wparam, lparam)
        }
    }

    pub struct WinTrayHandle {
        shared: SharedState,
        hwnd: AtomicIsize,
        active: bool,
        thread: Option<JoinHandle<()>>,
    }

    impl WinTrayHandle {
        pub fn start<F>(on_event: F, initial_hotkey: &str) -> Self
        where
            F: Fn(WinTrayEvent) + Send + 'static,
        {
            let initial_tooltip = format!("待機中 · キー {initial_hotkey}");
            let shared = SharedState {
                tooltip: Arc::new(Mutex::new(initial_tooltip.clone())),
                recording: Arc::new(Mutex::new(false)),
            };
            let shared_bg = shared.clone();
            let (ready_tx, ready_rx) = mpsc::channel::<Option<isize>>();

            let handle = thread::Builder::new()
                .name("ohv-win-tray".to_string())
                .spawn(move || unsafe {
                    let Ok(hinstance) = GetModuleHandleW(None) else {
                        let _ = ready_tx.send(None);
                        return;
                    };
                    let class_name = to_wide("OpenHinoVoiceTrayV1");
                    let wc = WNDCLASSW {
                        lpfnWndProc: Some(wnd_proc),
                        hInstance: hinstance.into(),
                        lpszClassName: PCWSTR(class_name.as_ptr()),
                        ..Default::default()
                    };
                    let _ = RegisterClassW(&wc);

                    let title = to_wide("OpenHinoVoice");
                    let Ok(hwnd) = CreateWindowExW(
                        WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                        PCWSTR(class_name.as_ptr()),
                        PCWSTR(title.as_ptr()),
                        WS_POPUP,
                        0,
                        0,
                        1,
                        1,
                        None,
                        None,
                        HINSTANCE(hinstance.0),
                        None,
                    ) else {
                        let _ = ready_tx.send(None);
                        return;
                    };

                    // Win32 encodes integer resource ID 1 in this pointer-shaped parameter.
                    #[allow(clippy::manual_dangling_ptr)]
                    let app_icon_res = PCWSTR(1usize as *const u16);
                    let icon = LoadIconW(HINSTANCE(hinstance.0), app_icon_res)
                        .or_else(|_| LoadIconW(None, IDI_APPLICATION))
                        .unwrap_or_default();

                    let taskbar_msg_name = to_wide("TaskbarCreated");
                    let taskbar_created_msg =
                        RegisterWindowMessageW(PCWSTR(taskbar_msg_name.as_ptr()));

                    if !add_icon(hwnd, icon, &initial_tooltip) {
                        let _ = DestroyWindow(hwnd);
                        let _ = ready_tx.send(None);
                        return;
                    }

                    WND_CTX.with(|cell| {
                        *cell.borrow_mut() = Some(WndContext {
                            shared: shared_bg,
                            on_event: Box::new(on_event),
                            icon,
                            taskbar_created_msg,
                        });
                    });

                    let _ = ready_tx.send(Some(hwnd.0 as isize));

                    let mut msg = MSG::default();
                    while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
                        let _ = TranslateMessage(&msg);
                        DispatchMessageW(&msg);
                    }

                    delete_icon(hwnd);
                    let _ = DestroyWindow(hwnd);
                    WND_CTX.with(|cell| {
                        *cell.borrow_mut() = None;
                    });
                })
                .ok();

            let hwnd_raw = if handle.is_some() {
                ready_rx.recv_timeout(Duration::from_secs(2)).ok().flatten()
            } else {
                None
            };

            let active = hwnd_raw.is_some();
            Self {
                shared,
                hwnd: AtomicIsize::new(hwnd_raw.unwrap_or(0)),
                active,
                thread: handle,
            }
        }

        pub fn is_active(&self) -> bool {
            self.active
        }

        pub fn set_status(&self, tooltip: &str, is_recording: bool) {
            if let Ok(mut g) = self.shared.tooltip.lock() {
                *g = tooltip.to_string();
            }
            if let Ok(mut g) = self.shared.recording.lock() {
                *g = is_recording;
            }
            let raw = self.hwnd.load(Ordering::Acquire);
            if raw != 0 {
                let hwnd = HWND(raw as *mut std::ffi::c_void);
                unsafe {
                    let _ = PostMessageW(hwnd, WM_TRAY_UPDATE, WPARAM(0), LPARAM(0));
                }
            }
        }
    }

    impl Drop for WinTrayHandle {
        fn drop(&mut self) {
            let raw = self.hwnd.swap(0, Ordering::AcqRel);
            if raw != 0 {
                let hwnd = HWND(raw as *mut std::ffi::c_void);
                unsafe {
                    let _ = PostMessageW(hwnd, WM_TRAY_SHUTDOWN, WPARAM(0), LPARAM(0));
                }
            }
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }
}

#[cfg(target_os = "windows")]
pub use imp::WinTrayHandle;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_tooltip_prefixes_and_null_terminates() {
        let buf = encode_tooltip_utf16("待機中 · キー Ctrl+Space");
        let end = buf.iter().position(|&c| c == 0).unwrap();
        let decoded = String::from_utf16(&buf[..end]).unwrap();
        assert_eq!(decoded, "OpenHinoVoice - 待機中 · キー Ctrl+Space");
    }

    #[test]
    fn encode_tooltip_handles_empty_and_overlong_text() {
        let empty = encode_tooltip_utf16("   ");
        let end = empty.iter().position(|&c| c == 0).unwrap();
        assert_eq!(String::from_utf16(&empty[..end]).unwrap(), "OpenHinoVoice");

        let long_text = "あ".repeat(200);
        let truncated = encode_tooltip_utf16(&long_text);
        assert_eq!(truncated[127], 0);
        let len = truncated.iter().position(|&c| c == 0).unwrap();
        assert!(len <= 127);
        assert!(String::from_utf16(&truncated[..len]).is_ok());
    }

    #[test]
    fn menu_and_mouse_mappings_match_expected_events() {
        assert_eq!(toggle_menu_label(false), "音声入力を開始");
        assert_eq!(toggle_menu_label(true), "録音を確定して文字起こし");
        assert_eq!(
            menu_command_to_event(CMD_TOGGLE),
            Some(WinTrayEvent::ToggleRecording)
        );
        assert_eq!(
            menu_command_to_event(CMD_SHOW),
            Some(WinTrayEvent::ShowMainWindow)
        );
        assert_eq!(menu_command_to_event(CMD_QUIT), Some(WinTrayEvent::QuitApp));
        assert_eq!(menu_command_to_event(9999), None);

        assert_eq!(
            tray_mouse_event_action(WM_LBUTTONUP_RAW),
            TrayMouseAction::ShowMainWindow
        );
        assert_eq!(
            tray_mouse_event_action(WM_MBUTTONUP_RAW),
            TrayMouseAction::ToggleRecording
        );
        assert_eq!(
            tray_mouse_event_action(WM_RBUTTONUP_RAW),
            TrayMouseAction::ShowContextMenu
        );
        assert_eq!(tray_mouse_event_action(0), TrayMouseAction::Ignore);
    }
}
