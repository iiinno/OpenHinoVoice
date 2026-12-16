//! Windows zero-focus-stealing overlay window helper (`WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST`).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayAnchor {
    BottomCenter,
    TopCenter,
    NearCaret,
}

#[derive(Debug, Clone, Copy)]
pub struct OverlayWindowStyle {
    pub click_through: bool,
    pub always_on_top: bool,
    pub anchor: OverlayAnchor,
}

impl Default for OverlayWindowStyle {
    fn default() -> Self {
        Self {
            click_through: true,
            always_on_top: true,
            anchor: OverlayAnchor::BottomCenter,
        }
    }
}

/// Applies non-activating, topmost, optional click-through Win32 extended styles to a raw HWND.
#[cfg(target_os = "windows")]
pub fn apply_windows_overlay_style(hwnd_raw: isize, style: OverlayWindowStyle) {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::{
        GetWindowLongW, SetWindowLongW, SetWindowPos, GWL_EXSTYLE, HWND_TOPMOST, SWP_NOACTIVATE,
        SWP_NOMOVE, SWP_NOSIZE, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
        WS_EX_TRANSPARENT,
    };

    let hwnd = HWND(hwnd_raw as *mut core::ffi::c_void);
    unsafe {
        let mut ex = GetWindowLongW(hwnd, GWL_EXSTYLE) as u32;
        ex |= WS_EX_NOACTIVATE.0 | WS_EX_TOOLWINDOW.0;
        if style.always_on_top {
            ex |= WS_EX_TOPMOST.0;
        }
        if style.click_through {
            ex |= WS_EX_TRANSPARENT.0;
        }
        let _ = SetWindowLongW(hwnd, GWL_EXSTYLE, ex as i32);
        if style.always_on_top {
            let _ = SetWindowPos(
                hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
            );
        }
    }
}

#[cfg(not(target_os = "windows"))]
pub fn apply_windows_overlay_style(_hwnd_raw: isize, _style: OverlayWindowStyle) {}
