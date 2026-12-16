//! 0.0ms hot-path active-window context cache driven asynchronously by foreground events.

use std::sync::RwLock;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum AppProfile {
    #[default]
    General,
    Code,
    Chat,
    Email,
    Browser,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ActiveAppContext {
    pub process_name: String,
    pub window_title: String,
    pub profile: AppProfile,
}

/// Thread-safe foreground context cache updated off the hot path (0ms read latency).
pub struct ForegroundContextCache {
    current: RwLock<ActiveAppContext>,
}

impl Default for ForegroundContextCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ForegroundContextCache {
    pub fn new() -> Self {
        Self {
            current: RwLock::new(ActiveAppContext::default()),
        }
    }

    pub fn update(&self, process_name: impl Into<String>, window_title: impl Into<String>) {
        let proc = process_name.into();
        let title = window_title.into();
        let profile = classify_process(&proc, &title);
        if let Ok(mut guard) = self.current.write() {
            *guard = ActiveAppContext {
                process_name: proc,
                window_title: title,
                profile,
            };
        }
    }

    pub fn snapshot(&self) -> ActiveAppContext {
        self.current
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

pub fn classify_process(process_name: &str, window_title: &str) -> AppProfile {
    let p = process_name.to_ascii_lowercase();
    let t = window_title.to_ascii_lowercase();
    if p.contains("code")
        || p.contains("cursor")
        || p.contains("zed")
        || p.contains("idea")
        || p.contains("windowsterminal")
        || p.contains("wezterm")
    {
        AppProfile::Code
    } else if p.contains("slack")
        || p.contains("discord")
        || p.contains("teams")
        || p.contains("line")
    {
        AppProfile::Chat
    } else if p.contains("outlook") || p.contains("thunderbird") || t.contains("gmail") {
        AppProfile::Email
    } else if p.contains("chrome") || p.contains("msedge") || p.contains("firefox") {
        AppProfile::Browser
    } else {
        AppProfile::General
    }
}
