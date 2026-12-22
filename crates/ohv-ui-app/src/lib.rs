//! GPUI + Material 3 Expressive Desktop App Shell & Views for OpenHinoVoice v1.0.

pub mod shell;
pub mod text_input;
pub mod views;

pub use shell::{
    AppRoute, AvailableModel, ChatGptAuthState, DesktopAppShell, DesktopAppState, DesktopCommand,
    DisplaySettingsState, FormatSettingsState, FormatTextField, HistoryFilter, HistoryItem,
    InputSettingsState, ModelCardState, VadSettingsState,
};
pub use text_input::{TextInput, TextInputEvent, TextInputState};
