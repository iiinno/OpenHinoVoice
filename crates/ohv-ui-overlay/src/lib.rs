//! GPUI 60–120fps Material 3 Expressive Floating Voice Overlay Pill.

pub mod pill;
pub mod waveform;
pub mod win_layer;

pub use pill::{OverlayState, VoiceOverlayPill};
pub use waveform::ReactiveWaveform;
pub use win_layer::{OverlayAnchor, OverlayWindowStyle};
