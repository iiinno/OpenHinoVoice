//! OpenHinoVoice v1.0 — Material 3 Expressive (M3E) Design System for GPUI 0.3.

pub mod components;
pub mod icons;
pub mod motion;
pub mod tokens;

pub use components::{
    M3Button, M3ButtonVariant, M3Card, M3CardVariant, M3Chip, M3IconButton, M3LatencyBadge,
    M3NavigationRail, M3RailDestination, M3SegmentedButton, M3Slider, M3Switch,
};
pub use icons::{IconKind, M3Icon};
pub use motion::{MotionScheme, SpringPreset, SpringSpec, SpringState};
pub use tokens::{
    M3EColorScheme, M3EElevation, M3EShape, M3ETheme, M3ETypeStyle, M3ETypography, ThemeMode,
};
