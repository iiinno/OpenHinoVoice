# OpenHinoVoice v1.0 — GPUI + Material 3 Expressive (M3E) Design System

**Date:** 2026-12-16  
**Crate:** `crates/ohv-m3e-theme`  
**UI Runtime:** Pure Native Rust **GPUI `0.3.0`** (`zed-industries/gpui`, zero WebView, 60–120fps GPU-accelerated)  
**Parity Target:** 1-to-1 token parity with **Android Jetpack Compose Material 3 Expressive** (`MotionScheme.expressive()`)

## 1. Visual Language
- **Vibrant Tonal Surfaces**: 5-tier tonal container hierarchy (`SurfaceContainerLowest` → `SurfaceContainerHighest`) + dynamic Windows Accent seed generation (`M3EColorScheme::from_seed`).
- **Expressive Shape Morphing**: `ExtraSmall (4px)` → `Full (9999px)` pill; active recording morphs smoothly from squircle (`16px`) to capsule pill (`Full`).
- **Spring Physics Motion (`motion.rs`)**: Damped harmonic springs matching Jetpack Compose `MotionScheme.expressive()` (`ExpressiveFastSpatial` $k=800, \zeta=0.6$; `ExpressiveDefaultSpatial` $k=380, \zeta=0.8$; critically damped `Effects` $\zeta=1.0$).
- **Japanese-First Typography**: `"BIZ UDPGothic"` / `"Yu Gothic UI"` / `"Noto Sans JP"` paired with `"JetBrains Mono"` for latency telemetry (`ms`).

## 2. Reusable GPUI `RenderOnce` Components (`components.rs`)
- `M3Button` (`Filled`, `Tonal`, `Outlined`, `Text`, `ExpressiveFab`)
- `M3Card` (`Elevated`, `Filled`, `Outlined`)
- `M3Switch`, `M3Slider`, `M3SegmentedButton`, `M3Chip`, `M3LatencyBadge`, `M3NavigationRail`
