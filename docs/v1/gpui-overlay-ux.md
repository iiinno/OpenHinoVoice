# OpenHinoVoice v1.0 — GPUI Floating Voice Overlay (`ohv-ui-overlay`)

**Date:** 2026-12-16  
**Crate:** `crates/ohv-ui-overlay`  
**Constraints:** Pure native GPUI `0.3.0`, zero WebView, zero Push-to-Talk state, zero focus stealing on Windows (`WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST`).

## 1. M3E Expressive Floating Pill State Machine
- `Idle`: Hidden or ultra-minimal `12px` indicator dot.
- `Listening`: Expands via `ExpressiveDefaultSpatial` spring (`k=380, ζ=0.8`) into vibrant tonal pill (`280–420px`) with 60–120fps multi-bar reactive waveform + live partial transcript ticker.
- `Transcribing`: Compact pulse morph while Haas/speech.cpp finalizes.
- `Committed`: Crisp checkmark flash + monospace total latency badge (e.g. `42ms`) + auto-fade.
- `Error`: Error-container pill with concise Japanese status message.
