# OpenHinoVoice v1.0 — GPUI + M3E Desktop Application (`ohv-ui-app`)

**Date:** 2026-12-16  
**Crate:** `crates/ohv-ui-app`  
**UI Stack:** Native Rust **GPUI `0.3.0`** + `ohv-m3e-theme` (zero WebView, zero Push-to-Talk, zero `llama-server`).

## 1. Screen Architecture (M3E Navigation Rail)
- **ダッシュボード (`Dashboard`)**: Expressive status hero card, live latency breakdown badges (`VAD`, `ASR`, `Format`, `Paste`, `Total`), active model indicator, recent utterances with 1-click copy.
- **モデルハブ (`Models`)**: `Haas-ja-v1.0-Ternary` (166.5 MiB, recommended default) + `speech.cpp` v0.18.1 catalog (`haas-ja-v1.0`, `haas-ja-v1.0-dialogue`, `kanaria-v1.0`, `reazonspeech-v2`, `silero-vad`) with disk/RAM/keyword badges and 1-click switch.
- **音声・VAD設定 (`Settings`)**: Mic selector, PR #22 VAD sensitivity sliders (`preroll_ms`, `silence_close_ms`, `speech_ratio`, `min_speech_rms`), Silero-VAD hybrid toggle, Tier-0 formatting toggles, and theme switcher (Dark / Light).
- **履歴 (`History`)**: Filterable dictation history with millisecond latency tags and instant re-copy.
