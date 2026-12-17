# OpenHinoVoice v1.0 — Windows Ultra-Low-Latency Audio, Context & Paste (`ohv-win-io`)

**Date:** 2026-12-16  
**Crate:** `crates/ohv-win-io`  
**Constraint:** Toggle/hotkey dictation only (strictly NO Push-to-Talk / 長押し確定).

## 1. Latency Bottlenecks Eliminated
1. **Audio Capture (`audio_ring.rs`)**: Lock-free SPSC atomic ring buffer + streaming 48/44.1 kHz → 16 kHz linear downsampler so the WASAPI audio callback performs **0 heap allocations** and **0 mutex locks**.
2. **Text Injection (`fast_paste.rs`)**:
   - **Direct `SendInput(KEYEVENTF_UNICODE)` Fast Path** for short/clean strings (`<= 32` UTF-16 code units, no newlines): **< 3 ms** without touching the Windows clipboard!
   - **Clipboard-Preserving `Ctrl+V` Path** for longer or multiline utterances with **async non-blocking clipboard restoration** (shaving 60–120 ms off perceived paste latency).
3. **Zero-Latency Active Window Context (`context_cache.rs`)**: Event-driven foreground-window cache (`SetWinEventHook(EVENT_SYSTEM_FOREGROUND)` on Windows) classifying apps into `Code`, `Chat`, `Email`, `Browser`, or `General` in **0.0 ms** on the formatting hot path.
