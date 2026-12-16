# OpenHinoVoice v1.0 Architecture

**Date:** 2026-12-16  
**Branch:** `feat/v1-major-update`  
**Status:** v1.0 Foundation Design

---

## 1. Executive Summary & v0.5.0 Pain Points

OpenHinoVoice v0.5.0 proved the core Japanese voice-input workflow (toggle recording, Edit mode, live captions, VAD segmentation, and `speech.cpp` v0.18.1 compatibility), but its monolithic single-crate architecture (`src/`) creates hard ceilings for latency, portability, and developer velocity:

| Area | v0.5.0 Bottleneck (Observed in `src/`) | v1.0 Architectural Fix |
| :--- | :--- | :--- |
| **Crate Structure** | Single binary/lib crate (`openhinovoice`) with 22 tightly coupled modules (`app.rs` ~3,800 LOC, `format.rs` ~2,000 LOC, `asr.rs` ~1,760 LOC) and 22 Win32 feature flags in root `Cargo.toml`. | Multi-crate Cargo Workspace separating platform-independent core, ASR/formatting engines, GPUI + M3E UI, Windows I/O, and Android FFI. |
| **ASR Transport** | Spawns external `speech.exe` child process (`src/asr.rs`), Base64-encodes 100 ms PCM16 slices (`3,200 B`) into JSON lines over OS stdin/stdout pipes, and defaults `keep_worker_minutes = 0`. | In-process zero-copy `PcmSlice<'_>` handoff to `ohv-haas-ternary` and `ohv-speech-ffi` (`speech.cpp` v0.18.1 C-FFI), eliminating process spawn, Base64, JSON, and pipe copies. |
| **Partial Recognition** | Polls every ~1 s by re-sending buffered PCM for partial captions (`partial_caption`). | Speculative streaming partial updates via `AsrBackend::push_audio`, emitting `PartialTranscript` with `stable_text` + `unstable_text` delta splits. |
| **Text Formatting** | Relies on synchronous/streaming HTTP (`ureq`) to cloud LLMs or local OpenAI-compatible HTTP daemons (`http://127.0.0.1:8080/v1`, up to 60 s cold load). | In-process deterministic `ohv-format-fast` (< 5 ms CPU) for Japanese punctuation, disfluency cleanup, and lexicon replacement. Cloud LLM kept strictly opt-in for high-context/Edit mode. |
| **GUI & Event Loop** | `eframe`/`egui` (`0.37`) settings + raw Win32 layered overlay driven by a `MsgWaitForMultipleObjectsEx` loop with `Arc<Mutex<...>>`. | Native GPU-accelerated **GPUI + Material 3 Expressive (M3E)** (`ohv-m3e-theme`, `ohv-ui-app`, `ohv-ui-overlay`) driven by lock-free `AppEvent` / `UiCommand` channels. |
| **Observability** | Ad-hoc `usage-log.jsonl` timestamps with no live latency feedback. | Microsecond-precision `StageTimer` + zero-allocation `LatencyRingBuffer` (p50/p95) powering a live GPUI latency pill. |

---

## 2. Explicit v1.0 Non-Negotiable Constraints

1. **NO WebView:** Zero Tauri, Electron, WebView2, or embedded browser engines. Desktop UI is 100% native Rust **GPUI + Material 3 Expressive (M3E)**; future Android UI is native Kotlin/Compose M3E calling into Rust via `ohv-mobile-ffi`.
2. **NO Push-to-Talk (長押し確定):** Hold-key-to-record/release-to-commit is explicitly excluded. v1.0 preserves the proven toggle-and-confirm ergonomics (`F8` start, `Enter` confirm, `Esc` cancel, second `Enter` raw bypass, VAD-assisted segmentation, and Edit mode).
3. **NO `llama-server`:** Zero local `llama-server` child processes or local HTTP LLM server management. Millisecond formatting runs in-process via `ohv-format-fast`; optional remote OpenAI-compatible APIs remain supported only when explicitly configured by the user.
4. **Backward-Compatible `config.toml`:** Existing user settings (`provider` IDs, `terms` lexicon, `[segment]` tuning, `theme = "hinomaru"`) remain readable and migratable without breaking existing installations.

---

## 3. Multi-Crate Cargo Workspace Architecture

### 3.1 Layer & Crate Map

```mermaid
graph TD
    subgraph Core["Platform-Independent Core (Pure Rust / C-FFI)"]
        CORE["ohv-core<br/>Events, Metrics, Pipeline Traits"]
        HAAS["ohv-haas-ternary<br/>Haas-ja-v1.0-Ternary 1.58-bit Engine"]
        SPEECH["ohv-speech-ffi<br/>speech.cpp v0.18.1 In-Process FFI"]
        FMT["ohv-format-fast<br/>Sub-5ms Deterministic JP Formatter"]
    end

    subgraph UI["Native GPUI + Material 3 Expressive UI"]
        THEME["ohv-m3e-theme<br/>M3E Tokens, Palettes, Spring Motion"]
        APP["ohv-ui-app<br/>GPUI Settings, Lexicon, History, Models"]
        OVL["ohv-ui-overlay<br/>GPUI HUD, Live Caption, Latency Pill"]
    end

    subgraph Platform["Platform Adapters & Bridges"]
        WIN["ohv-win-io<br/>Win32 Hooks, WASAPI, UIA, Paste, Tray"]
        MOB["ohv-mobile-ffi<br/>Android UniFFI / C-ABI Bridge"]
    end

    HAAS --> CORE
    SPEECH --> CORE
    FMT --> CORE

    APP --> THEME
    APP --> CORE
    OVL --> THEME
    OVL --> CORE

    WIN --> CORE
    MOB --> CORE
    MOB --> HAAS
    MOB --> SPEECH
    MOB --> FMT
```

### 3.2 Crate Responsibilities & Dependency Boundaries

| Layer | Crate | Responsibilities | Allowed Dependencies | Forbidden Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| **Core** | `ohv-core` | Lock-free `AppEvent`/`UiCommand` types, `StageTimer`, `UtteranceMetrics`, `LatencyRingBuffer` (p50/p95), zero-copy `PcmSlice<'_>`, `AsrBackend`/`TextFormatter`/`TextInjector` traits, `VoicePipeline` coordinator. | `std`, `serde` | `windows`, `gpui`, `eframe`, `cpal`, `ureq`, any C/C++ sys crate |
| **Core** | `ohv-haas-ternary` | Native inference adapter for `@studio_yebisu`'s `Haas-ja-v1.0-Ternary` (1.58-bit ternary weights, SIMD/AVX2/NEON/GPU kernels, streaming KV/encoder cache for speculative partials). | `ohv-core`, SIMD/compute backend | Win32, GPUI, HTTP |
| **Core** | `ohv-speech-ffi` | Safe Rust wrapper over `speech.cpp` v0.18.1 C API (`lib`/`dll` dynamic or static link), preserving `model.options` capability negotiation (`keywords` vs. unsupported models like Kanaria/ReazonSpeech). | `ohv-core`, `libc` / `libloading` | `std::process::Command` (`speech.exe` pipe), GPUI, Win32 |
| **Core** | `ohv-format-fast` | Ultra-fast deterministic Japanese post-processor: filler/disfluency stripping, rule/FST punctuation restoration, user `terms` lexicon canonicalization, optional Edit-mode cloud fallback interface. | `ohv-core`, `serde` | `llama-server`, GPUI, Win32 |
| **UI** | `ohv-m3e-theme` | Material 3 Expressive design system tokens: tonal color roles (including `hinomaru` and Windows adaptive light/dark), typography scale, shape corners, elevation, and expressive spring curves. | `gpui` (or color/math primitives) | Win32, ASR, audio |
| **UI** | `ohv-ui-app` | Native GPUI desktop application shell: settings dashboard, lexicon editor, recovery history, model catalog/downloader, and latency diagnostics view. | `ohv-core`, `ohv-m3e-theme`, `gpui` | WebView, `eframe`, direct Win32 audio |
| **UI** | `ohv-ui-overlay` | Native GPUI frameless always-on-top HUD: live waveform, `stable_text` + `unstable_text` streaming caption bar, Edit-mode preview pill, and **live latency pill** (`last` / `p50` / `p95` ms). | `ohv-core`, `ohv-m3e-theme`, `gpui` | WebView, `eframe`, ASR backends |
| **Platform** | `ohv-win-io` | Windows-only I/O: WASAPI/`cpal` capture into pre-allocated PCM ring buffer, low-level keyboard hook (`F8`/`Enter`/`Esc`), UIA caret & selection reader (Edit mode), clipboard/`SendInput` text injector, tray icon, startup registry, sound feedback. | `ohv-core`, `windows`, `cpal` | GPUI, `eframe`, ASR inference |
| **Platform** | `ohv-mobile-ffi` | Cross-platform C-ABI / UniFFI facade exporting `VoicePipeline`, `AppEvent` callbacks, and `LatencySummary` to Android (`InputMethodService` + Jetpack Compose M3E). | `ohv-core`, `ohv-haas-ternary`, `ohv-speech-ffi`, `ohv-format-fast` | `windows`, `gpui`, `ohv-win-io` |

---

## 4. End-to-End Millisecond Latency Budget

The latency clock starts at **voice-end** (either VAD silence close or user `Enter` confirm) and stops when the formatted Japanese text is committed into the target application.

- **CPU Target (Total E2E):** `< 150 ms`
- **GPU Target (Total E2E):** `< 60 ms`

| Pipeline Stage | Metric Field (`UtteranceMetrics`) | CPU Budget (ms) | GPU Budget (ms) | Engineering Mechanism |
| :--- | :--- | :---: | :---: | :--- |
| **1. Endpointing / Confirm** | `vad_close_ms` | `<= 10.0` | `<= 5.0` | Adaptive RMS/VAD endpointing or immediate `Enter` dispatch; no 100 ms polling sleep. |
| **2. Audio Handoff** | `audio_transfer_ms` | `<= 2.0` | `<= 1.0` | Zero-copy `PcmSlice<'_>` over pre-allocated lock-free ring buffer (`f32` 16 kHz mono). Eliminates Base64, JSON, and OS pipe overhead. |
| **3. ASR Tail Inference** | `asr_infer_ms` | `<= 120.0` | `<= 42.0` | In-process `Haas-ja-v1.0-Ternary` (1.58-bit weights) / `speech.cpp` v0.18.1 FFI with persistent loaded weights and speculative streaming pre-decode during speech so only the final tail frame is flushed at voice-end. |
| **4. Fast Formatting** | `format_ms` | `<= 5.0` | `<= 3.0` | In-process `ohv-format-fast` (deterministic filler removal, punctuation, lexicon replacement). Zero HTTP/LLM roundtrip on the fast path. |
| **5. Text Injection** | `paste_ms` | `<= 13.0` | `<= 9.0` | Fast Win32 clipboard swap + `SendInput` (or UIA direct insertion where supported) with minimal settle delay. |
| **Total Voice-End → Paste** | **`total_e2e_ms`** | **`<= 150.0`** | **`<= 60.0`** | Monitored per utterance by `StageTimer` and aggregated in `LatencyRingBuffer` (p50/p95). |

### Telemetry & GPUI Live Latency Pill

`ohv-core::metrics::StageTimer` instruments every stage with monotonic microsecond precision (`std::time::Instant`). Upon completion, `VoicePipeline` pushes `UtteranceMetrics` into a zero-allocation `LatencyRingBuffer` (default capacity: 64 utterances) and emits `AppEvent::LatencyMeasured { breakdown, summary }`. `ohv-ui-overlay` renders the live latency pill directly from `LatencySummary` (`last_e2e_ms`, `p50_e2e_ms`, `p95_e2e_ms`) with M3E tonal color coding:
- **Green / Tertiary:** `< 60 ms` (GPU target met)
- **Primary / Neutral:** `60–150 ms` (CPU target met)
- **Warning / Error:** `> 150 ms` (budget exceeded; tooltip expands the 5-stage `LatencyBreakdown`)

---

## 5. Threading & Lock-Free Data Flow

To guarantee zero UI jank and deterministic sub-millisecond handoffs, v1.0 strictly separates threads and bans `Arc<Mutex<...>>` on the hot audio/ASR path:

1. **Audio Capture Thread (`ohv-win-io` / Android Oboe):** Writes 16 kHz mono `f32` frames into a lock-free SPSC ring buffer. No heap allocations, no locks.
2. **Pipeline Worker Thread (`ohv-core::VoicePipeline`):**
   - Consumes zero-copy `PcmSlice<'_>` windows from the audio ring buffer.
   - Feeds incremental windows to `AsrBackend::push_audio` for speculative `PartialTranscript` updates.
   - Receives `UiCommand`s over a lock-free channel (`F8` start, `Enter` confirm, `Esc` cancel).
   - Executes `finalize_utterance` → `TextFormatter::format` → `TextInjector::inject`, emitting `AppEvent`s via the non-blocking `EventSink` trait.
3. **GPUI Render Thread (`ohv-ui-app`, `ohv-ui-overlay`):**
   - Drains `AppEvent`s on frame wake-up and updates M3E overlay/window state at native display refresh rate.
   - Sends user actions as `UiCommand`s without blocking on ASR or I/O.

### Edit Mode Safety Invariant (Preserved from `src/state.rs`)

When recording in `Editing` mode (triggered by starting recording while text is selected):
- A second `Enter` during `EditRecognizing` or `EditFormatting` is **ignored** so the spoken instruction is never pasted over the user's selected text.
- If formatting fails in Edit mode, `VoicePipeline` emits `NoticeCode::EditUnavailable` and **never** falls back to pasting the raw spoken instruction.

---

## 6. Build Optimization & Remote Compute Strategy

Because compiling monolithic Rust + Win32 + GUI binaries locally caused laptop OOM crashes, the v1.0 workspace is designed for low-RAM incremental builds and remote compilation:

- **Workspace Isolation:** `ohv-core` has only `serde` as a dependency and compiles in < 2 s on any machine. UI crates (`ohv-ui-*`) never pull in C++ FFI or `windows`; `ohv-win-io` never pulls in GPUI.
- **Fast Linkers & Caching:** Configure `sccache` and `lld-link` / `mold` in remote build profiles; avoid `lto = true` + `codegen-units = 1` during development builds (reserve for release artifacts).
- **Remote Build Workflow:** Heavy full-workspace builds, cross-compilation, and test suites execute on remote compute (e.g., ColabCLI / cloud runners), while local edits remain lightweight and focused.

---

## 7. Phased Migration Plan (v0.5.0 → v1.0)

1. **Phase 1 (Current):** Establish `docs/v1/architecture.md` and `crates/ohv-core` (`events`, `metrics`, `pipeline`) without disturbing existing `src/` or root `Cargo.toml`.
2. **Phase 2 (Engines):** Implement `crates/ohv-haas-ternary`, `crates/ohv-speech-ffi` (v0.18.1 in-process C-FFI), and `crates/ohv-format-fast`.
3. **Phase 3 (Native GPUI + M3E):** Build `crates/ohv-m3e-theme`, `crates/ohv-ui-overlay` (with live latency pill), and `crates/ohv-ui-app`.
4. **Phase 4 (Platform Cutover):** Extract Windows modules from `src/` into `crates/ohv-win-io`, promote root `Cargo.toml` to a Cargo Workspace, retire `eframe` and `speech.exe` pipe IPC, and wire `crates/ohv-mobile-ffi` for Android.
