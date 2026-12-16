# OpenHinoVoice v1.0 — Android Native IME & Material 3 Expressive (M3E) Bridge Specification

**Date:** 2026-12-16  
**Branch:** `feat/v1-major-update`  
**Crate:** `crates/ohv-mobile-ffi`  
**Design Tokens:** `crates/ohv-mobile-ffi/tokens/m3e_tokens.json`

---

## 1. Architecture Goals & Non-Negotiable Constraints

OpenHinoVoice v1.0 establishes a single Rust voice core shared between **Windows (GPUI + M3E)** and **Android (native `InputMethodService` + Jetpack Compose M3E)**.

- **Strictly Native UI:** Zero WebView, zero Tauri/Electron, zero embedded browser engines on either Windows or Android.
- **Tap-to-Toggle / Hands-Free VAD Commit (No Push-to-Talk):** Android IME dictation starts on a single tap of the expressive voice FAB and commits via VAD silence detection or an explicit tap on the done button. Push-to-Talk (hold-to-speak) is explicitly excluded in v1.0.
- **Zero `llama-server`:** Formatting runs deterministically in milliseconds via `ohv-format-fast` + user lexicon replacement (`replace_explicit`), with optional cloud formatting only when explicitly configured by the user.
- **Offline-First & Private:** Full Japanese voice recognition and deterministic formatting operate 100% on-device with no network requirement after the initial model pack fetch.

```text
+-----------------------------------------------------------------------+
| Android IME Host (Kotlin / Jetpack Compose + Material 3 Expressive)   |
|  - OhvInputMethodService (InputMethodService + LifecycleOwner)        |
|  - AudioRecord (16 kHz mono PCM16, 20-40 ms frames, VOICE_RECOGNITION)|
|  - Compose M3E Voice Strip, Waveform Bars, Lexicon/Candidate Chips    |
|  - InputConnection.setComposingText() / commitText()                  |
+----------------------------------+------------------------------------+
                                   | UniFFI (Kotlin) / JNI C-ABI
                                   v
+-----------------------------------------------------------------------+
| libohv_mobile_ffi.so (aarch64-linux-android via cargo-ndk)            |
|  - HandleRegistry (u64 opaque handles, RwLock<HashMap<u64, Arc<_>>>)  |
|  - MobileVoiceEngine (Mutex-guarded PCM ring, VAD/RMS, telemetry)     |
|  - Embedded M3E_TOKENS_JSON (single source of truth)                  |
+----------------------------------+------------------------------------+
                                   | Workspace Rust Crates (no Win32/GPUI)
           +-----------------------+-----------------------+
           v                       v                       v
  +-----------------+    +--------------------+   +-------------------+
  |    ohv-core     |    |  ohv-haas-ternary  |   |  ohv-format-fast  |
  | state, lexicon, |    | Haas-ja-v1.0-Tern. |   | deterministic JP  |
  | framing, config |    | 166 MiB Apache-2.0 |   | punct + lexicon   |
  |                 |    | ARM NEON LUT-GEMV  |   | (< 5 ms, no LLM)  |
  +-----------------+    +--------------------+   +-------------------+
```

---

## 2. Why `Haas-ja-v1.0-Ternary` Makes On-Device Android Voice Keyboards Viable

Traditional local ASR models (Whisper Large/Medium or GGUF-quantized general LLMs) fail inside an Android `InputMethodService` because Android aggressively kills IME processes that exceed ~300–400 MiB RSS or spike thermals during background keyboard sessions.

`Haas-ja-v1.0-Ternary` (1.58-bit ternary weights, **Apache-2.0**) solves all three mobile constraints simultaneously:

| Constraint | Legacy Local ASR / `llama-server` | `Haas-ja-v1.0-Ternary` + `ohv-format-fast` |
|---|---|---|
| **Disk Footprint** | 800 MiB – 3.5 GiB | **166 MiB** on disk (fits cleanly in Play Asset Delivery fast-follow pack) |
| **Licensing** | Mixed / restrictive weights | **Apache-2.0** (commercial & OSS redistribution safe) |
| **Peak IME RSS** | 900 MiB+ (triggers Android `onTrimMemory` kill) | **~220–280 MiB** steady-state inference RSS |
| **Compute Kernel** | FP16/INT8 GEMV + heavy dequantization | **ARM NEON LUT-GEMV** (`vqtbl1q_u8` + `vdotq_s32` / `vmlal_s16`) |
| **End-of-Utterance Latency** | 600–2,500 ms | **Target < 200 ms** on Snapdragon 7/8 & Tensor SoCs (`RTF < 0.15x`) |
| **Post-Processing** | Local LLM (`llama-server`, +1–3 s, +2 GiB RAM) | **`ohv-format-fast`** deterministic JP punctuation & lexicon (**< 5 ms**) |

### ARM NEON LUT-GEMV Advantage on `aarch64-linux-android`

1. **Zero Floating-Point Weight Dequantization:** Ternary weights $\{-1, 0, +1\}$ pack 4 weights per byte (or 5 trits per byte) and precompute small activation sums into L1-resident 16-entry lookup tables queried via NEON `vqtbl1q_u8`.
2. **Memory-Bandwidth Relief:** Mobile LPDDR5/LPDDR5X bandwidth is the primary bottleneck for single-utterance (batch = 1) speech inference. Compressing weights to 166 MiB cuts DRAM traffic by ~8×–10× vs. FP16, reducing both latency and battery drain per utterance.
3. **Thermal Sustainability:** Lower DRAM + ALU energy keeps the SoC off thermal throttling during multi-minute continuous dictation sessions.
4. **Thread Scheduling:** `EngineConfig.threads = 0` auto-pins inference to big/performance cores (e.g., 2–4 threads on Cortex-X / A7xx) rather than saturating efficiency cores, avoiding Android UI jank on the Compose render thread.

---

## 3. Cross-Compilation Pipeline (`cargo-ndk` + `UniFFI`)

> **Build Location Policy:** Never run `cargo`, `cargo-ndk`, or `uniffi-bindgen` on the user's laptop. All Android cross-compilation runs in **ColabCLI** or **GitHub Actions** Linux runners with `sccache`.

### 3.1 Target Matrix

| Android ABI | Rust Target Triple | NDK API | Priority | Notes |
|---|---|---|---|---|
| `arm64-v8a` | `aarch64-linux-android` | 26+ (Android 8.0) | **Primary** | Enables ARMv8.2-A NEON + `dotprod` LUT-GEMV |
| `x86_64` | `x86_64-linux-android` | 26+ | Dev / CI | Android Emulator automated instrumentation tests |
| `armeabi-v7a` | `armv7-linux-androideabi` | 26+ | Optional | Legacy 32-bit devices (scalar/NEON fallback) |

### 3.2 Remote CI / ColabCLI Build Commands

```bash
# 1. Install targets and tooling (once in CI container / ColabCLI image)
rustup target add aarch64-linux-android x86_64-linux-android
cargo install cargo-ndk uniffi_bindgen

# 2. Build stripped shared libraries with NEON LUT-GEMV & UniFFI enabled
RUSTFLAGS="-C target-feature=+neon,+dotprod" \
cargo ndk \
  -t arm64-v8a \
  -t x86_64 \
  --platform 26 \
  -o android/app/src/main/jniLibs \
  build --release -p ohv-mobile-ffi --features "c-abi,uniffi-bindings,haas-ternary,fast-format"

# 3. Generate Kotlin UniFFI bindings from the compiled cdylib
uniffi-bindgen generate \
  --library android/app/src/main/jniLibs/arm64-v8a/libohv_mobile_ffi.so \
  --language kotlin \
  --out-dir android/app/src/main/java/dev/openhinovoice/ffi
```

### 3.3 FFI Safety & Threading Contract (`ohv-mobile-ffi`)

`crates/ohv-mobile-ffi` exposes two equivalent surfaces backed by the same `MobileVoiceEngine`:

1. **C-ABI (`c-abi`, default):** Uses a process-global `HandleRegistry` (`RwLock<HashMap<u64, Arc<MobileVoiceEngine>>>`) issuing monotonic non-zero `u64` handles (`ohv_engine_create`, `ohv_engine_destroy`, `ohv_push_pcm_chunk`, `ohv_finish_utterance`, `ohv_cancel_utterance`, `ohv_set_lexicon_json`, `ohv_get_latency_stats_json`, `ohv_get_m3e_tokens_json`, `ohv_string_free`).
   - Eliminates raw-pointer UAF and double-free bugs when Android tears down or restarts `InputMethodService`.
   - Every Rust-allocated UTF-8 JSON string must be freed via `ohv_string_free`.
2. **UniFFI (`uniffi-bindings`, opt-in):** Exposes `MobileVoiceEngine` directly as a Kotlin `AutoCloseable` object with idiomatic `Result` / exception mapping, eliminating manual pointer freeing in Kotlin IME code.

---

## 4. Native Android IME (`InputMethodService`) Integration

### 4.1 Hosting Jetpack Compose inside `InputMethodService`

`InputMethodService` does not provide a `LifecycleOwner` or `SavedStateRegistryOwner` out of the box. `OhvInputMethodService` wraps its root `ComposeView` with:
- A service-scoped `LifecycleRegistry` (transitioning `CREATED → STARTED → RESUMED` in `onWindowShown()` and `PAUSED → STOPPED` in `onWindowHidden()`).
- `SavedStateRegistryController` + `ViewModelStoreOwner` attached to `window.window.decorView` via `setViewTreeLifecycleOwner` / `setViewTreeSavedStateRegistryOwner`.
- `onTrimMemory(TRIM_MEMORY_RUNNING_LOW)` hook that drops idle model scratch buffers (retaining the mmap'd 166 MiB read-only weight file) so Android keeps the IME resident.

### 4.2 Audio Capture & Utterance Lifecycle

1. **Start (Tap-to-Toggle):** User taps the M3E expressive mic FAB. Service verifies `RECORD_AUDIO` permission (routing to a minimal native Compose permission activity if absent), opens `AudioRecord` (`MediaRecorder.AudioSource.VOICE_RECOGNITION`, `16_000 Hz`, `CHANNEL_IN_MONO`, `ENCODING_PCM_16BIT`), and starts a high-priority `Dispatchers.IO` coroutine.
2. **Streaming Ingestion:** Every 20–40 ms (`320–640` samples), the capture coroutine calls `engine.push_pcm_chunk(samples)` and feeds frame RMS into the Compose M3E waveform state flow (60/120 Hz spring-interpolated bars).
3. **Commit:** On VAD end-of-speech or user tap on the Done action:
   - `AudioRecord.stop()` releases the microphone immediately.
   - `engine.finish_utterance()` returns `UtteranceResult { raw_text, formatted_text, asr_latency_ms, format_latency_ms, total_latency_ms }`.
   - IME calls `currentInputConnection?.commitText(result.formatted_text, 1)` and surfaces an undo / raw-text toggle chip in the candidate bar.
4. **Cancel:** Tapping Cancel or dismissing the keyboard calls `engine.cancel_utterance()` and clears any composing text without writing to history.

### 4.3 Lexicon Synchronization

The user's terminology dictionary (`Vec<LexiconTerm>` matching desktop `src/lexicon.rs::Term`: `canonical`, `replace_from`, `hint`) is stored locally in JSON and pushed to Rust via `set_lexicon_json()` on IME startup and whenever edited in the native Compose settings screen. Longest-match, single-pass non-recursive replacement runs identically on Windows and Android.

---

## 5. Shared M3E Design Token Pipeline (`m3e_tokens.json`)

`crates/ohv-mobile-ffi/tokens/m3e_tokens.json` is the **single canonical source of truth** for OpenHinoVoice's Material 3 Expressive visual language, anchored to the product brand seed **`#BC002D` (Hino Crimson)** from `assets/branding/manifest.json`.

```text
crates/ohv-mobile-ffi/tokens/m3e_tokens.json  (Canonical Source of Truth)
        │
        ├──► Windows GPUI (crates/ohv-ui-gpui)
        │      - Embedded via include_str! / build.rs typed codegen
        │      - Maps hex → gpui::Rgba, shapeDp → gpui::px(),
        │        springs → critically/under-damped spring integrator
        │      - Font stack: BIZ UDPGothic / Yu Gothic UI / Segoe UI Variable
        │
        └──► Android Jetpack Compose M3E (android/app)
               - Gradle codegen task emits OhvM3eTokens.kt
               - Maps color.light / color.dark → ColorScheme
               - Optional Android 12+ Material You surface blend while
                 locking semantic.recording (#BC002D / #FF8094) for brand clarity
               - Maps motion.springs → androidx.compose.animation.core.spring(
                   dampingRatio = ..., stiffness = ...
                 )
               - Font stack: Noto Sans CJK JP / Roboto Flex
```

### Cross-Platform State Parity

| Voice State | Semantic Color (Light / Dark) | Shape / Motion Token | Desktop GPUI Overlay | Android Compose IME |
|---|---|---|---|---|
| **Idle** | `#33363D` / `#E7EAF0` | `micFabExpressive` (20dp) | Collapsed pill / tray idle | Expressive rounded-square mic FAB |
| **Recording** | `#BC002D` / `#FF8094` | `micFabRecordingMorph` (`full`) + `expressiveFastSpatial` | Expanding crimson pill + live waveform | FAB morphs to pill + live waveform strip |
| **Recognizing** | `#596471` / `#BFC7D2` | `overlayStateTransition` (`expressiveDefaultSpatial`) | Subtle shimmer + elapsed ms | Composing text preview + progress bar |
| **Formatting** | `#755A2F` / `#E5C18D` | `colorToneCrossfade` (`expressiveFastEffects`) | Amber-gold accent badge | Candidate bar formatting indicator |
| **Editing** | `#7B3F8C` / `#DFB8EB` | `expressiveDefaultSpatial` | Selection head + edit instruction pill | Highlighted selection rewrite chip |
| **Error / Warning** | `#A64A00` / `#FFBD66` | `standardFastEffects` | Non-blocking error pill (no fake paste) | Inline retry / mic-permission chip |

Accessibility: When Windows `SPI_GETCLIENTAREAANIMATION == false` or Android `Settings.Global.TRANSITION_ANIMATION_SCALE == 0f`, both platforms replace spring physics with `motion.reducedMotionFallbackMs` (`80 / 150 / 220 ms` crossfades).

---

## 6. Performance, Memory & Packaging Budgets (Android Target)

| Metric | Target Budget | Measurement Method |
|---|---|---|
| Base APK size (excluding model pack) | **≤ 12 MiB** (`arm64-v8a` split) | Gradle `assembleRelease` APK analyzer |
| `Haas-ja-v1.0-Ternary` model pack | **166 MiB** (on-demand / Play Asset Delivery) | SHA-256 verified asset pack |
| IME idle RSS (model mmap'd, inactive) | **≤ 90 MiB** | `adb shell dumpsys meminfo` |
| IME active inference peak RSS | **≤ 280 MiB** | `adb shell dumpsys meminfo` during 15 s utterance |
| `push_pcm_chunk` (40 ms frame) | **< 0.5 ms** | `ohv_get_latency_stats_json` / systrace |
| End-of-utterance → `commitText()` | **< 200 ms** (p50), **< 350 ms** (p95) | Instrumented IME benchmark on mid-range ARM64 |
| Compose IME frame time (waveform) | **≤ 8.3 ms** (120 Hz) / **≤ 16.6 ms** (60 Hz) | `FrameMetricsAggregator` |
