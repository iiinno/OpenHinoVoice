# OpenHinoVoice v1.0 — End-to-End Integration Roadmap & Release Gate Plan

**Date:** 2026-12-16  
**Local Branch:** `feat/v1-major-update`  
**Baseline:** `v0.5.0` (`main` + PR #22 VAD/preroll + PR #23 `speech.cpp` v0.18.1 compatibility)

---

## 1. Standing Engineering Policies (Applies to Every Phase)

1. **Zero Local Heavy Rust Builds:** Never run `cargo build`, `cargo check`, `cargo test`, `cargo clippy`, or release packaging on the user's laptop (prevents OOM crashes). All compilation, linting, tests, and benchmarks execute on **ColabCLI** or **GitHub Actions** runners.
2. **No Premature Push:** Keep all v1.0 integration commits strictly local on `feat/v1-major-update` until every gate below is green and the user gives an explicit **green light** for the single-shot v1.0 push and release.
3. **Hard Product Boundaries:**
   - Strictly native **GPUI + Material 3 Expressive (M3E)** on Windows and **Jetpack Compose M3E** on Android (**zero WebView**).
   - **No Push-to-Talk** (keep tap-to-toggle / hotkey + Enter / VAD commit).
   - **No `llama-server`** (use `Haas-ja-v1.0-Ternary` + `ohv-format-fast` for millisecond-level local latency).
4. **Measurement Integrity (`AGENTS.md`):** Never run UI and ASR performance measurements concurrently. Never count simulated `Replay` or `SendInput` return codes as proof of real text insertion.

---

## 2. The 10 v1.0 Workstreams

| WS | Workstream | Primary Crate / Path | Owner Deliverable |
|---|---|---|---|
| **WS1** | Workspace Architecture & Core Extraction | `crates/ohv-core` | Platform-agnostic state machine, lexicon, config, history, VAD/PCM framing |
| **WS2** | `Haas-ja-v1.0-Ternary` + `speech.cpp` v0.18.1 | `crates/ohv-haas-ternary` | 166 MiB Apache-2.0 ternary ASR engine, AVX2/NEON LUT-GEMV, `model.options` compat |
| **WS3** | Millisecond Fast Formatter | `crates/ohv-format-fast` | Deterministic JP punctuation, filler cleanup, explicit lexicon (< 5 ms; optional cloud) |
| **WS4** | Native GPUI + M3E Desktop UI | `crates/ohv-ui-gpui` | Floating voice pill overlay, M3E settings window, lexicon editor (replaces `eframe`) |
| **WS5** | Shared M3E Design System & Branding | `crates/ohv-mobile-ffi/tokens/m3e_tokens.json`, `assets/branding/` | Canonical `#BC002D` M3E tokens, spring physics, tray icons, sound presets |
| **WS6** | Windows Platform & Core Text Insertion | `crates/ohv-win32` | Global hotkey hook, WASAPI capture, UIA selection/Edit mode, real clipboard + EDIT paste |
| **WS7** | Android / Cross-Platform FFI Bridge | `crates/ohv-mobile-ffi`, `docs/v1/android-m3e-bridge.md` | C-ABI + UniFFI `MobileVoiceEngine`, `cargo-ndk` ARM64 spec, Compose M3E IME bridge |
| **WS8** | Build Optimization & Remote Compute | `.cargo/config.toml`, `scripts/`, ColabCLI, `.github/workflows/` | Workspace crate splitting, `sccache`, `lld`, ColabCLI remote verify loop |
| **WS9** | Benchmark Harness & Telemetry Gates | `scripts/verify*.ps1`, `reports/perf/` | Isolated ASR & GPUI perf suites, E2E Enter-to-paste latency, RSS/VRAM gates |
| **WS10** | Docs, Migration & Single-Shot Release | `README*.md`, `docs/releases/v1.0.0.md`, `THIRD_PARTY_LICENSES.txt` | v0.5.0 → v1.0 config migration, Apache-2.0 Haas notice, SHA256SUMS, release checklist |

---

## 3. Phased Integration Plan

### Phase 0: Pre-Cutover Spec & Crate Freeze (Current Stage)
- All 10 workstreams land their isolated crates, tokens, scripts, and specifications on local `feat/v1-major-update` without modifying legacy `src/` or root `Cargo.toml`.
- Cross-check interface contracts:
  - `ohv-core::LexiconTerm` matches `ohv-mobile-ffi::LexiconTerm` and legacy `src/lexicon.rs::Term`.
  - `ohv-ui-gpui` and `ohv-mobile-ffi` both consume `crates/ohv-mobile-ffi/tokens/m3e_tokens.json` with zero duplicated hex values.
  - `ohv-haas-ternary` exposes a clean synchronous/streaming `transcribe_f32(&[f32])` trait consumable by both `ohv-win32` and `ohv-mobile-ffi`.

### Phase 1: Root Workspace Cutover (`Cargo.toml` Migration)
Executed in a single dedicated cutover commit on local `feat/v1-major-update`:
1. Convert root `Cargo.toml` into a Cargo workspace with `[workspace.dependencies]` and explicit members:
   ```toml
   [workspace]
   resolver = "2"
   members = [
       "crates/ohv-core",
       "crates/ohv-haas-ternary",
       "crates/ohv-format-fast",
       "crates/ohv-ui-gpui",
       "crates/ohv-win32",
       "crates/ohv-mobile-ffi",
       "crates/ohv-app", # thin Windows binary entrypoint producing openhinovoice.exe
   ]
   ```
2. Wire `ohv-mobile-ffi` feature hooks (`haas-ternary = ["dep:ohv-haas-ternary"]`, `fast-format = ["dep:ohv-format-fast"]`) so Android and Windows share 100% of ASR and formatting code.
3. Remove legacy `eframe` / `glow` dependencies from the desktop binary once `ohv-ui-gpui` passes feature parity.
4. Preserve `[package.metadata.winresource]` and `[profile.release]` (`opt-level = 2`, `lto = "thin"` for fast CI or `true` for release, `strip = true`, `panic = "abort"`).
5. Verify zero prohibited dependencies (`webview2`, `tauri`, `wry`, `llama-server` process spawns, or Push-to-Talk key-hold states) exist anywhere in `Cargo.lock`.

### Phase 2: ColabCLI & Remote Compute Verification Loop
Because local laptop builds are prohibited, every iteration after Phase 1 runs through the remote verification loop:

1. **Bundle Local Delta (Laptop, lightweight):**
   - Pack tracked + untracked workspace files via `git archive` / `tar` (excluding `target/`, `releases/`, `video/`, `reports/`), keeping transfer size `< 10 MiB`.
2. **Remote Linux Verification (ColabCLI with `sccache` + `lld`):**
   - Upload bundle to ColabCLI worker with persistent `SCCACHE_DIR` and `CARGO_TARGET_DIR`.
   - Run platform-independent crate suite:
     - `cargo check --workspace --exclude ohv-win32 --exclude ohv-app`
     - `cargo test -p ohv-core -p ohv-haas-ternary -p ohv-format-fast -p ohv-mobile-ffi`
     - `cargo clippy --workspace --exclude ohv-win32 --exclude ohv-app -- -D warnings`
   - Run Android cross-compile smoke check:
     - `cargo ndk -t arm64-v8a --platform 26 build --release -p ohv-mobile-ffi --features "c-abi,uniffi-bindings,haas-ternary,fast-format"`
   - Pull back compact JSON logs (`result.json`, clippy diagnostics) to laptop for inspection.
3. **Windows Target Verification (GitHub Actions / Windows Runner — only when staging branch or release green light is approved):**
   - Full Windows MSVC build (`x86_64-pc-windows-msvc`) with `sccache` + `lld-link`.
   - Run `pwsh -NoProfile -File scripts/verify.ps1 -Mode Fast` first, then `-Mode Full`.

### Phase 3: Benchmark Gates & Performance Sign-Off
Run ASR benchmarks and GPUI UI benchmarks **in separate passes** (never concurrently) and record target path + hardware conditions alongside every figure:

| Gate ID | Subsystem | Metric | Pass Threshold | Blocking? |
|---|---|---|---|---|
| **G1** | ASR (`Haas-ja-v1.0-Ternary`) | End-of-utterance ASR latency (3–5 s JP utterance, CPU AVX2) | **< 150 ms** (p50), **< 250 ms** (p95) | Yes |
| **G2** | Formatter (`ohv-format-fast`) | Deterministic JP punctuation + lexicon pass | **< 5 ms** (p99) | Yes |
| **G3** | Desktop E2E | Real Enter → actual target EDIT paste latency (local offline) | **< 220 ms** (p50) | Yes |
| **G4** | GPUI + M3E UI | Overlay & Settings frame time (1080p/4K HiDPI) | **≤ 8.3 ms** (p95, ≥ 120 Hz capable) | Yes |
| **G5** | Memory Footprint | Idle RSS / Active dictation peak RSS (Windows) | **≤ 80 MiB** idle / **≤ 320 MiB** peak | Yes |
| **G6** | Binary & Model Size | `openhinovoice.exe` stripped size / Haas weights | **≤ 25 MiB** exe / **166 MiB** model | Yes |
| **G7** | Android FFI (`ohv-mobile-ffi`) | `libohv_mobile_ffi.so` (`arm64-v8a` stripped) + unit tests | **≤ 8 MiB** `.so`, 100% FFI tests pass | Yes |

### Phase 4: Windows GPUI E2E QA & Core Verification
All automated Windows QA runs inside isolated `APPDATA`, `LOCALAPPDATA`, and `OHV_TEST_NAMESPACE` so the user's live config, API keys, and running instance are never touched:

1. **Mandatory Core Regression (`build.json`):**
   - `coreClipboardVerified == true` (real Windows clipboard round-trip)
   - `coreTextInsertionVerified == true` (real Recording → Enter → target EDIT control body verification)
   - Zero-test runs, missing corpora, or unspecified models are hard failures.
2. **GPUI + M3E Visual & Accessibility Audit:**
   - Light & Dark themes verified against `m3e_tokens.json` (`#BC002D` / `#FF8094` recording tokens).
   - HiDPI scaling (100%, 125%, 150%, 200%) without text clipping on Japanese `BIZ UDPGothic` / `Yu Gothic UI`.
   - Reduced-motion fallback (`SPI_GETCLIENTAREAANIMATION == false`) verified.
   - Zero terminal window flashes (`CreateNoWindow` / `windowsHide: true`) during child process calls.
3. **v0.5.0 → v1.0.0 Migration Check:**
   - Existing `%APPDATA%\OpenHinoVoice\config.toml` loads cleanly without overwriting user API keys, hotkeys, or lexicon terms.
   - `speech.cpp` v0.18.1 `model.options` compatibility verified.
4. **Manual Real-Device Smoke (Recorded Separately from CI):**
   - Real microphone dictation into Notepad, VS Code, browser textareas, and Slack/Discord.
   - Edit mode (select text → hotkey → voice rewrite instruction → Enter).

### Phase 5: Single-Shot v1.0 Release Checklist (Requires Explicit User Green Light)

> **STOP GATE:** Do not execute any `git push`, tag push, or GitHub Release creation until the user explicitly approves release execution.

- [ ] **5.1 Clean Local History:** Review `git status` and `git log` on `feat/v1-major-update`; ensure no temporary logs, secrets, API keys, or local scratch artifacts are tracked.
- [ ] **5.2 License & Attribution Audit:** Confirm `THIRD_PARTY_LICENSES.txt` includes `Haas-ja-v1.0-Ternary` (Apache-2.0), `speech.cpp`, `gpui`, and updated crate licenses.
- [ ] **5.3 Documentation Sync:** Finalize `README.md`, `README.en.md`, `AGENTS.md`, and `docs/releases/v1.0.0.md` with verified benchmark numbers (including exact hardware & measurement path).
- [ ] **5.4 Single-Shot Push & CI Confirmation:** Upon user approval, push `feat/v1-major-update` (or merge to `main`) once and wait for GitHub Actions `ci.yml`, `ui-check.yml`, `perf-check.yml`, and `release.yml` to turn 100% green on the exact release SHA.
- [ ] **5.5 Artifact & Checksum Verification:** Verify `build.json` (`coreClipboardVerified: true`, `coreTextInsertionVerified: true`) on the exact release SHA, generate `SHA256SUMS.txt`, and verify `openhinovoice.exe` download URL.
- [ ] **5.6 Publish `v1.0.0` Release & Tag:** Create annotated tag `v1.0.0` and publish the GitHub Release with `openhinovoice.exe`, `LICENSE`, `THIRD_PARTY_LICENSES.txt`, and `SHA256SUMS.txt`.
- [ ] **5.7 Rollback Readiness:** Keep `v0.5.0` release assets untouched on GitHub and preserve the user's previous local `openhinovoice.exe` backup during desktop update.
