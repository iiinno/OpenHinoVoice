# OpenHinoVoice v1.0 Build Pipeline & Remote ColabCLI Workflow

OpenHinoVoice v1.0 introduces a native GPUI + Material 3 Expressive (M3E) GUI overhaul and a millisecond-level local ASR engine (`Haas-ja-v1.0-Ternary` + `speech.cpp`). Full Rust builds with LTO (`lto = true`, `codegen-units = 1`), large Windows bindings (`windows` 0.58), and native GPU UI crates can exceed the 30 GB RAM budget of a local laptop.

This document defines the v1.0 build architecture:
1. **Remote high-RAM cloud builds via `colab` CLI (`google-colab-cli` v0.8.1)**
2. **Cargo workspace crate-splitting strategy** to minimize incremental compile times and peak RAM
3. **Build-efficiency toolchain** (`cargo-xwin`, `sccache`, `mold`, `cargo-nextest`, `cargo-hakari`, Cranelift)
4. **GitHub Actions CI cache & runner optimization**

---

## 1. Local Safety Rules & `.cargo/config.toml`

Never run full `cargo build --release`, `cargo clippy`, or `cargo test` on the 30 GB development laptop when working on heavy UI/ASR changes. `.cargo/config.toml` provides memory-safe guardrails even if a local command is invoked accidentally:

- **`jobs = 2`**: Caps parallel `rustc` invocations locally so peak RAM stays bounded. Remote Colab VMs and CI override this via `CARGO_BUILD_JOBS=$(nproc)`.
- **Linux `mold` linker + `split-debuginfo = "unpacked"`**: Scoped to `[target.x86_64-unknown-linux-gnu]` so linking is sub-second on Linux without breaking native MSVC builds on Windows CI.
- **Lean dev debuginfo**: `[profile.dev]` sets `debug = "line-tables-only"` and `[profile.dev.package."*"]` sets `opt-level = 1` with `debug = false`, cutting linker memory and disk footprint by ~60–70%.
- **`sccache` via `RUSTC_WRAPPER`**: Enabled through environment variables (`RUSTC_WRAPPER=/usr/bin/sccache` locally on Linux, `RUSTC_WRAPPER=sccache` on Colab/CI) rather than hardcoding a Linux path in `.cargo/config.toml`, keeping GitHub Actions `windows-latest` portable.

---

## 2. Exact `colab` CLI Workflow (`google-colab-cli` v0.8.1)

The installed CLI at `/home/inouemasaki/.local/bin/colab` (`colab version` -> `0.8.1`) manages live Google Colab VMs as persistent Jupyter kernels rooted at `/content`.

### Authentication

Two global authentication strategies are supported (passed **before** the subcommand):

- **OAuth2 (default, interactive browser consent cached in OS keyring)**:
  ```bash
  colab sessions
  ```
- **Application Default Credentials (recommended for headless/automated scripts)**:
  ```bash
  gcloud auth application-default login \
    --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
  colab --auth adc sessions
  ```

### Automated One-Command Build (`scripts/colab_build.sh`)

```bash
# 1. Dry-run to verify packaging and inspect exact colab commands (no VM allocated)
./scripts/colab_build.sh --dry-run

# 2. Full remote verification & Windows x86_64 release build (auto-stops VM on exit)
./scripts/colab_build.sh

# 3. Warm-session workflow (keeps sccache, Cargo target/, and xwin SDK cached on VM)
./scripts/colab_build.sh --keep -s ohv-v1-warm --mode check
./scripts/colab_build.sh --reuse --keep -s ohv-v1-warm --mode win-release --fast-release
colab stop -s ohv-v1-warm   # Always stop when done to avoid burning compute units
```

Outputs are downloaded automatically to `./dist-colab/`:
- `dist-colab/bin/openhinovoice.exe` (and `overlay_preview.exe` when present)
- `dist-colab/SHA256SUMS.txt`
- `dist-colab/logs/*.log` (`10_fmt_check.log`, `20_clippy_windows.log`, `30_nextest_host.log`, `40_build_win_release.log`, `98_sccache_stats.log`, `99_rustc_version.log`)

### Manual `colab` CLI Command Reference

| Step | Command | Notes |
| --- | --- | --- |
| Provision high-RAM CPU VM | `colab new -s ohv-build --high-mem` | Omit `--gpu`/`--tpu` for lowest-cost high-RAM CPU build VM. Drop `--high-mem` on free tier. |
| Upload source archive | `colab upload -s ohv-build /tmp/ohv-src.tar.gz /content/ohv-src.tar.gz` | Always use absolute `/content/...` paths. |
| Execute remote build script | `colab exec -s ohv-build --timeout 0 -f build.py` | `--timeout 0` disables the 30s idle output timeout during long LTO links. |
| Run ad-hoc shell command | `colab ssh -s ohv-build -- bash -lc 'sccache --show-stats'` | Requires `~/.ssh/id_ed25519` (or `-i`). `colab exec -f` is preferred for scripts. |
| Optional Drive cache mount | `colab drivemount -s ohv-build /content/drive` | Interactive TTY only; useful for persisting `sccache` across VM lifetimes. |
| Download built artifacts | `colab download -s ohv-build /content/ohv-dist.tar.gz ./dist-colab/ohv-dist.tar.gz` | Pulls binaries, checksums, and build logs back locally. |
| Check VM status / sessions | `colab status -s ohv-build` / `colab sessions` | Verify IDLE/BUSY state and check for orphaned VMs. |
| Release VM | `colab stop -s ohv-build` (or `colab stop --all`) | Always stop idle sessions to avoid compute-unit drain. |
| Isolate parallel runs | `colab --config /tmp/ohv-colab.json new -s job1` | Isolates session state from `~/.config/colab-cli/sessions.json`. |

---

## 3. Workspace Crate-Splitting Strategy (v1.0)

Currently, `Cargo.toml` compiles the entire application as a single monolithic crate (`src/app.rs` 148 KB, `src/settings.rs` 117 KB, `src/overlay.rs` 94 KB, `src/format.rs` 78 KB, `src/asr.rs` 67 KB, `src/paste.rs` 51 KB, `src/config.rs` 50 KB). Any single-line edit in formatting or settings forces `rustc` to re-typecheck and re-codegen the entire crate alongside heavy `windows` and GUI dependencies.

Splitting into a Cargo Workspace under `crates/` cuts incremental rebuild times by 5–10× and dramatically lowers peak compiler RAM:

```text
OpenHinoVoice/
├── Cargo.toml                      # [workspace] resolver = "2", shared [workspace.dependencies]
├── .cargo/config.toml              # Memory-safe defaults + Linux mold + sccache guidance
└── crates/
    ├── ohv-core/                   # Pure Rust, zero Win32/GUI deps (Linux-testable!)
    │   └── config, state, lexicon, format, history, segment, usage, recovery
    ├── ohv-audio/                  # Audio capture (cpal), resampling, VAD ring buffer
    ├── ohv-asr/                    # ASR trait, Haas-ja-v1.0-Ternary / speech.cpp FFI, cloud providers
    ├── ohv-win32/                  # #[cfg(windows)] Win32 APIs: paste, hook, uia, startup, sound, context
    ├── ohv-ui/                     # GPUI + M3E overlay & settings UI (no Win32 hook or ASR FFI coupling)
    ├── ohv-app/                    # Thin binary crate (`openhinovoice.exe`) + build.rs (`winresource`)
    └── ohv-workspace-hack/         # Auto-generated by `cargo hakari` for feature unification
```

### Why This Split Minimizes Compile Time & RAM

1. **Pure-Rust Linux testing (`ohv-core`, `ohv-asr` logic)**: `cargo nextest run -p ohv-core` runs natively on Linux Colab and `ubuntu-latest` CI in seconds without Windows runners or Wine.
2. **Dependency firewalls**: Isolating `windows` 0.58 inside `ohv-win32` and `gpui` inside `ohv-ui` prevents upstream macro/monomorphization bloat from re-running when editing `ohv-core` or `ohv-asr`.
3. **Pipelined compilation**: Cargo builds `ohv-core` `.rmeta` first, then compiles `ohv-audio`, `ohv-asr`, `ohv-win32`, and `ohv-ui` concurrently across Colab's CPU cores.
4. **Smaller peak LTO/codegen units**: Leaf crates stay small enough that `sccache` achieves near-100% cache hit rates on unchanged crates across branches.

---

## 4. Build-Efficiency Toolchain

| Tool | Role | Configuration / Usage |
| --- | --- | --- |
| **`cargo-xwin`** | Cross-compile `x86_64-pc-windows-msvc` `.exe` from Linux/Colab | Fetches & caches Windows CRT + SDK (`XWIN_CACHE_DIR=/content/ohv-cache/xwin`) and links via `lld-link`. Pair with `RC=llvm-rc` so `build.rs` (`winresource`) embeds `assets/branding/app.ico` and version metadata on Linux. |
| **`sccache`** | Compilation cache across branches & clean target dirs | Installed locally at `/usr/bin/sccache` and bootstrapped on Colab via `cargo-binstall`. Set `RUSTC_WRAPPER=sccache` and `SCCACHE_DIR=/content/ohv-cache/sccache` (or GCS/S3 bucket for team-wide shared cache). |
| **`mold`** | Ultra-fast Linux linker | Installed locally at `/usr/bin/mold` and configured in `.cargo/config.toml` under `[target.x86_64-unknown-linux-gnu]`. Cuts Linux test/binary link times from seconds to tens of milliseconds. |
| **`cargo-nextest`** | Fast parallel test runner | Installed locally at `~/.cargo/bin/cargo-nextest` and bootstrapped on Colab. Runs each test in its own process with better parallelism, clean failure logs, and `--no-fail-fast`. |
| **`cargo-hakari`** | Workspace feature unification | Once `crates/` workspace is active, run `cargo hakari generate` to maintain `crates/ohv-workspace-hack`. Prevents `serde`, `windows`, or `tokio` from compiling multiple times with slightly different feature flags. |
| **`rustc_codegen_cranelift`** | Fast dev codegen backend (nightly) | For rapid local/Colab dev checks: `CARGO_PROFILE_DEV_CODEGEN_BACKEND=cranelift cargo +nightly build -Zcodegen-backend`. Cuts unoptimized codegen time by ~20–40% and reduces memory spikes vs. LLVM. |

---

## 5. GitHub Actions CI & Release Cache Optimization

Current `.github/workflows/ci.yml` runs all checks on `windows-latest` with `Swatinem/rust-cache@v2` (`timeout-minutes: 45`). As v1.0 adds GPUI and local ASR crates, optimize CI as follows while keeping `.github/workflows/release.yml`'s strict `build.json` / `verification.json` / `SHA256SUMS.txt` provenance contract unchanged:

1. **Split Linux-fast checks onto `ubuntu-latest`** (parallel job before or alongside `windows-latest`):
   - Run `cargo fmt --all -- --check`, `cargo clippy -p ohv-core`, and `cargo nextest run -p ohv-core` on `ubuntu-latest` with `mold` + `sccache`.
   - `ubuntu-latest` runners cost 1/2 as much in billing multiplier and compile significantly faster than `windows-latest` due to lower NTFS I/O overhead.
2. **Layer `sccache` on top of `Swatinem/rust-cache@v2` in `windows-latest`**:
   ```yaml
   - uses: mozilla-actions/sccache-action@v0.0.6
   - uses: Swatinem/rust-cache@v2
     with:
       cache-on-failure: true
       shared-key: "v1-windows-msvc"
   ```
   With job-level env:
   ```yaml
   env:
     RUSTC_WRAPPER: sccache
     SCCACHE_GHA_ENABLED: "true"
   ```
   `sccache` caches individual `rustc` object compilations across PRs/commits even when `Cargo.lock` changes invalidate parts of `target/`.
3. **Install prebuilt `cargo-nextest` via `taiki-e/install-action@nextest`**:
   - Replaces slow `cargo test` serial compilation/execution for unit suites without building `cargo-nextest` from source.
4. **Keep `windows-latest` focused on Windows-only contracts**:
   - Real Windows clipboard contract (`paste::tests::clipboard_write_tracks_the_published_sequence`)
   - Isolated E2E text insertion (`app::core_e2e::record_enter_pastes_once_and_restores_clipboard`)
   - Full release build (`openhinovoice.exe` + `overlay_preview.exe`) with `winresource` version verification and `SHA256SUMS.txt` generation consumed by `release.yml`.
