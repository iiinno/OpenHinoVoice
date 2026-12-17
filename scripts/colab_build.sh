#!/usr/bin/env bash
# OpenHinoVoice v1.0 Remote Build & Verification Pipeline on Google Colab
#
# Offloads heavy Rust compilation, clippy, nextest, and x86_64-pc-windows-msvc
# cross-compilation (via cargo-xwin) from a 30 GB local laptop to a high-RAM
# Google Colab VM using `google-colab-cli` (`colab` v0.8.1+).
#
# Usage:
#   ./scripts/colab_build.sh [OPTIONS]
#
# Examples:
#   ./scripts/colab_build.sh                         # Full pipeline (all) on high-RAM CPU VM
#   ./scripts/colab_build.sh --mode core             # Fast Linux check/test + ohv-smoke on core crates
#   ./scripts/colab_build.sh --mode windows          # Windows x86_64-pc-windows-msvc cross-build only
#   ./scripts/colab_build.sh --keep -s ohv-warm      # Keep VM alive for fast warm rebuilds
#   ./scripts/colab_build.sh --reuse -s ohv-warm     # Reuse warm VM (sccache + xwin cached)
#   ./scripts/colab_build.sh --dry-run               # Package tarball & print commands only

set -euo pipefail

# ---------------------------------------------------------------------------
# Defaults & CLI parsing
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

COLAB_BIN="${COLAB_BIN:-$(command -v colab || echo "$HOME/.local/bin/colab")}"
COLAB_AUTH="${COLAB_AUTH:-oauth2}"          # oauth2 | adc
COLAB_CONFIG="${COLAB_CONFIG:-}"            # Optional isolated session state JSON
SESSION_NAME=""
HIGH_MEM=1
GPU_TYPE=""
REUSE_SESSION=0
KEEP_SESSION=0
MODE="all"                                  # core | all | windows (legacy: check | test | win-release)
OUT_DIR="${REPO_ROOT}/dist-colab"
USE_GIT_ARCHIVE=0
DRY_RUN=0
BUILD_PREVIEW_EXAMPLE=1
FAST_RELEASE=0

usage() {
  cat <<'EOF'
Usage: scripts/colab_build.sh [OPTIONS]

Options:
  -s, --session NAME     Colab session name (default: auto-generated ohv-build-*)
      --reuse            Reuse an existing warm Colab session (implies skipping `colab new`)
      --keep             Keep the Colab session running after completion (do not `colab stop`)
      --high-mem         Request a high-RAM machine shape (default; requires Colab Pro/Pro+)
      --no-high-mem      Use standard RAM machine shape (for free tier or fallback)
      --gpu TYPE         Optional GPU accelerator (T4, L4, G4, H100, A100; default: CPU)
      --mode MODE        Pipeline mode: core | all | windows | linux-gui (default: all)
                         - core:      fast Linux check/test on platform-independent crates + ohv-smoke
                         - all:       full workspace check + ohv-smoke + Windows MSVC cross-build
                         - windows:   Windows cross-build only (openhinovoice.exe, ohv-desktop.exe, ohv-smoke.exe)
                         - linux-gui: Native Linux GPUI release binary (ohv-desktop) for local GUI preview
      --fast-release     Override release profile with LTO=thin & codegen-units=16 for rapid iteration
      --no-preview       Skip building --example overlay_preview
      --git-archive      Package committed HEAD via `git archive` instead of local working tree
      --out-dir DIR      Local output directory for artifacts & logs (default: ./dist-colab)
      --auth MODE        Colab CLI auth strategy: oauth2 | adc (default: oauth2)
      --config PATH      Isolated colab-cli session state file (--config)
      --dry-run          Create source tarball and print exact colab commands without running
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -s|--session)        SESSION_NAME="$2"; shift 2 ;;
    --reuse)             REUSE_SESSION=1; shift ;;
    --keep)              KEEP_SESSION=1; shift ;;
    --high-mem)          HIGH_MEM=1; shift ;;
    --no-high-mem)       HIGH_MEM=0; shift ;;
    --gpu)               GPU_TYPE="$2"; shift 2 ;;
    --mode)              MODE="$2"; shift 2 ;;
    --fast-release)      FAST_RELEASE=1; shift ;;
    --no-preview)        BUILD_PREVIEW_EXAMPLE=0; shift ;;
    --git-archive)       USE_GIT_ARCHIVE=1; shift ;;
    --out-dir)           OUT_DIR="$2"; shift 2 ;;
    --auth)              COLAB_AUTH="$2"; shift 2 ;;
    --config)            COLAB_CONFIG="$2"; shift 2 ;;
    --dry-run)           DRY_RUN=1; shift ;;
    -h|--help)           usage; exit 0 ;;
    *)
      echo "[colab_build] Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$MODE" in
  core|all|windows|linux-gui|check|test|win-release) ;;
  *)
    echo "[colab_build] Invalid --mode '$MODE'. Expected: core | all | windows | linux-gui" >&2
    exit 2
    ;;
esac

if [[ ! -x "$COLAB_BIN" ]]; then
  echo "[colab_build] Error: colab CLI not found at '$COLAB_BIN'." >&2
  echo "  Install with: uv tool install google-colab-cli" >&2
  exit 1
fi

SHORT_SHA="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo "nogit")"
TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
if [[ -z "$SESSION_NAME" ]]; then
  if [[ "$REUSE_SESSION" -eq 1 ]]; then
    echo "[colab_build] Error: --reuse requires an explicit -s/--session NAME." >&2
    exit 2
  fi
  SESSION_NAME="ohv-build-${SHORT_SHA}-${TIMESTAMP}"
fi

# Build global colab CLI flags (must precede subcommand)
COLAB_GLOBAL_ARGS=(--auth "$COLAB_AUTH")
if [[ -n "$COLAB_CONFIG" ]]; then
  COLAB_GLOBAL_ARGS+=(--config "$COLAB_CONFIG")
fi

colab_cmd() {
  "$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" "$@"
}

# ---------------------------------------------------------------------------
# Temp files & safe cleanup trap (never leave billable VMs orphaned)
# ---------------------------------------------------------------------------
TMP_DIR="$(mktemp -d -t ohv-colab-XXXXXX)"
SRC_TARBALL="${TMP_DIR}/ohv-src.tar.gz"
REMOTE_RUNNER="${TMP_DIR}/colab_remote_build.py"
SESSION_CREATED=0

cleanup() {
  local exit_code=$?
  if [[ "$SESSION_CREATED" -eq 1 && "$KEEP_SESSION" -eq 0 && "$DRY_RUN" -eq 0 ]]; then
    echo "[colab_build] Stopping Colab session '${SESSION_NAME}' to release compute units..."
    colab_cmd stop -s "$SESSION_NAME" || echo "[colab_build] Warning: failed to stop '${SESSION_NAME}'; run '$COLAB_BIN stop -s ${SESSION_NAME}' manually." >&2
  elif [[ "$KEEP_SESSION" -eq 1 && "$DRY_RUN" -eq 0 ]]; then
    echo "[colab_build] Session '${SESSION_NAME}' left running (--keep). Stop later with:"
    echo "  $COLAB_BIN stop -s ${SESSION_NAME}"
  fi
  rm -rf "$TMP_DIR"
  exit "$exit_code"
}
trap cleanup EXIT

# ---------------------------------------------------------------------------
# Step 1: Package repository (excluding target/, .git/, video/, releases/)
# ---------------------------------------------------------------------------
echo "[colab_build] Packaging repository from '${REPO_ROOT}'..."
if [[ "$USE_GIT_ARCHIVE" -eq 1 ]]; then
  git -C "$REPO_ROOT" archive --format=tar.gz -o "$SRC_TARBALL" HEAD \
    -- . ':!video' ':!releases'
else
  tar -C "$REPO_ROOT" -czf "$SRC_TARBALL" \
    --exclude='./target' \
    --exclude='./.git' \
    --exclude='./video' \
    --exclude='./releases' \
    --exclude='./.worktrees' \
    --exclude='./dist-colab' \
    --exclude='./tests/corpus/*.wav' \
    .
fi

TAR_SIZE="$(du -h "$SRC_TARBALL" | awk '{print $1}')"
echo "[colab_build] Created source archive: ${SRC_TARBALL} (${TAR_SIZE})"

# ---------------------------------------------------------------------------
# Step 2: Generate remote Python driver for `colab exec --timeout 0 -f ...`
# ---------------------------------------------------------------------------
cat > "$REMOTE_RUNNER" <<'PYEOF'
#!/usr/bin/env python3
"""Remote OpenHinoVoice build & verification driver executed on a Google Colab VM."""

import hashlib
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import time

MODE = os.environ.get("OHV_MODE", "all")
BUILD_PREVIEW = os.environ.get("OHV_BUILD_PREVIEW", "1") == "1"
FAST_RELEASE = os.environ.get("OHV_FAST_RELEASE", "0") == "1"

SRC_ARCHIVE = pathlib.Path("/content/ohv-src.tar.gz")
WORK_DIR = pathlib.Path("/content/ohv-src")
CACHE_DIR = pathlib.Path("/content/ohv-cache")
TARGET_DIR = CACHE_DIR / "target"
SCCACHE_DIR = CACHE_DIR / "sccache"
XWIN_DIR = CACHE_DIR / "xwin"
OUT_DIR = pathlib.Path("/content/ohv-out")
LOG_DIR = OUT_DIR / "logs"
DIST_TARBALL = pathlib.Path("/content/ohv-dist.tar.gz")

CARGO_BIN = pathlib.Path.home() / ".cargo" / "bin"

CORE_CRATES = [
    "ohv-core",
    "ohv-haas-ternary",
    "ohv-speech-ffi",
    "ohv-format-fast",
    "ohv-win-io",
    "ohv-mobile-ffi",
    "ohv-e2e-harness",
]


def core_pkg_args() -> list[str]:
    args: list[str] = []
    for crate in CORE_CRATES:
        args.extend(["-p", crate])
    return args


def banner(msg: str) -> None:
    print(f"\n==================== {msg} ====================", flush=True)


def run_step(
    name: str,
    cmd: list[str] | str,
    *,
    cwd: pathlib.Path | None = None,
    env: dict[str, str] | None = None,
    shell: bool = False,
    allow_fail: bool = False,
) -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{name}.log"
    t0 = time.monotonic()
    banner(f"STEP: {name}")
    print(f"$ {cmd}", flush=True)

    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        shell=shell,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    with log_path.open("w", encoding="utf-8") as lf:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
    rc = proc.wait()
    elapsed = time.monotonic() - t0
    print(f"[{name}] exit={rc} elapsed={elapsed:.1f}s log={log_path}", flush=True)
    if rc != 0 and not allow_fail:
        raise RuntimeError(f"Step '{name}' failed with exit code {rc}")
    return rc


def build_env() -> dict[str, str]:
    env = os.environ.copy()
    path_parts = [str(CARGO_BIN), "/usr/local/bin", env.get("PATH", "")]
    env["PATH"] = ":".join(p for p in path_parts if p)
    env["CARGO_TERM_COLOR"] = "never"
    env["CARGO_BUILD_JOBS"] = str(os.cpu_count() or 4)
    env["CARGO_TARGET_DIR"] = str(TARGET_DIR)
    env["SCCACHE_DIR"] = str(SCCACHE_DIR)
    env["SCCACHE_CACHE_SIZE"] = "10G"
    env["XWIN_CACHE_DIR"] = str(XWIN_DIR)
    # winresource in build.rs uses llvm-rc on Linux hosts to embed app.ico & version info.
    if shutil.which("llvm-rc", path=env["PATH"]):
        env["RC"] = shutil.which("llvm-rc", path=env["PATH"]) or "llvm-rc"
    if shutil.which("sccache", path=env["PATH"]):
        env["RUSTC_WRAPPER"] = shutil.which("sccache", path=env["PATH"]) or "sccache"
    if FAST_RELEASE:
        env["CARGO_PROFILE_RELEASE_LTO"] = "thin"
        env["CARGO_PROFILE_RELEASE_CODEGEN_UNITS"] = "16"
    return env


def bootstrap_toolchain(env: dict[str, str]) -> dict[str, str]:
    banner("VM Hardware & Disk")
    subprocess.run("nproc && free -h && df -h /content", shell=True, check=False)

    needs_windows = MODE in ("all", "windows", "win-release", "check")
    needs_linux_gui = MODE in ("linux-gui",)

    # 1. System packages (idempotent)
    apt_checks = [
        ("clang", "clang"),
        ("lld", "lld"),
        ("mold", "mold"),
        ("pkg-config", "pkg-config"),
    ]
    if needs_windows:
        apt_checks.extend([
            ("lld", "lld-link"),
            ("llvm", "llvm-rc"),
            ("mingw-w64", "x86_64-w64-mingw32-windres"),
        ])
    need_apt = [
        pkg
        for pkg, binary in apt_checks
        if not shutil.which(binary, path=env["PATH"])
    ]
    if needs_linux_gui:
        gui_headers = [
            "/usr/include/xkbcommon/xkbcommon.h",
            "/usr/include/wayland-client.h",
            "/usr/include/vulkan/vulkan.h",
            "/usr/include/fontconfig/fontconfig.h",
            "/usr/include/xcb/xcb.h",
        ]
        if any(not pathlib.Path(h).exists() for h in gui_headers):
            need_apt.append("linux-gui-deps")
    if need_apt:
        apt_pkgs = "clang lld mold pkg-config libssl-dev libasound2-dev curl tar xz-utils"
        if needs_windows:
            apt_pkgs += " llvm mingw-w64"
        if needs_linux_gui:
            apt_pkgs += (
                " libxkbcommon-dev libxkbcommon-x11-dev libwayland-dev"
                " libxcb1-dev libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev"
                " libfontconfig1-dev libvulkan-dev"
            )
        run_step(
            "00_apt_deps",
            "DEBIAN_FRONTEND=noninteractive apt-get update -qq && "
            f"DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends {apt_pkgs}",
            shell=True,
            env=env,
        )

    # 2. Rustup + stable + clippy + rustfmt (+ Windows MSVC target when needed)
    if not shutil.which("rustup", path=env["PATH"]):
        run_step(
            "01_install_rustup",
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | "
            "sh -s -- -y --default-toolchain stable --component clippy,rustfmt",
            shell=True,
            env=env,
        )
    env = build_env()
    if needs_windows:
        run_step(
            "02_rustup_target",
            ["rustup", "target", "add", "x86_64-pc-windows-msvc"],
            env=env,
        )

    # 3. Fast prebuilt tools via cargo-binstall (sccache, cargo-nextest, cargo-xwin)
    required_tools = ["sccache", "cargo-nextest"]
    if needs_windows:
        required_tools.append("cargo-xwin")
    missing_tools = [
        t
        for t in required_tools
        if not shutil.which(t, path=env["PATH"])
    ]
    if missing_tools:
        if not shutil.which("cargo-binstall", path=env["PATH"]):
            run_step(
                "03_install_binstall",
                "curl -L --proto '=https' --tlsv1.2 -sSf "
                "https://raw.githubusercontent.com/cargo-bins/cargo-binstall/main/install-from-binstall-release.sh | bash",
                shell=True,
                env=env,
            )
        run_step(
            "04_install_tools",
            ["cargo", "binstall", "--no-confirm", "--locked", *missing_tools],
            env=env,
        )

    return build_env()


def unpack_source() -> None:
    if not SRC_ARCHIVE.exists():
        raise FileNotFoundError(f"Missing uploaded archive: {SRC_ARCHIVE}")
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(SRC_ARCHIVE, "r:gz") as tf:
        tf.extractall(WORK_DIR)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_artifacts(env: dict[str, str]) -> None:
    banner("Collecting Artifacts & Logs")
    bin_out = OUT_DIR / "bin"
    bin_out.mkdir(parents=True, exist_ok=True)

    win_release = TARGET_DIR / "x86_64-pc-windows-msvc" / "release"
    linux_release = TARGET_DIR / "release"
    candidates = [
        win_release / "openhinovoice.exe",
        win_release / "ohv-desktop.exe",
        win_release / "ohv-smoke.exe",
        win_release / "examples" / "overlay_preview.exe",
        linux_release / "ohv-desktop",
    ]
    checksum_lines: list[str] = []
    for src in candidates:
        if src.exists():
            dst = bin_out / src.name
            shutil.copy2(src, dst)
            digest = sha256_file(dst)
            checksum_lines.append(f"{digest}  bin/{src.name}")
            print(f"  collected: {src.name} ({dst.stat().st_size:,} bytes) sha256={digest}", flush=True)

    if checksum_lines:
        (OUT_DIR / "SHA256SUMS.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    # Capture sccache & rustc metadata
    run_step("98_sccache_stats", ["sccache", "--show-stats"], env=env, allow_fail=True)
    run_step("99_rustc_version", ["rustc", "-Vv"], env=env, allow_fail=True)

    if DIST_TARBALL.exists():
        DIST_TARBALL.unlink()
    with tarfile.open(DIST_TARBALL, "w:gz") as tf:
        tf.add(OUT_DIR, arcname=".")
    print(f"Packaged remote artifacts to {DIST_TARBALL} ({DIST_TARBALL.stat().st_size:,} bytes)", flush=True)


def main() -> int:
    for d in (CACHE_DIR, TARGET_DIR, SCCACHE_DIR, XWIN_DIR):
        d.mkdir(parents=True, exist_ok=True)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    env = build_env()
    status = 0
    try:
        unpack_source()
        env = bootstrap_toolchain(env)

        if MODE in ("core", "all", "test"):
            pkg_args = core_pkg_args()
            run_step(
                "15_check_core_linux",
                ["cargo", "check", *pkg_args, "--all-targets"],
                cwd=WORK_DIR,
                env=env,
            )
            run_step(
                "30_nextest_core",
                ["cargo", "nextest", "run", *pkg_args, "--no-fail-fast"],
                cwd=WORK_DIR,
                env=env,
            )
            run_step(
                "35_smoke_core",
                ["cargo", "run", "-p", "ohv-e2e-harness", "--bin", "ohv-smoke"],
                cwd=WORK_DIR,
                env=env,
            )

        if MODE in ("all", "check"):
            run_step("10_fmt_check", ["cargo", "fmt", "--all", "--", "--check"], cwd=WORK_DIR, env=env)
            run_step(
                "20_clippy_windows",
                [
                    "cargo",
                    "xwin",
                    "clippy",
                    "--workspace",
                    "--all-targets",
                    "--target",
                    "x86_64-pc-windows-msvc",
                    "--",
                    "-D",
                    "warnings",
                ],
                cwd=WORK_DIR,
                env=env,
            )

        if MODE in ("all", "windows", "win-release"):
            run_step(
                "40_build_win_release",
                [
                    "cargo",
                    "xwin",
                    "build",
                    "--release",
                    "--workspace",
                    "--bins",
                    "--target",
                    "x86_64-pc-windows-msvc",
                ],
                cwd=WORK_DIR,
                env=env,
            )
            if BUILD_PREVIEW and (WORK_DIR / "examples" / "overlay_preview.rs").exists():
                run_step(
                    "41_build_overlay_preview",
                    [
                        "cargo",
                        "xwin",
                        "build",
                        "--release",
                        "-p",
                        "openhinovoice",
                        "--example",
                        "overlay_preview",
                        "--target",
                        "x86_64-pc-windows-msvc",
                    ],
                    cwd=WORK_DIR,
                    env=env,
                )

        if MODE in ("linux-gui",):
            run_step(
                "45_build_linux_gui",
                [
                    "cargo",
                    "build",
                    "--release",
                    "-p",
                    "ohv-desktop",
                    "--bin",
                    "ohv-desktop",
                ],
                cwd=WORK_DIR,
                env=env,
            )
    except Exception as exc:
        print(f"\n[colab_remote_build] ERROR: {exc}", file=sys.stderr, flush=True)
        status = 1
    finally:
        # Always collect logs (and any built binaries) so the caller can inspect failures.
        try:
            collect_artifacts(env)
        except Exception as collect_exc:
            print(f"[colab_remote_build] Warning: artifact collection failed: {collect_exc}", file=sys.stderr, flush=True)

    return status


if __name__ == "__main__":
    sys.exit(main())
PYEOF

# ---------------------------------------------------------------------------
# Dry-run mode
# ---------------------------------------------------------------------------
NEW_ARGS=(new -s "$SESSION_NAME")
if [[ "$HIGH_MEM" -eq 1 ]]; then
  NEW_ARGS+=(--high-mem)
fi
if [[ -n "$GPU_TYPE" ]]; then
  NEW_ARGS+=(--gpu "$GPU_TYPE")
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[colab_build] DRY RUN — would execute:"
  if [[ "$REUSE_SESSION" -eq 0 ]]; then
    echo "  $COLAB_BIN ${COLAB_GLOBAL_ARGS[*]} ${NEW_ARGS[*]}"
  fi
  echo "  $COLAB_BIN ${COLAB_GLOBAL_ARGS[*]} upload -s ${SESSION_NAME} ${SRC_TARBALL} /content/ohv-src.tar.gz"
  echo "  $COLAB_BIN ${COLAB_GLOBAL_ARGS[*]} exec -s ${SESSION_NAME} --timeout 0 --env OHV_MODE=${MODE} --env OHV_BUILD_PREVIEW=${BUILD_PREVIEW_EXAMPLE} --env OHV_FAST_RELEASE=${FAST_RELEASE} -f ${REMOTE_RUNNER}"
  echo "  $COLAB_BIN ${COLAB_GLOBAL_ARGS[*]} download -s ${SESSION_NAME} /content/ohv-dist.tar.gz ${OUT_DIR}/ohv-dist.tar.gz"
  if [[ "$KEEP_SESSION" -eq 0 ]]; then
    echo "  $COLAB_BIN ${COLAB_GLOBAL_ARGS[*]} stop -s ${SESSION_NAME}"
  fi
  exit 0
fi

# ---------------------------------------------------------------------------
# Step 3: Provision (or reuse) Colab session
# ---------------------------------------------------------------------------
if [[ "$REUSE_SESSION" -eq 0 ]]; then
  echo "[colab_build] Provisioning Colab session '${SESSION_NAME}'..."
  if ! colab_cmd "${NEW_ARGS[@]}"; then
    echo "[colab_build] Failed to provision session. If --high-mem is unavailable on your tier, retry with --no-high-mem." >&2
    exit 1
  fi
  SESSION_CREATED=1
else
  echo "[colab_build] Reusing warm Colab session '${SESSION_NAME}'..."
fi

# ---------------------------------------------------------------------------
# Step 4: Upload source archive
# ---------------------------------------------------------------------------
echo "[colab_build] Uploading source archive to /content/ohv-src.tar.gz..."
colab_cmd upload -s "$SESSION_NAME" "$SRC_TARBALL" /content/ohv-src.tar.gz

# ---------------------------------------------------------------------------
# Step 5: Execute remote build & verification pipeline
# ---------------------------------------------------------------------------
echo "[colab_build] Running remote build pipeline (mode=${MODE})..."
EXEC_RC=0
colab_cmd exec -s "$SESSION_NAME" \
  --timeout 0 \
  --env "OHV_MODE=${MODE}" \
  --env "OHV_BUILD_PREVIEW=${BUILD_PREVIEW_EXAMPLE}" \
  --env "OHV_FAST_RELEASE=${FAST_RELEASE}" \
  -f "$REMOTE_RUNNER" || EXEC_RC=$?

# ---------------------------------------------------------------------------
# Step 6: Download artifacts & logs to ./dist-colab/
# ---------------------------------------------------------------------------
mkdir -p "$OUT_DIR"
echo "[colab_build] Downloading artifacts and logs to '${OUT_DIR}'..."
if colab_cmd download -s "$SESSION_NAME" /content/ohv-dist.tar.gz "${OUT_DIR}/ohv-dist.tar.gz"; then
  tar -xzf "${OUT_DIR}/ohv-dist.tar.gz" -C "$OUT_DIR"
  rm -f "${OUT_DIR}/ohv-dist.tar.gz"
  echo "[colab_build] Downloaded files in '${OUT_DIR}':"
  find "$OUT_DIR" -maxdepth 2 -type f | sort
else
  echo "[colab_build] Warning: could not download /content/ohv-dist.tar.gz from session '${SESSION_NAME}'." >&2
fi

if [[ "$EXEC_RC" -ne 0 ]]; then
  echo "[colab_build] Remote build pipeline failed (exit=${EXEC_RC}). Inspect logs in '${OUT_DIR}/logs/'." >&2
  exit "$EXEC_RC"
fi

echo "[colab_build] Build pipeline succeeded. Artifacts & logs saved in '${OUT_DIR}'."
