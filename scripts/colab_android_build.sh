#!/usr/bin/env bash
# OpenHinoVoice Android Beta APK End-to-End Build Script (ColabCLI / Linux CI)
#
# Builds the native `ohv-mobile-ffi` JNI libraries (arm64-v8a + x86_64) via
# `cargo-ndk` + Android NDK r27c and assembles the Android Beta Debug APK via
# Gradle, staging the artifact at `dist-colab/android/OpenHinoVoice-beta-debug.apk`.
#
# Modes:
#   Default (ColabCLI): Uploads source to Colab VM `ohv-v1-build`, runs the
#                       Android SDK/NDK/Rust/Gradle pipeline remotely, and
#                       downloads `dist-colab/android/OpenHinoVoice-beta-debug.apk`.
#   --local (Linux CI): Runs the exact same build pipeline directly on the
#                       current Linux VM/runner (caching SDK/NDK under
#                       `/content/android-sdk`).
#
# Usage:
#   ./scripts/colab_android_build.sh                     # Reuse/run on Colab VM `ohv-v1-build`
#   ./scripts/colab_android_build.sh --new --keep        # Provision fresh `ohv-v1-build` & keep warm
#   ./scripts/colab_android_build.sh --local             # Run directly on Colab / Linux CI host
#   ./scripts/colab_android_build.sh --dry-run           # Print ColabCLI commands without running

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

COLAB_BIN="${COLAB_BIN:-$(command -v colab || echo "$HOME/.local/bin/colab")}"
COLAB_AUTH="${COLAB_AUTH:-oauth2}"
COLAB_CONFIG="${COLAB_CONFIG:-}"
SESSION_NAME="ohv-v1-build"
REUSE_SESSION=1
KEEP_SESSION=1
HIGH_MEM=1
LOCAL_MODE=0
DRY_RUN=0
OUT_DIR="${REPO_ROOT}/dist-colab/android"

# Pinned Android toolchain versions (cached under /content/android-sdk)
ANDROID_SDK_ROOT="${ANDROID_SDK_ROOT:-/content/android-sdk}"
NDK_VERSION="27.2.12479018" # Android NDK r27c
PLATFORM_PKG="platforms;android-35"
BUILD_TOOLS_PKG="build-tools;35.0.0"
CMDLINE_TOOLS_URL="https://dl.google.com/android/repository/commandlinetools-linux-11076708_latest.zip"

usage() {
  cat <<'EOF'
Usage: scripts/colab_android_build.sh [OPTIONS]

Options:
  -s, --session NAME     Colab session name (default: ohv-v1-build)
      --reuse            Reuse existing warm Colab session (default)
      --new              Provision a new Colab session via `colab new`
      --keep             Keep Colab session alive after build (default)
      --stop             Stop Colab session after build finishes
      --high-mem         Request high-RAM VM when provisioning (default)
      --no-high-mem      Use standard RAM VM when provisioning
      --local            Run build directly on this Linux/Colab host (skip ColabCLI)
      --out-dir DIR      Output directory for APK (default: ./dist-colab/android)
      --auth MODE        Colab CLI auth strategy: oauth2 | adc (default: oauth2)
      --config PATH      Isolated colab-cli session state file (--config)
      --dry-run          Package tarball and print ColabCLI commands without executing
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -s|--session)   SESSION_NAME="$2"; shift 2 ;;
    --reuse)        REUSE_SESSION=1; shift ;;
    --new)          REUSE_SESSION=0; shift ;;
    --keep)         KEEP_SESSION=1; shift ;;
    --stop)         KEEP_SESSION=0; shift ;;
    --high-mem)     HIGH_MEM=1; shift ;;
    --no-high-mem)  HIGH_MEM=0; shift ;;
    --local)        LOCAL_MODE=1; shift ;;
    --out-dir)      OUT_DIR="$2"; shift 2 ;;
    --auth)         COLAB_AUTH="$2"; shift 2 ;;
    --config)       COLAB_CONFIG="$2"; shift 2 ;;
    --dry-run)      DRY_RUN=1; shift ;;
    -h|--help)      usage; exit 0 ;;
    *)
      echo "[colab_android_build] Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

run_local_android_build() {
  local work_root="$1"
  local out_dir="$2"

  export ANDROID_SDK_ROOT="${ANDROID_SDK_ROOT:-/content/android-sdk}"
  export ANDROID_HOME="${ANDROID_SDK_ROOT}"
  export ANDROID_NDK_HOME="${ANDROID_SDK_ROOT}/ndk/${NDK_VERSION}"
  export ANDROID_NDK_ROOT="${ANDROID_NDK_HOME}"
  export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/content/ohv-cache/target-android}"
  export JAVA_TOOL_OPTIONS="${JAVA_TOOL_OPTIONS:+${JAVA_TOOL_OPTIONS} }-XX:-UseContainerSupport"
  export PATH="${HOME}/.cargo/bin:${ANDROID_SDK_ROOT}/cmdline-tools/latest/bin:${ANDROID_SDK_ROOT}/platform-tools:${PATH}"

  echo "[ohv-android-build] Work root: ${work_root}"
  echo "[ohv-android-build] Android SDK cache: ${ANDROID_SDK_ROOT}"

  # 1. Ensure JDK 17 + unzip + curl
  if ! command -v java >/dev/null 2>&1 || ! command -v unzip >/dev/null 2>&1; then
    echo "[ohv-android-build] Installing OpenJDK 17 and unzip..."
    DEBIAN_FRONTEND=noninteractive apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
      openjdk-17-jdk-headless unzip curl ca-certificates
  fi

  # 2. Install/verify Android SDK command-line tools under /content/android-sdk
  local sdkmanager="${ANDROID_SDK_ROOT}/cmdline-tools/latest/bin/sdkmanager"
  if [[ ! -x "${sdkmanager}" ]]; then
    echo "[ohv-android-build] Installing Android SDK command-line tools..."
    mkdir -p "${ANDROID_SDK_ROOT}/cmdline-tools"
    local tmp_zip tmp_dir
    tmp_zip="$(mktemp /tmp/cmdline-tools-XXXXXX.zip)"
    tmp_dir="$(mktemp -d /tmp/cmdline-tools-XXXXXX)"
    curl -fsSL "${CMDLINE_TOOLS_URL}" -o "${tmp_zip}"
    unzip -q "${tmp_zip}" -d "${tmp_dir}"
    rm -rf "${ANDROID_SDK_ROOT}/cmdline-tools/latest"
    mv "${tmp_dir}/cmdline-tools" "${ANDROID_SDK_ROOT}/cmdline-tools/latest"
    rm -rf "${tmp_zip}" "${tmp_dir}"
  else
    echo "[ohv-android-build] Using cached Android SDK command-line tools."
  fi

  # 3. Install/verify platforms;android-35, build-tools;35.0.0, and NDK r27c (27.2.12479018)
  local missing_pkgs=()
  [[ -d "${ANDROID_SDK_ROOT}/platforms/android-35" ]] || missing_pkgs+=("${PLATFORM_PKG}")
  [[ -d "${ANDROID_SDK_ROOT}/build-tools/35.0.0" ]] || missing_pkgs+=("${BUILD_TOOLS_PKG}")
  [[ -d "${ANDROID_NDK_HOME}" ]] || missing_pkgs+=("ndk;${NDK_VERSION}")

  if (( ${#missing_pkgs[@]} > 0 )); then
    echo "[ohv-android-build] Accepting SDK licenses & installing: ${missing_pkgs[*]}"
    yes | "${sdkmanager}" --sdk_root="${ANDROID_SDK_ROOT}" --licenses >/dev/null || true
    "${sdkmanager}" --sdk_root="${ANDROID_SDK_ROOT}" "${missing_pkgs[@]}"
  else
    echo "[ohv-android-build] Using cached SDK 35, build-tools 35.0.0, and NDK r27c (${NDK_VERSION})."
  fi

  # 4. Install/verify Rust toolchain, Android targets, and cargo-ndk
  if ! command -v rustup >/dev/null 2>&1; then
    echo "[ohv-android-build] Installing rustup (stable)..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
    export PATH="${HOME}/.cargo/bin:${PATH}"
  fi

  echo "[ohv-android-build] Ensuring Rust targets: aarch64-linux-android, x86_64-linux-android..."
  rustup target add aarch64-linux-android x86_64-linux-android

  if ! command -v cargo-ndk >/dev/null 2>&1; then
    echo "[ohv-android-build] Installing cargo-ndk..."
    if command -v cargo-binstall >/dev/null 2>&1; then
      cargo binstall --no-confirm --locked cargo-ndk
    else
      cargo install cargo-ndk --locked
    fi
  else
    echo "[ohv-android-build] Using cached $(cargo ndk --version)"
  fi

  # 5. Cross-compile ohv-mobile-ffi into android/app/src/main/jniLibs
  mkdir -p "${work_root}/android/app/src/main/jniLibs"
  echo "[ohv-android-build] Cross-compiling ohv-mobile-ffi (arm64-v8a + x86_64)..."
  (
    cd "${work_root}"
    cargo ndk -t arm64-v8a -t x86_64 -o android/app/src/main/jniLibs build -p ohv-mobile-ffi --release
  )

  # 6. Build Android Debug APK via Gradle
  if [[ ! -d "${work_root}/android" ]]; then
    echo "[ohv-android-build] ERROR: android/ project directory not found at ${work_root}/android" >&2
    exit 1
  fi

  local gradle_home="${ANDROID_SDK_ROOT}/gradle-8.10.2"
  if [[ ! -f "${work_root}/android/gradlew" ]] && ! command -v gradle >/dev/null 2>&1; then
    if [[ ! -x "${gradle_home}/bin/gradle" ]]; then
      echo "[ohv-android-build] Installing Gradle 8.10.2..."
      local g_zip
      g_zip="$(mktemp /tmp/gradle-8.10.2-XXXXXX.zip)"
      curl -fsSL "https://services.gradle.org/distributions/gradle-8.10.2-bin.zip" -o "${g_zip}"
      unzip -q "${g_zip}" -d "${ANDROID_SDK_ROOT}"
      rm -f "${g_zip}"
    fi
    export PATH="${gradle_home}/bin:${PATH}"
  fi

  echo "[ohv-android-build] Running Gradle :app:assembleDebug..."
  (
    cd "${work_root}/android"
    printf 'sdk.dir=%s\nndk.dir=%s\n' "${ANDROID_SDK_ROOT}" "${ANDROID_NDK_HOME}" > local.properties
    if [[ -f "./gradlew" ]]; then
      chmod +x ./gradlew
      ./gradlew :app:assembleDebug --no-daemon
    else
      gradle :app:assembleDebug --no-daemon
    fi
  )

  # 7. Stage APK to dist-colab/android/OpenHinoVoice-beta-debug.apk
  local apk_src="${work_root}/android/app/build/outputs/apk/debug/app-debug.apk"
  if [[ ! -f "${apk_src}" ]]; then
    echo "[ohv-android-build] ERROR: Expected APK not found at ${apk_src}" >&2
    exit 1
  fi

  mkdir -p "${out_dir}"
  local apk_dst="${out_dir}/OpenHinoVoice-beta-debug.apk"
  cp -f "${apk_src}" "${apk_dst}"
  # Run in the output directory so the checksum file holds no local path
  (cd "${out_dir}" && sha256sum OpenHinoVoice-beta-debug.apk > SHA256SUMS.txt)
  echo "[ohv-android-build] Staged APK: ${apk_dst} ($(du -h "${apk_dst}" | awk '{print $1}'))"
}

# ---------------------------------------------------------------------------
# Direct Linux CI / inside-Colab execution path
# ---------------------------------------------------------------------------
if [[ "$LOCAL_MODE" -eq 1 ]]; then
  run_local_android_build "$REPO_ROOT" "$OUT_DIR"
  exit 0
fi

# ---------------------------------------------------------------------------
# ColabCLI orchestration path (default target VM: ohv-v1-build)
# ---------------------------------------------------------------------------
if [[ ! -x "$COLAB_BIN" ]]; then
  echo "[colab_android_build] Error: colab CLI not found at '$COLAB_BIN'." >&2
  echo "  Install with: uv tool install google-colab-cli" >&2
  echo "  Or run directly on Linux CI with: ./scripts/colab_android_build.sh --local" >&2
  exit 1
fi

COLAB_GLOBAL_ARGS=(--auth "$COLAB_AUTH")
if [[ -n "$COLAB_CONFIG" ]]; then
  COLAB_GLOBAL_ARGS+=(--config "$COLAB_CONFIG")
fi

colab_cmd() {
  "$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" "$@"
}

TMP_DIR="$(mktemp -d -t ohv-android-colab-XXXXXX)"
SRC_TARBALL="${TMP_DIR}/ohv-android-src.tar.gz"
REMOTE_DRIVER="${TMP_DIR}/remote_android_build.py"
SESSION_CREATED=0

cleanup() {
  local rc=$?
  if [[ "$SESSION_CREATED" -eq 1 && "$KEEP_SESSION" -eq 0 && "$DRY_RUN" -eq 0 ]]; then
    echo "[colab_android_build] Stopping Colab session '${SESSION_NAME}'..."
    colab_cmd stop -s "$SESSION_NAME" || true
  fi
  rm -rf "$TMP_DIR"
  exit "$rc"
}
trap cleanup EXIT

echo "[colab_android_build] Packaging repository from '${REPO_ROOT}'..."
tar -C "$REPO_ROOT" -czf "$SRC_TARBALL" \
  --exclude='./target' \
  --exclude='./.git' \
  --exclude='./video' \
  --exclude='./releases' \
  --exclude='./.worktrees' \
  --exclude='./dist-colab' \
  --exclude='./android/.gradle' \
  --exclude='./android/app/build' \
  .

cat > "$REMOTE_DRIVER" <<'PYEOF'
#!/usr/bin/env python3
import pathlib
import shutil
import subprocess
import sys
import tarfile

SRC_TAR = pathlib.Path("/content/ohv-android-src.tar.gz")
WORK_DIR = pathlib.Path("/content/ohv-android-src")

if WORK_DIR.exists():
    shutil.rmtree(WORK_DIR)
WORK_DIR.mkdir(parents=True, exist_ok=True)
with tarfile.open(SRC_TAR, "r:gz") as tf:
    tf.extractall(WORK_DIR)

script = WORK_DIR / "scripts" / "colab_android_build.sh"
script.chmod(0o755)
p = subprocess.Popen(
    ["bash", str(script), "--local"],
    cwd=str(WORK_DIR),
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
sys.exit(rc)
PYEOF

NEW_ARGS=(new -s "$SESSION_NAME")
if [[ "$HIGH_MEM" -eq 1 ]]; then
  NEW_ARGS+=(--high-mem)
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[colab_android_build] DRY RUN — would execute:"
  if [[ "$REUSE_SESSION" -eq 0 ]]; then
    echo "  $COLAB_BIN ${COLAB_GLOBAL_ARGS[*]} ${NEW_ARGS[*]}"
  fi
  echo "  $COLAB_BIN ${COLAB_GLOBAL_ARGS[*]} upload -s ${SESSION_NAME} ${SRC_TARBALL} /content/ohv-android-src.tar.gz"
  echo "  $COLAB_BIN ${COLAB_GLOBAL_ARGS[*]} exec -s ${SESSION_NAME} --timeout 0 -f ${REMOTE_DRIVER}"
  echo "  $COLAB_BIN ${COLAB_GLOBAL_ARGS[*]} download -s ${SESSION_NAME} /content/ohv-android-src/dist-colab/android/OpenHinoVoice-beta-debug.apk ${OUT_DIR}/OpenHinoVoice-beta-debug.apk"
  exit 0
fi

if [[ "$REUSE_SESSION" -eq 0 ]]; then
  echo "[colab_android_build] Provisioning Colab session '${SESSION_NAME}'..."
  colab_cmd "${NEW_ARGS[@]}"
  SESSION_CREATED=1
else
  echo "[colab_android_build] Reusing warm Colab session '${SESSION_NAME}'..."
fi

echo "[colab_android_build] Uploading source archive to /content/ohv-android-src.tar.gz..."
colab_cmd upload -s "$SESSION_NAME" "$SRC_TARBALL" /content/ohv-android-src.tar.gz

echo "[colab_android_build] Executing remote Android Beta APK build on '${SESSION_NAME}'..."
colab_cmd exec -s "$SESSION_NAME" --timeout 0 -f "$REMOTE_DRIVER"

mkdir -p "$OUT_DIR"
echo "[colab_android_build] Downloading APK to '${OUT_DIR}/OpenHinoVoice-beta-debug.apk'..."
colab_cmd download -s "$SESSION_NAME" \
  /content/ohv-android-src/dist-colab/android/OpenHinoVoice-beta-debug.apk \
  "${OUT_DIR}/OpenHinoVoice-beta-debug.apk"

(cd "$OUT_DIR" && sha256sum OpenHinoVoice-beta-debug.apk > SHA256SUMS.txt)
echo "[colab_android_build] Done: ${OUT_DIR}/OpenHinoVoice-beta-debug.apk"
