#!/usr/bin/env bash
set -euo pipefail

# OpenHinoVoice Fast Colab Iteration Loop
# Preserves remote /content/ohv-src mtimes & Cargo incremental cache via
# in-place SHA-256 delta sync, then runs targeted bench/test/check/release modes.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

SESSION="${OHV_COLAB_SESSION:-ohv-loop}"
MODE="haas-bench"
FULL_SYNC=0
NO_SYNC=0
RELEASE_PROFILE=0
THREADS="4"
SCALING=0
MODEL_PATH="/content/ohv-bench/haas-ja-ternary.safetensors"
WAV_PATH="/content/ohv-bench/short.wav"
REMOTE_SRC="/content/ohv-src"
REMOTE_DELTA="/content/ohv-delta.tar.gz"
REMOTE_TARGET_DIR="/content/ohv-cache/target"
COLAB_CLI="${COLAB_CLI:-colab}"
GOLDEN_TEXT=""

SYNC_PATHS=(
  "Cargo.toml"
  "Cargo.lock"
  "crates"
  "scripts"
  "tests"
)

log() { printf '[colab-fast-loop] %s\n' "$*"; }
die() { printf '[colab-fast-loop] ERROR: %s\n' "$*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    -s|--session) SESSION="$2"; shift 2 ;;
    -m|--mode) MODE="$2"; shift 2 ;;
    --full) FULL_SYNC=1; shift ;;
    --no-sync) NO_SYNC=1; shift ;;
    --release-profile) RELEASE_PROFILE=1; shift ;;
    --threads) THREADS="$2"; shift 2 ;;
    --scaling) SCALING=1; shift ;;
    --model) MODEL_PATH="$2"; shift 2 ;;
    --wav) WAV_PATH="$2"; shift 2 ;;
    --golden-text) GOLDEN_TEXT="$2"; shift 2 ;;
    *) die "Unknown argument: $1" ;;
  esac
done

if [[ "$SCALING" -eq 1 ]]; then
  THREAD_LIST="1 2 4 8"
else
  THREAD_LIST="$THREADS"
fi

colab_exec_bash() {
  local bash_script="$1"
  local timeout="${2:-180}"
  python3 - "$bash_script" <<'PY' | "$COLAB_CLI" exec -s "$SESSION" --timeout "$timeout"
import sys, base64
b64 = base64.b64encode(sys.argv[1].encode('utf-8')).decode('ascii')
print(f"""import base64, subprocess, sys
script = base64.b64decode({b64!r}).decode('utf-8')
p = subprocess.Popen(['bash', '-euo', 'pipefail', '-c', script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end='', flush=True)
rc = p.wait()
if rc != 0:
    print(f'[remote-exit] {{rc}}', flush=True)
    sys.exit(rc)
""")
PY
}

sync_delta() {
  local tmp_dir file_list tar_path count
  tmp_dir="$(mktemp -d)"
  trap 'rm -rf "$tmp_dir"' RETURN
  file_list="${tmp_dir}/files.lst"
  tar_path="${tmp_dir}/ohv-delta.tar.gz"

  pushd "$REPO_ROOT" >/dev/null
  if [[ "$FULL_SYNC" -eq 1 ]]; then
    { git ls-files -- "${SYNC_PATHS[@]}"; git ls-files --others --exclude-standard -- "${SYNC_PATHS[@]}"; } \
      | sort -u | while IFS= read -r f; do [[ -f "$f" ]] && printf '%s\n' "$f"; done > "$file_list"
  else
    { git diff --name-only -- "${SYNC_PATHS[@]}"; git diff --cached --name-only -- "${SYNC_PATHS[@]}"; git ls-files --others --exclude-standard -- "${SYNC_PATHS[@]}"; } \
      | sort -u | while IFS= read -r f; do [[ -f "$f" ]] && printf '%s\n' "$f"; done > "$file_list"
  fi

  count="$(wc -l < "$file_list" | tr -d ' ')"
  if [[ "$count" -eq 0 ]]; then
    popd >/dev/null
    log "No local changes under sync paths; skipping upload."
    return 0
  fi

  tar -czf "$tar_path" -T "$file_list"
  local tar_size
  tar_size="$(du -h "$tar_path" | cut -f1)"
  popd >/dev/null

  log "Uploading ${count} file(s) (${tar_size}) to ${SESSION}:${REMOTE_DELTA}..."
  "$COLAB_CLI" upload -s "$SESSION" "$tar_path" "$REMOTE_DELTA"

  colab_exec_bash "python3 - <<'PYEOF'
import hashlib, os, tarfile, tempfile
tar_path = '${REMOTE_DELTA}'
dest_root = os.path.abspath('${REMOTE_SRC}')
os.makedirs(dest_root, exist_ok=True)
updated = unchanged = 0
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(65536), b''): h.update(c)
    return h.hexdigest()
with tarfile.open(tar_path, 'r:gz') as tf:
    for m in tf.getmembers():
        if not m.isfile(): continue
        rel = os.path.normpath(m.name)
        if rel.startswith('..') or os.path.isabs(rel): continue
        target = os.path.abspath(os.path.join(dest_root, rel))
        data = tf.extractfile(m).read()
        nh = hashlib.sha256(data).hexdigest()
        if os.path.isfile(target) and sha(target) == nh:
            unchanged += 1
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(target), prefix='.ohv_')
        with os.fdopen(fd, 'wb') as out: out.write(data)
        os.chmod(tmp, m.mode & 0o777)
        os.replace(tmp, target)
        updated += 1
os.remove(tar_path)
print(f'[remote-sync] updated={updated} unchanged={unchanged} (mtime preserved)')
PYEOF" 60
}

remote_env() {
  local unset_wrapper="${1:-0}"
  cat <<EOF
export PATH="\$HOME/.cargo/bin:\$PATH"
export CARGO_TARGET_DIR="${REMOTE_TARGET_DIR}"
export CARGO_INCREMENTAL=1
export CARGO_BUILD_JOBS="\$(nproc)"
EOF
  [[ "$unset_wrapper" -eq 1 ]] && printf 'unset RUSTC_WRAPPER\n'
  printf 'cd "%s"\n' "$REMOTE_SRC"
}

if [[ "$NO_SYNC" -eq 0 ]]; then
  sync_delta
fi

case "$MODE" in
  haas-bench)
    if [[ "$RELEASE_PROFILE" -eq 1 ]]; then
      PFLAG="--release"; PDIR="release"; UNSET_W=0
    else
      PFLAG="--profile bench-fast"; PDIR="bench-fast"; UNSET_W=1
    fi
    GOLD_ARG=""
    [[ -n "$GOLDEN_TEXT" ]] && GOLD_ARG="--golden-text '${GOLDEN_TEXT}'"
    colab_exec_bash "$(remote_env "$UNSET_W")
echo '=== [haas-bench] cargo test -p ohv-haas-ternary ==='
cargo test ${PFLAG} -p ohv-haas-ternary
echo '=== [haas-bench] cargo build ${PFLAG} -p ohv-haas-ternary --example haas_bench ==='
cargo build ${PFLAG} -p ohv-haas-ternary --example haas_bench
BIN=\"\${CARGO_TARGET_DIR}/${PDIR}/examples/haas_bench\"
for t in ${THREAD_LIST}; do
  echo \"--- haas_bench (RAYON_NUM_THREADS=\${t}) ---\"
  RAYON_NUM_THREADS=\"\${t}\" OHV_PROFILE=1 \"\$BIN\" --iters 5 --json ${GOLD_ARG} \"${MODEL_PATH}\" \"${WAV_PATH}\"
done" 240
    ;;
  haas-test)
    colab_exec_bash "$(remote_env 0)
cargo test -p ohv-haas-ternary
cargo test -p ohv-haas-ternary --no-default-features
cargo clippy -p ohv-haas-ternary --all-targets -- -D warnings" 180
    ;;
  core-test)
    colab_exec_bash "$(remote_env 0)
cargo nextest run -p ohv-core -p ohv-haas-ternary -p ohv-format-fast -p ohv-speech-ffi -p ohv-win-io -p ohv-mobile-ffi -p ohv-tear-tests
cargo run --release -p ohv-e2e-harness" 240
    ;;
  desktop-check)
    colab_exec_bash "$(remote_env 0)
cargo check -p ohv-desktop -p ohv-ui-app -p ohv-ui-overlay -p ohv-m3e-theme
cargo test -p ohv-desktop -p ohv-ui-app -p ohv-ui-overlay -p ohv-m3e-theme" 240
    ;;
  desktop-release)
    colab_exec_bash "$(remote_env 0)
cargo build --release -p ohv-desktop
ls -lh \"\${CARGO_TARGET_DIR}/release/ohv-desktop\"" 300
    mkdir -p "${REPO_ROOT}/dist-colab/bin"
    "$COLAB_CLI" download -s "$SESSION" "${REMOTE_TARGET_DIR}/release/ohv-desktop" "${REPO_ROOT}/dist-colab/bin/ohv-desktop.tmp"
    chmod +x "${REPO_ROOT}/dist-colab/bin/ohv-desktop.tmp"
    mv -f "${REPO_ROOT}/dist-colab/bin/ohv-desktop.tmp" "${REPO_ROOT}/dist-colab/bin/ohv-desktop"
    log "Updated ${REPO_ROOT}/dist-colab/bin/ohv-desktop"
    ;;
  *) die "Unknown mode: $MODE" ;;
esac
