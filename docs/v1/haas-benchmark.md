# OpenHinoVoice v1.0 — Pure-Rust Haas-ja-v1.0-Ternary Benchmark

Measured on real Japanese speech audio (`16 kHz` mono PCM16 WAV) using the production `StudioYebisu-ship-it/Haas-ja-v1.0-Ternary` (`haas-ja-ternary.safetensors`, `166.54 MiB`, `haas-ja-redux-v1` base-3 5-trits/byte format).

## 1. End-to-End ASR Inference: Pure Rust (`ohv-haas-ternary`) vs PyTorch (`haas.py`)

Environment: Colab Linux x86_64 CPU (2 vCPUs, AVX2 + FMA). Median of 3 runs after 1 warmup run.

| Engine | Model Load | Short Clip (`7.44 s`) | Short RTF | Long Clip (`18.96 s`) | Long RTF | Accuracy vs `haas.py` |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Pure Rust `ohv-haas-ternary` (AVX2/FMA group-32)** | **147.6 ms** | **2,204.5 ms** | **0.296×** | **6,488.0 ms** | **0.342×** | **100.0% exact match** |
| Pure Rust `ohv-haas-ternary` (pre-opt scalar fallback) | 164.3 ms | 14,890.8 ms | 2.002× | 37,493.3 ms | 1.978× | 100.0% exact match |
| Reference PyTorch `haas.py` (CPU FP32, 2 threads) | 4,718.0 ms | 1,793.0 ms | 0.241× | 3,000.0 ms | 0.158× | Baseline (100%) |

### Key Highlights
- **32.0× faster model load** than PyTorch (`147.6 ms` vs `4,718.0 ms`): `ohv-haas-ternary` keeps all 604M ternary parameters compressed in base-3 (`5 trits/byte`) and memory-maps the `166.54 MiB` safetensors archive directly, avoiding PyTorch's full FP32 dequantization (~2.4 GB RAM).
- **6.75× speedup** on real speech via the row-parallel group-32 register-blocked AVX2/FMA & ARM NEON micro-kernel (`14.89 s → 2.20 s` on `7.44 s` audio, RTF `0.296×` — **3.37× faster than real-time** even on a 2-vCPU VM).
- **100% bit-accurate Japanese transcription** matching upstream `haas.py` character-for-character:
  - Short (`7.44 s`, 27 tokens): `こんにちはオープン日のボイスの音声認識テストです今日はいい天気ですね`
  - Long (`18.96 s`, 76 tokens): `オープンヒノボイスはジュンラスト製の産地量子化モデルを使ってローカル環境で高速に日本語を文字起こしできる音声入力アプリですクラウドに音声を送らないのでプライバシーも安全です`

## 2. Legacy `llama-server` Post-Processing vs Pure-Rust Tier-0 (`ohv-format-fast`)

Previously, OpenHinoVoice spawned a local `llama-server` child process to punctuate and format Japanese transcripts. In v1.0, `llama-server` is completely removed and replaced by the in-process pure-Rust `ohv-format-fast` Tier-0 pipeline.

Measured on the local Linux workstation (`llama-server` with `turion-jev-0.8b-Q4_K_M.gguf`, 4 CPU threads, `/v1/chat/completions`, median of 3 requests):

| Stage / Metric | Legacy `llama-server` (0.8B Q4_K_M) | Pure-Rust `ohv-format-fast` (v1.0) | Speedup / Savings |
| --- | ---: | ---: | --- |
| Process / Model Startup | `1,934.0 ms` | **`0 ms`** (in-process) | Eliminated |
| Extra Resident Memory (RSS) | `266.1 MB` | **`< 1 MB`** | **-265 MB RSS** |
| Short Transcript Formatting (34 chars) | `679.2 ms` | **`< 0.1 ms`** | **> 6,700× faster** |
| Long Transcript Formatting (94 chars) | `2,489.7 ms` | **`< 0.1 ms`** | **> 24,000× faster** |
| External Child Process / HTTP Loopback | Required | **None (zero IPC)** | Zero crash surface |

## 3. Reproducing

```bash
cargo run --release -p ohv-haas-ternary --example haas_bench -- \
  /path/to/haas-ja-ternary.safetensors \
  /path/to/test_ja_short.wav \
  /path/to/test_ja_long.wav
```
