# OpenHinoVoice v1.0 — Pure-Rust Haas-ja-v1.0-Ternary Benchmark

Measured on real Japanese speech audio (`16 kHz` mono PCM16 WAV) using the production `StudioYebisu-ship-it/Haas-ja-v1.0-Ternary` (`haas-ja-ternary.safetensors`, `166.54 MiB`, `haas-ja-redux-v1` base-3 5-trits/byte format).

## 1. End-to-End ASR Inference: Pure Rust (`ohv-haas-ternary`) vs PyTorch (`haas.py`)

Environment: Colab Linux x86_64 CPU (AMD EPYC 7B12, 4 physical cores / 8 threads, AVX2 + FMA). Median of 3 runs after 1 warmup run.

| Engine | Model Load | Short Clip (`7.44 s`) | Short RTF | Long Clip (`18.96 s`) | Long RTF | Speedup vs Scalar | Accuracy vs `haas.py` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Pure Rust `ohv-haas-ternary` (T-MAC 32×3 LUT + AVX2/NEON)** | **382.1 ms** | **431.2 ms** | **0.058×** | **1,210.3 ms** | **0.064×** | **34.5× / 31.0×** | **100.0% exact match** |
| Reference PyTorch `haas.py` (CPU FP32) | 4,718.0 ms | 1,793.0 ms | 0.241× | 3,000.0 ms | 0.158× | 8.3× / 12.5× | Baseline (100%) |
| Pure Rust `ohv-haas-ternary` (initial scalar baseline) | 164.3 ms | 14,890.8 ms | 2.002× | 37,493.3 ms | 1.978× | 1.0× | 100.0% exact match |

### Key Highlights
- **34.5× faster on short speech / 31.0× faster on long speech** than the initial pure-Rust scalar engine (`14,890.8 ms → 431.2 ms` on `7.44 s` audio, RTF `0.058×` = **17.2× faster than real-time**; `37,493.3 ms → 1,210.3 ms` on `18.96 s` audio, RTF `0.064×` = **15.7× faster than real-time**).
- **4.16× faster than PyTorch CPU** on short clips (`431.2 ms` vs `1,793.0 ms`) and **2.48× faster than PyTorch CPU** on long clips (`1,210.3 ms` vs `3,000.0 ms`), with **12.3× faster model startup** (`382.1 ms` vs `4,718.0 ms`) and ~166 MiB mmap footprint vs PyTorch's ~2.4 GB FP32 expansion.
- **100% portable general-purpose CPU optimizations** (runtime AVX2+FMA / ARM NEON feature detection + clean scalar fallback):
  - **T-MAC nibble-LUT (`vpshufb` + `vpaddb` + `vpmaddubsw`)**: 32-row × 3-frame register-blocked AVX2 (`17.45 MACs/op`) and ARM NEON `vqtbl1q_u8` kernels with L1d-resident tiling (`TF=24`), group-major LUTs, hoisted base-3 decode, and thread-local buffer pooling.
  - **4-frame INT8 `maddubs` AVX2** for `Int8Matrix` (`pre_encode.out` `[1024, 4096]`, `joint.joint_net.2` `[3078, 640]`).
  - **4-channel × 16-pixel AVX2 FMA `conv2d` 1×1**, branchless interior `3×3` stride-2 `conv2d`, hoisted AVX2 attention head loop, contiguous transposed depthwise conv1d + fused BatchNorm, and parallel AVX2 minimax-polynomial SiLU / GLU.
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
