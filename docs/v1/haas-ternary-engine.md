# OpenHinoVoice v1.0 — Haas-ja-v1.0-Ternary Native Rust Engine Architecture

**Target Crate:** `crates/ohv-haas-ternary`  
**Upstream Model:** `StudioYebisu-ship-it/Haas-ja-v1.0-Ternary` (Apache-2.0, derived from `third-intelligence/Haas-ja-v1.0`)  
**Date:** 2026-12-16

## 1. Exact Binary Layout of `haas-ja-ternary.safetensors`

`haas-ja-ternary.safetensors` compresses `Haas-ja-v1.0.nemo` from **1,175.29 MiB** down to **166.54 MiB** (`174,627,045` bytes, **85.83% reduction**; SHA-256: `d213d05ce39b86a345ed165eec036d3620b040c0945ca66508297b98d3b5d84f`) with an embedded SentencePiece tokenizer.

### 1.1 Safetensors Metadata (`__metadata__`)
- `format`: `"haas-ja-redux-v1"` (strict loader guard).
- `spec`: JSON `{ "<key>": [kind, width, shape] }` (`kind` is `"ternary"` or `"int8"`, `width` is group size per `f32` scale, `shape` is logical unpacked shape).
- Companion scale tensor: `<key>_scale` (`f32`).
- Embedded tokenizer: raw SentencePiece `.model` protobuf bytes in tensor `"vocab"` (`3,072` tokens `0..=3071`; TDT `BLANK = 3072`).

### 1.2 Base-3 Ternary Packing (5 trits/byte = 1.60 bits/weight)
Each `u8` byte `b` packs 5 signed trits `{-1, 0, +1}` in little-endian base-3 ($3^5 = 243 \le 256$):
```text
t[k] = ((b / 3^k) % 3) - 1,  k ∈ {0, 1, 2, 3, 4},  divisors = [1, 3, 9, 27, 81]
```

### 1.3 Verified Model Architecture (`haas.py`)
- **Frontend**: 16 kHz mono `f32`, pre-emphasis `0.97`, centered STFT (`n_fft=512`, `hop_length=160`, `win_length=400`, window `preprocessor.featurizer.window`), Log-Mel `ln(fb @ |X|^2 + 2^-24)`, Bessel `(L-1)` normalization (`eps=1e-5`), time padded to multiple of `16`.
- **Pre-encode (8× subsampling)**: 5 Conv2d layers (`encoder.pre_encode.conv.{0,2,3,5,6}`) → `encoder.pre_encode.out` → `× 32.0` xscaling.
- **Encoder**: 24-layer FastConformer (`d_model=1024`, 8 heads × 128 RelPos MHSA, Macaron FFN1/FFN2 with SiLU, Conv module with GLU + depthwise `k=9` + BN + SiLU).
- **Predictor**: **2-layer Kimi Delta Attention (KDA)** linear-RNN (`hist[960, 3]`, `memory[5, 64, 64]`, L2-norm `q/k`, softplus decay, delta-rule update, RMSNorm, sigmoid gate).
- **TDT Joint**: `joint.joint_net.2(ReLU(audio_t + pred))` → tokens `0..=3072` + duration skips `0..=4` (max 10 emissions/frame).

## 2. Native Rust SIMD TL1 LUT-GEMV vs. Python/PyTorch

| Metric | Python `haas.py` | `ohv-haas-ternary` (Rust SIMD) |
| :--- | :--- | :--- |
| **Weight RAM** | 1.16 GiB (BF16) / 2.30 GiB (FP32) | **~166.5 MiB** zero-copy `memmap2` |
| **Steady-State RSS** | 1.5–2.8 GiB | **~200 MiB** (mmap + bucketed scratchpads) |
| **Cold Start** | 1.5–3.0 s | **< 10 ms** (`mmap` + header/vocab parse) |
| **Per-Utterance Alloc** | Dynamic tensors | **0** (pre-allocated 2s/5s/10s/15s/30s buckets) |

Instead of unpacking weights into DRAM, `packing.rs` builds a **144-byte L1-resident split LUT** (`27` entries for low 3 trits + `9` entries for high 2 trits) per 5-element activation block, replacing every weight multiplication with 2 L1 loads + 1 add across AVX2 (`x86_64`) and NEON (`aarch64` Android).
