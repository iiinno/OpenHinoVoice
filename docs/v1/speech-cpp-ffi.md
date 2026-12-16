# OpenHinoVoice v1.0: `speech.cpp` v0.18.1 Direct C-API & Low-Latency ASR Architecture

**Date:** 2026-12-16  
**Branch:** `feat/v1-major-update`  
**Crate:** `crates/ohv-speech-ffi`  
**Target Runtime:** `nyosegawa/speech.cpp` `v0.18.1` (C API `4.x`, SOVERSION `4`)

## 1. Latency Comparison: JSON-RPC Worker IPC vs. Direct In-Process FFI

| Pipeline Stage | `speech worker` (stdin/stdout JSON-RPC + WAV/base64) | Direct `libloading` C-API (`ohv-speech-ffi`) | Expected Improvement |
| --- | --- | --- | --- |
| **Audio transport (3 s @ 48 kHz mono `f32`)** | WAV header + temp file write or base64 (~1.02 MB JSON line) + pipe copy (4–15 ms; worse under Defender) | Direct `&[f32]` pointer into `speech_request_set_audio()` (~0.05 ms) | 4–15 ms saved; zero disk I/O |
| **IPC & JSON framing** | `serde_json` + pipe context switch + child parse (1–4 ms) | Direct C call on dedicated ASR thread (< 0.01 ms) | 1–4 ms saved; tighter p99 |
| **Speech boundary detection** | RMS-only energy gate | Sub-10 ms RMS pre-gate + streaming `silero-vad` (`32 ms` chunk, ~0.02 ms compute, `4.3 ms` resampler holdback @ 48 kHz) | Immediate UI onset + click rejection |
| **Backend loading (`v0.18.1`)** | Separate CPU vs. Vulkan binaries | Single `speech.dll` / `libspeech.so.4` with dynamic `ggml` Vulkan loading & automatic CPU fallback | Zero-config GPU acceleration |

## 2. Streaming Silero-VAD + `model.options` Negotiation
- Uses `speech_model_load` / `speech_model_free` (no global `speech_init`), `speech_option_from_name()` for ABI-resilient option binding across `4.x` releases, and `speech_model_info_json()` to inspect `model.options` (`keywords`, `timestamps`, `decoding`, `decode_on_cpu`).
- Automatically suppresses `timestamps = true` when `keywords` is set on Haas (Haas two-pass keyword decoding is mutually exclusive with timestamps).
- Gracefully returns `FfiError::Unavailable(FallbackMetadata)` when `speech.dll` is absent so OpenHinoVoice falls back transparently to `speech worker` JSON-RPC + RMS VAD.
