# OpenHinoVoice v1.0 — Sub-10ms Real-Time Japanese Formatter (`ohv-format-fast`)

**Date:** 2026-12-16  
**Crate:** `crates/ohv-format-fast`  
**Strict Constraint:** **ZERO `llama-server`** (no HTTP/IPC round-trip, no slow autoregressive LLM token bottleneck on the hot path).

## 1. 3-Tier Ultra-Low-Latency Formatting Architecture

| Tier | Target Latency | Mechanism | Use Case |
| :--- | :---: | :--- | :--- |
| **Tier 0 (Always-On)** | **< 0.5 ms** | Precompiled `aho-corasick` (`LeftmostLongest`) lexicon + deterministic Japanese filler stripper + punctuation/width/code-mode normalizer | Instant default formatting for every utterance (Desktop & Android) |
| **Tier 1 (Optional In-Process)** | **5–25 ms** | Pluggable in-process ONNX/Candle tiny Japanese punctuation & kanji-disambiguation model (no HTTP, no `llama-server`) | High-precision long dictation without cloud dependency |
| **Tier 2 (Speculative Commit)** | **0 ms perceived** | Commit Tier-0 immediately; optional async cloud polish only when explicitly requested by user | Zero perceived waiting while keeping optional polish available |

## 2. Context-Aware App Profiles
- `Code`: Preserves ASCII identifiers (`snake_case`, `camelCase`, `::`, `->`), skips Japanese full-width symbol conversion inside code tokens.
- `Chat`: Natural casual punctuation (optional trailing `。` trim for Slack/Discord).
- `Email` / `General`: Full Japanese punctuation normalization, filler removal (`えーと`, `あのー`, `そのー`, `まあ`), and half-width ASCII/digit normalization.
