//! Native pure-Rust SIMD inference engine for StudioYebisu Haas-ja models:
//! `Haas-ja-v1.0-Ternary`, `Haas-ja-v1.5-Ternary`, and `Haas-ja-v1.5-Q4` (4-bit group-64).
//!
//! Implements base-3 ternary and signed 4-bit pair packing (`packing.py`),
//! 16 kHz Log-Mel frontend, 24-layer FastConformer + 2-layer KDA + TDT decoder
//! (with v1.5 `verbatim`/`intended` transcript modes, buffered streaming with
//! depthwise-conv future-leak correction, and Focus Mode FiLM speaker conditioning),
//! and embedded SentencePiece tokenizer (`haas.py`).

pub mod decoder;
pub mod encoder;
pub mod engine;
pub mod frontend;
pub mod packing;
pub mod tokenizer;
pub mod weights;

pub use decoder::{
    kda_step_math, l2_normalize_in_place, layer_norm, rms_norm_in_place, sigmoid, silu, softplus,
    HaasDecoder, KdaLayerState, KdaState, TranscriptMode,
};
pub use encoder::{
    sinusoidal_positions, streaming_masks, HaasEncoder, SpeakerVoiceprint, StreamConfig,
    StreamingMasks, SPEAKER_EMBED_DIM,
};
pub use engine::{
    find_stable_pause_boundary, BucketedScratchpad, EmbeddedSentencePiece, EngineStats, HaasConfig,
    HaasError, HaasStreamingSession, HaasTernaryEngine, HaasTranscript, StreamingPartial,
    TranscriptionResult, BLANK_TOKEN_ID, D_MODEL, ENCODER_LAYERS, HEAD_DIM, KDA_HEADS,
    KDA_HEAD_DIM, KDA_LAYERS, NUM_HEADS,
};
pub use frontend::{
    segment_audio, FrontendScratchpad, HaasFrontend, MelFeatures, HOP_LENGTH, LOG_ZERO_GUARD,
    MIN_SAMPLES, NORM_EPS, N_FFT, PRE_EMPHASIS, SAMPLE_RATE, TIME_PAD_MULTIPLE, WIN_LENGTH,
};
pub use packing::{
    dequantize_int8_to_f32, dequantize_q4_to_f32, dequantize_ternary_to_f32, pack_q4, pack_ternary,
    q4_gemv_f32, ternary_gemv_f32, ternary_gemv_tl1_f32, unpack_q4, unpack_ternary, QuantKind,
    TensorSpec, FORMAT, TERNARY_LUT, TRITS_PER_BYTE,
};
pub use tokenizer::{SentencePieceTokenizer, BLANK_ID, VOCAB_SIZE};
pub use weights::{
    HaasWeights, Int8Matrix, LinearWeight, Q4Matrix, TernaryMatrix, HAAS_SAFETENSORS_BYTES,
    HAAS_SAFETENSORS_SHA256, HAAS_SAFETENSORS_URL, HAAS_V15_Q4_BYTES, HAAS_V15_Q4_SHA256,
    HAAS_V15_Q4_URL, HAAS_V15_TERNARY_BYTES, HAAS_V15_TERNARY_SHA256, HAAS_V15_TERNARY_URL,
    MODE_TAG_TENSOR, SPEAKER_MOD_BIAS_TENSOR, SPEAKER_MOD_WEIGHT_TENSOR,
};
