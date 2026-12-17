//! Native pure-Rust SIMD ternary ASR engine for `StudioYebisu-ship-it/Haas-ja-v1.0-Ternary`.
//!
//! Implements the exact `haas-ja-redux-v1` base-3 ternary packing (`packing.py`),
//! 16 kHz Log-Mel frontend, 24-layer FastConformer + 2-layer KDA + TDT decoder
//! structure, and embedded SentencePiece tokenizer (`haas.py`).

pub mod decoder;
pub mod encoder;
pub mod engine;
pub mod frontend;
pub mod packing;
pub mod tokenizer;
pub mod weights;

pub use decoder::{
    kda_step_math, l2_normalize_in_place, layer_norm, rms_norm_in_place, sigmoid, silu, softplus,
    HaasDecoder, KdaLayerState, KdaState,
};
pub use encoder::{sinusoidal_positions, HaasEncoder};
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
    dequantize_int8_to_f32, dequantize_ternary_to_f32, pack_ternary, ternary_gemv_f32,
    ternary_gemv_tl1_f32, unpack_ternary, QuantKind, TensorSpec, FORMAT, TERNARY_LUT,
    TRITS_PER_BYTE,
};
pub use tokenizer::{SentencePieceTokenizer, BLANK_ID, VOCAB_SIZE};
pub use weights::{
    HaasWeights, Int8Matrix, LinearWeight, TernaryMatrix, HAAS_SAFETENSORS_BYTES,
    HAAS_SAFETENSORS_SHA256, HAAS_SAFETENSORS_URL,
};
