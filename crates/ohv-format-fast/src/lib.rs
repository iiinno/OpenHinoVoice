//! Sub-10ms real-time Japanese formatter for OpenHinoVoice v1.0 (zero `llama-server`).

pub mod lexicon_ac;
pub mod speculative;
pub mod tier0_rules;

pub use lexicon_ac::{FastLexicon, LexiconEntry};
pub use speculative::{
    FormatOutput, FormatProfile, FormattingPipeline, NeuralRefiner, SpeculativeStage,
};
pub use tier0_rules::{format_tier0, Tier0Config};
