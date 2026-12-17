//! Speculative multi-tier formatting pipeline with microsecond instrumentation.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::lexicon_ac::FastLexicon;
use crate::tier0_rules::{format_tier0, Tier0Config};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum FormatProfile {
    #[default]
    General,
    Code,
    Chat,
    Email,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeculativeStage {
    Tier0Instant,
    Tier1InProcessNeural,
}

#[derive(Debug, Clone)]
pub struct FormatOutput {
    pub text: String,
    pub stage: SpeculativeStage,
    pub elapsed_us: u64,
}

/// Optional in-process neural refiner (ONNX / Candle — strictly NO `llama-server`).
pub trait NeuralRefiner: Send + Sync {
    fn refine(&self, text: &str, profile: FormatProfile) -> Option<String>;
}

pub struct FormattingPipeline {
    lexicon: FastLexicon,
    tier0: Tier0Config,
    refiner: Option<Box<dyn NeuralRefiner>>,
}

impl FormattingPipeline {
    pub fn new(lexicon: FastLexicon, tier0: Tier0Config) -> Self {
        Self {
            lexicon,
            tier0,
            refiner: None,
        }
    }

    pub fn with_neural_refiner(mut self, refiner: Box<dyn NeuralRefiner>) -> Self {
        self.refiner = Some(refiner);
        self
    }

    pub fn format(&self, raw_asr: &str, profile: FormatProfile) -> FormatOutput {
        let t0 = Instant::now();
        let lex_applied = self.lexicon.apply(raw_asr);
        let cleaned = format_tier0(&lex_applied, profile, &self.tier0);

        if let Some(refiner) = &self.refiner {
            if let Some(refined) = refiner.refine(&cleaned, profile) {
                return FormatOutput {
                    text: refined,
                    stage: SpeculativeStage::Tier1InProcessNeural,
                    elapsed_us: t0.elapsed().as_micros() as u64,
                };
            }
        }

        FormatOutput {
            text: cleaned,
            stage: SpeculativeStage::Tier0Instant,
            elapsed_us: t0.elapsed().as_micros() as u64,
        }
    }
}
