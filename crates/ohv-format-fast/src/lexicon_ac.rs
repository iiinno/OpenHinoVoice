//! Zero-regex, O(n) Aho-Corasick (`LeftmostLongest`) custom lexicon replacement engine.

use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LexiconEntry {
    pub reading: String,
    pub surface: String,
}

/// Precompiled multi-pattern Japanese lexicon with single-pass O(n) replacement.
pub struct FastLexicon {
    ac: Option<AhoCorasick>,
    replacements: Vec<String>,
}

impl FastLexicon {
    pub fn empty() -> Self {
        Self {
            ac: None,
            replacements: Vec::new(),
        }
    }

    pub fn compile(entries: &[LexiconEntry]) -> Self {
        let mut patterns = Vec::with_capacity(entries.len());
        let mut replacements = Vec::with_capacity(entries.len());
        for e in entries {
            if !e.reading.is_empty() {
                patterns.push(e.reading.as_str());
                replacements.push(e.surface.clone());
            }
        }
        if patterns.is_empty() {
            return Self::empty();
        }
        let ac = AhoCorasickBuilder::new()
            .match_kind(MatchKind::LeftmostLongest)
            .build(&patterns)
            .ok();
        Self { ac, replacements }
    }

    pub fn apply(&self, input: &str) -> String {
        match &self.ac {
            Some(ac) => ac.replace_all(input, &self.replacements),
            None => input.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_match_non_recursive() {
        let lex = FastLexicon::compile(&[
            LexiconEntry {
                reading: "ひのぼいす".into(),
                surface: "OpenHinoVoice".into(),
            },
            LexiconEntry {
                reading: "じーぴーゆーあい".into(),
                surface: "GPUI".into(),
            },
        ]);
        assert_eq!(
            lex.apply("ひのぼいすをじーぴーゆーあいで作る"),
            "OpenHinoVoiceをGPUIで作る"
        );
    }
}
