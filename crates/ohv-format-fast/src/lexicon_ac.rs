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
    use tear_pbt::{gens, prop_assert, prop_assert_eq};

    #[tear_pbt::test]
    fn lexicon_prefers_longest_match_and_ignores_empty_readings() {
        let lex = FastLexicon::compile(&[
            LexiconEntry {
                reading: "".into(),
                surface: "SHOULD_NOT_APPEAR".into(),
            },
            LexiconEntry {
                reading: "ひのぼいす".into(),
                surface: "HinoVoice".into(),
            },
            LexiconEntry {
                reading: "おーぷんひのぼいす".into(),
                surface: "OpenHinoVoice".into(),
            },
            LexiconEntry {
                reading: "じーぴーゆーあい".into(),
                surface: "GPUI".into(),
            },
        ]);

        let token_gen = gens::constant_from(vec![
            "おーぷんひのぼいす",
            "ひのぼいす",
            "じーぴーゆーあい",
            "を",
            "で",
            "使う",
        ]);
        let text_gen = gens::vec(token_gen, 0..=12).map(|parts| parts.concat());

        tear_pbt::property(text_gen, |_cx, text| -> Result<(), String> {
            let out = lex.apply(&text);
            prop_assert!(!out.contains("SHOULD_NOT_APPEAR"));
            prop_assert!(!out.contains("おーぷんひのぼいす"));
            prop_assert!(!out.contains("ひのぼいす"));
            prop_assert!(!out.contains("じーぴーゆーあい"));
            prop_assert_eq!(lex.apply(&out), out);
            Ok(())
        })
        .check();
    }
}
