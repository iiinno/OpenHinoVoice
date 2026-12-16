//! Tier 0 (< 0.5ms) deterministic Japanese filler removal, width normalization, and profile formatting.

use serde::{Deserialize, Serialize};

use crate::speculative::FormatProfile;

const FILLERS: &[&str] = &[
    "えーっと、",
    "えーっと",
    "えーと、",
    "えーと",
    "あのー、",
    "あのー",
    "そのー、",
    "そのー",
    "うーんと、",
    "うーんと",
    "えっと、",
    "えっと",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tier0Config {
    pub strip_fillers: bool,
    pub normalize_fullwidth_ascii: bool,
    pub trim_chat_trailing_period: bool,
}

impl Default for Tier0Config {
    fn default() -> Self {
        Self {
            strip_fillers: true,
            normalize_fullwidth_ascii: true,
            trim_chat_trailing_period: true,
        }
    }
}

/// Runs deterministic sub-millisecond Tier-0 cleanup on raw ASR output.
pub fn format_tier0(input: &str, profile: FormatProfile, cfg: &Tier0Config) -> String {
    let mut s = input.trim().to_string();
    if s.is_empty() {
        return s;
    }

    if cfg.strip_fillers {
        for filler in FILLERS {
            if s.contains(filler) {
                s = s.replace(filler, "");
            }
        }
    }

    if cfg.normalize_fullwidth_ascii {
        s = normalize_fullwidth_alnum(&s);
    }

    // Collapse repeated spaces and clean space before Japanese punctuation.
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for ch in s.chars() {
        if ch == ' ' || ch == '\u{3000}' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            if prev_space && matches!(ch, '。' | '、' | '！' | '？') {
                out.pop();
            }
            out.push(ch);
            prev_space = false;
        }
    }

    let mut trimmed = out.trim().to_string();
    if profile == FormatProfile::Chat && cfg.trim_chat_trailing_period && trimmed.ends_with('。') {
        trimmed.pop();
    }
    trimmed
}

fn normalize_fullwidth_alnum(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        let code = ch as u32;
        if (0xFF10..=0xFF19).contains(&code)
            || (0xFF21..=0xFF3A).contains(&code)
            || (0xFF41..=0xFF5A).contains(&code)
        {
            if let Some(ascii) = char::from_u32(code - 0xFEE0) {
                out.push(ascii);
                continue;
            }
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_fillers_and_normalizes_chat() {
        let cfg = Tier0Config::default();
        let res = format_tier0("えーと、ＧＰＵＩで　作る。", FormatProfile::Chat, &cfg);
        assert_eq!(res, "GPUIで 作る");
    }
}
