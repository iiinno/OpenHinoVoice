//! Tier 0 (< 0.5ms) deterministic Japanese filler removal, width normalization, and profile formatting.

use std::sync::OnceLock;

use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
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

const FILLER_EMPTY: [&str; FILLERS.len()] = [""; FILLERS.len()];

fn filler_automaton() -> &'static AhoCorasick {
    static FILLER_AC: OnceLock<AhoCorasick> = OnceLock::new();
    FILLER_AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .match_kind(MatchKind::LeftmostLongest)
            .build(FILLERS)
            .expect("static FILLERS automaton must compile")
    })
}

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
        let ac = filler_automaton();
        // Zero-alloc fast check; iterate only if stripping a filler joins
        // surrounding characters into another filler (preserves idempotence).
        for _ in 0..8 {
            if !ac.is_match(&s) {
                break;
            }
            let next = ac.replace_all(&s, &FILLER_EMPTY);
            if next.len() == s.len() {
                break;
            }
            s = next;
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
    if profile == FormatProfile::Chat && cfg.trim_chat_trailing_period {
        while trimmed.ends_with('。') {
            trimmed.pop();
        }
        trimmed = trimmed.trim().to_string();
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
    use tear_pbt::{gens, prop_assert, prop_assert_eq};

    #[tear_pbt::test]
    fn tier0_formatting_is_idempotent_and_clean_for_arbitrary_japanese_inputs() {
        let token_gen = gens::constant_from(vec![
            "えーっと、",
            "えーと",
            "あのー、",
            "えっと",
            "ＧＰＵＩ",
            "１２３",
            "　",
            " ",
            "。",
            "、",
            "！",
            "？",
            "こんにちは",
            "音声入力",
            "えーっ",
            "と",
        ]);
        let input_gen = gens::vec(token_gen, 0..=20).map(|parts| parts.concat());
        let profile_gen = gens::constant_from(vec![
            FormatProfile::General,
            FormatProfile::Chat,
            FormatProfile::Email,
            FormatProfile::Code,
        ]);

        tear_pbt::property(
            (input_gen, profile_gen),
            |_cx, (text, profile)| -> Result<(), String> {
                let cfg = Tier0Config::default();
                let once = format_tier0(&text, profile, &cfg);
                let twice = format_tier0(&once, profile, &cfg);

                // Idempotence invariant
                prop_assert_eq!(&twice, &once);
                // No double spaces or fullwidth spaces remaining
                prop_assert!(!once.contains("  "));
                prop_assert!(!once.contains('\u{3000}'));
                // No fullwidth ASCII alnum remaining
                prop_assert!(!once.chars().any(|c| {
                    let code = c as u32;
                    (0xFF10..=0xFF19).contains(&code)
                        || (0xFF21..=0xFF3A).contains(&code)
                        || (0xFF41..=0xFF5A).contains(&code)
                }));
                // Chat mode never ends with trailing '。'
                if profile == FormatProfile::Chat {
                    prop_assert!(!once.ends_with('。'));
                }
                Ok(())
            },
        )
        .check();
    }

    #[test]
    fn single_pass_aho_corasick_filler_stripping_handles_common_and_nested_cases() {
        let cfg = Tier0Config::default();
        assert_eq!(
            format_tier0(
                "えーっと、あのー、こんにちは！",
                FormatProfile::General,
                &cfg
            ),
            "こんにちは！"
        );
        assert_eq!(
            format_tier0("えーっえーととテスト。", FormatProfile::Chat, &cfg),
            "テスト"
        );
        assert_eq!(
            format_tier0("フィラーなしの文章。", FormatProfile::General, &cfg),
            "フィラーなしの文章。"
        );
        let disabled = Tier0Config {
            strip_fillers: false,
            ..Tier0Config::default()
        };
        assert_eq!(
            format_tier0("えーっと、テスト", FormatProfile::General, &disabled),
            "えーっと、テスト"
        );
    }
}
