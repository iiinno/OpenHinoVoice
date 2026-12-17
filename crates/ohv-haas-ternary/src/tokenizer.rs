//! Pure-Rust, zero-dependency SentencePiece `.model` (`ModelProto`) protobuf decoder
//! for `StudioYebisu-ship-it/Haas-ja-v1.0-Ternary`.

use crate::HaasError;

/// Number of SentencePiece vocabulary entries in `Haas-ja-v1.0-Ternary`.
pub const VOCAB_SIZE: usize = 3072;

/// TDT/RNN-T blank token ID (immediately following the 3072 SentencePiece pieces).
pub const BLANK_ID: usize = 3072;

const METASPACE: char = '\u{2581}';

/// Embedded SentencePiece tokenizer parsed from raw `ModelProto` protobuf bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SentencePieceTokenizer {
    pieces: Vec<String>,
}

impl SentencePieceTokenizer {
    /// Parses a SentencePiece `ModelProto` binary protobuf (wire format) and extracts
    /// all `SentencePiece.piece` strings from repeated field 1 (`0x0A`).
    pub fn from_model_proto(bytes: &[u8]) -> Result<Self, HaasError> {
        let mut pieces = Vec::with_capacity(VOCAB_SIZE);
        let mut i = 0usize;
        while i < bytes.len() {
            let (tag, next) = read_varint(bytes, i)?;
            i = next;
            let field = tag >> 3;
            let wire = tag & 0x7;
            if field == 0 {
                return Err(HaasError::InvalidTokenizer(
                    "invalid protobuf field number 0".into(),
                ));
            }
            if field == 1 && wire == 2 {
                let (len, start) = read_len_delimited(bytes, i)?;
                let end = start + len;
                pieces.push(parse_sentence_piece(&bytes[start..end])?);
                i = end;
            } else {
                i = skip_field(bytes, i, wire)?;
            }
        }
        Ok(Self { pieces })
    }

    /// Constructs a tokenizer directly from an ordered list of SentencePiece piece strings.
    pub fn from_pieces(pieces: Vec<String>) -> Self {
        Self { pieces }
    }

    /// Returns the number of pieces in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    /// Returns the raw SentencePiece piece string for `id`, if in bounds.
    pub fn piece(&self, id: usize) -> Option<&str> {
        self.pieces.get(id).map(String::as_str)
    }

    /// Decodes a sequence of token IDs into UTF-8 text using standard SentencePiece
    /// `decode_pieces` semantics:
    /// - Ignores any `id >= self.pieces.len()` (including `BLANK_ID = 3072`).
    /// - Accumulates consecutive `<0xXX>` byte-fallback tokens and flushes via
    ///   `String::from_utf8_lossy`.
    /// - Replaces SentencePiece metaspace `▁` (`\u{2581}`) with `' '` and trims leading space.
    pub fn decode(&self, token_ids: &[usize]) -> String {
        let mut out = String::new();
        let mut byte_buf: Vec<u8> = Vec::new();

        for &id in token_ids {
            let Some(piece) = self.pieces.get(id) else {
                continue;
            };
            if let Some(b) = parse_byte_token(piece) {
                byte_buf.push(b);
            } else {
                flush_bytes(&mut byte_buf, &mut out);
                out.push_str(piece);
            }
        }
        flush_bytes(&mut byte_buf, &mut out);

        let replaced = out.replace(METASPACE, " ");
        replaced.trim_start_matches(' ').to_string()
    }
}

fn flush_bytes(byte_buf: &mut Vec<u8>, out: &mut String) {
    if !byte_buf.is_empty() {
        out.push_str(&String::from_utf8_lossy(byte_buf));
        byte_buf.clear();
    }
}

fn parse_byte_token(piece: &str) -> Option<u8> {
    let hex = piece
        .strip_prefix("<0x")
        .or_else(|| piece.strip_prefix("<0X"))?
        .strip_suffix('>')?;
    if hex.len() == 2 && hex.as_bytes().iter().all(u8::is_ascii_hexdigit) {
        u8::from_str_radix(hex, 16).ok()
    } else {
        None
    }
}

fn read_varint(buf: &[u8], mut i: usize) -> Result<(u64, usize), HaasError> {
    let mut val = 0u64;
    let mut shift = 0u32;
    while i < buf.len() {
        let b = buf[i];
        i += 1;
        val |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok((val, i));
        }
        shift += 7;
        if shift >= 64 {
            return Err(HaasError::InvalidTokenizer("varint overflow".into()));
        }
    }
    Err(HaasError::InvalidTokenizer("unexpected EOF in varint".into()))
}

fn read_len_delimited(buf: &[u8], i: usize) -> Result<(usize, usize), HaasError> {
    let (raw_len, start) = read_varint(buf, i)?;
    let len = usize::try_from(raw_len)
        .map_err(|_| HaasError::InvalidTokenizer("length-delimited field size overflow".into()))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| HaasError::InvalidTokenizer("length-delimited offset overflow".into()))?;
    if end > buf.len() {
        return Err(HaasError::InvalidTokenizer(
            "truncated length-delimited field".into(),
        ));
    }
    Ok((len, start))
}

fn skip_field(buf: &[u8], i: usize, wire: u64) -> Result<usize, HaasError> {
    match wire {
        // Varint
        0 => Ok(read_varint(buf, i)?.1),
        // 64-bit
        1 => {
            let end = i
                .checked_add(8)
                .ok_or_else(|| HaasError::InvalidTokenizer("64-bit field offset overflow".into()))?;
            if end > buf.len() {
                return Err(HaasError::InvalidTokenizer("truncated 64-bit field".into()));
            }
            Ok(end)
        }
        // Length-delimited
        2 => {
            let (len, start) = read_len_delimited(buf, i)?;
            Ok(start + len)
        }
        // 32-bit
        5 => {
            let end = i
                .checked_add(4)
                .ok_or_else(|| HaasError::InvalidTokenizer("32-bit field offset overflow".into()))?;
            if end > buf.len() {
                return Err(HaasError::InvalidTokenizer("truncated 32-bit field".into()));
            }
            Ok(end)
        }
        _ => Err(HaasError::InvalidTokenizer(format!(
            "unsupported protobuf wire type {wire}"
        ))),
    }
}

fn parse_sentence_piece(entry: &[u8]) -> Result<String, HaasError> {
    let mut i = 0usize;
    let mut piece = String::new();
    while i < entry.len() {
        let (tag, next) = read_varint(entry, i)?;
        i = next;
        let field = tag >> 3;
        let wire = tag & 0x7;
        if field == 0 {
            return Err(HaasError::InvalidTokenizer(
                "invalid protobuf field number 0 in SentencePiece".into(),
            ));
        }
        if field == 1 && wire == 2 {
            let (len, start) = read_len_delimited(entry, i)?;
            let end = start + len;
            let s = std::str::from_utf8(&entry[start..end])
                .map_err(|e| HaasError::InvalidTokenizer(e.to_string()))?;
            piece = s.to_string();
            i = end;
        } else {
            i = skip_field(entry, i, wire)?;
        }
    }
    Ok(piece)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let mut b = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn build_model_proto(pieces: &[&str]) -> Vec<u8> {
        let mut proto = Vec::new();
        for (idx, &p) in pieces.iter().enumerate() {
            let mut entry = Vec::new();
            // Field 1 (piece): tag 0x0A
            entry.push(0x0A);
            encode_varint(p.len() as u64, &mut entry);
            entry.extend_from_slice(p.as_bytes());
            // Field 2 (score, float32 wire type 5): tag = (2 << 3) | 5 = 0x15
            entry.push(0x15);
            entry.extend_from_slice(&(-(idx as f32)).to_le_bytes());
            // Field 3 (type, varint wire type 0): tag = (3 << 3) | 0 = 0x18
            entry.push(0x18);
            entry.push(1);

            // Outer ModelProto field 1 (repeated SentencePiece): tag 0x0A
            proto.push(0x0A);
            encode_varint(entry.len() as u64, &mut proto);
            proto.extend_from_slice(&entry);
        }
        // Add a trailing unrelated length-delimited field 2 (trainer_spec) to test skipping.
        proto.push(0x12);
        proto.push(2);
        proto.extend_from_slice(&[0x08, 0x01]);
        proto
    }

    #[test]
    fn parses_model_proto_and_decodes_japanese_with_byte_fallback() {
        let raw = build_model_proto(&[
            "<unk>",
            "\u{2581}こん",
            "<0xE3>",
            "<0x81>",
            "<0xAB>",
            "ちは",
            "\u{2581}世界",
        ]);
        let tok = SentencePieceTokenizer::from_model_proto(&raw).unwrap();
        assert_eq!(tok.vocab_size(), 7);
        assert_eq!(tok.piece(1), Some("\u{2581}こん"));

        // Include BLANK_ID and out-of-range IDs; both must be ignored cleanly.
        let decoded = tok.decode(&[BLANK_ID, 1, 2, 3, 4, 5, BLANK_ID, 6, 9999]);
        assert_eq!(decoded, "こんにちは 世界");
    }

    #[test]
    fn handles_invalid_utf8_byte_fallback_lossily() {
        let tok = SentencePieceTokenizer::from_pieces(vec![
            "<0xFF>".into(),
            "ok".into(),
        ]);
        assert_eq!(tok.decode(&[0, 1]), "\u{FFFD}ok");
    }
}
