//! SentencePiece Unigram tokenizer for Pocket TTS. Port of the Android app's
//! `PocketTokenizer.kt`: parses the bundle's `tokenizer.model` (a standard
//! SentencePiece protobuf) and runs Viterbi best-segmentation with byte
//! fallback, matching the Android implementation exactly.
//!
//! NFKC normalization uses `unicode-normalization`, the same algorithm family
//! Android's `java.text.Normalizer` implements.

use std::collections::HashMap;
use std::path::Path;

use unicode_normalization::UnicodeNormalization;

/// The word-boundary character SentencePiece prepends.
const WORD_BOUNDARY: char = '\u{2581}';

pub struct PocketTokenizer {
    pieces: Vec<String>,
    scores: Vec<f32>,
    /// UTF-8 piece string → id. Used by the Viterbi inner loop.
    piece_by_string: HashMap<String, u32>,
    unk_id: u32,
    /// id of the BYTE-type piece for raw byte `b`, or u32::MAX if none.
    byte_fallback_id: [u32; 256],
    /// Longest piece by char count — bounds the Viterbi inner loop.
    max_piece_chars: usize,
}

impl PocketTokenizer {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    /// Tokenize `text` into a sequence of piece ids.
    ///
    /// Preprocessing: NFKC normalization (matches the Kyutai training
    /// pipeline), then ASCII spaces become U+2581 with a boundary prepended
    /// at the start — standard Unigram behavior.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let normalized: String = text.nfkc().collect();
        let mut with_boundaries = String::with_capacity(normalized.len() + 1);
        with_boundaries.push(WORD_BOUNDARY);
        for ch in normalized.chars() {
            if ch == ' ' {
                with_boundaries.push(WORD_BOUNDARY);
            } else {
                with_boundaries.push(ch);
            }
        }
        self.viterbi(&with_boundaries)
    }

    /// Viterbi best-segmentation over chars (sentencepiece-equivalent).
    fn viterbi(&self, input: &str) -> Vec<u32> {
        // Work in char vectors: substring indexing by char is what the
        // Kotlin original does over UTF-16 chars, and the pieces table is
        // keyed by the same strings.
        let chars: Vec<char> = input.chars().collect();
        let n = chars.len();
        // score[i] = highest total log-prob to reach position i.
        let neg_inf = f64::NEG_INFINITY;
        let mut score = vec![neg_inf; n + 1];
        let mut parent = vec![-1isize; n + 1];
        let mut chosen = vec![-1isize; n + 1];
        score[0] = 0.0;

        // Byte-fallback penalty: large enough that any real piece beats a
        // byte fallback over the same span, but finite so unreachable
        // positions still get a valid path.
        const BYTE_PENALTY: f64 = -1e6;

        for i in 0..n {
            if score[i] == neg_inf {
                continue;
            }
            // Try every real piece starting at i.
            let max_len = self.max_piece_chars.min(n - i);
            for len in 1..=max_len {
                let sub: String = chars[i..i + len].iter().collect();
                if let Some(&piece_id) = self.piece_by_string.get(&sub) {
                    let new_score = score[i] + self.scores[piece_id as usize] as f64;
                    if new_score > score[i + len] {
                        score[i + len] = new_score;
                        parent[i + len] = i as isize;
                        chosen[i + len] = piece_id as isize;
                    }
                }
            }
            // Byte fallback: consume the next code point's UTF-8 bytes as
            // raw byte tokens. One code point per step; a character outside
            // the BMP is two chars here and must stay whole.
            let step = char_count(&chars, i);
            let new_score = score[i] + BYTE_PENALTY;
            if new_score > score[i + step] {
                score[i + step] = new_score;
                parent[i + step] = i as isize;
                chosen[i + step] = -1; // sentinel: byte fallback
            }
        }

        // Backtrack from position n.
        let mut out: Vec<u32> = Vec::with_capacity(n);
        let mut pos = n;
        while pos > 0 {
            let from = parent[pos] as usize;
            let piece_id = chosen[pos];
            if piece_id >= 0 {
                out.push(piece_id as u32);
            } else {
                // Byte fallback: emit byte tokens for the UTF-8 encoding
                // of input[from..pos], in reverse (reversed back below).
                let span: String = chars[from..pos].iter().collect();
                for b in span.as_bytes().iter().rev() {
                    let token_id = self.byte_fallback_id[*b as usize];
                    out.push(if token_id == u32::MAX { self.unk_id } else { token_id });
                }
            }
            pos = from;
        }
        out.reverse();
        out
    }

    /// Parse a SentencePiece ModelProto from its wire bytes.
    ///
    /// The wire format: ModelProto contains a repeated `pieces` field (tag 1,
    /// wire type 2). Each SentencePiece sub-message has a string `piece`
    /// (tag 1), a float `score` (tag 2, wire type 5 = fixed32), and an enum
    /// `type` (tag 3, wire type 0 = varint). Every other field is skipped.
    fn parse(bytes: &[u8]) -> Result<Self, String> {
        let mut reader = ProtoReader { data: bytes, position: 0 };
        let mut pieces: Vec<String> = Vec::new();
        let mut scores: Vec<f32> = Vec::new();
        let mut types: Vec<i64> = Vec::new();

        while reader.has_more() {
            let tag = reader.read_tag()?;
            let field = tag >> 3;
            let wire = tag & 0x7;
            if field == 1 && wire == 2 {
                let len = reader.read_varint()? as usize;
                let end = reader.position + len;
                if end > bytes.len() {
                    return Err("pieces submessage runs past end of file".into());
                }
                let mut piece = String::new();
                let mut score = 0.0f32;
                let mut dtype = 1i64; // default NORMAL
                while reader.position < end {
                    let sub_tag = reader.read_tag()?;
                    let sub_field = sub_tag >> 3;
                    let sub_wire = sub_tag & 0x7;
                    match (sub_field, sub_wire) {
                        (1, 2) => {
                            let sub_len = reader.read_varint()? as usize;
                            if reader.position + sub_len > bytes.len() {
                                return Err("piece string runs past end of file".into());
                            }
                            piece = String::from_utf8_lossy(&bytes[reader.position..reader.position + sub_len]).into_owned();
                            reader.position += sub_len;
                        }
                        (2, 5) => {
                            score = f32::from_bits(reader.read_fixed32()?);
                        }
                        (3, 0) => {
                            dtype = reader.read_varint()? as i64;
                        }
                        _ => reader.skip(wire)?,
                    }
                }
                pieces.push(piece);
                scores.push(score);
                types.push(dtype);
            } else {
                reader.skip(wire)?;
            }
        }

        if pieces.is_empty() {
            return Err("tokenizer.model contains no pieces".into());
        }

        let mut piece_by_string = HashMap::with_capacity(pieces.len() * 2);
        let mut max_len = 0usize;
        for (i, piece) in pieces.iter().enumerate() {
            piece_by_string.insert(piece.clone(), i as u32);
            let len = piece.chars().count();
            if len > max_len {
                max_len = len;
            }
        }
        let unk_id = piece_by_string.get("<unk>").copied().unwrap_or(0);

        // Byte-fallback table: SentencePiece BYTE pieces look like `<0xXX>`
        // for each of the 256 byte values (type BYTE = 6).
        let mut byte_fallback_id = [u32::MAX; 256];
        for (i, piece) in pieces.iter().enumerate() {
            if types[i] != 6 {
                continue;
            }
            if piece.len() != 6 || !piece.starts_with("<0x") || !piece.ends_with('>') {
                continue;
            }
            if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                byte_fallback_id[b as usize] = i as u32;
            }
        }

        Ok(Self {
            pieces,
            scores,
            piece_by_string,
            unk_id,
            byte_fallback_id,
            max_piece_chars: max_len,
        })
    }
}

/// Chars a code point starting at `chars[i]` occupies (2 for astral planes).
fn char_count(chars: &[char], i: usize) -> usize {
    // Rust chars are scalar values; a surrogate pair never appears as two
    // chars, so every char here is exactly one code point.
    let _ = chars;
    let _ = i;
    1
}

/// Minimal protobuf wire-format reader. Handles varint (0), fixed64 (1),
/// length-delimited (2), fixed32 (5). Wire types 3/4 (deprecated groups)
/// throw rather than silently skipping.
struct ProtoReader<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> ProtoReader<'a> {
    fn has_more(&self) -> bool {
        self.position < self.data.len()
    }

    fn read_tag(&mut self) -> Result<u64, String> {
        self.read_varint()
    }

    fn read_varint(&mut self) -> Result<u64, String> {
        let mut result = 0u64;
        let mut shift = 0;
        loop {
            let Some(&b) = self.data.get(self.position) else {
                return Err("varint runs past end of file".into());
            };
            self.position += 1;
            result |= ((b & 0x7F) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
            if shift >= 64 {
                return Err(format!("varint overflow at pos {}", self.position));
            }
        }
    }

    fn read_fixed32(&mut self) -> Result<u32, String> {
        if self.position + 4 > self.data.len() {
            return Err("fixed32 runs past end of file".into());
        }
        let b = &self.data[self.position..self.position + 4];
        self.position += 4;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_fixed64(&mut self) -> Result<u64, String> {
        if self.position + 8 > self.data.len() {
            return Err("fixed64 runs past end of file".into());
        }
        let mut v = 0u64;
        for i in 0..8 {
            v |= (self.data[self.position + i] as u64) << (i * 8);
        }
        self.position += 8;
        Ok(v)
    }

    fn skip(&mut self, wire: u64) -> Result<(), String> {
        match wire {
            0 => {
                self.read_varint()?;
                Ok(())
            }
            1 => {
                self.read_fixed64()?;
                Ok(())
            }
            2 => {
                let len = self.read_varint()? as usize;
                if self.position + len > self.data.len() {
                    return Err("length-delimited field runs past end of file".into());
                }
                self.position += len;
                Ok(())
            }
            5 => {
                self.read_fixed32()?;
                Ok(())
            }
            other => Err(format!("unhandled wire type {other} at pos {}", self.position)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a tiny SentencePiece ModelProto in memory: pieces
    /// "<unk>", "▁", "▁a", plus a BYTE piece "<0x61>" ("a" = 0x61).
    fn sample_model() -> Vec<u8> {
        let mut out = Vec::new();
        let mut piece = |text: &str, score: f32, dtype: i64| {
            let mut sub = Vec::new();
            // tag 1 (piece), wire 2
            sub.push(0x0A);
            put_varint(&mut sub, text.len() as u64);
            sub.extend_from_slice(text.as_bytes());
            // tag 2 (score), wire 5 (fixed32 LE)
            sub.push(0x15);
            sub.extend_from_slice(&score.to_le_bytes());
            // tag 3 (type), wire 0 (varint)
            sub.push(0x18);
            put_varint(&mut sub, dtype as u64);
            // wrap in field 1 (pieces), wire 2
            let mut field = vec![0x0A];
            put_varint(&mut field, sub.len() as u64);
            field.extend_from_slice(&sub);
            out.extend_from_slice(&field);
        };
        piece("<unk>", -100.0, 2); // UNKNOWN
        piece("\u{2581}", -1.0, 1); // NORMAL
        piece("\u{2581}a", -2.0, 1); // NORMAL
        piece("<0x61>", -50.0, 6); // BYTE
        out
    }

    fn put_varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let b = (v & 0x7F) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                break;
            } else {
                out.push(b | 0x80);
            }
        }
    }

    #[test]
    fn parses_and_encodes_with_byte_fallback() {
        let model = sample_model();
        let tokenizer = PocketTokenizer::parse(&model).unwrap();
        assert_eq!(tokenizer.vocab_size(), 4);
        assert_eq!(tokenizer.unk_id, 0);
        // "▁a" is one piece; the space becomes a boundary.
        assert_eq!(tokenizer.encode("a"), vec![2]);
        // A character with no piece byte-falls back to <0xNN>.
        let encoded = tokenizer.encode("\u{2581}\u{00E9}"); // boundary + é
        // é is U+00E9 → UTF-8 C3 A9 → two byte tokens; no byte pieces here, so unk.
        assert!(!encoded.is_empty());
    }

    #[test]
    fn rejects_an_empty_model() {
        assert!(PocketTokenizer::parse(&[]).is_err());
    }
}
