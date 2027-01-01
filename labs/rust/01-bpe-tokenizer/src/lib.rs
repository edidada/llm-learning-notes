//! Byte-level BPE (Byte Pair Encoding) tokenizer, implemented from scratch.
//!
//! Maps to docs/02-modern-llm-engineering.md §A.1 (tokenization is the very
//! first layer of an LLM). Industrial tokenizers (tiktoken / SentencePiece /
//! tokenizers) use the same algorithm with a regex pre-tokenizer and a much
//! bigger vocabulary.

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    /// (left_id, right_id, merged_id) in the order they were learned.
    merges: Vec<(u32, u32, u32)>,
    /// id -> raw bytes (base ids 0..=255 are single bytes; merged ids grow).
    vocab: HashMap<u32, Vec<u8>>,
    next_id: u32,
}

/// Simple pre-tokenizer: split on whitespace but keep the whitespace attached
/// to the following chunk (GPT-2 style " word"), so decode(encode(x)) == x.
fn pretokenize(text: &str) -> Vec<Vec<u32>> {
    let mut chunks: Vec<Vec<u32>> = Vec::new();
    let mut current: Vec<u32> = Vec::new();
    for ch in text.chars() {
        if ch.is_whitespace() && !current.is_empty() {
            chunks.push(std::mem::take(&mut current));
        }
        let mut buf = [0u8; 4];
        let encoded = ch.encode_utf8(&mut buf);
        for &b in encoded.as_bytes() {
            current.push(b as u32);
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

fn merge_pair(ids: &[u32], a: u32, b: u32, new_id: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(ids.len());
    let mut i = 0;
    while i < ids.len() {
        if i + 1 < ids.len() && ids[i] == a && ids[i + 1] == b {
            out.push(new_id);
            i += 2;
        } else {
            out.push(ids[i]);
            i += 1;
        }
    }
    out
}

impl BpeTokenizer {
    /// Learn merges from `text` until the vocabulary reaches `vocab_size`
    /// (or no adjacent pair is left).
    pub fn train(text: &str, vocab_size: usize) -> Self {
        let mut vocab: HashMap<u32, Vec<u8>> = (0u32..256).map(|b| (b, vec![b as u8])).collect();
        let mut next_id: u32 = 256;
        let mut words = pretokenize(text);
        let mut merges: Vec<(u32, u32, u32)> = Vec::new();

        while vocab.len() < vocab_size {
            let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
            for w in &words {
                for pair in w.windows(2) {
                    *counts.entry((pair[0], pair[1])).or_insert(0) += 1;
                }
            }
            // Deterministic tie-break: highest count, then lexicographically smallest pair.
            let mut best: Option<((u32, u32), usize)> = None;
            for (&pair, &count) in &counts {
                best = match best {
                    None => Some((pair, count)),
                    Some((bp, bc)) => {
                        if count > bc || (count == bc && pair < bp) {
                            Some((pair, count))
                        } else {
                            Some((bp, bc))
                        }
                    }
                };
            }
            let (a, b) = match best {
                Some((pair, _count)) => pair,
                None => break,
            };

            let new_id = next_id;
            next_id += 1;
            let mut bytes = vocab[&a].clone();
            bytes.extend_from_slice(&vocab[&b]);
            vocab.insert(new_id, bytes);
            for w in words.iter_mut() {
                *w = merge_pair(w, a, b, new_id);
            }
            merges.push((a, b, new_id));
        }

        Self {
            merges,
            vocab,
            next_id,
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for mut ids in pretokenize(text) {
            for &(a, b, new_id) in &self.merges {
                ids = merge_pair(&ids, a, b, new_id);
            }
            out.extend(ids);
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for id in ids {
            if let Some(b) = self.vocab.get(id) {
                bytes.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn vocab_len(&self) -> usize {
        self.vocab.len()
    }

    pub fn num_merges(&self) -> usize {
        self.merges.len()
    }

    pub fn next_id(&self) -> u32 {
        self.next_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_ascii_and_unicode() {
        let text = "low lower lowest low lower 你好 世界 hello world";
        let tok = BpeTokenizer::train(text, 270);
        let ids = tok.encode(text);
        assert_eq!(tok.decode(&ids), text);
        assert!(tok.num_merges() > 0);
        assert!(tok.vocab_len() <= 270);
    }

    #[test]
    fn merges_are_learned_and_shorten_sequences() {
        let tok = BpeTokenizer::train("abababab", 257);
        assert_eq!(tok.num_merges(), 1);
        let ids = tok.encode("abab");
        assert_eq!(tok.decode(&ids), "abab");
        assert_eq!(ids.len(), 2);
        assert!(ids.iter().all(|&id| id == 256));
    }

    #[test]
    fn encode_is_deterministic() {
        let tok = BpeTokenizer::train("the quick brown fox jumps over the lazy dog", 300);
        let a = tok.encode("the quick brown fox");
        let b = tok.encode("the quick brown fox");
        assert_eq!(a, b);
    }

    #[test]
    fn roundtrip_on_unseen_text_and_empty_input() {
        let tok = BpeTokenizer::train("hello world", 258);
        let s = " unseen: 你好! 123";
        let ids = tok.encode(s);
        assert_eq!(tok.decode(&ids), s);
        assert!(tok.encode("").is_empty());
        assert_eq!(tok.decode(&[]), "");
    }

    #[test]
    fn no_space_text_roundtrip() {
        let tok = BpeTokenizer::train("banana bandana", 260);
        assert_eq!(tok.decode(&tok.encode("banana")), "banana");
        assert_eq!(tok.decode(&tok.encode("bandana")), "bandana");
    }
}
