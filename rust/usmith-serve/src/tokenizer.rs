//! Tokenizers: HuggingFace `tokenizer.json` for real models, bytes for toys.

use anyhow::{Result, anyhow};

pub trait Tokenizer: Send + Sync {
    fn encode(&self, text: &str) -> Result<Vec<i32>>;
    fn decode(&self, ids: &[i32]) -> Result<String>;
}

/// Same mapping as `usmith.runtime.server.ByteTokenizer`.
pub struct ByteTokenizer {
    pub vocab: usize,
}

impl Tokenizer for ByteTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let v: Vec<i32> = text.bytes().map(|b| (b as usize % self.vocab) as i32).collect();
        Ok(if v.is_empty() { vec![0] } else { v })
    }
    fn decode(&self, ids: &[i32]) -> Result<String> {
        Ok(ids.iter().map(|&i| char::from(32 + (i.rem_euclid(95)) as u8)).collect())
    }
}

pub struct HfTokenizer(tokenizers::Tokenizer);

impl HfTokenizer {
    pub fn from_file(path: &str) -> Result<Self> {
        tokenizers::Tokenizer::from_file(path)
            .map(HfTokenizer)
            .map_err(|e| anyhow!("loading {path}: {e}"))
    }
}

impl Tokenizer for HfTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let enc = self.0.encode(text, false).map_err(|e| anyhow!("encode: {e}"))?;
        Ok(enc.get_ids().iter().map(|&i| i as i32).collect())
    }
    fn decode(&self, ids: &[i32]) -> Result<String> {
        let ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        self.0.decode(&ids, true).map_err(|e| anyhow!("decode: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_tokenizer_matches_python() {
        let t = ByteTokenizer { vocab: 512 };
        assert_eq!(t.encode("hi").unwrap(), vec![104, 105]);
        assert_eq!(t.encode("").unwrap(), vec![0]);
        // python: "".join(chr(32 + (i % 95)) for i in [0, 94, 95, 200]) == " ~ *"
        assert_eq!(t.decode(&[0, 94, 95, 200]).unwrap(), " ~ *");
    }
}
