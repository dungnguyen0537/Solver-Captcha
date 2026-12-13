use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Character vocabulary for CTC & GTC sequence recognition.
/// Token index `0` is strictly reserved for the CTC `<blank>` token (and `<pad/eos>` in GTC aux head).
/// Valid characters map to `1..=chars.len()`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Vocab {
    chars: Vec<char>,
    #[serde(skip)]
    ascii_lut: Vec<u16>,
}

impl Vocab {
    pub fn new(iter: impl IntoIterator<Item = char>) -> Self {
        let set: BTreeSet<char> = iter.into_iter().collect();
        let chars: Vec<char> = set.into_iter().collect();
        let mut v = Self {
            chars,
            ascii_lut: Vec::new(),
        };
        v.rebuild_lut();
        v
    }

    pub fn rebuild_lut(&mut self) {
        self.ascii_lut = vec![0u16; 128];
        for (idx, &ch) in self.chars.iter().enumerate() {
            let code = ch as u32;
            if code < 128 {
                self.ascii_lut[code as usize] = (idx + 1) as u16;
            }
        }
    }

    /// 62-character alphanumeric vocabulary: `0-9`, `A-Z`, `a-z` (+ blank 0 = 63 classes).
    pub fn alnum62() -> Self {
        Self::new(
            ('0'..='9')
                .chain('A'..='Z')
                .chain('a'..='z'),
        )
    }

    /// 36-character lowercase alphanumeric: `0-9`, `a-z` (+ blank 0 = 37 classes).
    pub fn alnum_lower36() -> Self {
        Self::new(('0'..='9').chain('a'..='z'))
    }

    /// 10-character digits: `0-9` (+ blank 0 = 11 classes).
    pub fn digits10() -> Self {
        Self::new('0'..='9')
    }

    pub fn from_charset(charset: &str) -> Self {
        Self::new(charset.chars())
    }

    pub fn from_labels<'a>(labels: impl IntoIterator<Item = &'a str>) -> Self {
        let mut set = BTreeSet::new();
        for label in labels {
            for ch in label.chars() {
                set.insert(ch);
            }
        }
        Self::new(set)
    }

    #[inline]
    pub fn chars(&self) -> &[char] {
        &self.chars
    }

    /// Total output classes including CTC blank at index 0.
    #[inline]
    pub fn num_classes(&self) -> usize {
        self.chars.len() + 1
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.chars.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    #[inline]
    pub fn char_to_idx(&self, ch: char) -> Option<usize> {
        let code = ch as u32;
        if code < 128 && !self.ascii_lut.is_empty() {
            let v = self.ascii_lut[code as usize] as usize;
            return if v == 0 { None } else { Some(v) };
        }
        self.chars.binary_search(&ch).ok().map(|i| i + 1)
    }

    #[inline]
    pub fn idx_to_char(&self, idx: usize) -> Option<char> {
        if idx == 0 || idx > self.chars.len() {
            None
        } else {
            Some(self.chars[idx - 1])
        }
    }

    pub fn encode(&self, text: &str) -> Option<Vec<usize>> {
        let mut out = Vec::with_capacity(text.len());
        for ch in text.chars() {
            out.push(self.char_to_idx(ch)?);
        }
        Some(out)
    }

    pub fn decode(&self, tokens: &[usize]) -> String {
        let mut s = String::with_capacity(tokens.len());
        for &t in tokens {
            if let Some(ch) = self.idx_to_char(t) {
                s.push(ch);
            }
        }
        s
    }

    /// Build a boolean class mask of length `num_classes()` where index 0 (`<blank>`)
    /// and all characters present in `whitelist` are enabled (`true`), and others are `false`.
    pub fn build_whitelist_mask(&self, whitelist: &str) -> Vec<bool> {
        let mut mask = vec![false; self.num_classes()];
        mask[0] = true; // CTC blank must always remain active
        for ch in whitelist.chars() {
            if let Some(idx) = self.char_to_idx(ch) {
                mask[idx] = true;
            }
        }
        mask
    }
}

/// Compute Levenshtein edit distance between two character sequences.
pub fn edit_distance(a: &str, b: &str) -> usize {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let m = ac.len();
    let n = bc.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = usize::from(ac[i - 1] != bc[j - 1]);
            curr[j] = (prev[j] + 1)
                .min(curr[j - 1] + 1)
                .min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vocab_roundtrip_and_blank() {
        let mut v = Vocab::alnum62();
        assert_eq!(v.num_classes(), 63);
        assert_eq!(v.idx_to_char(0), None);
        let enc = v.encode("0aZ9").unwrap();
        assert!(enc.iter().all(|&i| i >= 1 && i <= 62));
        assert_eq!(v.decode(&enc), "0aZ9");

        // Test post-deserialization LUT rebuild
        let json = serde_json::to_string(&v).unwrap();
        v = serde_json::from_str(&json).unwrap();
        v.rebuild_lut();
        assert_eq!(v.encode("0aZ9").unwrap(), enc);
    }

    #[test]
    fn test_edit_distance() {
        assert_eq!(edit_distance("by5y3", "by5y3"), 0);
        assert_eq!(edit_distance("by5y3", "by53"), 1);
        assert_eq!(edit_distance("006", "086"), 1);
    }
}
