//! Uncased WordPiece with byte offsets into the original, unmodified text.
use anyhow::{Result, ensure};
use std::collections::HashMap;
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

pub(super) struct Tokenizer(HashMap<String, usize>);

#[derive(Clone, Copy, Debug)]
pub(super) struct Piece {
    pub id: usize,
    pub start: usize,
    pub end: usize,
}

impl Tokenizer {
    pub fn load(text: &str) -> Result<Self> {
        let vocab: HashMap<_, _> = text
            .lines()
            .enumerate()
            .map(|(i, t)| (t.to_owned(), i))
            .collect();
        ensure!(
            vocab.len() == 30522
                && text.lines().count() == vocab.len()
                && ["[UNK]", "[CLS]", "[SEP]"]
                    .iter()
                    .enumerate()
                    .all(|(i, t)| vocab.get(*t) == Some(&(100 + i))),
            "expected the 30,522-entry BERT uncased vocabulary"
        );
        Ok(Self(vocab))
    }

    pub fn split(&self, text: &str) -> Vec<Piece> {
        let mut pieces = Vec::new();
        // Each normalized char keeps the extent of the original grapheme.
        let mut word: Vec<(char, usize, usize)> = Vec::new();
        for (i, c) in text.char_indices() {
            if c.is_whitespace() {
                self.word(&word, &mut pieces);
                word.clear();
                continue;
            }
            if c.is_control() || matches!(c, '\u{fffd}' | '\u{200b}'..='\u{200f}' | '\u{feff}') {
                continue;
            }
            if is_combining_mark(c) {
                if let Some(last) = word.last_mut() {
                    last.2 = i + c.len_utf8()
                }
                continue;
            }
            let single = c.is_ascii_punctuation()
                || matches!(c,
                '\u{2000}'..='\u{206f}'|'\u{3000}'..='\u{303f}'|'\u{3400}'..='\u{4dbf}'|
                '\u{4e00}'..='\u{9fff}'|'\u{f900}'..='\u{faff}'|'\u{20000}'..='\u{2fa1f}');
            if single {
                self.word(&word, &mut pieces);
                word.clear()
            }
            for x in c.to_lowercase().nfd().filter(|ch| !is_combining_mark(*ch)) {
                word.push((x, i, i + c.len_utf8()));
            }
            if single {
                self.word(&word, &mut pieces);
                word.clear()
            }
        }
        self.word(&word, &mut pieces);
        pieces
    }

    fn word(&self, word: &[(char, usize, usize)], out: &mut Vec<Piece>) {
        if word.is_empty() {
            return;
        }
        let old = out.len();
        let mut start = 0;
        if word.len() <= 100 {
            let mut part = String::new();
            while start < word.len() {
                part.clear();
                if start > 0 {
                    part.push_str("##")
                }
                part.extend(word[start..].iter().map(|x| x.0));
                let mut end = word.len();
                while end > start && !self.0.contains_key(&part) {
                    part.pop();
                    end -= 1;
                }
                if end == start {
                    break;
                }
                out.push(Piece {
                    id: self.0[&part],
                    start: word[start].1,
                    end: word[end - 1].2,
                });
                start = end;
            }
        }
        if start < word.len() {
            out.truncate(old);
            out.push(Piece {
                id: 100,
                start: word[0].1,
                end: word[word.len() - 1].2,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn normalized_offsets_keep_the_verbatim_source() {
        let tok = Tokenizer(
            [("cafe", 1), ("play", 2), ("##ing", 3), (".", 4), ("中", 5)]
                .map(|(s, i)| (s.to_owned(), i))
                .into(),
        );
        let raw = "CAFÉ Cafe\u{301} playing. playX中";
        let pieces = tok.split(raw);
        assert_eq!(
            pieces
                .iter()
                .map(|p| (p.id, &raw[p.start..p.end]))
                .collect::<Vec<_>>(),
            [
                (1, "CAFÉ"),
                (1, "Cafe\u{301}"),
                (2, "play"),
                (3, "ing"),
                (4, "."),
                (100, "playX"),
                (5, "中")
            ]
        );
    }
}
