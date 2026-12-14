//! Name lookup separately from the word index. For instance, many
//! institutions mention a person's name without being their biography.
use super::{Article, Library, SEED, fingerprint};
use anyhow::{Result, ensure};
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

// One u64 per title. The article limit fits in 23 bits. The next bit
// makes unqualified titles sort before names with a parenthetical suffix.
pub(super) const ROW_MASK: u64 = (1 << 23) - 1;
const QUALIFIED: u64 = 1 << 23;
const HASH_MASK: u64 = u64::MAX << 24;
const MAX_CANDIDATES: usize = 128;

fn base(s: &str) -> &str {
    s.trim()
        .strip_suffix(')')
        .and_then(|v| v.split_once(" ("))
        .map_or(s.trim(), |(v, _)| v.trim())
}
fn fold(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut space = false;
    for c in s
        .nfd()
        .filter(|&c| !is_combining_mark(c))
        .flat_map(char::to_lowercase)
    {
        if c.is_alphanumeric() || matches!(c, '+' | '#') {
            if space && !out.is_empty() {
                out.push(' ');
            }
            out.push(c);
            space = false;
        } else {
            space = true;
        }
    }
    out
}
pub(super) fn key(s: &str) -> u64 {
    let main = base(s);
    fingerprint(fold(main).as_bytes(), SEED) & HASH_MASK
        | if main == s.trim() { 0 } else { QUALIFIED }
}

impl Library {
    /// Return articles with the requested normalized title, including
    /// qualified variants when the request itself has no qualifier.
    /// Equality is checked against the original title on every lookup.
    pub fn titles(&self, name: &str, limit: usize) -> Result<Vec<Article>> {
        ensure!(
            name.chars().count() <= 512 && limit <= 100,
            "title or result limit too large"
        );
        let name = name.trim();
        let plain = base(name);
        let target = fold(plain);
        if limit == 0 || target.is_empty() {
            return Ok(vec![]);
        }
        let qualified = (plain != name).then(|| fold(name));
        let hash = key(name) & HASH_MASK;
        let first = self.titles.partition_point(|&v| v < hash);
        let mut matches = vec![];
        for &v in self.titles[first..].iter().take(MAX_CANDIDATES) {
            if v & HASH_MASK != hash {
                break;
            }
            if qualified.is_some() && v & QUALIFIED == 0 {
                continue;
            }
            let doc = self.article((v & ROW_MASK) as usize)?;
            if fold(base(&doc.title)) == target
                && qualified.as_ref().is_none_or(|q| fold(&doc.title) == *q)
            {
                matches.push(doc);
                if matches.len() == limit {
                    break;
                }
            }
        }
        Ok(matches)
    }
}
