use super::super::index::{Scoring, keywords};
use super::{Article, Library, MAX_TERM_BYTES, SEED, fingerprint};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::collections::BTreeSet;

const QUERY_TERMS: usize = 24;
const POSTINGS_BUDGET: usize = 1_000_000;
const MAX_RESULTS: usize = 100;

#[derive(Debug, Serialize)]
pub struct Match {
    pub article: Article,
    pub score: f64,
    pub matched: usize,
    pub coverage: f64,
}

struct Term {
    count: usize,
    start: u64,
    length: usize,
    idf: f64,
}

struct Cursor {
    bytes: Vec<u8>,
    pos: usize,
    remaining: usize,
    idf: f64,
    row: u32,
    tf: f64,
}

impl Cursor {
    fn advance(&mut self, entries: u64) -> Result<()> {
        if self.remaining == 0 {
            ensure!(
                self.pos == self.bytes.len(),
                "unexpected data after posting list"
            );
            self.row = u32::MAX;
            return Ok(());
        }
        let mut value = 0;
        let mut shift = 0;
        loop {
            let b = *self.bytes.get(self.pos).context("incomplete posting")?;
            self.pos += 1;
            ensure!(shift < 28 || (shift == 28 && b < 16), "posting overflow");
            value |= u32::from(b & 127) << shift;
            if b < 128 {
                break;
            }
            shift += 7;
        }
        let step = value >> 6;
        let body = value & 15;
        let title = (value >> 4) & 3;
        ensure!(
            step > 0 && body + title > 0 && u64::from(self.row) + u64::from(step) <= entries,
            "invalid library posting"
        );
        self.row += step;
        self.tf = f64::from(body) + 2.2 * f64::from(title);
        self.remaining -= 1;
        Ok(())
    }
}

impl Library {
    fn term(&self, word: &str) -> Result<Option<Term>> {
        let hash = fingerprint(word.as_bytes(), SEED);
        let keys = &self.keys[..self.keys.len() - 1];
        let first = keys.partition_point(|k| k.hash < hash);
        for (offset, key) in keys[first..].iter().enumerate() {
            if key.hash != hash {
                break;
            }
            ensure!(offset < 8, "corrupt hash bucket");
            let span = self.keys[first + offset + 1].position - key.position;
            ensure!(span >= 7, "invalid dictionary entry");
            let buf =
                self.read_range(key.position, span.min((MAX_TERM_BYTES + 6) as u64) as usize)?;
            let size = usize::from(u16::from_le_bytes([buf[0], buf[1]]));
            ensure!(
                (1..=MAX_TERM_BYTES).contains(&size) && buf.len() >= size + 6,
                "invalid word length"
            );
            // A hash collision cannot supply another word's evidence.
            if &buf[2..size + 2] != word.as_bytes() {
                continue;
            }
            let count = u32::from_le_bytes(buf[size + 2..size + 6].try_into()?) as usize;
            let length = span - (size + 6) as u64;
            ensure!(
                count > 0
                    && count as u64 <= self.stats.entries
                    && (count as u64..=count as u64 * 5).contains(&length),
                "invalid posting list length"
            );
            return Ok(Some(Term {
                count,
                start: key.position + (size + 6) as u64,
                length: length as usize,
                idf: ((self.stats.entries as f64 + 1.) / (count as f64 + 0.5)).ln(),
            }));
        }
        Ok(None)
    }

    fn cursor(&self, t: Term) -> Result<Cursor> {
        let mut cursor = Cursor {
            bytes: self.read_range(t.start, t.length)?,
            pos: 0,
            remaining: t.count,
            idf: t.idf,
            row: 0,
            tf: 0.,
        };
        cursor.advance(self.stats.entries)?;
        Ok(cursor)
    }

    /// Require every content word. Do not mistake a document budget for
    /// evidence that there was only one possible answer.
    pub(super) fn conjunction(&self, q: &str) -> Result<Option<Vec<Article>>> {
        let mut terms = Vec::new();
        let mut remaining = POSTINGS_BUDGET;
        for word in keywords(q).into_iter().collect::<BTreeSet<_>>() {
            let Some(t) = self.term(&word)? else {
                return Ok(Some(vec![]));
            };
            if t.count > remaining || terms.len() >= QUERY_TERMS {
                return Ok(None);
            }
            remaining -= t.count;
            terms.push(t);
        }
        if terms.is_empty() {
            return Ok(Some(vec![]));
        }
        terms.sort_by_key(|t| t.count);
        let mut cursors = terms
            .into_iter()
            .map(|t| self.cursor(t))
            .collect::<Result<Vec<_>>>()?;
        let mut rows = vec![];
        let mut bytes = 0;
        let mut target = cursors[0].row;
        'next: while target != u32::MAX {
            for c in &mut cursors {
                while c.row < target {
                    c.advance(self.stats.entries)?;
                }
                if c.row > target {
                    target = c.row;
                    continue 'next;
                }
            }
            let row = target as usize - 1;
            bytes += (self.offsets[row + 1] >> super::OFFSET_BITS)
                - (self.offsets[row] >> super::OFFSET_BITS);
            if rows.len() >= 4096 || bytes > 4 * 1024 * 1024 {
                return Ok(None);
            }
            rows.push(row);
            cursors[0].advance(self.stats.entries)?;
            target = cursors[0].row;
        }
        rows.into_iter()
            .map(|r| self.article(r))
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }

    /// Limit file reads to a million postings per request. Rarer terms
    /// have priority. Unseen terms still count against query coverage.
    pub fn search(&self, question: &str, limit: usize) -> Result<Vec<Match>> {
        self.rank(question, limit, Scoring::Bm25)
    }
    pub fn rank(&self, question: &str, limit: usize, method: Scoring) -> Result<Vec<Match>> {
        ensure!(
            question.chars().count() <= 512 && limit <= MAX_RESULTS,
            "query or result limit too large"
        );
        if limit == 0 {
            return Ok(vec![]);
        }
        let mut total = 0.;
        let mut terms = vec![];
        for word in keywords(question).into_iter().collect::<BTreeSet<_>>() {
            if let Some(term) = self.term(&word)? {
                total += term.idf;
                terms.push(term);
            } else {
                total += ((self.stats.entries as f64 + 1.) / 0.5).ln();
            }
        }
        terms.sort_by_key(|t| t.count);
        let mut cursors = vec![];
        let mut remaining = POSTINGS_BUDGET;
        for t in terms.into_iter().take(QUERY_TERMS) {
            if t.count > remaining {
                break;
            }
            remaining -= t.count;
            cursors.push(self.cursor(t)?);
        }
        let mut best: Vec<(f64, usize, usize, f64)> = Vec::with_capacity(limit + 1);
        let mean = (self.stats.words as f64 / self.stats.entries as f64).max(1.);
        // Lists are in row order. Merge them in place so the scratch
        // space per search is independent of the entire corpus size.
        while let Some(id) = cursors
            .iter()
            .map(|c| c.row)
            .min()
            .filter(|&i| i != u32::MAX)
        {
            let row = id as usize - 1;
            let length = (self.offsets[row] & 0xffff) as f64 / mean;
            let mut score = 0.;
            let mut weight = 0.;
            let mut matched = 0;
            for c in &mut cursors {
                if c.row != id {
                    continue;
                }
                matched += 1;
                weight += c.idf;
                score += match method {
                    Scoring::Bm25 => c.idf * c.tf * 2.2 / (c.tf + 1.2 * (0.35 + 0.65 * length)),
                    Scoring::Overlap => 1.,
                };
                c.advance(self.stats.entries)?;
            }
            if best.len() < limit || score > best[limit - 1].0 {
                let i = best.partition_point(|h| h.0 >= score);
                best.insert(i, (score, row, matched, (weight / total).min(1.)));
                best.truncate(limit);
            }
        }
        best.into_iter()
            .map(|(score, row, matched, coverage)| {
                Ok(Match {
                    article: self.article(row)?,
                    score,
                    matched,
                    coverage,
                })
            })
            .collect()
    }
}
