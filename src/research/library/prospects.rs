//! Estimate how useful an unread passage might be before paying for a
//! reader pass. A likely mention is a lead. It cannot endorse an answer.
use super::{
    Library, Passage,
    answers::{Reading, THRESHOLD, estimates},
};
use crate::research::{
    index::{keywords, words},
    intent,
    reader::Extractor,
};
use anyhow::{Result, ensure};
use std::sync::LazyLock;

pub const WIDTH: usize = 35;
pub const MINIMUM: f64 = 0.15;
const EXTRA: usize = 2;
pub const FIRST: usize = 3;
pub type Features = [f64; WIDTH];
pub static FIT: LazyLock<Features> = LazyLock::new(|| {
    let values: Vec<f64> =
        serde_json::from_str(include_str!("../../../calibration/prospects.json"))
            .expect("passage prospect fit");
    values.try_into().expect("passage prospect dimensions")
});

pub fn applicable(question: &str, passages: &[Passage]) -> bool {
    intent::eligible(question)
        && !passages.is_empty()
        && passages.iter().all(|p| p.name_rank == 0 && p.word_rank > 0)
}

/// Score only unread articles. A prospect is a chance to see a
/// mention, not a probability the reader will return the right answer.
fn choose<T>(
    confidence: f64,
    tail: impl Iterator<Item = T>,
    estimate: impl Fn(&T) -> f64,
) -> Vec<T> {
    if !(0.0..THRESHOLD).contains(&confidence) {
        return vec![];
    }
    let mut ranked = tail
        .filter_map(|item| {
            let p = estimate(&item);
            ((0.0..=1.).contains(&p) && (1. - confidence) * p >= MINIMUM).then_some((p, item))
        })
        .collect::<Vec<_>>();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    ranked
        .into_iter()
        .take(EXTRA)
        .map(|(_, item)| item)
        .collect()
}

impl Library {
    /// The first three are identical to Library::readings. Only their
    /// estimates control whether to extend the reading budget. After a
    /// check the full pool can supply both agreement and disagreement.
    pub fn check_readings(&self, q: &str, reader: &Extractor) -> Result<Vec<Reading>> {
        ensure!(
            self.calibrated_ranking(),
            "requires the pinned reference collection"
        );
        let pool = self.passages(q, 22)?;
        let extend = pool.len() > FIRST && applicable(q, &pool);
        let mut passages = pool.into_iter();
        let read = |passage: Passage| Reading {
            span: reader.read(q, &passage.article.text),
            passage,
        };
        let mut readings = passages.by_ref().take(FIRST).map(read).collect::<Vec<_>>();
        if extend && let Some(first) = estimates(q, &readings).first() {
            let query = Query::new(q);
            let extra = choose(first.score, passages, |p| query.estimate(p));
            readings.extend(extra.into_iter().map(read));
        }
        Ok(readings)
    }
}

fn overlap(q: &[String], target: &[String]) -> usize {
    q.iter().filter(|w| target.contains(w)).count()
}
fn longest(q: &[String], target: &[String]) -> usize {
    (1..=6.min(q.len()).min(target.len()))
        .rev()
        .find(|&n| q.windows(n).any(|w| target.windows(n).any(|v| v == w)))
        .unwrap_or_default()
}

pub struct Query {
    tokens: Vec<String>,
    terms: Vec<String>,
}
impl Query {
    pub fn new(q: &str) -> Self {
        Self {
            tokens: words(q).take(24).collect(),
            terms: keywords(q),
        }
    }
    pub fn features(&self, p: &Passage) -> Features {
        let a = &p.article;
        let body = words(&a.text).collect::<Vec<_>>();
        let title = words(&a.title).collect::<Vec<_>>();
        let terms = keywords(&a.text);
        let subject = keywords(&a.title);
        let digit = body.iter().any(|w| w.chars().any(char::is_numeric));
        let year = body
            .iter()
            .any(|w| w.len() == 4 && w.as_bytes().iter().all(u8::is_ascii_digit));
        let n = self.terms.len().max(1) as f64;
        let hits = overlap(&self.terms, &terms);
        let name = overlap(&self.terms, &subject);
        let beyond = self
            .terms
            .iter()
            .filter(|w| terms.contains(w) && !subject.contains(w))
            .count();
        let title_run = longest(&self.tokens, &title);
        let caps = a
            .text
            .split_whitespace()
            .filter(|s| s.chars().next().is_some_and(char::is_uppercase))
            .count() as f64
            / body.len().max(1) as f64;
        let starts = |kind: &str| self.tokens.first().is_some_and(|w| w == kind);
        [
            1.,
            p.coverage,
            1. / p.word_rank.max(1) as f64,
            f64::from(p.word_rank == 1),
            p.score,
            hits.min(6) as f64 / 6.,
            hits as f64 / n,
            f64::from(hits as f64 == n),
            overlap(&self.terms, &terms[..terms.len().min(16)]) as f64 / n,
            f64::from(hits > 0),
            name as f64 / n,
            name as f64 / subject.len().max(1) as f64,
            beyond.min(5) as f64 / 5.,
            beyond as f64 / (n - name as f64).max(1.),
            longest(&self.tokens, &body) as f64 / 6.,
            title_run as f64 / 6.,
            f64::from(title_run == title.len()),
            (body.len() as f64 + 1.).ln() / 5.,
            title.len().min(12) as f64 / 12.,
            f64::from(body.len() > 35),
            f64::from(body.len() > 80),
            f64::from(a.title.contains(" (")),
            caps,
            f64::from(digit),
            f64::from(year),
            f64::from(starts("when")),
            f64::from(starts("who")),
            f64::from(starts("where")),
            f64::from(starts("how")),
            f64::from(starts("which")),
            f64::from(starts("when") && year),
            f64::from(starts("when") && digit),
            f64::from(starts("how") && digit),
            f64::from(starts("who")) * caps,
            f64::from(starts("who") && year),
        ]
    }
    pub fn estimate(&self, p: &Passage) -> f64 {
        let z = self
            .features(p)
            .iter()
            .zip(FIT.iter())
            .map(|(x, w)| x * w)
            .sum::<f64>();
        1. / (1. + (-z).exp())
    }
}

#[test]
fn uncertainty_pays_for_at_most_two_further_reads() {
    let select = |confidence| choose(confidence, [0.24, 0.5, 0.3, 0.2, 0.4].into_iter(), |v| *v);
    assert_eq!(select(0.), [0.5, 0.4]);
    assert_eq!(select(0.65), [0.5]);
    assert!(select(0.79).is_empty());
    assert!(select(f64::NAN).is_empty());
    assert!(choose(0.8, [0.99].into_iter(), |_| panic!("no work after support")).is_empty());
    assert_eq!(choose(0.5, [5, 4, 3].into_iter(), |_| 0.30), [5, 4]);
    assert_eq!(
        choose(0.5, [f64::NAN, 1.01, 0.33].into_iter(), |p| *p),
        [0.33]
    );
}

#[test]
fn phrases_do_not_cross_gaps_and_the_maximum_is_six() {
    let q = words("in what year was the station opened").collect::<Vec<_>>();
    assert_eq!(longest(&q, &q), 6);
    assert_eq!(
        longest(&q, &words("the station was opened").collect::<Vec<_>>()),
        2
    );
    assert_eq!(longest(&q, &[]), 0);
}
