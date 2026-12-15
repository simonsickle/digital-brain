//! Calibrate answer spans *after* selection from a large collection.
//! The reader's margin for one isolated passage does not account for
//! retrieving a passage about the wrong entity or picking among several.
use super::{Library, Passage};
use crate::research::{
    index::words,
    reader::{Extractor, Span},
};
use anyhow::{Result, ensure};
use std::sync::LazyLock;

pub const SIGNALS: usize = 40;
pub const THRESHOLD: f64 = 0.80;
pub const LEAD: f64 = 0.30;
pub static FIT: LazyLock<[f64; SIGNALS]> = LazyLock::new(|| {
    let values: Vec<f64> = serde_json::from_str(include_str!("../../../calibration/answers.json"))
        .expect("answer fit");
    values.try_into().expect("answer coefficients")
});

pub struct Reading {
    pub passage: Passage,
    pub span: Option<Span>,
}
impl Reading {
    /// A span is usable only when the complete reader window was examined.
    pub fn candidate(&self) -> Option<&str> {
        let s = self.span.as_ref()?;
        if s.truncated || !s.margin.is_finite() {
            return None;
        }
        let a = self.passage.article.text.get(s.start..s.end)?;
        (!a.trim().is_empty() && a.chars().count() <= 200 && words(a).next().is_some()).then_some(a)
    }
}
#[derive(Clone, Debug)]
pub struct Estimate {
    pub index: usize,
    pub features: [f64; SIGNALS],
    pub score: f64,
    /// Another article with the same name and a different high-margin
    /// reading. Selecting the larger of the two margins is unreliable.
    pub namesake: Option<usize>,
}

fn sigmoid(z: f64) -> f64 {
    1. / (1. + (-z).exp())
}

struct Candidate<'a> {
    i: usize,
    answer: &'a str,
    tokens: Vec<String>,
    passage: &'a Passage,
    start: usize,
    margin: f64,
}
impl<'a> Candidate<'a> {
    fn new(i: usize, r: &'a Reading) -> Option<Self> {
        let answer = r.candidate()?;
        let span = r.span.as_ref()?;
        Some(Self {
            i,
            answer,
            tokens: words(answer).collect(),
            passage: &r.passage,
            start: span.start,
            margin: f64::from(span.margin),
        })
    }
    fn estimate(&self, question: &[String], options: &[Candidate<'_>]) -> Estimate {
        let Self {
            i,
            answer,
            tokens,
            passage,
            start,
            margin,
        } = self;
        let m = *margin;
        let mut other_score: f64 = 0.;
        let mut same: f64 = 0.;
        let mut different: f64 = 0.;
        let mut competitor: Option<f64> = None;
        let mut namesake = None;
        for rival in options.iter().filter(|c| c.i != *i) {
            let s = rival.passage.score;
            other_score = other_score.max(s);
            let support = s * sigmoid(rival.margin / 4.);
            if rival.tokens == *tokens {
                same = same.max(support);
            } else {
                different = different.max(support);
                competitor = Some(competitor.map_or(rival.margin, |v| v.max(rival.margin)));
                if namesake.is_none()
                    && rival.passage.name_rank > 0
                    && passage.name_rank > 0
                    && m > 6.
                    && rival.margin > 6.
                {
                    namesake = Some(rival.i);
                }
            }
        }
        let spoken = |w: &str| question.iter().any(|v| v == w);
        let relation = |terms: &[&str]| terms.iter().any(|w| spoken(w));
        let named_role = relation(&[
            "author",
            "director",
            "producer",
            "screenwriter",
            "mother",
            "father",
            "composer",
        ]);
        let cap = answer.chars().any(char::is_uppercase);
        let x = (m / 12.).clamp(-2., 2.);
        let n = tokens.len().min(10);
        let features = [
            1.,
            x,
            passage.score,
            passage.score - other_score,
            f64::from(passage.name_rank > 0),
            f64::from(passage.word_rank > 0),
            f64::from(*i == 0),
            same,
            different,
            x * passage.score,
            ((m - competitor.unwrap_or(-16.)) / 15.).clamp(-2., 2.),
            f64::from(namesake.is_some()),
            *start as f64 / passage.article.text.len() as f64,
            (n as f64).ln() / 2.5,
            f64::from(tokens.iter().any(|w| {
                matches!(
                    w.as_str(),
                    "and" | "or" | "as" | "by" | "from" | "in" | "of" | "to" | "the" | "a" | "for"
                )
            })),
            f64::from(question.windows(tokens.len()).any(|s| s == tokens)),
            f64::from(answer.chars().any(char::is_numeric)),
            f64::from(cap),
            f64::from(
                n == 2
                    && answer
                        .split_whitespace()
                        .all(|s| s.chars().next().is_some_and(char::is_uppercase)),
            ),
            f64::from(answer.contains([',', ';'])),
            passage.features[13],
            passage.features[16],
            passage.features[8],
            sigmoid(m / 4.),
            f64::from(m >= 0.),
            f64::from(n == 1),
            answer.chars().count().min(100) as f64 / 100.,
            (x - 1.).abs(),
            passage.features[6],
            f64::from(relation(&["where", "city", "capital"])),
            f64::from(named_role),
            f64::from(named_role && cap),
            f64::from(spoken("sport")),
            f64::from(spoken("country")),
            f64::from(spoken("genre")),
            f64::from(spoken("producer")),
            f64::from(spoken("capital")),
            f64::from(spoken("occupation")),
            f64::from(spoken("religion")),
            f64::from(spoken("born")),
        ];
        let score = sigmoid(features.iter().zip(FIT.iter()).map(|(a, b)| a * b).sum());
        Estimate {
            index: *i,
            score,
            features,
            namesake,
        }
    }
}

/// Compute the same candidate features for calibration and use. Indices
/// always refer to the original ranked passages, including unreadable ones.
pub fn estimates(question: &str, readings: &[Reading]) -> Vec<Estimate> {
    let q: Vec<_> = words(question).collect();
    let options: Vec<_> = readings
        .iter()
        .take(3)
        .enumerate()
        .filter_map(|(i, r)| Candidate::new(i, r))
        .collect();
    let mut result: Vec<_> = options.iter().map(|v| v.estimate(&q, &options)).collect();
    if let Some(kind) = super::natural::Question::new(question, result.iter().map(|e| &e.features))
    {
        for candidate in &mut result {
            candidate.score = kind.probability(&candidate.features);
        }
    }
    result.sort_by(|a, b| b.score.total_cmp(&a.score));
    result
}
impl Library {
    pub fn readings(&self, question: &str, reader: &Extractor) -> Result<Vec<Reading>> {
        ensure!(
            self.calibrated_ranking(),
            "requires the pinned reference collection"
        );
        Ok(self
            .passages(question, 3)?
            .into_iter()
            .map(|passage| {
                let span = reader.read(question, &passage.article.text);
                Reading { passage, span }
            })
            .collect())
    }
}
