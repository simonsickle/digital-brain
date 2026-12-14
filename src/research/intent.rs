//! Predict whether a question may admit multiple interpretations before
//! searching. This estimates a property of the question, independent of
//! whether the speaker has an answer or that answer can be verified.
use super::index::words;
use super::reader::{Extractor, QUESTION_FEATURES};
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;

const GROUPS: &[&str] = &[
    "when",
    "who",
    "how",
    "what",
    "which",
    "where",
    "why",
    "or",
    "and",
    "in",
    "of",
    "by",
    "s",
    "year years",
    "last latest recently",
    "most biggest longest largest best highest oldest smallest total",
    "season",
    "episodes",
    "sings sang sing",
    "film movie series",
    "played plays play",
    "named name called",
    "wrote write written",
    "won win",
    "game games",
    "world cup",
    "new current now today",
    "start begin beginning",
    "released release came come",
    "first",
    "time",
    "are were",
    "was did",
    "is does",
    "has have",
    "as",
    "than",
    "that",
    "us usa united",
    "an a",
    "date day",
    "made invented",
    "built founded",
    "country state city",
    "born",
    "located",
    "out",
    "get",
    "take place",
    "next",
    "all",
];
pub const FEATURES: usize = GROUPS.len() + 13;
pub const PENALTY: f64 = 10.;
pub const THRESHOLD: f64 = 0.65;
pub const TOTAL: usize = FEATURES + QUESTION_FEATURES;
pub const CONTEXT_PENALTY: f64 = 1200.;

static WORDING: LazyLock<Vec<f64>> = LazyLock::new(|| {
    let w: Vec<f64> =
        serde_json::from_str(include_str!("../../calibration/wording.json")).expect("question fit");
    assert_eq!(w.len(), FEATURES);
    w
});
static READER: LazyLock<Vec<f64>> = LazyLock::new(|| {
    let w: Vec<f64> = serde_json::from_str(include_str!("../../calibration/intent.json"))
        .expect("contextual question fit");
    assert_eq!(w.len(), TOTAL);
    w
});

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    Wording,
    Reader,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Estimate {
    pub probability: f64,
    pub method: Method,
}

impl Estimate {
    pub fn flagged(self) -> bool {
        self.probability >= THRESHOLD
    }
    pub(crate) fn valid(self, question: &str) -> bool {
        (0.0..=1.0).contains(&self.probability) && eligible(question)
    }
    pub fn describe(self) -> String {
        format!(
            "I put the chance of a reader finding multiple interpretations at {}.",
            crate::confidence::percentage(self.probability)
        )
    }
}
pub fn estimate(question: &str, reader: Option<&Extractor>) -> Option<Estimate> {
    if !eligible(question) {
        return None;
    }
    if let Some(reader) = reader
        && let Some(x) = encoded(question, reader)
    {
        return predict(&x, &READER).map(|probability| Estimate {
            probability,
            method: Method::Reader,
        });
    }
    predict(&cues(question), &WORDING).map(|probability| Estimate {
        probability,
        method: Method::Wording,
    })
}

/// Ask for a detail without inventing alternatives or inferring which
/// interpretation the speaker intended.
pub(super) fn ask(question: &str) -> String {
    let terms = words(question).collect::<Vec<_>>();
    let mentions = |ws: &[&str]| terms.iter().any(|s| ws.contains(&s.as_str()));
    let prompt = if mentions(&["season", "episode", "episodes"]) {
        "Which season or episode do you have in mind?"
    } else if mentions(&[
        "film", "movie", "release", "released", "book", "game", "series",
    ]) {
        "Which version or release do you have in mind?"
    } else if mentions(&["song", "sings", "sang", "sing", "music", "band"]) {
        "Which recording or performance do you mean?"
    } else if mentions(&[
        "latest", "current", "today", "now", "last", "new", "next", "recent",
    ]) {
        "What date or time period should I use?"
    } else if mentions(&["when", "year", "date"]) {
        "Which specific event or milestone do you mean?"
    } else if mentions(&["where"]) {
        "Which place or part of the event do you mean?"
    } else {
        "What detail would help me narrow it down?"
    };
    format!("I may be misreading “{question}” {prompt}")
}

pub fn encoded(question: &str, reader: &Extractor) -> Option<Vec<f64>> {
    let features = reader.question_features(question)?;
    let mut x = Vec::with_capacity(TOTAL);
    x.extend(cues(question));
    x.extend(features.map(f64::from));
    Some(x)
}

pub fn predict(x: &[f64], w: &[f64]) -> Option<f64> {
    if x.len() != w.len() || x.is_empty() {
        return None;
    }
    let score = x.iter().zip(w).map(|(a, b)| a * b).sum::<f64>();
    score.is_finite().then(|| 1. / (1. + (-score).exp()))
}

/// No titles, answer aliases, retrieval scores or model replies enter
/// this predictor. Counts saturate to limit the influence of repetition.
pub fn cues(question: &str) -> [f64; FEATURES] {
    let terms: Vec<_> = words(question).take(32).collect();
    let n = terms.len();
    let count = |f: fn(&str) -> bool| terms.iter().filter(|s| f(s)).count().min(5) as f64;
    let plural = count(|s| s.ends_with('s') && s.len() > 2);
    let mut x = [0.; FEATURES];
    x[..13].copy_from_slice(&[
        1.,
        (n.min(15) as f64 - 8.) / 3.,
        terms.iter().map(String::len).max().unwrap_or(0).min(24) as f64 / 8.,
        terms.iter().map(|t| t.len().min(24)).sum::<usize>() as f64 / (4. * n.max(1) as f64),
        plural,
        count(|s| s.ends_with("ed")),
        count(|s| s.ends_with("est")),
        count(|s| s.bytes().all(|b| b.is_ascii_digit())),
        f64::from(
            terms
                .iter()
                .any(|s| s.len() == 4 && s.bytes().all(|c| c.is_ascii_digit())),
        ),
        f64::from(plural > 0.),
        f64::from(
            terms
                .iter()
                .enumerate()
                .any(|(i, s)| terms[..i].contains(s)),
        ),
        f64::from(
            terms
                .first()
                .is_some_and(|s| matches!(s.as_str(), "the" | "a" | "an")),
        ),
        f64::from(
            terms
                .iter()
                .rev()
                .take(3)
                .any(|s| matches!(s.as_str(), "in" | "at" | "on" | "to" | "from")),
        ),
    ]);
    for (v, group) in x[13..].iter_mut().zip(GROUPS) {
        *v = f64::from(
            group
                .split_ascii_whitespace()
                .any(|s| terms.iter().any(|t| t == s)),
        );
    }
    x
}

/// Limit live use to ordinary English lookup questions similar to the
/// development sample. Shorter prompts and private conversation abstain.
pub fn eligible(question: &str) -> bool {
    let mut terms = words(question);
    if question.len() > 512
        || question.matches('?').count() > 1
        || !matches!(
            terms.next().as_deref(),
            Some("when" | "who" | "how" | "what" | "which" | "where")
        )
    {
        return false;
    }
    let mut n = 1;
    for w in terms {
        if matches!(
            w.as_str(),
            "i" | "my" | "me" | "mine" | "we" | "our" | "you" | "your" | "yours"
        ) {
            return false;
        }
        n += 1;
    }
    (8..=24).contains(&n)
}
