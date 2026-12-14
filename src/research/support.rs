//! Estimate whether a paragraph contains enough evidence to answer a
//! question. This model has no access to answer spans or model replies.
use super::index::{filler, keywords, stem, words};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
pub const N: usize = 24;
pub type Features = [f64; N];

#[derive(Debug, Serialize, Deserialize)]
pub struct Coefficients {
    pub weights: Features,
    pub bias: f64,
}
impl Coefficients {
    pub fn estimate(&self, v: &Features) -> f64 {
        let z = self
            .weights
            .iter()
            .zip(v)
            .fold(self.bias, |a, (w, x)| a + w * x);
        1. / (1. + (-z).exp())
    }
}
#[derive(Debug)]
pub struct Reading<'a> {
    pub excerpt: &'a str,
    pub vector: Features,
}
fn fraction(x: usize, n: usize) -> f64 {
    x as f64 / n.max(1) as f64
}
fn consecutive(query: &[String], data: &[String]) -> usize {
    let mut row = vec![0usize; query.len() + 1];
    let mut best = 0;
    for word in data {
        for j in (0..query.len()).rev() {
            row[j + 1] = if *word == query[j] { row[j] + 1 } else { 0 };
            best = best.max(row[j + 1]);
        }
    }
    best
}
fn number_token(w: &str) -> bool {
    w.chars().any(|c| c.is_ascii_digit())
}
fn proper(text: &str) -> BTreeSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() > 1 && t.starts_with(char::is_uppercase))
        .map(str::to_lowercase)
        .filter(|s| !filler(s))
        .map(|w| stem(&w))
        .collect()
}
fn neg(w: &str) -> bool {
    matches!(
        w,
        "no" | "not"
            | "never"
            | "except"
            | "without"
            | "neither"
            | "nor"
            | "nothing"
            | "none"
            | "nobody"
            | "cannot"
            | "lack"
            | "instead"
            | "least"
            | "fewest"
    )
}
fn pieces(text: &str) -> impl Iterator<Item = &str> {
    text.split_inclusive(['.', '!', '?', '\n'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
}
pub fn evaluate<'a>(question: &str, paragraph: &'a str) -> Reading<'a> {
    let raw: Vec<_> = words(question).take(128).collect();
    let q: Vec<_> = raw.iter().filter(|w| !filler(w)).map(|w| stem(w)).collect();
    let query: BTreeSet<_> = q.iter().collect();
    let data = keywords(paragraph);
    let document: BTreeSet<_> = data.iter().collect();
    let count = query.len();
    let present = query.intersection(&document).count();
    let missing = count - present;
    let qnames = proper(question);
    let pnames = proper(paragraph);
    let numeric = raw.iter().any(|w| number_token(w));
    let asks_quantity = matches!(raw.first().map(String::as_str), Some("when"))
        || raw.iter().any(|w| {
            matches!(
                w.as_str(),
                "many"
                    | "much"
                    | "year"
                    | "date"
                    | "time"
                    | "number"
                    | "percent"
                    | "old"
                    | "long"
                    | "far"
                    | "tall"
            )
        });
    let asks_entity = matches!(
        raw.first().map(String::as_str),
        Some("who" | "whom" | "where" | "whose")
    );
    let mut best_score = -1.;
    let mut second = -1.;
    let mut line = "";
    let mut features = [0.; N];
    let mut num = 0;
    for sentence in pieces(paragraph) {
        num += 1;
        let ws = keywords(sentence);
        let bag: BTreeSet<_> = ws.iter().collect();
        let here = query.intersection(&bag).count();
        let matching = fraction(here, count);
        let adjacent = consecutive(&q, &ws);
        let phrase = fraction(adjacent, count);
        let density = fraction(here, ws.len());
        let number = ws.iter().any(|w| number_token(w) && !query.contains(w));
        let names = proper(sentence);
        let entity = names.difference(&qnames).next().is_some();
        let sort = matching
            + 0.18 * phrase
            + 0.09 * density
            + 0.1 * f64::from(number && asks_quantity)
            + 0.06 * f64::from(entity && asks_entity);
        if sort > best_score {
            second = best_score;
            best_score = sort;
            line = sentence;
            features[0] = matching;
            features[1] = phrase;
            features[2] = density;
            features[3] = f64::from(number && asks_quantity);
            features[4] = f64::from(entity && asks_entity);
            features[5] = fraction(names.intersection(&qnames).count(), qnames.len());
            features[6] = f64::from(ws.iter().any(|w| neg(w)) != raw.iter().any(|w| neg(w)));
            features[7] = fraction((count - here).min(5), 5);
        } else {
            second = second.max(sort);
        }
    }
    features[8] = fraction(present, count);
    features[9] = f64::from(missing == 0);
    features[10] = f64::from(missing == 1);
    features[11] = fraction(missing.min(5), 5);
    features[12] = fraction(qnames.difference(&pnames).count(), qnames.len());
    features[13] = f64::from(qnames.difference(&pnames).next().is_some());
    features[14] = f64::from(numeric && q.iter().any(|w| number_token(w) && !document.contains(w)));
    features[15] = f64::from(asks_quantity);
    features[16] = f64::from(asks_entity);
    features[17] = f64::from(!pnames.is_subset(&qnames));
    features[18] = f64::from(raw.iter().any(|w| neg(w)));
    features[19] = f64::from(data.iter().any(|w| neg(w)));
    features[20] = (best_score - second.max(0.)).clamp(0., 1.);
    features[21] = fraction(count.min(12), 12);
    features[22] = fraction(data.len().min(250), 250);
    features[23] = fraction(num.min(12), 12);
    Reading {
        excerpt: line,
        vector: features,
    }
}
