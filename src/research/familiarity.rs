//! A failed recall can still bring related details to mind. Familiarity
//! describes that experience at the time of the attempt. It supplies neither
//! a candidate nor an observation that could verify one.
use super::{
    Gap, Notebook, Reason,
    index::{filler, keywords, stem, words},
    observations,
};
use crate::{
    ConfidenceLevel, Memory,
    self_model::{Attempt, Domain},
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Familiarity {
    /// Largest overlap with a *single* earlier statement.
    pub matched: u8,
    pub cues: u8,
    /// Positions in the sorted set of query terms. No source text is copied.
    mask: u16,
    /// Accessibility of distinct associated details, sampled at recall.
    pub accessibility: f64,
}
impl Familiarity {
    /// Subjective intensity, not a probability of knowing a true answer.
    pub fn intensity(self) -> f64 {
        let familiarity = f64::from(self.matched) / f64::from(self.cues.max(1));
        (familiarity * (0.5 + 0.5 * self.accessibility))
            .sqrt()
            .min(0.96)
    }
    pub fn describe(self) -> String {
        format!(
            "This feels familiar. An earlier statement matched {} of {} cues. I can bring related details to mind, but I can’t recall the answer.",
            self.matched, self.cues
        )
    }
    pub(super) fn clue(self, q: &str) -> String {
        // Mention only the questioner's own words. Combining two words
        // into a quotation could imply a phrase we never heard.
        let mut seen = BTreeSet::new();
        let cues: Vec<_> = terms(q).into_iter().collect();
        let known: Vec<_> = words(q)
            .filter(|w| !filler(w))
            .filter(|w| {
                let key = stem(w);
                cues.binary_search(&key)
                    .is_ok_and(|n| n < 16 && self.mask & (1 << n) != 0)
                    && seen.insert(key)
            })
            .filter(|w| w.chars().count() <= 32)
            .take(2)
            .collect();
        let opening = match known.as_slice() {
            [a, b] => format!("I recognize “{a}” and “{b}” from earlier."),
            _ => "This feels familiar.".into(),
        };
        format!("{opening} I still have no answer to “{q}” Could you give me another clue?")
    }
    pub(super) fn valid(self, q: &str) -> bool {
        (2..=16).contains(&self.cues)
            && (2..=self.cues).contains(&self.matched)
            && self.matched * 2 >= self.cues
            && self.mask.count_ones() == u32::from(self.matched)
            && u32::from(self.mask) < (1u32 << self.cues)
            && (0.0..=1.0).contains(&self.accessibility)
            && self.accessibility > 0.
            && terms(q).len() == usize::from(self.cues)
    }
}
fn terms(s: &str) -> BTreeSet<String> {
    keywords(s).into_iter().collect()
}

fn recall(memory: &Memory, g: &Gap) -> Option<Familiarity> {
    let cues = terms(&g.question);
    if !(2..=16).contains(&cues.len()) || !observations::solo(memory, g) {
        return None;
    }
    let mut extras = BTreeMap::<String, u64>::new();
    let mut matched = 0;
    let mut mask = 0;
    let mut latest = 0;
    for (minute, text, _) in observations::statements(memory, "") {
        if minute >= g.opened || !observations::eligible(text.trim(), &g.question, Some(&cues)) {
            continue;
        }
        // At least two cues and half the question must match this one
        // statement. Combining isolated words across unrelated memories
        // would make an arbitrary question feel familiar.
        let words = terms(text);
        let overlap = words.intersection(&cues).count();
        if (overlap, minute) > (matched, latest) && words.len() > overlap {
            matched = overlap;
            latest = minute;
            mask = cues
                .iter()
                .enumerate()
                .filter(|(_, k)| words.contains(*k))
                .fold(0, |m, (i, _)| m | (1 << i));
        }
        for extra in words.difference(&cues) {
            let at = extras.entry(extra.clone()).or_default();
            *at = (*at).max(minute);
        }
    }
    if extras.is_empty() {
        return None;
    }
    // Four accessible details fill the budget. Repetitions refresh a
    // detail but cannot occupy another slot. Access halves in two days.
    let mut at: Vec<_> = extras.into_values().collect();
    at.sort_unstable_by(|a, b| b.cmp(a));
    let accessibility = at
        .into_iter()
        .take(4)
        .map(|t| 0.25 / (1. + (g.opened - t) as f64 / 2880.))
        .sum();
    Some(Familiarity {
        matched: matched as u8,
        cues: cues.len() as u8,
        mask,
        accessibility,
    })
}

impl Notebook {
    pub(crate) fn notice_familiarity(&mut self, a: &Attempt, memory: &Memory) {
        if a.forecast.domain != Domain::Knowledge
            || !a
                .assessment
                .is_some_and(|j| j.level == ConfidenceLevel::Unknown)
            || !memory.working.last().is_some_and(|e| {
                e.minute == a.minute && e.speaker.as_deref() == Some("") && e.text == a.question
            })
        {
            return;
        }
        if let Some(g) = self
            .gaps
            .iter_mut()
            .find(|g| g.opened == a.minute && g.question.eq_ignore_ascii_case(a.question.trim()))
            && matches!(g.reason, Reason::NoAnswer | Reason::Unverified)
            && g.checks == 0
            && !g.asked
            && !g.ready()
        {
            g.familiarity = recall(memory, g);
        }
    }
}
