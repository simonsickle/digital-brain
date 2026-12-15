//! Learn how often a voluntary reread yields a supported span. This
//! prediction concerns the search, independently of the answer's grade.
use super::{Citation, Finding, Gap, Notebook, Origin, Verdict, availability::Searches, rephrase};
use crate::{Brain, Memory, clamp};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchKind {
    Recall,
    Reply,
    Reference,
}

/// A forecast sampled before reading, paired with the eventual outcome.
/// No source text, answer or question needs to be saved here.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Discovery {
    pub minute: u64,
    pub kind: SearchKind,
    pub prior: Searches,
    pub found: bool,
    pub interest: f64,
}
impl Discovery {
    pub fn expected(self) -> f64 {
        self.prior.availability()
    }
    pub fn prediction_error(self) -> f64 {
        f64::from(self.found) - self.expected()
    }
    /// A separate pulse. A delayed report must never update the current
    /// action's habit, eligibility trace, adapter or correctness record.
    pub fn dopamine_pulse(self) -> f64 {
        0.18 * self.interest * self.prediction_error()
    }
    pub(crate) fn describe(self) -> String {
        let source = match self.kind {
            SearchKind::Recall => "rereading an earlier observation",
            SearchKind::Reply => "checking a new clue",
            SearchKind::Reference => "checking a new reference",
        };
        let result = if self.found {
            "found support"
        } else {
            "found no clear answer"
        };
        format!(
            "I expected a {:.0}% chance of finding support when {source}. I {result}. I track this separately from correct answers.",
            100. * self.expected()
        )
    }
}

#[derive(Clone, Default, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Information {
    rates: [Searches; 3],
    last: Option<Discovery>,
}
impl Information {
    pub fn empty(&self) -> bool {
        self.last.is_none()
    }
    pub fn valid(&self) -> bool {
        self.rates.iter().all(|r| r.valid())
            && self.last.map_or_else(
                || self.rates.iter().all(|r| r.attempted == 0),
                |d| {
                    if !d.prior.valid() || !(0.0..=1.0).contains(&d.interest) {
                        return false;
                    }
                    let mut updated = d.prior;
                    updated.observe(d.found);
                    self.rates[d.kind as usize] == updated
                },
            )
    }
    pub fn forecast(&self, g: &Gap) -> Prospect {
        let (kind, title) = if let Some(t) = &g.triggered_by {
            (SearchKind::Reference, Some(t.to_owned()))
        } else if let Some(t) = g.observation {
            (
                SearchKind::Reply,
                Some(format!("Observation at minute {t}")),
            )
        } else {
            (SearchKind::Recall, None)
        };
        // A request for a clue spends the impulse to ask. Retain the
        // original motivation for recognizing a useful response.
        let mut interest = g.interest();
        if g.asked
            && kind != SearchKind::Recall
            && let Some(f) = g.familiarity
        {
            interest = interest.max(f.intensity());
        }
        Prospect {
            kind,
            title,
            prior: self.rates[kind as usize],
            interest,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Prospect {
    pub(super) kind: SearchKind,
    title: Option<String>,
    prior: Searches,
    interest: f64,
}
impl Prospect {
    fn relevant(&self, c: &Citation) -> bool {
        let origin = match self.kind {
            SearchKind::Reference => c.origin == Origin::Reference,
            _ => matches!(c.origin, Origin::Observation | Origin::Gist),
        };
        origin
            && self
                .title
                .as_ref()
                .is_none_or(|t| c.title.eq_ignore_ascii_case(t))
            && !c.truncated
            && !c.indirect
            && c.margin.is_some()
            && c.exact.is_some()
    }
    pub fn measure(&self, f: &Finding, previous: &[Finding]) -> Option<Discovery> {
        if f.public_topic.is_some() || f.collection.is_some() || f.chain.is_some() {
            return None;
        }
        let found = f.verdict == Verdict::Supported;
        // Quotation-only mode, failed jobs and matches from another
        // source cannot change a reader's expected success rate.
        let c = if found {
            let c = f.citations.first()?;
            if !self.relevant(c) || c.answer.is_none() || c.exact? < rephrase::THRESHOLD {
                return None;
            }
            c
        } else {
            f.citations.iter().find(|c| self.relevant(c))?
        };
        // One outcome per current ticket. Replaying a recent result
        // under another title is not a new discovery.
        if previous.iter().any(|p| {
            p.question.eq_ignore_ascii_case(&f.question)
                && (p.verdict == Verdict::Supported) == found
                && p.citations.iter().any(|old| {
                    old.exact.is_some()
                        && old.quote.eq_ignore_ascii_case(&c.quote)
                        && old.answer == c.answer
                })
        }) {
            return None;
        }
        Some(Discovery {
            minute: f.minute,
            kind: self.kind,
            prior: self.prior,
            found,
            interest: self.interest,
        })
    }
}
impl Notebook {
    pub fn discovery(&self) -> Option<Discovery> {
        self.information.last
    }
}

impl Memory {
    fn retain_evidence(&mut self, citation: &Citation, gain: f64) {
        if !matches!(citation.origin, Origin::Observation | Origin::Gist) {
            return;
        }
        let Some(minute) = citation
            .title
            .strip_prefix("Observation at minute ")
            .and_then(|s| s.parse::<u64>().ok())
        else {
            return;
        };
        let strengthen = |value: &mut f64| *value = clamp(*value + (1. - *value) * gain);
        // The memory may have moved or been evicted while the reader ran.
        // No entry is created or reconstructed from the worker's reply.
        if let Some(e) = self.working.iter_mut().chain(&mut self.episodic).find(|e| {
            e.minute == minute
                && e.speaker.as_deref() == Some("")
                && e.text.contains(&citation.quote)
        }) {
            strengthen(&mut e.salience);
        } else if let Some(t) = self.long_term.iter_mut().find(|t| {
            !t.truncated
                && t.minute == minute
                && t.speaker.as_deref() == Some("")
                && t.gist.contains(&citation.quote)
        }) {
            strengthen(&mut t.strength);
        }
    }
}
impl Brain {
    pub(crate) fn notice_discovery(&mut self, mut d: Discovery) {
        let elapsed = self.body.minute.saturating_sub(d.minute);
        d.minute = self.body.minute;
        d.interest = self.encoding_interest(d.interest) / (1. + elapsed as f64 / 60.);
        let history = &mut self.notebook.information;
        history.rates[d.kind as usize].observe(d.found);
        history.last = Some(d);
        let pulse = d.dopamine_pulse();
        self.chemistry.dopamine = clamp(self.chemistry.dopamine + pulse);
        self.affect.mood = (self.affect.mood + 0.3 * pulse).clamp(-1., 1.);
        if pulse > 0.
            && let Some(c) = self.notebook.latest().and_then(|f| f.citations.first())
        {
            self.memory.retain_evidence(c, 1.5 * pulse);
        }
    }
}
