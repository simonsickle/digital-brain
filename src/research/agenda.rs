//! Prospective memory. A changed source can reinstate an unresolved intention.
//! There is no timer and the system never retries just because time passed.
use super::{Document, Notebook, Origin, Verdict, index::keywords, validate_question};
use crate::{
    Audit, Evidence,
    self_model::{Attempt, Domain},
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub(super) const MAX_GAPS: usize = 12;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    Wrong,
    NoAnswer,
    Conflict,
    Unverified,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Gap {
    pub question: String,
    pub opened: u64,
    pub reason: Reason,
    pub checks: u32,
    /// A new, matching document makes one more attempt worth considering.
    pub triggered_by: Option<String>,
}

fn matches(q: &str, d: &Document) -> bool {
    let need: BTreeSet<_> = keywords(q).into_iter().collect();
    if need.is_empty() {
        return false;
    }
    let have: BTreeSet<_> = keywords(&d.title)
        .into_iter()
        .chain(keywords(&d.text))
        .collect();
    let count = need.intersection(&have).count();
    count >= 2 || (count == 1 && need.len() <= 2)
}

impl Notebook {
    pub fn gaps(&self) -> &[Gap] {
        &self.gaps
    }
    pub fn ready(&self) -> usize {
        self.gaps
            .iter()
            .filter(|g| g.triggered_by.is_some())
            .count()
    }
    pub(super) fn cue(&mut self, title: &str) {
        let Some(doc) = self
            .sources
            .iter()
            .find(|v| v.title.eq_ignore_ascii_case(title))
        else {
            return;
        };
        for g in &mut self.gaps {
            if matches(&g.question, doc) {
                g.triggered_by = Some(title.to_owned())
            }
        }
    }
    pub(super) fn retire_trigger(&mut self, title: &str) {
        for g in &mut self.gaps {
            if g.triggered_by
                .as_ref()
                .is_some_and(|v| v.eq_ignore_ascii_case(title))
            {
                g.triggered_by = None
            }
        }
    }
    pub(crate) fn active_gap(&self) -> Option<&Gap> {
        self.gaps
            .iter()
            .filter(|g| g.triggered_by.is_some())
            .min_by_key(|g| {
                (
                    g.checks,
                    !matches!(g.reason, Reason::Wrong | Reason::Conflict),
                    g.opened,
                )
            })
    }
    pub(super) fn scheduled(&mut self, q: &str) {
        if let Some(g) = self
            .gaps
            .iter_mut()
            .find(|g| g.question.eq_ignore_ascii_case(q.trim()))
        {
            g.triggered_by = None;
            g.checks = g.checks.saturating_add(1);
        }
    }
    pub fn dismiss(&mut self, q: &str) -> bool {
        let old = self.gaps.len();
        self.gaps
            .retain(|g| !g.question.eq_ignore_ascii_case(q.trim()));
        old > self.gaps.len()
    }
    fn unresolved(&mut self, q: &str, minute: u64, reason: Reason) {
        let text = q.trim();
        if validate_question(text).is_err()
            || crate::memory::personal::field(text).is_some()
            || !matches!(Domain::of(text), Domain::Knowledge | Domain::Recall)
        {
            return;
        }
        if let Some(g) = self
            .gaps
            .iter_mut()
            .find(|g| g.question.eq_ignore_ascii_case(text))
        {
            if reason == Reason::Wrong || g.reason != Reason::Wrong {
                g.reason = reason
            }
            return;
        }
        if self.gaps.len() >= MAX_GAPS {
            let drop = self
                .gaps
                .iter()
                .position(|g| g.triggered_by.is_none())
                .unwrap_or(0);
            self.gaps.remove(drop);
        }
        self.gaps.push(Gap {
            question: text.to_owned(),
            opened: minute,
            reason,
            checks: 0,
            triggered_by: None,
        });
    }
    pub(crate) fn graded(&mut self, a: &Attempt, correct: bool) {
        if correct {
            self.dismiss(&a.question);
        } else {
            self.unresolved(&a.question, a.minute, Reason::Wrong)
        }
    }
    pub(crate) fn consider(&mut self, a: &Audit, text: &str, minute: u64, reply: &str) {
        if a.finding.is_some() || a.evidence == Evidence::Deferred || text.chars().count() > 512 {
            return;
        }
        if a.evidence == Evidence::Exact {
            self.dismiss(text);
            return;
        }
        let lower = reply.trim_start().to_ascii_lowercase();
        let explicit_gap = [
            "i don't know",
            "i do not know",
            "i'm not sure",
            "i am not sure",
            "i need a model",
            "i need more information",
            "i have no record",
        ]
        .iter()
        .any(|v| lower.starts_with(v));
        let why = match a.evidence {
            Evidence::Disagreement => Reason::Conflict,
            Evidence::Insufficient | Evidence::Fallback => Reason::NoAnswer,
            _ if explicit_gap || (a.route == "template" && text.ends_with('?')) => {
                Reason::Unverified
            }
            _ => return,
        };
        self.unresolved(text, minute, why);
    }
    pub(super) fn after_search(&mut self, f: &super::Finding) {
        let reason = match f.verdict {
            Verdict::Supported => {
                self.dismiss(&f.question);
                return;
            }
            Verdict::Conflict => Reason::Conflict,
            Verdict::Related => Reason::Unverified,
            Verdict::Missing => Reason::NoAnswer,
        };
        self.unresolved(&f.question, f.minute, reason);
    }
    pub(super) fn verify_gaps(&self) -> bool {
        self.gaps.len() <= MAX_GAPS
            && self.gaps.iter().all(|g| {
                validate_question(&g.question).is_ok()
                    && g.triggered_by.as_ref().is_none_or(|name| {
                        self.sources.iter().any(|s| {
                            s.origin == Origin::Reference
                                && s.title == *name
                                && matches(&g.question, s)
                        })
                    })
            })
    }
}
