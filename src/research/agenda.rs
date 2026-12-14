//! Prospective memory. A changed source can reinstate an unresolved intention.
//! There is no timer and the system never retries just because time passed.
use super::{
    Document, Finding, Notebook, Origin, Verdict, index::keywords, rephrase, validate_question,
};
use crate::{
    Audit, Confidence, ConfidenceLevel, Evidence,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RequestKind {
    Detail,
    Evidence,
    Clue,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Gap {
    pub question: String,
    pub opened: u64,
    pub reason: Reason,
    pub checks: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checked_library: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assessment: Option<Confidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ambiguity: Option<super::intent::Estimate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub familiarity: Option<super::Familiarity>,
    /// A request for help can be voiced once, without consuming a check.
    #[serde(default)]
    pub asked: bool,
    /// A short detail can be bound to one actual clarification request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail_requested: Option<u64>,
    /// A new, matching document makes one more attempt worth considering.
    pub triggered_by: Option<String>,
    /// Only the timestamp is retained. A check must still find the complete
    /// question and statement with the right attribution in memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation: Option<u64>,
}

impl Gap {
    /// Compare error estimates across calibrated guesses. Preserve the
    /// separate treatment of unknowns, grade feedback and conflicts.
    fn candidate(&self) -> Option<f64> {
        let c = self.assessment?;
        if c.basis != crate::confidence::Basis::TokenModel || self.reason != Reason::Unverified {
            return None;
        }
        c.score
    }
    pub fn ready(&self) -> bool {
        self.triggered_by.is_some() || self.observation.is_some()
    }
    /// A source can check a fact. Only the speaker can specify what
    /// they meant. Keep these two reasons for asking a question apart.
    pub fn needs_detail(&self) -> bool {
        !self.asked
            && self.checks == 0
            && !self.ready()
            && matches!(self.reason, Reason::NoAnswer | Reason::Unverified)
            && self.ambiguity.is_some_and(|a| a.flagged())
            && self.assessment.is_some_and(|j| {
                use crate::confidence::Basis;
                !matches!(
                    j.basis,
                    Basis::Ambiguity | Basis::Mismatch | Basis::Grade | Basis::Conflict
                ) && j.score.is_none_or(|p| p < 0.85)
            })
    }
    pub fn interest(&self) -> f64 {
        let value = self.assessment.map_or(0.14, |a| a.curiosity);
        if self.needs_detail() {
            value.max(self.ambiguity.map_or(0., |a| a.probability))
        } else if !self.asked
            && self.checks <= 1
            && !self.ready()
            && let Some(f) = self.familiarity
        {
            value.max(f.intensity())
        } else {
            value
        }
    }
    pub fn wants_clue(&self) -> bool {
        !self.asked
            && self.checks <= 1
            && !self.ready()
            && !self.needs_detail()
            && self
                .familiarity
                .is_some_and(|f| f.accessibility >= 0.5 && f.intensity() >= 0.7)
    }
    pub(super) fn awaiting_observation(&self) -> bool {
        // A familiar blank can have one preliminary reread before a clue.
        // Only a subsequent utterance may cause a second check.
        self.asked && (self.checks == 0 || self.checks == 1 && self.familiarity.is_some())
    }
    /// Curiosity about the answer and the cost of retrying are separate.
    pub fn priority(&self) -> f64 {
        let interest = self.interest();
        let correction = if matches!(self.reason, Reason::Wrong | Reason::Conflict) {
            0.08
        } else {
            0.
        };
        (interest + correction) / (1. + 0.45 * f64::from(self.checks))
    }
    fn can_ask(&self) -> bool {
        if self.needs_detail() || self.wants_clue() {
            return true;
        }
        !self.asked
            && self.checks == 0
            && !self.ready()
            && self.reason == Reason::Unverified
            && self.assessment.is_some_and(|j| {
                // The search just asked the user to choose a title.
                // Don't follow it with an unrelated request for evidence.
                j.basis != crate::confidence::Basis::Ambiguity
                    && matches!(
                        j.level,
                        ConfidenceLevel::Tentative
                            | ConfidenceLevel::Likely
                            | ConfidenceLevel::Partial
                    )
                    && j.curiosity >= 0.70
            })
    }
    pub fn describe(&self) -> String {
        if self.needs_detail()
            && let Some(risk) = self.ambiguity
        {
            return format!("{} {}", risk.describe(), super::intent::ask(&self.question));
        }
        if self.wants_clue()
            && let Some(f) = self.familiarity
        {
            return f.clue(&self.question);
        }
        let mut text = if let Some(title) = &self.triggered_by {
            format!(
                "I want to see whether “{title}” helps answer “{}”",
                self.question
            )
        } else if let Some(minute) = self.observation {
            format!(
                "I want to check what I heard at minute {minute} against “{}”",
                self.question
            )
        } else {
            format!(
                "I have an unresolved question. “{}” I need more evidence.",
                self.question
            )
        };
        if let Some(j) = self.assessment {
            text.push(' ');
            text.push_str(&j.describe());
        }
        text
    }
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

fn follow_up<'a>(findings: &'a [Finding], question: &str) -> Option<&'a str> {
    let f = findings
        .iter()
        .rev()
        .find(|f| f.question.eq_ignore_ascii_case(question))?;
    if f.verdict == Verdict::Supported {
        return None;
    }
    f.chain.as_ref()?.follow_up.as_deref()
}

fn relevant(findings: &[Finding], q: &str, doc: &Document) -> bool {
    matches(q, doc)
        || follow_up(findings, q)
            .and_then(rephrase::Property::parse)
            .is_some_and(|(_, name)| rephrase::contains(&doc.text, name))
}

impl Notebook {
    pub fn follow_up(&self, question: &str) -> Option<&str> {
        follow_up(&self.findings, question)
    }
    /// The name in a follow-up is only available while its supporting
    /// finding is retained. Revalidate any outstanding cues on eviction.
    pub(super) fn reconcile_cues(&mut self) {
        for g in &mut self.gaps {
            if let Some(title) = &g.triggered_by
                && !self
                    .sources
                    .iter()
                    .any(|d| d.title == *title && relevant(&self.findings, &g.question, d))
            {
                g.triggered_by = None;
            }
        }
    }
    pub fn gaps(&self) -> &[Gap] {
        &self.gaps
    }
    pub fn ready(&self) -> usize {
        self.gaps
            .iter()
            .filter(|g| g.ready() || self.can_consult(g))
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
            if relevant(&self.findings, &g.question, doc) {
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
    fn best(&self, eligible: impl Fn(&Gap) -> bool) -> Option<&Gap> {
        self.gaps.iter().filter(|g| eligible(g)).min_by(|a, b| {
            b.priority()
                .total_cmp(&a.priority())
                .then_with(|| a.opened.cmp(&b.opened))
        })
    }
    pub(crate) fn active_gap(&self) -> Option<&Gap> {
        self.best(Gap::ready)
    }
    /// Offer each uncertain factual question at most once for a given
    /// collection. Ranking and file reads happen later, in the worker.
    fn can_consult(&self, g: &Gap) -> bool {
        self.library.as_ref().is_some_and(|index| {
            g.checked_library != Some(index.stats().fingerprint)
                && (g.reason != Reason::Unverified
                    || g.assessment
                        .is_none_or(|a| a.score.is_none_or(|p| p < 0.85)))
                && Domain::of(&g.question) == Domain::Knowledge
        })
    }
    pub(crate) fn library_gap(&self) -> Option<&Gap> {
        self.library.as_ref()?;
        if self.pending() || !self.goals.is_empty() || self.active_gap().is_some() {
            return None;
        }
        let first = self.best(|g| self.can_consult(g))?;
        let Some(history) = self
            .local_experience()
            .filter(|_| first.candidate().is_some())
        else {
            return Some(first);
        };
        self.gaps
            .iter()
            .filter(|g| self.can_consult(g))
            .filter_map(|g| {
                let value = history.priority(&g.question, g.candidate()?)
                    / (1. + 0.45 * f64::from(g.checks));
                Some((g, value))
            })
            .min_by(|(a, x), (b, y)| {
                y.total_cmp(x)
                    .then_with(|| b.priority().total_cmp(&a.priority()))
                    .then_with(|| a.opened.cmp(&b.opened))
            })
            .map(|(g, _)| g)
    }
    fn local_experience(&self) -> Option<&super::availability::Availability> {
        let id = self.library()?.stats().fingerprint;
        self.history
            .as_ref()
            .filter(|h| h.collection == id)
            .map(|h| &h.availability)
    }
    /// Past opportunities to find a source. This rate does not grade
    /// either the article or the first answer.
    pub fn search_history(&self, question: &str) -> Option<super::availability::Searches> {
        let similar = self.local_experience()?.similar(question);
        (similar.attempted > 0).then_some(similar)
    }
    pub fn next_history(&self) -> Option<super::availability::Searches> {
        self.search_history(&self.library_gap()?.question)
    }
    pub(crate) fn question_to_ask(&self) -> Option<&Gap> {
        if self.pending()
            || !self.goals.is_empty()
            || self.active_gap().is_some()
            || self.library_gap().is_some()
        {
            return None;
        }
        self.best(Gap::can_ask)
    }
    pub(crate) fn ask_once(&mut self, minute: u64) -> Option<(String, RequestKind)> {
        let g = self.question_to_ask()?;
        let detail = g.needs_detail();
        let q = g.question.clone();
        let clarify = detail && self.follow_up(&q).is_none();
        let clue = g.wants_clue().then(|| g.describe());
        let g = self.gaps.iter_mut().find(|g| g.question == q)?;
        g.asked = true;
        if clarify {
            g.detail_requested = Some(minute);
            return Some((super::intent::ask(&q), RequestKind::Detail));
        }
        if let Some(reply) = clue {
            return Some((reply, RequestKind::Clue));
        }
        let q = self.follow_up(&q).unwrap_or(&q);
        Some((
            format!(
                "I’m still unsure about “{q}” What source or observation could I use to check it?"
            ),
            RequestKind::Evidence,
        ))
    }
    pub fn focus(&self) -> Option<&Gap> {
        self.active_gap()
            .or_else(|| self.library_gap())
            .or_else(|| self.question_to_ask())
            .or_else(|| self.best(|_| true))
    }
    pub fn curiosity(&self) -> f64 {
        self.focus()
            .filter(|g| g.assessment.is_some())
            .map_or(0., Gap::interest)
    }
    pub(super) fn scheduled(&mut self, q: &str) {
        if let Some(g) = self
            .gaps
            .iter_mut()
            .find(|g| g.question.eq_ignore_ascii_case(q.trim()))
        {
            g.triggered_by = None;
            g.observation = None;
            g.checks = g.checks.saturating_add(1);
        }
    }
    pub fn dismiss(&mut self, q: &str) -> bool {
        let old = self.gaps.len();
        self.gaps
            .retain(|g| !g.question.eq_ignore_ascii_case(q.trim()));
        let removed = old > self.gaps.len();
        if removed {
            self.retire_question(q);
        }
        removed
    }
    fn unresolved(
        &mut self,
        q: &str,
        minute: u64,
        reason: Reason,
        assessment: Option<Confidence>,
        ambiguity: Option<super::intent::Estimate>,
    ) {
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
                g.reason = reason;
                g.assessment = assessment;
                g.ambiguity = ambiguity;
                g.familiarity = None;
            }
            return;
        }
        if self.gaps.len() >= MAX_GAPS {
            let drop = self.gaps.iter().position(|g| !g.ready()).unwrap_or(0);
            let old = self.gaps.remove(drop);
            self.retire_question(&old.question);
        }
        self.gaps.push(Gap {
            question: text.to_owned(),
            opened: minute,
            reason,
            checks: 0,
            checked_library: None,
            assessment,
            ambiguity,
            familiarity: None,
            asked: false,
            detail_requested: None,
            triggered_by: None,
            observation: None,
        });
    }
    pub(crate) fn later_finding(&self, a: &Attempt) -> Option<&Finding> {
        self.findings
            .iter()
            .rev()
            .find(|f| f.minute > a.minute && f.question.eq_ignore_ascii_case(&a.question))
    }
    pub(crate) fn corrected(&self, a: &Attempt) -> bool {
        self.later_finding(a)
            .is_some_and(|f| f.verdict == Verdict::Supported)
    }
    pub(crate) fn graded(&mut self, a: &Attempt, correct: bool) {
        // A negative grade still scores the original response. A source
        // found later may have already answered the open question.
        if correct || self.corrected(a) {
            self.dismiss(&a.question);
        } else {
            self.unresolved(
                &a.question,
                a.minute,
                Reason::Wrong,
                a.current(),
                a.ambiguity,
            )
        }
    }
    pub(crate) fn consider(&mut self, audit: &Audit, attempt: &Attempt, text: &str) {
        if audit.finding.is_some()
            || audit.evidence == Evidence::Deferred
            || text.chars().count() > 512
        {
            return;
        }
        let reason = match audit.evidence {
            Evidence::Exact => {
                self.dismiss(text);
                return;
            }
            Evidence::Disagreement => Reason::Conflict,
            Evidence::Insufficient | Evidence::Fallback => Reason::NoAnswer,
            _ if attempt.assessment.is_some() && audit.evidence != Evidence::Cited => {
                Reason::Unverified
            }
            _ => return,
        };
        self.unresolved(
            text,
            attempt.minute,
            reason,
            attempt.assessment,
            attempt.ambiguity,
        );
    }
    pub(super) fn after_search(
        &mut self,
        f: &super::Finding,
        ambiguity: Option<super::intent::Estimate>,
    ) {
        let reason = match f.verdict {
            Verdict::Supported => {
                self.dismiss(&f.question);
                return;
            }
            Verdict::Conflict => Reason::Conflict,
            Verdict::Related | Verdict::Tentative | Verdict::Ambiguous | Verdict::Mismatch => {
                Reason::Unverified
            }
            Verdict::Missing => Reason::NoAnswer,
        };
        // The preliminary reread can find the familiar statement but no
        // answer. Keep the experience long enough to request a clue once.
        if f.background.is_some()
            && f.collection.is_none()
            && f.public_topic.is_none()
            && f.verdict == Verdict::Related
            && f.chain.is_none()
            && !f.citations.is_empty()
            && f.citations
                .iter()
                .all(|c| matches!(c.origin, Origin::Observation | Origin::Gist))
            && let Some(g) = self
                .gaps
                .iter_mut()
                .find(|g| g.question.eq_ignore_ascii_case(&f.question))
            && g.checks == 1
            && !g.asked
            && g.familiarity.is_some()
        {
            g.reason = reason;
            g.assessment = Some(Confidence::finding(f));
            return;
        }
        self.unresolved(
            &f.question,
            f.minute,
            reason,
            Some(Confidence::finding(f)),
            ambiguity,
        );
    }
    pub(super) fn verify_gaps(&self) -> bool {
        self.gaps.len() <= MAX_GAPS
            && self.gaps.iter().all(|g| {
                validate_question(&g.question).is_ok()
                    && g.assessment.is_none_or(Confidence::valid)
                    && g.ambiguity.is_none_or(|a| a.valid(&g.question))
                    && g.familiarity.is_none_or(|f| {
                        f.valid(&g.question)
                            && g.assessment.is_some_and(|a| {
                                matches!(
                                    a.basis,
                                    crate::confidence::Basis::NoAnswer
                                        | crate::confidence::Basis::Lead
                                )
                            })
                            && matches!(g.reason, Reason::NoAnswer | Reason::Unverified)
                    })
                    && g.detail_requested.is_none_or(|t| g.asked && t >= g.opened)
                    && g.observation
                        .is_none_or(|t| g.awaiting_observation() && t > g.opened)
                    && g.triggered_by.as_ref().is_none_or(|name| {
                        self.sources.iter().any(|s| {
                            s.origin == Origin::Reference
                                && s.title == *name
                                && relevant(&self.findings, &g.question, s)
                        })
                    })
            })
    }
}
