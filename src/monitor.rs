//! Confidence is a prediction about answer correctness, separate from preference reward.
//! A grade must refer to the last decision once. No grade means no calibration update.
use crate::cortex::Proposal;
use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Evidence {
    Exact,
    Cited,
    Translated,
    Agreement,
    Disagreement,
    Reviewed,
    Unchecked,
    Insufficient,
    Fallback,
    /// The action is committed but no speech has been produced yet.
    Deferred,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Audit {
    pub route: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<crate::choice::Selection>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finding: Option<Box<crate::research::Finding>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub translation: Option<crate::planning::Problem>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub likelihood: Option<crate::confidence::ReplyLikelihood>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fact_review: Option<crate::confidence::review::Review>,
    /// A second judgment about the question itself, never an answer grade.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ambiguity: Option<crate::research::intent::Estimate>,
    pub evidence: Evidence,
    pub calls: u8,
    pub checks: Vec<String>,
    pub confidence: Option<f64>,
    pub observations: u64,
}
impl Audit {
    pub fn new(route: &str, evidence: Evidence, calls: u8) -> Self {
        Self {
            route: route.to_owned(),
            selection: None,
            finding: None,
            translation: None,
            likelihood: None,
            fact_review: None,
            ambiguity: None,
            evidence,
            calls,
            checks: vec![],
            confidence: None,
            observations: 0,
        }
    }
    pub fn checked(mut self, detail: impl Into<String>) -> Self {
        self.checks.push(detail.into());
        self
    }
    pub fn key(&self) -> String {
        format!("{}:{:?}", self.route, self.evidence)
    }
    pub(crate) fn conflict(&self) -> bool {
        matches!(
            self.evidence,
            Evidence::Disagreement | Evidence::Insufficient
        )
    }
}
pub struct Answer {
    pub proposal: Proposal,
    pub audit: Audit,
}
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct Reliability {
    pub graded: u64,
    pub correct: u64,
    pub squared_error: f64,
}
impl Reliability {
    /// Posterior predictive mean, Laplace smoothing. Omitted from UI until there are examples.
    pub fn estimate(&self) -> f64 {
        (self.correct as f64 + 1.) / (self.graded as f64 + 2.)
    }
    pub fn brier(&self) -> Option<f64> {
        (self.graded > 0).then(|| self.squared_error / self.graded as f64)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Review {
    pub question_minute: u64,
    pub minute: u64,
    pub changed: bool,
    pub answer: String,
}
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Monitor {
    pub history: BTreeMap<String, Reliability>,
    pub pending: Option<Audit>,
    pub recent_error: f64,
    pub unresolved: bool,
    pub last_grade: Option<bool>,
    pub answered_at: Option<u64>,
    pub review: Option<Review>,
}
impl Monitor {
    pub fn record(&mut self, mut audit: Audit) -> Audit {
        if audit.evidence == Evidence::Deferred {
            self.pending = None;
            self.review = None;
            self.last_grade = None;
            return audit;
        }
        if let Some(r) = self.history.get(&audit.key()) {
            audit.confidence = Some(r.estimate());
            audit.observations = r.graded;
        }
        self.unresolved = audit.conflict();
        self.review = None;
        self.last_grade = None;
        self.pending = (!matches!(audit.evidence, Evidence::Fallback)).then(|| audit.clone());
        audit
    }
    pub(crate) fn record_review(
        &mut self,
        mut audit: Audit,
        question_minute: u64,
        minute: u64,
        previous: &str,
        answer: &str,
    ) -> Audit {
        let deferred = audit.evidence == Evidence::Deferred;
        let changed = !deferred && answer != previous;
        let verified = audit.evidence == Evidence::Exact;
        let attempted = verified
            || audit.calls > 0
            || matches!(
                audit.route.as_str(),
                "rules" | "notes" | "research" | "personal" | "causal_text"
            );
        if !deferred {
            audit.checks.push(
                if !attempted {
                    "No independent check available."
                } else if changed {
                    "Fresh answer differs. A change alone does not establish correctness."
                } else {
                    "A fresh check reached the same answer."
                }
                .into(),
            );
        }
        if attempted {
            audit = self.record(audit);
        } else {
            self.pending = None;
            if !deferred {
                audit.route = "recheck".into();
                audit.evidence = Evidence::Insufficient;
            }
        }
        self.unresolved = !verified;
        self.review = Some(Review {
            question_minute,
            minute,
            changed,
            answer: answer.to_owned(),
        });
        audit
    }
    pub fn grade(&mut self, correct: bool) -> Result<()> {
        let pending = self
            .pending
            .as_ref()
            .context("no answer awaiting a grade")?;
        let key = pending.key();
        ensure!(
            self.history.len() < 64 || self.history.contains_key(&key),
            "grade history full"
        );
        let r = self.history.entry(key).or_default();
        let forecast = r.estimate();
        r.squared_error += (forecast - f64::from(correct)).powi(2);
        r.graded += 1;
        r.correct += u64::from(correct);
        self.recent_error = 0.65 * self.recent_error + 0.35 * f64::from(!correct);
        self.unresolved = !correct;
        self.last_grade = Some(correct);
        self.pending = None;
        Ok(())
    }
}

impl crate::Brain {
    // The original question must still be in working memory. Never feed its
    // previous answer to the blind pass. At most one retry for that question.
    pub(crate) fn to_review(&self) -> Option<&crate::Episode> {
        if !self.needs_check() || self.monitor.review.is_some() {
            return None;
        }
        // An unresolved lookup already read the available sources. Its
        // agenda will wake up on new evidence. Blind repetition here would
        // also replace the grade target with the same unsupported answer.
        if self
            .monitor
            .pending
            .as_ref()
            .is_some_and(|a| a.finding.is_some())
            || self
                .self_model
                .latest
                .as_ref()
                .is_some_and(|a| a.graded.is_none() && self.notebook.later_finding(a).is_some())
        {
            return None;
        }
        let e = self.memory.working.last()?;
        (self.monitor.answered_at == Some(e.minute)
            && self.body.minute.saturating_sub(e.minute) < 60
            && !e.reply.is_empty())
        .then_some(e)
    }
}
