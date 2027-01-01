//! A compact account of this agent's observed competence and decisions.
//! Forecasts are sealed before an answer. Only a grade is a label.
use crate::{Action, Audit, Brain, Confidence, Decision, Evidence, Reliability, Stage, clip};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Domain {
    Arithmetic,
    Quantitative,
    Reasoning,
    Selection,
    Recall,
    Text,
    Creative,
    Knowledge,
    Vision,
    Conversation,
}

impl Domain {
    pub fn label(self) -> &'static str {
        match self {
            Self::Arithmetic => "arithmetic",
            Self::Quantitative => "quantitative",
            Self::Reasoning => "reasoning",
            Self::Selection => "multiple choice",
            Self::Recall => "memory",
            Self::Text => "literal text",
            Self::Creative => "creative",
            Self::Knowledge => "factual",
            Self::Vision => "visual",
            Self::Conversation => "conversational",
        }
    }
    pub fn of(question: &str) -> Self {
        use Domain::*;
        let lower = question.trim().to_lowercase();
        let words = lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .collect::<Vec<_>>();
        let has = |keys: &[&str]| words.iter().any(|w| keys.contains(w));
        let nums = words
            .iter()
            .filter(|w| w.bytes().any(|c| c.is_ascii_digit()))
            .count();
        if crate::choice::recognized(question) {
            Selection
        } else if crate::operations::literal_task(question) {
            Text
        } else if lower.starts_with("causal:") || crate::operations::reasoning_task(question) {
            Reasoning
        } else if has(&[
            "poem", "compose", "invent", "imagine", "create", "draw", "write",
        ]) {
            Creative
        } else if has(&["remember", "recall"])
            || lower.contains(" my ")
            || lower.contains("i told you")
        {
            Recall
        } else if lower.starts_with("plan puzzle:")
            || lower.starts_with("notes:")
            || lower.starts_with("rules:")
            || lower.starts_with("racers:")
            || has(&[
                "prove", "imply", "entail", "deduce", "route", "believes", "before", "after",
            ]) && nums == 0
        {
            Reasoning
        } else if nums > 0
            && (lower.contains(['+', '*', '/', '=', '×', '÷', '^'])
                || nums >= 2 && lower.contains('-')
                || has(&["solve", "calculate", "compute"]))
        {
            Arithmetic
        } else if nums >= 2 || has(&["percent", "ratio", "average", "probability"]) {
            Quantitative
        } else if lower.ends_with('?')
            || words.first().is_some_and(|w| {
                matches!(
                    *w,
                    "what"
                        | "where"
                        | "when"
                        | "who"
                        | "why"
                        | "how"
                        | "which"
                        | "explain"
                        | "describe"
                        | "define"
                        | "find"
                )
            })
        {
            Knowledge
        } else {
            Conversation
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Forecast {
    pub domain: Domain,
    pub correct: u64,
    pub examples: u64,
    /// Beta(1, 1) posterior predictive mean, not a claim to know this fact.
    pub probability: f64,
    pub brier: Option<f64>,
    pub review: bool,
}
impl Forecast {
    pub fn weak(&self) -> bool {
        self.examples >= 2 && self.probability < 0.45
    }
    pub fn describe(&self) -> String {
        if self.examples == 0 {
            format!(
                "I have no prior grades for {} {}.",
                self.domain.label(),
                if self.review { "reviews" } else { "answers" }
            )
        } else {
            format!(
                "For {} {} my record before this question was {} correct out of {}. My smoothed estimate was {:.0}%.",
                self.domain.label(),
                if self.review { "reviews" } else { "answers" },
                self.correct,
                self.examples,
                self.probability * 100.
            )
        }
    }
}

/// This is evidence about a particular response. The response itself stays
/// in working memory, separate from remembered observations.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Attempt {
    pub minute: u64,
    pub question: String,
    pub forecast: Forecast,
    pub method: String,
    pub evidence: Evidence,
    pub post_answer: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub likelihood: Option<crate::confidence::ReplyLikelihood>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fact_review: Option<crate::confidence::review::Review>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ambiguity: Option<crate::research::intent::Estimate>,
    /// Frozen before any feedback. The issued answer stays in working memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assessment: Option<Confidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<crate::choice::Selection>,
    pub graded: Option<bool>,
}

impl Attempt {
    pub fn current(&self) -> Option<Confidence> {
        self.assessment
            .map(|j| self.graded.map_or(j, |ok| j.graded(ok)))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Choice {
    pub minute: u64,
    pub autonomous: bool,
    pub gate: String,
    pub selected: Action,
    pub preferred: Action,
    pub score: Option<f64>,
    pub alternative: Option<(Action, f64)>,
    pub link_bias: f64,
    pub without_links: Action,
    pub outcome: Option<String>,
}
impl Choice {
    pub(crate) fn capture(
        minute: u64,
        autonomous: bool,
        selected: Action,
        d: &Decision,
        outcome: Option<String>,
    ) -> Self {
        let biases = d.links.as_ref().map(crate::repl::Trace::biases);
        let bias = |a: Action| biases.map_or(0., |b| b[a as usize]);
        let mut base = None;
        for &(a, value) in &d.scores {
            let v = value - bias(a);
            if base.is_none_or(|(_, best)| v > best) {
                base = Some((a, v))
            }
        }
        Self {
            minute,
            autonomous,
            selected,
            gate: d.gate.clone(),
            preferred: d.preferred,
            score: d.scores.first().map(|s| s.1),
            alternative: d.scores.get(1).copied(),
            link_bias: bias(selected),
            without_links: base.map_or(d.preferred, |s| s.0),
            outcome: outcome.map(|s| clip(&s, 160)),
        }
    }
    pub fn describe(&self) -> String {
        let mut description = if let (Some(a), Some((other, b))) = (self.score, self.alternative) {
            format!(
                "I chose {:?}. My policy ranked {:?} first ({a:.3}) and {other:?} second ({b:.3}).",
                self.selected, self.preferred
            )
        } else {
            format!("The {} gate required {:?}.", self.gate, self.selected)
        };
        if self.preferred != self.without_links {
            description.push_str(&format!(
                " Removing the circuit contributions from those scores puts {:?} first.",
                self.without_links
            ));
        }
        if let Some(v) = &self.outcome {
            description.push_str(&format!(" Recorded outcome — {v}."))
        }
        description
    }
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SelfModel {
    pub initial: BTreeMap<Domain, Reliability>,
    pub revisions: BTreeMap<Domain, Reliability>,
    pub calibration: crate::confidence::record::Calibration,
    pub models: crate::confidence::Models,
    pub latest: Option<Attempt>,
    pub recent: Vec<Attempt>,
    pub choice: Option<Choice>,
}

impl SelfModel {
    pub fn forecast(&self, text: &str, review: bool) -> Forecast {
        self.in_domain(Domain::of(text), review)
    }
    pub(crate) fn in_domain(&self, domain: Domain, review: bool) -> Forecast {
        let by_type = if review {
            &self.revisions
        } else {
            &self.initial
        };
        let r = by_type.get(&domain).cloned().unwrap_or_default();
        Forecast {
            domain,
            examples: r.graded,
            correct: r.correct,
            probability: r.estimate(),
            brier: r.brier(),
            review,
        }
    }
    pub(crate) fn begin(
        &mut self,
        minute: u64,
        text: &str,
        forecast: Forecast,
        audit: &Audit,
        reply: &str,
    ) {
        self.latest = Some(Attempt {
            minute,
            question: clip(text, 512),
            assessment: Confidence::assess(&forecast, audit, reply, &self.models),
            forecast,
            method: clip(&audit.route, 80),
            evidence: audit.evidence,
            post_answer: audit.confidence,
            likelihood: audit.likelihood,
            fact_review: audit.fact_review,
            ambiguity: audit.ambiguity,
            selection: audit.selection.clone(),
            graded: None,
        });
    }
    pub(crate) fn delivered(&mut self, audit: &Audit, reply: &str) {
        if let Some(a) = &mut self.latest
            && a.evidence == Evidence::Deferred
        {
            a.method = clip(&audit.route, 80);
            a.evidence = audit.evidence;
            a.post_answer = audit.confidence;
            a.likelihood = audit.likelihood;
            a.fact_review = audit.fact_review;
            a.ambiguity = audit.ambiguity;
            a.assessment = Confidence::assess(&a.forecast, audit, reply, &self.models);
            a.selection = audit.selection.clone();
        }
    }
    pub(crate) fn grade(&mut self, correct: bool) {
        let Some(a) = self.latest.as_mut() else {
            return;
        };
        if a.graded.is_some() || a.evidence == Evidence::Deferred {
            return;
        }
        a.graded = Some(correct);
        if let Some(j) = a.assessment {
            self.calibration.grade(a.forecast.domain, j, correct);
            self.models.grade(a, j, correct);
        }
        let by_type = if a.forecast.review {
            &mut self.revisions
        } else {
            &mut self.initial
        };
        let entry = by_type.entry(a.forecast.domain).or_default();
        entry.squared_error += (a.forecast.probability - f64::from(correct)).powi(2);
        entry.graded += 1;
        entry.correct += u64::from(correct);
        if self.recent.len() >= 12 {
            self.recent.remove(0);
        }
        self.recent.push(a.clone());
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(self.calibration.valid(), "invalid confidence history");
        ensure!(self.models.valid(), "invalid model calibration");
        ensure!(self.recent.len() <= 12, "too many recent grades");
        for r in self.initial.values().chain(self.revisions.values()) {
            ensure!(
                r.graded < u64::MAX / 2
                    && r.correct <= r.graded
                    && (0.0..=r.graded as f64).contains(&r.squared_error),
                "invalid skill history"
            );
        }
        for a in self.recent.iter().chain(self.latest.iter()) {
            ensure!(
                a.question.chars().count() <= 512
                    && a.method.chars().count() <= 80
                    && a.ambiguity.is_none_or(|p| p.valid(&a.question))
                    && a.selection.as_ref().is_none_or(|s| s.valid())
                    && a.assessment.is_none_or(Confidence::valid_issued)
                    && a.fact_review.is_none_or(|r| r.matches_attempt(a))
                    && a.assessment
                        .and_then(|j| j.model)
                        .is_none_or(|_| a.likelihood.is_some()
                            && matches!(a.method.as_str(), "fast" | "quiz")
                            && a.evidence == Evidence::Unchecked
                            && a.forecast.domain == Domain::Knowledge
                            && !a.forecast.review)
                    && a.likelihood
                        .is_none_or(crate::confidence::ReplyLikelihood::valid)
                    && a.forecast.correct <= a.forecast.examples
                    && (0.0..=1.0).contains(&a.forecast.probability)
                    && a.post_answer.is_none_or(|v| (0.0..=1.0).contains(&v)),
                "invalid attempt"
            );
        }
        if let Some(c) = &self.choice {
            ensure!(
                c.gate.len() <= 40 && c.outcome.as_ref().is_none_or(|v| v.chars().count() <= 160),
                "invalid action summary"
            );
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Aspect {
    #[default]
    Overview,
    Choice,
    Confidence,
    Calibration,
    Learning,
    Gaps,
    Intent,
    Curiosity,
    Feelings,
}
impl Aspect {
    pub fn detect(text: &str) -> Option<Self> {
        let raw = text
            .trim()
            .trim_end_matches(['?', '.', '!'])
            .to_ascii_lowercase();
        let raw = raw
            .strip_prefix("hello, ")
            .or_else(|| raw.strip_prefix("hi, "))
            .unwrap_or(&raw);
        Some(match raw {
            "why did you feel that way"
            | "why do you feel that way"
            | "why do you feel like that"
            | "what made you feel that way"
            | "what affected your mood"
            | "what changed your mood" => Self::Feelings,
            "what are you curious about"
            | "what are you curious about today"
            | "what do you want to learn"
            | "what do you want to know" => Self::Curiosity,
            "how did you decide"
            | "why did you do that"
            | "why did you choose that"
            | "why did you make that decision" => Self::Choice,
            "how confident are you"
            | "what is your confidence level"
            | "how certain are you"
            | "are you confident in that"
            | "are you sure"
            | "how sure are you"
            | "do you trust your last answer" => Self::Confidence,
            "how well calibrated are you"
            | "how accurate is your confidence"
            | "how often are you right"
            | "how often are you wrong"
            | "are you overconfident"
            | "are you underconfident"
            | "do you overestimate yourself"
            | "do you underestimate yourself"
            | "does your confidence match your accuracy" => Self::Calibration,
            "what have you learned"
            | "what did you learn"
            | "what have you learned about yourself"
            | "what mistakes have you made" => Self::Learning,
            "what do you need to find out"
            | "what are you unsure about"
            | "what would change your mind"
            | "what don't you know"
            | "what are your blind spots" => Self::Gaps,
            "what will you do next" | "what do you want" | "what are you trying to do" => {
                Self::Intent
            }
            "who are you"
            | "what do you know about yourself"
            | "tell me about yourself"
            | "are you self aware"
            | "are you self-aware"
            | "what are you aware of about yourself" => Self::Overview,
            _ => return None,
        })
    }
}

/// A report reads only accessible state. It does not consume a turn,
/// compete for credit, repeat model text, or inspect a hidden world.
#[derive(Clone, Debug, Serialize)]
pub struct SelfReport {
    pub available: bool,
    pub description: String,
    pub choice: Option<Choice>,
    pub attempt: Option<Attempt>,
    pub assessment: Option<Confidence>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration: Option<crate::confidence::record::Summary>,
    pub next: Option<Action>,
    pub body_prediction: Option<crate::PredictionError>,
    pub skill: Option<Forecast>,
    pub gaps: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub explanation: Option<crate::FeelingReport>,
}

impl Brain {
    /// A later research result can qualify an answer without rewriting its
    /// original assessment or taking ownership of the user's next grade.
    fn later_finding(&self) -> Option<&crate::research::Finding> {
        let a = self.self_model.latest.as_ref()?;
        if a.graded == Some(true) || a.evidence == Evidence::Deferred {
            return None;
        }
        self.notebook.later_finding(a).filter(|f| {
            // Rejecting the initial guess settles that particular candidate.
            // Only a supported alternative can supersede the rejection.
            a.graded.is_none() || f.verdict == crate::research::Verdict::Supported
        })
    }
    pub fn needs_check(&self) -> bool {
        self.later_finding().map_or(self.monitor.unresolved, |f| {
            f.verdict != crate::research::Verdict::Supported
        })
    }
    pub fn assessment(&self) -> Option<Confidence> {
        if let Some(f) = self.later_finding() {
            return Some(Confidence::finding(f));
        }
        self.self_model.latest.as_ref()?.current()
    }
    /// Related details that were accessible on this particular blank.
    /// A new attempt, an answer, dismissal or a grade retires this report.
    pub fn familiarity(&self) -> Option<crate::research::Familiarity> {
        let a = self.self_model.latest.as_ref()?;
        if a.graded.is_some()
            || !matches!(
                self.assessment()?.basis,
                crate::confidence::Basis::NoAnswer | crate::confidence::Basis::Lead
            )
        {
            return None;
        }
        self.notebook
            .gaps()
            .iter()
            .find(|g| g.opened == a.minute && g.question.eq_ignore_ascii_case(a.question.trim()))?
            .familiarity
    }
    /// Additional interest in clarifying the last question. The original
    /// answer, its assessment and the grade target stay untouched.
    pub fn clarification_interest(&self) -> Option<f64> {
        let a = self.self_model.latest.as_ref()?;
        let g = self
            .notebook
            .gaps()
            .iter()
            .find(|g| g.question.eq_ignore_ascii_case(a.question.trim()))?;
        let interest = g.interest();
        (g.needs_detail() && interest > self.assessment()?.curiosity).then_some(interest)
    }
    fn curiosity(&self) -> String {
        if let Some(view) = self.sight.current()
            && view.recognition.confidence.score.is_none_or(|p| p < 0.85)
        {
            return view.recognition.describe();
        }
        if let Some(goal) = self.notebook.goals().first() {
            return format!("I want to investigate “{}”", goal.question);
        }
        if let Some(g) = self.notebook.library_gap() {
            let evidence=self.notebook.search_history(&g.question).map(|h|format!(
                " I found support here for {} of {} similar questions I checked. A source can still be wrong.",
                h.supported,h.attempted)).unwrap_or_default();
            return format!(
                "I want to check “{}” in the local reference library. {}{evidence}",
                g.question,
                g.assessment.map_or_else(String::new, |a| a.describe())
            );
        }
        if let Some(g) = self.notebook.focus() {
            if let Some(f) = self.notebook.latest()
                && f.verdict == crate::research::Verdict::Ambiguous
                && g.question.eq_ignore_ascii_case(&f.question)
            {
                return f.summary();
            }
            if let Some(q) = self.notebook.follow_up(&g.question) {
                return format!("{} My next question is “{q}”", g.describe());
            }
            return g.describe();
        }
        if let Some(study) = self.science.learner() {
            return if study.contradicted() {
                "I want to find an explanation for the observation that none of my hypotheses predicted.".into()
            } else if study.pending().is_some() {
                "I want to see whether the pending experiment will change my prediction.".into()
            } else {
                format!(
                    "I want to compare the explanations for my study. So far I have {} measurements.",
                    study.completed()
                )
            };
        }
        if !self.goal.trim().is_empty() {
            return format!(
                "I want to find a next step toward my goal, “{}”.",
                self.goal
            );
        }
        let i = self.agency.choose();
        let place = ["garden", "noisy street", "library"][i];
        let count = self.agency.visits[i];
        if count == 0 {
            format!(
                "I’m curious about the {place}. I haven’t visited it yet. I want to see what I can learn there."
            )
        } else {
            format!(
                "I want to revisit the {place} and check my reward prediction. My estimate is {:+.2} after {count} visits.",
                self.agency.estimates[i]
            )
        }
    }
    pub fn self_report(&self, aspect: Aspect, question: Option<&str>) -> SelfReport {
        let stage = self.body.stage;
        let mut r = SelfReport {
            available: false,
            description: "Self-report is unavailable.".into(),
            choice: None,
            attempt: None,
            assessment: None,
            calibration: None,
            next: None,
            body_prediction: None,
            skill: None,
            gaps: Vec::new(),
            explanation: None,
        };
        if stage != Stage::Awake || !self.wiring.access.report {
            return r;
        }
        r.available = true;
        let m = &self.self_model;
        r.choice = m.choice.clone();
        r.attempt = m.latest.clone();
        r.assessment = self.assessment();
        let next = self.wiring.limbic.autonomous(self).preferred;
        r.next = Some(next);
        if self.wiring.access.forward_model {
            r.body_prediction = self.embodiment.last.clone()
        }
        if let Some(p) = &r.body_prediction
            && p.maximum > 0.12
            && self.body.minute.saturating_sub(p.minute) < 6
        {
            r.gaps.push(format!(
                "After {:?}, my estimate of {} missed by {:.0} percentage points.",
                p.action,
                p.largest,
                100. * p.maximum
            ));
        }
        let research_gap = self.notebook.gap();
        if self.needs_check()
            && let Some(a) = &m.latest
            && !research_gap
                .as_ref()
                .is_some_and(|g| g.contains(&a.question))
        {
            r.gaps.push(format!(
                "I still need to check my answer to “{}”",
                a.question
            ));
        }
        if let Some(gap) = research_gap {
            r.gaps.push(gap)
        }
        if let Some(item) = self.inquiry() {
            r.gaps.push(format!(
                "I need another observation to check the source of “{}”.",
                clip(&item.content, 100)
            ));
        }
        if let Some(study) = self.science.learner() {
            if study.contradicted() {
                r.gaps
                    .push("The study results contradict all of my candidate explanations.".into())
            } else if study.pending().is_some() {
                r.gaps
                    .push("I need the result of my pending experiment.".into())
            }
        }
        if let Some((domain, entry)) = m
            .initial
            .iter()
            .filter(|(_, v)| v.graded >= 2 && v.estimate() < 0.5)
            .min_by(|a, b| a.1.estimate().total_cmp(&b.1.estimate()))
        {
            r.gaps.push(format!("For {} questions I have {} correct in {} graded attempts. I should seek an independent check.",domain.label(),entry.correct,entry.graded));
        }
        let describe_confidence = || {
            let Some(a) = &m.latest else {
                return "I have no recorded answer to assess.".to_string();
            };
            let mut s = String::new();
            if let Some(j) = self.assessment() {
                s.push_str(&j.describe());
                s.push(' ');
            }
            if let Some(f) = self.familiarity() {
                s.push_str(&f.describe());
                s.push(' ');
            }
            if let Some(risk) = a.ambiguity {
                s.push_str(&risk.describe());
                s.push(' ');
                if let Some(level) = self.clarification_interest() {
                    s.push_str(&format!(
                        "Clarifying the question raises my interest to {}. ",
                        crate::confidence::percentage(level)
                    ));
                }
            }
            if self.later_finding().is_some() {
                s.push_str("This assessment comes from a later source check. ");
                if a.graded.is_none() {
                    s.push_str("The original response is still the one you can grade. ");
                }
            }
            if (self.later_finding().is_some() || a.graded.is_some())
                && let Some(p) = a.assessment.and_then(|j| j.score)
            {
                s.push_str(&format!(
                    "My original confidence was {}. ",
                    crate::confidence::percentage(p)
                ));
            }
            s.push_str(&a.forecast.describe());
            match a.evidence {
                Evidence::Deferred => {
                    s.push_str(" I have no completed response for this question.")
                }
                Evidence::Fallback => s.push_str(" I could not complete the requested inference."),
                _ => {
                    s.push_str(&format!(
                        " The response used {} with {:?} evidence.",
                        a.method, a.evidence
                    ));
                    if let Some(p) = a.post_answer {
                        s.push_str(&format!(
                            " Previous grades for that method suggested {:.0}% accuracy.",
                            100. * p
                        ));
                    } else {
                        s.push_str(
                            " I have no past grades for that method and evidence combination.",
                        );
                    }
                }
            }
            if let Some(selection) = &a.selection {
                s.push(' ');
                s.push_str(&selection.describe());
            }
            if let Some(review) = a.fact_review {
                s.push(' ');
                s.push_str(&review.explanation());
            }
            if let Some(ok) = a.graded {
                s.push_str(if ok {
                    " You marked it correct."
                } else {
                    " You marked the original response wrong."
                })
            }
            s
        };
        let describe_learning = || {
            let mut s = vec![];
            if let Some(d) = self.notebook.discovery() {
                s.push(d.describe());
            }
            for (d, h) in &m.initial {
                s.push(format!(
                    "{d:?} — {} of {} graded first answers correct.",
                    h.correct, h.graded
                ))
            }
            if let Some(a) = m.recent.iter().rev().find(|a| a.graded == Some(false)) {
                s.push(format!(
                    "My most recent recorded error concerned “{}” using {}.",
                    a.question, a.method
                ));
            }
            if let Some(a) = m
                .recent
                .iter()
                .rev()
                .find(|a| a.forecast.review && a.graded == Some(true))
            {
                s.push(format!(
                    "You accepted a revised answer about “{}”.",
                    a.question
                ));
            }
            if self.circuit.updates() > 0 {
                s.push(format!(
                    "Feedback has changed my circuit {} times.",
                    self.circuit.updates()
                ))
            }
            if self.agency.adapter.updates > 0 {
                s.push(format!(
                    "My action adapter has {} updates.",
                    self.agency.adapter.updates
                ))
            }
            if s.is_empty() {
                "I have no graded examples or circuit updates to report yet.".to_owned()
            } else {
                s.join(" ")
            }
        };
        let purpose = if self.goal.trim().is_empty() {
            "I have no assigned goal.".to_owned()
        } else {
            format!("My current goal is “{}”.", self.goal)
        };
        let action = format!(
            "With my present signals my next autonomous preference is {next:?}. New observations can change that."
        );
        r.description = if let Some(q) = question {
            let skill = m.forecast(q, false);
            let mut text = if skill.examples > 0 {
                format!(
                    "For {} questions I have {} correct out of {}. I estimate {:.0}% accuracy before attempting this one.",
                    skill.domain.label(),
                    skill.correct,
                    skill.examples,
                    skill.probability * 100.
                )
            } else {
                format!(
                    "I have no prior grades for {} questions. I would be guessing at my accuracy.",
                    skill.domain.label()
                )
            };
            if skill.weak() {
                text.push_str(" I should allow an independent check.")
            }
            r.skill = Some(skill);
            text
        } else {
            match aspect {
                Aspect::Feelings => {
                    r.explanation = self
                        .appraisal
                        .as_ref()
                        .map(|trace| trace.explain(self.body.minute, &self.experience));
                    r.explanation.as_ref().map_or_else(
                        || "I have no recorded appraisal to explain yet.".into(),
                        crate::FeelingReport::describe,
                    )
                }
                Aspect::Curiosity => self.curiosity(),
                Aspect::Confidence => describe_confidence(),
                Aspect::Calibration => {
                    let summary = m.calibration.summary(None);
                    let description = summary.describe();
                    r.calibration = Some(summary);
                    description
                }
                Aspect::Learning => describe_learning(),
                Aspect::Choice => r.choice.as_ref().map_or_else(
                    || "I have no recorded decision yet.".to_string(),
                    |c| c.describe(),
                ),
                Aspect::Intent => format!("{purpose} {action}"),
                Aspect::Gaps => {
                    let mut text = if r.gaps.is_empty() {
                        "I have no active discrepancy to report.".into()
                    } else {
                        r.gaps.join(" ")
                    };
                    text.push_str(" A new observation, a verified derivation, or a correctness grade can change my assessment.");
                    text
                }
                Aspect::Overview => {
                    let tone = self.experience.tone();
                    let mut s = format!(
                        "I am a simulated agent. I track my own actions, feelings and errors. My current tone is {tone}. {purpose} {action}"
                    );
                    if let Some(c) = &r.choice {
                        s.push(' ');
                        s.push_str(&c.describe())
                    }
                    if let Some(g) = r.gaps.first() {
                        s.push(' ');
                        s.push_str(g)
                    }
                    s
                }
            }
        };
        r
    }
}
