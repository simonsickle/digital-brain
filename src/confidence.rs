//! Subjective confidence in a particular candidate. Keep this separate from
//! the measured accuracy of the method, the answer itself and reward.
mod adjustment;
pub use adjustment::{Adjustment, Estimate, Models};
mod likelihood;
pub mod record;
pub mod review;
use crate::{
    Audit, Evidence,
    research::{Finding, Verdict},
    self_model::{Domain, Forecast},
};
pub use likelihood::ReplyLikelihood;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfidenceLevel {
    Unknown,
    Partial,
    Doubtful,
    Tentative,
    Likely,
    Strong,
    Conflicted,
    Checked,
    Accepted,
    Rejected,
}

impl ConfidenceLevel {
    fn for_score(p: f64) -> Self {
        match p {
            ..0.30 => Self::Doubtful,
            ..0.65 => Self::Tentative,
            ..0.85 => Self::Likely,
            _ => Self::Strong,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Basis {
    NoAnswer,
    Lead,
    Conflict,
    Inference,
    TokenModel,
    Appearance,
    Agreement,
    Review,
    Interpretation,
    Passage,
    Archive,
    Statement,
    Ambiguity,
    Mismatch,
    Observation,
    TwoPassages,
    Record,
    Verification,
    Grade,
}

/// The scale is a control signal. A missing score means there is no single
/// candidate to rate. A lead can be interesting without licensing an answer.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Confidence {
    pub level: ConfidenceLevel,
    pub score: Option<f64>,
    pub curiosity: f64,
    pub basis: Basis,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<Estimate>,
}

impl Confidence {
    fn new(level: ConfidenceLevel, score: Option<f64>, curiosity: f64, basis: Basis) -> Self {
        Self {
            level,
            score,
            curiosity,
            basis,
            model: None,
        }
    }
    pub(crate) fn candidate(score: f64, basis: Basis) -> Self {
        let level = ConfidenceLevel::for_score(score);
        // Normalized Bernoulli variance. A plausible, unresolved candidate
        // offers more scope for a useful check than an almost settled one.
        Self::new(level, Some(score), 4. * score * (1. - score), basis)
    }
    pub(crate) fn unknown() -> Self {
        Self::new(ConfidenceLevel::Unknown, None, 0.14, Basis::NoAnswer)
    }
    fn conflicted() -> Self {
        Self::new(ConfidenceLevel::Conflicted, None, 0.94, Basis::Conflict)
    }
    pub fn finding(f: &Finding) -> Self {
        match f.verdict {
            Verdict::Missing => Self::unknown(),
            Verdict::Conflict => Self::conflicted(),
            Verdict::Ambiguous => Self::new(ConfidenceLevel::Partial, None, 0.95, Basis::Ambiguity),
            Verdict::Mismatch => Self::new(ConfidenceLevel::Partial, None, 0.90, Basis::Mismatch),
            Verdict::Tentative => f
                .citations
                .first()
                .and_then(|c| c.exact)
                .map_or_else(Self::unknown, |p| Self::candidate(p, Basis::Archive)),
            Verdict::Related => {
                // Related passages can justify a follow-up, never a guess
                // about which words the reader declined to extract.
                let lead = f
                    .citations
                    .iter()
                    .filter(|c| !c.indirect && !c.truncated)
                    .map(|c| c.answerable)
                    .fold(0., f64::max);
                Self::new(
                    ConfidenceLevel::Partial,
                    None,
                    if f.chain.as_ref().is_some_and(|c| c.follow_up.is_some()) {
                        0.92
                    } else {
                        0.42 + 0.38 * lead
                    },
                    Basis::Lead,
                )
            }
            Verdict::Supported => {
                if f.collection.is_some()
                    && f.citations.first().is_some_and(|c| {
                        matches!(
                            c.origin,
                            crate::research::Origin::Library | crate::research::Origin::Dbpedia
                        ) && c.answer.is_some()
                            && c.margin.is_none()
                            && c.exact.is_none()
                    })
                {
                    // Use the ordinary prior for a cited record. The reader
                    // did not produce this text, so its curve does not apply.
                    return Self::candidate(0.84, Basis::Statement);
                }
                let estimate = f.citations.first().and_then(|c| c.exact).unwrap_or(0.8);
                if let Some(other) = f
                    .chain
                    .as_ref()
                    .and_then(|c| c.name_citation)
                    .and_then(|i| f.citations.get(i))
                    .and_then(|c| c.exact)
                {
                    // Charge both estimated reading errors without assuming
                    // that two spans extracted by the same model are independent.
                    return Self::candidate((estimate + other - 1.).max(0.), Basis::TwoPassages);
                }
                let basis = match f.citations.first().map(|c| c.origin) {
                    Some(crate::research::Origin::Dbpedia) => Basis::Archive,
                    Some(crate::research::Origin::Observation | crate::research::Origin::Gist) => {
                        Basis::Observation
                    }
                    _ => Basis::Passage,
                };
                Self::candidate(estimate, basis)
            }
        }
    }
    pub(crate) fn assess(
        forecast: &Forecast,
        a: &Audit,
        reply: &str,
        models: &Models,
    ) -> Option<Self> {
        if a.evidence == Evidence::Deferred {
            return None;
        }
        if let Some(f) = &a.finding {
            return Some(Self::finding(f));
        }
        if matches!(forecast.domain, Domain::Conversation | Domain::Creative) {
            return None;
        }
        let (prior, basis) = match a.evidence {
            Evidence::Exact => {
                return Some(Self::new(
                    ConfidenceLevel::Checked,
                    Some(1.),
                    0.,
                    Basis::Verification,
                ));
            }
            Evidence::Disagreement => return Some(Self::conflicted()),
            Evidence::Insufficient | Evidence::Fallback => return Some(Self::unknown()),
            Evidence::Deferred => return None,
            Evidence::Cited => (0.84, Basis::Record),
            Evidence::Translated => (0.68, Basis::Interpretation),
            Evidence::Agreement => (0.68, Basis::Agreement),
            Evidence::Reviewed => (0.60, Basis::Review),
            Evidence::Unchecked => (0.50, Basis::Inference),
        };
        let (hedge, abstained) = phrasing(reply);
        if a.route == "template" || abstained {
            return Some(Self::unknown());
        }
        if forecast.domain == Domain::Knowledge
            && !forecast.review
            && let Some((score, details)) = models.assess(a)
        {
            let mut prediction = Self::candidate(score, Basis::TokenModel);
            prediction.model = Some(details);
            return Some(prediction);
        }
        // Use one history at a time. Most prior labels appear in both.
        // A few grades can move the estimate, without immediately eclipsing
        // the evidence available for this answer.
        let (n, mean) = match a.confidence {
            Some(p) => (a.observations, p),
            None => (forecast.examples, forecast.probability),
        };
        let weight = n as f64 / (n as f64 + 4.);
        let mut score = prior + weight * (mean - prior);
        if hedge {
            score = score.min(0.6);
        }
        Some(Self::candidate(score, basis))
    }

    pub(crate) fn graded(self, correct: bool) -> Self {
        if correct {
            // A good abstention is still an abstention.
            Self::new(
                ConfidenceLevel::Accepted,
                self.score.map(|_| 1.),
                0.,
                Basis::Grade,
            )
        } else {
            let surprise = self.score.unwrap_or_default();
            Self::new(
                ConfidenceLevel::Rejected,
                self.score.map(|_| 0.),
                0.48 + 0.52 * surprise,
                Basis::Grade,
            )
        }
    }
    pub(crate) fn valid(self) -> bool {
        let bounded = |v: f64| (0.0..=1.0).contains(&v);
        self.score.is_none_or(bounded)
            && bounded(self.curiosity)
            && (self.basis == Basis::TokenModel) == self.model.is_some()
            && self.model.is_none_or(|d| {
                bounded(d.unadjusted)
                    && d.prior_grades < u64::MAX / 2
                    && self.score.is_some_and(|p| {
                        ConfidenceLevel::for_score(p) == self.level
                            && (self.curiosity - 4. * p * (1. - p)).abs() < 1e-8
                    })
            })
            && match self.level {
                ConfidenceLevel::Unknown
                | ConfidenceLevel::Partial
                | ConfidenceLevel::Conflicted => self.score.is_none(),
                ConfidenceLevel::Checked => self.score == Some(1.),
                ConfidenceLevel::Accepted => self.score.is_none_or(|p| p == 1.),
                ConfidenceLevel::Rejected => self.score.is_none_or(|p| p == 0.),
                level => self
                    .score
                    .is_some_and(|p| ConfidenceLevel::for_score(p) == level),
            }
    }
    pub(crate) fn valid_issued(self) -> bool {
        self.valid()
            && !matches!(
                self.level,
                ConfidenceLevel::Accepted | ConfidenceLevel::Rejected
            )
            && self.basis != Basis::Grade
    }
    pub fn describe(self) -> String {
        let why = match self.basis {
            Basis::NoAnswer => "I have no answer to assess.",
            Basis::Lead => "I have a lead, but no supported answer yet.",
            Basis::Conflict => "The available answers disagree.",
            Basis::Ambiguity => {
                "Several subjects share a name. Choosing one would help me check the answer."
            }
            Basis::Mismatch => {
                "I withdrew my candidate after checking what kind of place it was. I still need an answer to the original question."
            }
            Basis::Archive => {
                "I estimated the chance of matching a reference answer after searching and reading up to five historical abstracts. The archive may be incomplete or out of date."
            }
            Basis::Statement => {
                "The source states the relation directly. I used my starting confidence for a cited record. The claim still needs an independent check."
            }
            Basis::Inference => "I have a candidate answer without independent evidence.",
            Basis::Appearance => {
                "I compared visual features with examples you labeled. The estimate depends on how well those examples cover this view."
            }
            Basis::TokenModel => {
                "I estimated my chance of matching a factual answer from how predictable my words were on similar questions. I still need a source to verify it."
            }
            Basis::Agreement => "The answers agreed. They could share a mistake.",
            Basis::Review => "I reviewed the answer without an independent check.",
            Basis::Interpretation => "The result depends on how I interpreted the question.",
            Basis::TwoPassages => {
                "I need both readings to hold. My estimate allows for an error in either passage."
            }
            Basis::Passage => {
                "My estimate concerns reading the passage. The source itself could be wrong."
            }
            Basis::Observation => {
                "I found a statement in memory. This score estimates how well I read it. The statement may still be wrong."
            }
            Basis::Record => "I found a record that supports this answer.",
            Basis::Verification => "I checked the result under the stated assumptions.",
            Basis::Grade if self.level == ConfidenceLevel::Accepted => "You accepted the response.",
            Basis::Grade => "You rejected the response. I need to revisit it.",
        };
        let score = match self.score {
            Some(p) => format!(" · subjective confidence {}", percentage(p)),
            None => String::new(),
        };
        let grades=self.model.filter(|d|d.prior_grades>0).map_or_else(String::new,|d|
            format!(" I adjusted the initial {} using {} previous graded responses from this model.",percentage(d.unadjusted),d.prior_grades));
        format!(
            "{:?}{score} · curiosity {:.0}%. {why}{grades}",
            self.level,
            100. * self.curiosity
        )
    }
}

pub(crate) fn percentage(p: f64) -> String {
    if p > 0. && p < 0.01 {
        "<1%".into()
    } else if p > 0.99 && p < 1. {
        ">99%".into()
    } else {
        format!("{:.0}%", 100. * p)
    }
}

fn phrasing(reply: &str) -> (bool, bool) {
    let s = reply.trim().to_lowercase().replace('’', "'");
    let hedge = [
        "i think ",
        "my guess is ",
        "maybe ",
        "perhaps ",
        "it might be ",
    ]
    .iter()
    .any(|v| s.starts_with(v) || s.contains(&format!("but {v}")));
    (hedge, !hedge && no_candidate(&s))
}

fn no_candidate(s: &str) -> bool {
    s.is_empty()
        || [
            "i don't know",
            "i do not know",
            "i'm not sure",
            "i am not sure",
            "i need a model",
            "i need more information",
            "i have no record",
            "i can't determine",
            "i cannot determine",
            "i have no idea",
            "unknown",
        ]
        .iter()
        .any(|v| s.starts_with(v))
}
