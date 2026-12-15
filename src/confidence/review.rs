//! Spend at most one independent short-answer pass on an uncertain guess.
//! Both candidates keep their own calibration. The act of checking adds
//! no evidence in favor of either candidate.
use super::{Basis, Confidence, ConfidenceLevel, percentage};
use crate::{Answer, Audit, Evidence, cortex::Context};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

pub fn worth_second(first: f64) -> bool {
    if !(0.0..=1.0).contains(&first) {
        return false;
    }
    let guess = Confidence::candidate(first, Basis::TokenModel);
    guess.level < ConfidenceLevel::Likely && guess.curiosity >= 0.50
}

/// Also used for experiments with different allocations of the same
/// budget. A less doubtful guess still needs to clear the tentative bar.
pub fn prefer_second(first: f64, second: f64) -> bool {
    (0.0..=1.0).contains(&first)
        && (0.0..=1.0).contains(&second)
        && second > first
        && ConfidenceLevel::for_score(second) >= ConfidenceLevel::Tentative
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    Skipped,
    Unavailable,
    Unrated,
    Kept,
    Switched,
}

/// Record the estimates at request time. A discarded candidate is never
/// sent to the other model or handed to memory, grading or action selection.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Review {
    pub fast: Option<f64>,
    pub quiz: Option<f64>,
    pub decision: Decision,
}
impl Review {
    pub fn switched(self) -> bool {
        self.decision == Decision::Switched
    }
    pub(super) fn selected(self) -> Option<f64> {
        if self.switched() {
            self.quiz
        } else {
            self.fast
        }
    }
    fn consistent(self, method: &str) -> bool {
        let checked = self.fast.is_some_and(worth_second);
        let consistent = match self.decision {
            Decision::Skipped => !checked && self.quiz.is_none(),
            Decision::Unavailable | Decision::Unrated => checked && self.quiz.is_none(),
            Decision::Kept | Decision::Switched => {
                checked
                    && self
                        .fast
                        .zip(self.quiz)
                        .is_some_and(|(p, q)| self.switched() == prefer_second(p, q))
            }
        };
        consistent
            && [self.fast, self.quiz]
                .into_iter()
                .flatten()
                .all(|p| (0.0..=1.0).contains(&p))
            && method == if self.switched() { "quiz" } else { "fast" }
    }
    pub fn valid(self, a: &Audit) -> bool {
        self.consistent(&a.route)
            && a.calls == 1 + u8::from(self.decision != Decision::Skipped)
            && a.evidence == Evidence::Unchecked
            && a.selection.is_none()
            && a.finding.is_none()
            && a.translation.is_none()
            && (self.selected().is_none()
                || a.likelihood.is_some_and(super::ReplyLikelihood::valid))
    }
    pub(crate) fn matches_attempt(self, a: &crate::self_model::Attempt) -> bool {
        self.consistent(&a.method)
            && a.evidence == Evidence::Unchecked
            && a.selection.is_none()
            && a.forecast.domain == crate::self_model::Domain::Knowledge
            && !a.forecast.review
            && a.assessment.is_some_and(|j| match self.selected() {
                Some(p) => j.basis == Basis::TokenModel && j.score == Some(p),
                None => j.model.is_none(),
            })
    }
    pub(crate) fn explanation(self) -> String {
        let Some(p) = self.fast else {
            return "I had no measurable first guess to check.".into();
        };
        let mut message = format!("I gave my first guess {} confidence. ", percentage(p));
        match self.decision {
            Decision::Skipped => message.push_str("I saved the second call."),
            Decision::Unavailable => {
                message.push_str("The second call failed. I kept my first guess.")
            }
            Decision::Unrated => {
                message.push_str("The second model offered no measurable alternative.")
            }
            Decision::Kept | Decision::Switched => {
                let picked = if self.switched() { "second" } else { "first" };
                let Some(q) = self.quiz else {
                    return "I have no complete comparison.".into();
                };
                message.push_str(&format!(
                    "An independent guess scored {}. I chose the {picked}. Both can be wrong.",
                    percentage(q)
                ));
            }
        }
        message
    }
}

fn candidate(c: &Context, mut answer: Answer, route: &str) -> Result<(Answer, Option<f64>)> {
    let a = &answer.audit;
    ensure!(
        a.route == route
            && a.evidence == Evidence::Unchecked
            && a.calls == 1
            && a.selection.is_none()
            && a.translation.is_none()
            && a.finding.is_none()
            && a.fact_review.is_none(),
        "expected a single unaided fact answer"
    );
    answer.proposal = answer.proposal.checked(c)?;
    let p = if super::phrasing(&answer.proposal.reply).1 {
        None
    } else {
        c.calibration.assess(a).map(|(p, _)| p)
    };
    Ok((answer, p))
}

pub(crate) fn resolve(
    c: &Context,
    first: Answer,
    second: impl FnOnce() -> Result<Answer>,
) -> Result<Answer> {
    let (mut chosen, fast) = candidate(c, first, "fast")?;
    let mut review = Review {
        fast,
        quiz: None,
        decision: Decision::Skipped,
    };
    if let Some(p) = fast.filter(|&p| worth_second(p)) {
        review.decision = match second().and_then(|a| candidate(c, a, "quiz")) {
            Err(_) => Decision::Unavailable,
            Ok((_, None)) => Decision::Unrated,
            Ok((other, Some(q))) => {
                review.quiz = Some(q);
                if prefer_second(p, q) {
                    chosen = other;
                    Decision::Switched
                } else {
                    Decision::Kept
                }
            }
        };
        // Each model made exactly one request. Preserve the cost of an
        // invalid or failed response even when the first guess survives.
        chosen.audit.calls = 2;
    }
    chosen.audit.checks.push(review.explanation());
    chosen.audit.fact_review = Some(review);
    Ok(chosen)
}

#[test]
fn uncertainty_can_trigger_a_second_opinion_but_no_bonus_or_upgrade_on_a_tie() {
    for p in [f64::NAN, f64::INFINITY, -0.5, 0., 0.14, 0.65, 1., 2.] {
        assert!(!worth_second(p));
    }
    for p in [0.15, 0.3, 0.5, 0.649] {
        assert!(worth_second(p));
    }
    assert!(prefer_second(0.20, 0.30));
    assert!(!prefer_second(0.20, 0.29));
    assert!(!prefer_second(0.50, 0.50));
    assert!(!prefer_second(0.45, 0.44));
    assert!(!prefer_second(0.50, 1.01));
    assert!(!prefer_second(f64::NAN, 0.92));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Action, Brain, Stimulus,
        confidence::{Models, ReplyLikelihood},
        cortex::Proposal,
    };

    fn context() -> Context {
        Context::new(
            &Brain::default(),
            &Stimulus::parse("Who wrote The Third Round?"),
            Action::Respond,
            vec![Action::Respond],
            2,
            0.,
        )
    }
    fn answer(route: &str, text: &str, m: f64) -> Answer {
        let mut audit = Audit::new(route, Evidence::Unchecked, 1);
        audit.likelihood = Some(ReplyLikelihood {
            tokens: 2,
            minimum: m,
            mean: m,
        });
        Answer {
            audit,
            proposal: Proposal {
                action: Action::Respond,
                reply: text.to_owned(),
            },
        }
    }
    #[test]
    fn skip_blanks_and_extreme_scores_even_with_high_token_likelihood() {
        let ctx = context();
        for (text, m) in [("I don't know.", 0.), ("Alice", 0.), ("Bob", -3.)] {
            let first = answer("fast", text, m);
            let a = resolve(&ctx, first, || panic!("no second call")).unwrap();
            let review = a.audit.fact_review.unwrap();
            assert_eq!(a.audit.calls, 1);
            assert_eq!(a.proposal.reply, text);
            assert!(review.valid(&a.audit));
            assert_eq!(review.fast.is_some(), text != "I don't know.");
            assert_eq!(review.decision, Decision::Skipped);
        }
    }
    #[test]
    fn a_failed_abstaining_or_disallowed_check_cannot_replace_the_first_guess() {
        let ctx = context();
        let mut invalid = answer("quiz", "invalid", -0.001);
        invalid.proposal.action = Action::Create;
        for (second, decision) in [
            (Err(anyhow::anyhow!("timeout")), Decision::Unavailable),
            (Ok(answer("quiz", "I don’t know.", 0.)), Decision::Unrated),
            (Ok(invalid), Decision::Unavailable),
            (Ok(answer("quiz", "weak", -2.)), Decision::Kept),
        ] {
            let first = answer("fast", "first", -1.);
            let expected = ctx.calibration.assess(&first.audit).unwrap();
            let result = resolve(&ctx, first, || second).unwrap();
            let review = result.audit.fact_review.unwrap();
            assert!(review.valid(&result.audit));
            assert_eq!(result.proposal.reply, "first");
            assert_eq!(result.audit.calls, 2);
            assert_eq!(review.decision, decision);
            assert_eq!(ctx.calibration.assess(&result.audit).unwrap(), expected);
        }
    }
    #[test]
    fn issue_the_second_forecast_unchanged_and_reject_inconsistent_audits() {
        let mut c = context();
        assert!(c.calibration.quiz.observe(0.6, true));
        let second = answer("quiz", "second", -0.001);
        let expected = c.calibration.assess(&second.audit).unwrap();
        let out = resolve(&c, answer("fast", "first", -1.), || Ok(second)).unwrap();
        assert_eq!(out.proposal.reply, "second");
        let a = out.audit;
        assert_eq!(a.evidence, Evidence::Unchecked);
        assert_eq!(a.route, "quiz");
        assert_eq!(c.calibration.assess(&a).unwrap(), expected);
        assert_eq!(expected.1.prior_grades, 1);
        assert!(Models::default().assess(&a).is_none());
        let mut forged = a.clone();
        forged.calls = 1;
        assert!(c.calibration.assess(&forged).is_none());
        forged = a.clone();
        forged.fact_review = None;
        assert!(c.calibration.assess(&forged).is_none());
        forged = a.clone();
        forged.fact_review.as_mut().unwrap().quiz = Some(0.99);
        assert!(c.calibration.assess(&forged).is_none());
        forged = a.clone();
        forged.route = "fast".into();
        assert!(c.calibration.assess(&forged).is_none());
    }
}
