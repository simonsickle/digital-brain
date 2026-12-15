//! Adjust an item's forecast to the user's graded outcomes. One intercept
//! per measured profile preserves the ordering of differently scored items.
use super::ReplyLikelihood;
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;

const PRIOR: f64 = 0.10;
const SHARE: f64 = 0.02;
const EPS: f64 = 1e-9;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Adjustment {
    pub graded: u64,
    pub offset: f64,
    pub information: f64,
    pub weight: f64,
}
impl Default for Adjustment {
    fn default() -> Self {
        Self {
            graded: 0,
            offset: 0.,
            information: 0.,
            weight: PRIOR,
        }
    }
}
impl Adjustment {
    pub fn valid(self) -> bool {
        self.graded < u64::MAX / 2
            && (-4.0..=4.0).contains(&self.offset)
            && (0.0..=(self.graded as f64 * 0.25).min(12.5) + 1e-8).contains(&self.information)
            && (0.0..=1.0).contains(&self.weight)
            && (self.graded > 0
                || (self.offset == 0. && self.information == 0. && self.weight == PRIOR))
    }
    fn alternative(self, p: f64) -> f64 {
        let adjusted = p * self.offset.exp();
        adjusted / (1. - p + adjusted)
    }
    /// Blend two monotone forecasts. In a familiar setting the original
    /// fit can still win against an overreactive online estimator.
    pub fn predict(self, unadjusted: f64) -> Option<f64> {
        if !self.valid() || !(0.0..=1.0).contains(&unadjusted) {
            return None;
        }
        let p = unadjusted.clamp(EPS, 1. - EPS);
        Some(p + self.weight * (self.alternative(p) - p))
    }
    /// Score both forecasts *before* learning. Share a small fraction
    /// with the prior to allow recovery when the question mix changes.
    pub fn observe(&mut self, unadjusted: f64, correct: bool) -> bool {
        let Some(issued) = self.predict(unadjusted) else {
            return false;
        };
        let alternative = self.alternative(unadjusted.clamp(EPS, 1. - EPS));
        let likelihood = |p: f64| if correct { p } else { 1. - p };
        let posterior = self.weight * likelihood(alternative) / likelihood(issued);
        self.weight = (1. - SHARE) * posterior.clamp(0., 1.) + SHARE * PRIOR;
        // Regularized online Newton step on the alternative's intercept.
        self.information = (1. - SHARE) * self.information + alternative * (1. - alternative);
        let gradient = f64::from(correct) - alternative;
        self.offset = (self.offset + gradient / (1. + self.information)).clamp(-4., 4.);
        self.graded += 1;
        true
    }
}

#[derive(Deserialize)]
struct Curve {
    intercept: f64,
    slope: f64,
}
#[derive(Deserialize)]
struct Fit {
    minimum: Curve,
}

static FAST: LazyLock<Fit> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../calibration/fast.json"))
        .expect("compiled fast answer calibration")
});

#[derive(Deserialize)]
struct QuizFit {
    quiz: [f64; 4],
}
static QUIZ: LazyLock<QuizFit> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../calibration/quiz.json"))
        .expect("compiled quiz answer calibration")
});

impl ReplyLikelihood {
    pub fn quiz_score(self, history: Adjustment) -> Option<f64> {
        let x = self.quiz_features()?;
        let z = x.iter().zip(QUIZ.quiz).map(|(a, b)| a * b).sum::<f64>();
        history.predict(1. / (1. + (-z).exp()))
    }
    pub fn fast_score(self, history: Adjustment) -> Option<f64> {
        if !self.valid() || !history.valid() {
            return None;
        }
        let curve = &FAST.minimum;
        history.predict(1. / (1. + (-curve.intercept - curve.slope * self.minimum).exp()))
    }
}

/// A read-only account of the starting point of an issued prediction.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Estimate {
    pub unadjusted: f64,
    pub prior_grades: u64,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Models {
    pub fast: Adjustment,
    pub quiz: Adjustment,
}
impl Models {
    pub fn valid(&self) -> bool {
        self.fast.valid() && self.quiz.valid()
    }
    pub(super) fn assess(&self, a: &crate::Audit) -> Option<(f64, Estimate)> {
        let m = a.likelihood?;
        if a.evidence != crate::Evidence::Unchecked
            || a.fact_review.map_or(a.calls != 1, |r| !r.valid(a))
        {
            return None;
        }
        let (history, unadjusted) = match a.route.as_str() {
            "fast" => (self.fast, m.fast_score(Adjustment::default())?),
            "quiz" => (self.quiz, m.quiz_score(Adjustment::default())?),
            _ => return None,
        };
        let p = history.predict(unadjusted)?;
        if let Some(review) = a.fact_review
            && (review.selected()? - p).abs() > 1e-9
        {
            return None;
        }
        Some((
            p,
            Estimate {
                unadjusted,
                prior_grades: history.graded,
            },
        ))
    }
    pub(crate) fn grade(
        &mut self,
        a: &crate::self_model::Attempt,
        j: super::Confidence,
        correct: bool,
    ) {
        let history = match a.method.as_str() {
            "fast" => &mut self.fast,
            "quiz" => &mut self.quiz,
            _ => return,
        };
        if j.basis == super::Basis::TokenModel
            && let Some(details) = j.model
            && history.graded == details.prior_grades
        {
            history.observe(details.unadjusted, correct);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn learning_shifts_an_intercept_and_can_change_direction() {
        let mut a = Adjustment::default();
        assert_eq!(a.predict(0.5), Some(0.5));
        assert!(!a.observe(f64::NAN, true));
        assert!(!a.observe(-0.1, true));
        assert_eq!(a.graded, 0);
        assert!(a.observe(0.5, true));
        assert!((a.offset - 0.4).abs() < 1e-12);
        assert!((a.weight - 0.1).abs() < 1e-12);
        assert!((a.predict(0.5).unwrap() - 0.509868766).abs() < 1e-8);
        for _ in 0..140 {
            assert!(a.observe(0.5, true));
        }
        assert!(a.predict(0.5).unwrap() > 0.92 && a.weight > 0.90);
        assert!(a.predict(0.75) > a.predict(0.25));
        for _ in 0..300 {
            assert!(a.observe(0.5, false));
        }
        assert!(a.valid() && a.predict(0.5).unwrap() < 0.06);
        assert_eq!(a.graded, 441);
    }
    #[test]
    fn contradictory_feedback_can_favor_the_original_estimate() {
        let mut a = Adjustment::default();
        for i in 0..160 {
            assert!(a.observe(0.5, i % 2 == 0));
        }
        assert!(a.weight < PRIOR);
        assert!((a.predict(0.5).unwrap() - 0.5).abs() < 0.01);
        for p in [0., 1., 1e-200, 1. - 1e-14] {
            assert!(a.observe(p, p < 0.5));
            assert!(a.valid());
        }
    }
}
