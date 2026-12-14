//! Compare confidence as expressed before feedback with later operator
//! grades. Only single-candidate responses have a probability to score.
use super::{Confidence, ConfidenceLevel};
use crate::self_model::Domain;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Band {
    pub graded: u64,
    pub correct: u64,
    /// Sum of the probabilities issued before the grades.
    pub expected: f64,
    pub squared_error: f64,
}
impl Band {
    fn combine(&mut self, other: Self) {
        self.graded += other.graded;
        self.correct += other.correct;
        self.expected += other.expected;
        self.squared_error += other.squared_error;
    }
    pub fn mean(self) -> Option<f64> {
        (self.graded > 0).then(|| self.expected / self.graded as f64)
    }
    pub fn accuracy(self) -> Option<f64> {
        (self.graded > 0).then(|| self.correct as f64 / self.graded as f64)
    }
    pub fn brier(self) -> Option<f64> {
        (self.graded > 0).then(|| self.squared_error / self.graded as f64)
    }
    fn valid(self, level: ConfidenceLevel) -> bool {
        let (low, high) = match level {
            ConfidenceLevel::Doubtful => (0., 0.30),
            ConfidenceLevel::Tentative => (0.30, 0.65),
            ConfidenceLevel::Likely => (0.65, 0.85),
            ConfidenceLevel::Strong => (0.85, 1.),
            ConfidenceLevel::Checked => (1., 1.),
            _ => return false,
        };
        self.graded > 0
            && self.graded < u64::MAX / 64
            && self.correct <= self.graded
            && (0.0..=self.graded as f64).contains(&self.squared_error)
            && (low - 1e-8..=high + 1e-8).contains(&(self.expected / self.graded as f64))
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Calibration(BTreeMap<Domain, BTreeMap<ConfidenceLevel, Band>>);

#[derive(Clone, Debug, Default, Serialize)]
pub struct Summary {
    pub total: Band,
    pub levels: BTreeMap<ConfidenceLevel, Band>,
}
impl Calibration {
    pub(crate) fn grade(&mut self, domain: Domain, initial: Confidence, correct: bool) {
        let Some(p) = initial.score else { return };
        let outcome = f64::from(correct);
        self.0
            .entry(domain)
            .or_default()
            .entry(initial.level)
            .or_default()
            .combine(Band {
                graded: 1,
                correct: u64::from(correct),
                expected: p,
                squared_error: (p - outcome).powi(2),
            });
    }
    pub(crate) fn valid(&self) -> bool {
        self.0
            .values()
            .all(|v| v.iter().all(|(&level, &s)| s.valid(level)))
    }
    /// Project the record across skills or restrict it to a single domain.
    pub fn summary(&self, domain: Option<Domain>) -> Summary {
        let mut out = Summary::default();
        for (&key, levels) in &self.0 {
            if domain.is_some_and(|d| d != key) {
                continue;
            }
            for (&level, &s) in levels {
                out.total.combine(s);
                out.levels.entry(level).or_default().combine(s);
            }
        }
        out
    }
    pub(crate) fn skill(&self, domain: Domain) -> Option<Band> {
        let mut out = Band::default();
        for &s in self.0.get(&domain)?.values() {
            out.combine(s);
        }
        (out.graded > 0).then_some(out)
    }
}

impl Summary {
    pub fn describe(&self) -> String {
        let a = self.total;
        let Some(mean) = a.mean() else {
            return "I need correctness grades on answers with a candidate before I can compare confidence with performance.".into();
        };
        let accuracy = a.accuracy().unwrap();
        let mut text = format!(
            "I averaged {:.0}% confidence. You marked {} of {} scored responses correct ({:.0}%). My Brier score was {:.3}.",
            100. * mean,
            a.correct,
            a.graded,
            100. * accuracy,
            a.brier().unwrap()
        );
        if a.graded < 5 {
            text.push_str(" I have too few grades to judge a pattern.");
        } else if (mean - accuracy).abs() >= 0.05 {
            let direction = if mean > accuracy {
                "overconfident"
            } else {
                "underconfident"
            };
            text.push_str(&format!(
                " On these responses I was {direction} by {:.0} percentage points on average.",
                100. * (mean - accuracy).abs()
            ));
        }
        for (level, b) in &self.levels {
            text.push_str(&format!(
                " {level:?} · {} of {} correct, {:.0}% mean confidence.",
                b.correct,
                b.graded,
                100. * b.mean().unwrap()
            ));
        }
        text
    }
}
