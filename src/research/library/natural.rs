//! A span found by word search has no title match to anchor the answer.
//! Interpret its margin and the form of the answer in the context of the
//! question. Both deployment and the offline experiment use this gate.
use super::answers::SIGNALS;
use crate::research::{index::words, intent};
use std::sync::LazyLock;

const OPENINGS: [&str; 6] = ["when", "who", "how", "what", "which", "where"];
const INTERACTIONS: usize = 6;
pub const WIDTH: usize = SIGNALS + INTERACTIONS * OPENINGS.len();
pub type Weights = [f64; WIDTH];
pub static FIT: LazyLock<Weights> = LazyLock::new(|| {
    let values: Vec<f64> = serde_json::from_str(include_str!("../../../calibration/natural.json"))
        .expect("word search coefficients");
    values.try_into().expect("word search dimensions")
});

#[derive(Clone, Copy, Debug)]
pub struct Question(usize);
impl Question {
    pub fn new<'a>(question: &str, rows: impl Iterator<Item = &'a [f64; SIGNALS]>) -> Option<Self> {
        if !intent::eligible(question) {
            return None;
        }
        let mut present = false;
        for row in rows {
            if row[4] != 0. {
                return None;
            }
            present = true;
        }
        let first = words(question).next()?;
        let opening = OPENINGS.iter().position(|&w| w == first)?;
        present.then_some(Self(opening))
    }
    pub fn features(self, row: &[f64; SIGNALS]) -> [f64; WIDTH] {
        let mut x = [0.; WIDTH];
        x[..SIGNALS].copy_from_slice(row);
        // Intercept, span margin, digits, capitals, length and the margin
        // over a rival answer. Each term can depend on the opening word.
        let terms = [1., row[1], row[16], row[17], row[13], row[10]];
        for (block, value) in terms.iter().enumerate() {
            x[SIGNALS + block * OPENINGS.len() + self.0] = *value;
        }
        x
    }
    pub fn probability(self, row: &[f64; SIGNALS]) -> f64 {
        let x = self.features(row);
        let logit: f64 = x.iter().zip(FIT.iter()).map(|(a, b)| a * b).sum();
        1. / (1. + (-logit).exp())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_single_candidate_from_a_name_lookup_keeps_the_whole_original_comparison() {
        let q = "When were electric trains introduced on the London underground?";
        let mut x = [0.; SIGNALS];
        x[0] = 1.;
        x[1] = 0.6;
        x[16] = 1.;
        let mut named = x;
        named[4] = 1.;
        assert!(Question::new(q, [&x, &named].into_iter()).is_none());
        assert!(Question::new(q, std::iter::empty()).is_none());
        for other in [
            "Where is London?",
            "When did I last travel on the London underground?",
        ] {
            assert!(Question::new(other, [&x].into_iter()).is_none());
        }
        let kind = Question::new(q, [&x].into_iter()).unwrap();
        let f = kind.features(&x);
        assert_eq!(&f[..SIGNALS], &x);
        assert_eq!(f[SIGNALS], 1.);
        assert_eq!(f[SIGNALS + 6], 0.6);
        assert_eq!(f[SIGNALS + 12], 1.);
        assert!(kind.probability(&x).is_finite());
    }
}
