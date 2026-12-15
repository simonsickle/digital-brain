//! A guess can feel uncertain even if the archive is unlikely to help.
//! Learn which questions tend to produce support, separately from whether
//! the user later grades a particular answer correct.
use super::index::words;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const LIMIT: u16 = 512;

/// Share observations between similar openings without retaining names,
/// questions or answers here. The 128 buckets can collide. A collision can
/// change the order of two searches but cannot change an answer's score.
fn bucket(question: &str) -> u8 {
    let mut h = 0xcbf29ce484222325_u64;
    for word in words(question).take(2) {
        for b in word.bytes().chain(std::iter::once(b' ')) {
            h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }
    (h >> 57) as u8
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Searches {
    pub supported: u16,
    pub attempted: u16,
}
impl Searches {
    /// Posterior mean under a Beta(1,5) prior for a selective reader.
    pub fn availability(self) -> f64 {
        (1. + f64::from(self.supported)) / (6. + f64::from(self.attempted))
    }
    pub(super) fn valid(self) -> bool {
        self.attempted <= LIMIT && self.supported <= self.attempted
    }
    pub(super) fn observe(&mut self, success: bool) {
        if self.attempted >= LIMIT {
            self.attempted /= 2;
            self.supported /= 2;
        }
        self.attempted += 1;
        self.supported += u16::from(success);
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Availability {
    buckets: BTreeMap<u8, Searches>,
}
impl Availability {
    pub fn record(&mut self, question: &str, supported: bool) {
        self.buckets
            .entry(bucket(question))
            .or_default()
            .observe(supported);
    }
    pub fn similar(&self, question: &str) -> Searches {
        self.buckets
            .get(&bucket(question))
            .copied()
            .unwrap_or_default()
    }
    /// Relative value of a local check, not a probability of being correct.
    /// With no history, curiosity alone controls the first check.
    pub fn priority(&self, question: &str, confidence: f64) -> f64 {
        if self.buckets.is_empty() {
            return 4. * confidence * (1. - confidence);
        }
        self.similar(question).availability() * (1. - confidence)
    }
    pub(super) fn valid(&self) -> bool {
        self.buckets
            .iter()
            .all(|(k, v)| *k < 128 && v.attempted > 0 && v.valid())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct History {
    pub collection: u64,
    pub availability: Availability,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_history_changes_the_preferred_check_but_never_grades_the_candidate() {
        let mut a = Availability::default();
        let q = "Who wrote The Silence?";
        let other = "In what city is the observatory?";
        assert!(a.priority(q, 0.50) > a.priority(other, 0.10));
        a.record("WHO wrote a poem?", false);
        a.record("In what country is the observatory?", true);
        assert_eq!(
            a.similar(q),
            Searches {
                attempted: 1,
                supported: 0
            }
        );
        assert_eq!(
            a.similar(other),
            Searches {
                attempted: 1,
                supported: 1
            }
        );
        assert!(a.priority(q, 0.50) < a.priority(other, 0.10));
        assert_eq!(a.priority(q, 0.5), 0.5 / 7.);
        let data = serde_json::to_string(&a).unwrap();
        assert!(!data.contains("poem") && !data.contains("observatory"));
        let restored: Availability = serde_json::from_str(&data).unwrap();
        assert_eq!(restored.similar(q), a.similar(q));
    }
    #[test]
    fn bounded_counters_can_change_course_and_malformed_counts_fail_validation() {
        let mut a = Availability::default();
        for i in 0..2000 {
            a.record(&format!("sample{i} example?"), i % 3 == 0);
        }
        let q = "Who was the director?";
        for _ in 0..5000 {
            a.record(q, true);
        }
        assert!(a.similar(q).availability() > 0.95);
        for _ in 0..2000 {
            a.record(q, false);
        }
        assert!(a.similar(q).availability() < 0.1);
        assert!(a.valid() && a.buckets.len() <= 128);
        for (id, attempted, supported) in [(128, 1, 1), (0, 0, 0), (0, 1, 2), (0, LIMIT + 1, 0)] {
            let mut bad = Availability::default();
            bad.buckets.insert(
                id,
                Searches {
                    attempted,
                    supported,
                },
            );
            assert!(!bad.valid());
        }
    }
}
