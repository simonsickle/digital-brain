//! Bounded, explicitly supervised visual concepts. Each prototype is the
//! direction of a sum of single-view, unit length descriptors.
use super::Embedding;
use crate::{Confidence, confidence::Basis};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

const MAX_LABELS: usize = 32;
const MAX_VIEWS: usize = 64;
const WIDTH: usize = 1024;

#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Prototype {
    sum: Vec<f32>,
    crops: Vec<u64>,
}

#[derive(Clone, Default, Serialize)]
#[serde(transparent)]
pub struct Concepts(BTreeMap<String, Prototype>);

impl<'de> Deserialize<'de> for Concepts {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let memory = Self(BTreeMap::deserialize(deserializer)?);
        memory.validate().map_err(serde::de::Error::custom)?;
        Ok(memory)
    }
}

impl std::fmt::Debug for Concepts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.inventory()).finish()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Neighbor {
    pub label: String,
    pub examples: usize,
    pub similarity: f64,
    pub concentration: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Comparison {
    pub closest: Neighbor,
    pub alternative: Option<Neighbor>,
    pub categories: usize,
    pub repeated: bool,
}

impl Comparison {
    /// Predictors for a balanced mix of seen and unseen categories.
    /// Clamp counts to the range exercised in the calibration study.
    pub fn predictors(&self) -> [f64; 7] {
        let top = &self.closest;
        let gap = self
            .alternative
            .as_ref()
            .map_or(0., |other| top.similarity - other.similarity);
        [
            1.,
            5. * top.similarity,
            5. * gap,
            (self.categories.min(8) as f64).ln(),
            (top.examples.min(10) as f64).ln(),
            f64::from(self.alternative.is_some()),
            5. * (1. - top.concentration),
        ]
    }
    pub fn confidence(&self) -> Confidence {
        if self.repeated {
            return Confidence::candidate(0.99, Basis::Record);
        }
        #[derive(Deserialize)]
        struct Fit {
            weights: [f64; 7],
        }
        static FIT: std::sync::LazyLock<Fit> = std::sync::LazyLock::new(|| {
            serde_json::from_str(include_str!("../../calibration/vision.json"))
                .expect("compiled visual confidence fit")
        });
        let z: f64 = self
            .predictors()
            .into_iter()
            .zip(FIT.weights)
            .map(|(a, b)| a * b)
            .sum();
        // The sorted order of a tie is a display choice, never evidence.
        let ceiling = if self
            .alternative
            .as_ref()
            .is_some_and(|a| self.closest.similarity - a.similarity <= 1e-6)
        {
            0.5
        } else {
            0.99
        };
        Confidence::candidate(
            (1. / (1. + (-z).exp())).clamp(0.01, ceiling),
            Basis::Appearance,
        )
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Recognition {
    pub neighbors: Option<Comparison>,
    pub confidence: Confidence,
}

impl Recognition {
    /// An invitation to teach is issued only for the current image. It
    /// cannot start a web search or convert a guessed label into a fact.
    pub fn describe(&self) -> String {
        let Some(c) = &self.neighbors else {
            return "I have no labeled examples yet. What should I call this?".to_owned();
        };
        let name = &c.closest.label;
        if c.repeated {
            return format!("I remember this view. You labeled it “{name}”.");
        }
        let Some(p) = self.confidence.score else {
            return "I need a label for this view.".to_owned();
        };
        if p < 0.3 {
            return "I don't recognize this reliably. What is it?".to_owned();
        }
        if p < 0.85 {
            if let Some(other) = &c.alternative
                && c.closest.similarity - other.similarity < 0.06
            {
                return format!(
                    "It resembles both “{name}” and “{}”. What would you call it?",
                    other.label
                );
            }
            return format!(
                "It looks a little like “{name}”. Is that right, or is this something else?"
            );
        }
        format!("This looks like the examples you labeled “{name}”.")
    }
}

fn valid_label(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 48
        && s.trim() == s
        && s.chars().any(char::is_alphabetic)
        && s.chars()
            .all(|c| c.is_alphanumeric() || matches!(c, ' ' | '-' | '\'' | '’'))
}

fn norm(values: &[f32]) -> f64 {
    values
        .iter()
        .map(|&v| f64::from(v).powi(2))
        .sum::<f64>()
        .sqrt()
}

impl Concepts {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.0.len() <= MAX_LABELS, "too many visual categories");
        let mut seen = BTreeSet::new();
        for (label, p) in &self.0 {
            ensure!(
                valid_label(label) && label.to_lowercase() == *label,
                "invalid visual label"
            );
            let n = p.crops.len();
            ensure!(
                (1..=MAX_VIEWS).contains(&n)
                    && p.crops.iter().all(|id| seen.insert(*id))
                    && p.sum.len() == WIDTH
                    && (1e-6..=n as f64 + 1e-3).contains(&norm(&p.sum)),
                "invalid visual prototype"
            );
        }
        Ok(())
    }
    pub fn inventory(&self) -> BTreeMap<&str, usize> {
        self.0
            .iter()
            .map(|(label, p)| (label.as_str(), p.crops.len()))
            .collect()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn forget(&mut self, label: &str) -> Result<()> {
        ensure!(
            self.0.remove(&label.trim().to_lowercase()).is_some(),
            "unknown visual label"
        );
        Ok(())
    }

    /// Only an explicit lesson updates this memory. An identical crop
    /// cannot vote twice, including when presented under a different name.
    pub fn teach(&mut self, view: &Embedding, label: &str) -> Result<usize> {
        let label = label.trim().to_lowercase();
        ensure!(
            valid_label(&label),
            "use a visual label of up to 48 bytes containing letters, numbers, apostrophes, spaces or hyphens"
        );
        ensure!(
            !self.0.values().any(|p| p.crops.contains(&view.crop)),
            "this view already has a label"
        );
        ensure!(
            self.0.contains_key(&label) || self.0.len() < MAX_LABELS,
            "visual category limit reached"
        );
        let mut updated = view.values().to_vec();
        if let Some(p) = self.0.get(&label) {
            ensure!(
                p.crops.len() < MAX_VIEWS,
                "enough examples of this category"
            );
            for (a, b) in updated.iter_mut().zip(&p.sum) {
                *a += b;
            }
        }
        ensure!(
            updated.len() == WIDTH && norm(&updated) > 1e-6,
            "incompatible visual examples"
        );
        let p = self.0.entry(label).or_default();
        p.sum = updated;
        p.crops.push(view.crop);
        Ok(p.crops.len())
    }

    pub fn inspect(&self, view: &Embedding) -> Recognition {
        let mut items: Vec<_> = self
            .0
            .iter()
            .map(|(label, p)| {
                let length = norm(&p.sum);
                let projection = p
                    .sum
                    .iter()
                    .zip(view.values())
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum::<f64>();
                (
                    p.crops.contains(&view.crop),
                    Neighbor {
                        label: label.clone(),
                        examples: p.crops.len(),
                        similarity: (projection / length).clamp(-1., 1.),
                        concentration: (length / p.crops.len() as f64).min(1.),
                    },
                )
            })
            .collect();
        items
            .sort_by(|(a, x), (b, y)| b.cmp(a).then_with(|| y.similarity.total_cmp(&x.similarity)));
        let mut items = items.into_iter();
        let neighbors = items.next().map(|(repeated, closest)| Comparison {
            closest,
            alternative: items.next().map(|(_, v)| v),
            categories: self.0.len(),
            repeated,
        });
        let confidence = neighbors
            .as_ref()
            .map_or_else(Confidence::unknown, Comparison::confidence);
        Recognition {
            neighbors,
            confidence,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ConfidenceLevel;

    fn view(id: u64, a: f32, b: f32) -> Embedding {
        let mut values = vec![0.; WIDTH];
        let length = a.hypot(b);
        values[0] = a / length;
        values[1] = b / length;
        Embedding { values, crop: id }
    }

    #[test]
    fn no_label_without_teaching_and_no_training_by_repetition() {
        let mut c = Concepts::default();
        let a = view(10, 1., 0.);
        let fresh = c.inspect(&a);
        assert_eq!(fresh.confidence.level, ConfidenceLevel::Unknown);
        assert!(fresh.neighbors.is_none());
        assert!(fresh.describe().contains("What"));
        for bad in [
            "",
            "  ",
            "123",
            "x\ny",
            "red <script>",
            "a/b",
            &"x".repeat(49),
        ] {
            assert!(c.teach(&a, bad).is_err());
        }
        assert!(c.is_empty());
        assert_eq!(c.teach(&a, "  Red fox ").unwrap(), 1);
        let saved = serde_json::to_vec(&c).unwrap();
        for _ in 0..12 {
            assert_eq!(c.inspect(&a).confidence.basis, Basis::Record);
            assert!(c.teach(&a, "cat").is_err());
            assert!(c.teach(&a, "red fox").is_err());
        }
        assert_eq!(serde_json::to_vec(&c).unwrap(), saved);
        let mut restored: Concepts = serde_json::from_slice(&saved).unwrap();
        restored.forget("Red FOX").unwrap();
        assert!(restored.forget("red fox").is_err());
        restored.teach(&a, "cat").unwrap();
        assert_eq!(restored.inspect(&a).neighbors.unwrap().closest.label, "cat");
    }

    #[test]
    fn a_second_view_can_change_the_match_for_a_novel_crop() {
        let mut c = Concepts::default();
        let query = view(4, 0.45, 0.55);
        c.teach(&view(1, 1., 0.), "first").unwrap();
        c.teach(&view(2, 0., 1.), "second").unwrap();
        assert_eq!(c.inspect(&query).neighbors.unwrap().closest.label, "second");
        assert_eq!(c.teach(&view(3, 0.12, 0.88), "first").unwrap(), 2);
        let seen = c.inspect(&query);
        let best = seen.neighbors.unwrap();
        assert_eq!(best.closest.label, "first");
        assert_eq!(best.alternative.unwrap().label, "second");
        assert!(!best.repeated);
        assert_eq!(seen.confidence.basis, Basis::Appearance);
        let p = seen.confidence.score.unwrap();
        assert!((seen.confidence.curiosity - 4. * p * (1. - p)).abs() < 1e-10);
    }

    #[test]
    fn identical_features_cannot_gain_confidence_from_a_tie() {
        let mut c = Concepts::default();
        c.teach(&view(1, 1., 0.), "first").unwrap();
        let initial = c.inspect(&view(7, 1., 0.));
        c.teach(&view(2, 1., 0.), "second").unwrap();
        let tie = c.inspect(&view(7, 1., 0.));
        assert!(tie.confidence.score.unwrap() <= 0.5);
        assert!(tie.confidence.score < initial.confidence.score);
        assert!(tie.describe().contains('?'));
        assert_eq!(
            c.inspect(&view(2, 1., 0.)).neighbors.unwrap().closest.label,
            "second"
        );
    }

    #[test]
    fn malformed_or_oversized_memories_are_not_usable() {
        let mut c = Concepts::default();
        for i in 0..MAX_LABELS {
            c.teach(&view(i as u64, 1., 0.), &format!("object{i}"))
                .unwrap();
        }
        assert!(c.teach(&view(1000, 1., 0.), "overflow").is_err());
        for i in 1..MAX_VIEWS {
            c.teach(&view(1000 + i as u64, 1., 0.), "object0").unwrap();
        }
        assert!(c.teach(&view(2000, 1., 0.), "object0").is_err());
        c.validate().unwrap();
        let saved = serde_json::to_value(c).unwrap();
        for invalid in [
            serde_json::json!([0.1]),
            serde_json::json!(vec![0.; WIDTH]),
            serde_json::json!(vec![10.; WIDTH]),
        ] {
            let mut altered = saved.clone();
            altered["object0"]["sum"] = invalid;
            assert!(serde_json::from_value::<Concepts>(altered).is_err());
        }
        let mut altered = saved;
        altered["object0"]["crops"] = serde_json::json!([1]);
        assert!(serde_json::from_value::<Concepts>(altered).is_err());
    }
}
