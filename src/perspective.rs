//! A fallible, first-person estimate of the source of an experience. The log of
//! actual input provenance stays separate, including when an estimate is wrong.
use crate::{Action, Brain, Origin, Stage, clamp, clip};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Judgment {
    Perceived,
    Imagined,
    Uncertain,
    Conflicting,
    Unavailable,
}
impl Judgment {
    fn decide(p: f64) -> Self {
        if p >= 0.68 {
            Self::Perceived
        } else if p <= 0.32 {
            Self::Imagined
        } else {
            Self::Uncertain
        }
    }
    pub(crate) fn phrase(self) -> &'static str {
        match self {
            Self::Perceived => "I think I perceived",
            Self::Imagined => "I think I imagined",
            Self::Uncertain => "I cannot tell whether I imagined or perceived",
            Self::Conflicting => "I have conflicting impressions of",
            Self::Unavailable => "I have no accessible impression of",
        }
    }
}
/// The observer receives only these two features. No source, text or role label.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct EvidenceSample {
    pub signal: f64,
    pub intention: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceModel {
    pub weights: [f64; 3],
    pub graded: u64,
    pub squared_error: f64,
}
impl Default for SourceModel {
    fn default() -> Self {
        Self {
            weights: [0., 5.0, -4.7],
            graded: 0,
            squared_error: 0.,
        }
    }
}
impl SourceModel {
    /// Logistic signal detection with a separate, imperfect copy of mental effort.
    pub fn estimate(&self, x: EvidenceSample) -> f64 {
        let [offset, strength, effort] = self.weights;
        let score = offset + strength * (x.signal - 0.5) + effort * x.intention;
        1. / (1. + (-score).exp())
    }
    pub fn brier(&self) -> Option<f64> {
        (self.graded != 0).then(|| self.squared_error / self.graded as f64)
    }
    fn train(&mut self, lesson: &Lesson) {
        // Score the original forecast. Recompute the gradient at current weights.
        let target = f64::from(lesson.observed);
        self.squared_error += (target - lesson.predicted).powi(2);
        self.graded += 1;
        let residual = target - self.estimate(lesson.x);
        let rate = 0.18 / (1. + self.graded as f64 / 200.).sqrt();
        for (w, x) in self
            .weights
            .iter_mut()
            .zip([1., lesson.x.signal - 0.5, lesson.x.intention])
        {
            *w = (*w + rate * residual * x).clamp(-9., 9.);
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Impression {
    pub minute: u64,
    pub content: String,
    pub cues: EvidenceSample,
    pub p_external: f64,
    pub judgment: Judgment,
    pub tone: String,
    pub valence: f64,
    pub agency: f64,
    pub action: Option<Action>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Lesson {
    x: EvidenceSample,
    predicted: f64,
    observed: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Intention {
    minute: u64,
    content: String,
    effort: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Inquiry {
    pub content: String,
    pub opened: u64,
    pub requested: bool,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Perspective {
    pub model: SourceModel,
    pub inquiry: Option<Inquiry>,
    pub impressions: Vec<Impression>,
    /// Sequestered for offline learning. Contains no strings or retrieval keys.
    lessons: Vec<Lesson>,
    intention: Option<Intention>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Attribution {
    pub judgment: Judgment,
    pub matches: usize,
    pub p_external: Option<f64>,
    pub description: String,
    pub first: Option<Impression>,
    pub latest: Option<Impression>,
}
fn same(a: &str, b: &str) -> bool {
    let clean = |x: &str| x.trim().trim_end_matches(['.', '!', '?']).to_lowercase();
    clean(a) == clean(b)
}
impl Perspective {
    /// An intentional image leaves a transient trace that can still be present
    /// when the same thing is seen again. It is evidence, not a source label.
    pub(crate) fn intend(&mut self, text: &str, minute: u64, effort: f64) {
        self.intention = Some(Intention {
            content: clip(text, 160),
            minute,
            effort: clamp(effort),
        });
    }
    fn cues(&self, text: &str, now: u64, sensory: f64, use_intention: bool) -> EvidenceSample {
        let intention = self
            .intention
            .as_ref()
            .filter(|t| now.saturating_sub(t.minute) < 12 && same(text, &t.content))
            .map_or(0., |t| {
                t.effort * (-(now.saturating_sub(t.minute) as f64) / 4.).exp()
            });
        let resonance = self
            .impressions
            .iter()
            .rev()
            .find(|v| now.saturating_sub(v.minute) < 12 && same(&v.content, text))
            .map_or(0., |v| {
                v.cues.signal * (-(now.saturating_sub(v.minute) as f64) / 5.).exp()
            });
        EvidenceSample {
            signal: clamp(sensory + 0.35 * resonance * (1. - sensory)),
            intention: if use_intention { intention } else { 0. },
        }
    }
    pub(crate) fn consolidate(&mut self) {
        for lesson in self.lessons.drain(..) {
            self.model.train(&lesson);
        }
        self.intention = None;
        self.inquiry = None;
    }
    pub fn latest(&self, now: u64) -> Option<&Impression> {
        self.impressions.last().filter(|i| i.minute == now)
    }
    /// Interrogate the estimates that were made when each experience occurred.
    /// There is no lookup in the training queue or the observation store.
    fn attribute(&self, query: &str, now: u64) -> Attribution {
        let matches = self
            .impressions
            .iter()
            .filter(|v| same(&v.content, query))
            .collect::<Vec<_>>();
        let aged = |v: &Impression| {
            0.5 + (v.p_external - 0.5) * (-(now.saturating_sub(v.minute) as f64) / 10080.).exp()
        };
        let n = matches.len();
        let evidence = matches.iter().map(|v| aged(v)).collect::<Vec<_>>();
        let conflicting =
            evidence.iter().any(|p| *p <= 0.32) && evidence.iter().any(|p| *p >= 0.68);
        let p = (n > 0 && !conflicting).then(|| evidence.iter().sum::<f64>() / n as f64);
        let judgment = if conflicting {
            Judgment::Conflicting
        } else {
            p.map(Judgment::decide).unwrap_or(Judgment::Unavailable)
        };
        let first = matches.first().copied().cloned();
        let latest = matches.last().copied().cloned();
        let mut description = format!(
            "{} “{}”.",
            judgment.phrase(),
            query.trim_end_matches(['.', '!', '?'])
        );
        if let (Some(a), Some(b)) = (&first, &latest) {
            if n > 1 && a.tone != b.tone {
                description.push_str(&format!(
                    " My earliest impression felt {}. The most recent felt {}.",
                    a.tone, b.tone
                ));
            } else {
                description.push_str(&format!(" My most recent impression felt {}.", b.tone));
            }
        }
        Attribution {
            judgment,
            matches: n,
            p_external: p,
            description,
            first,
            latest,
        }
    }
}
impl Brain {
    pub fn attribute(&self, text: &str) -> Result<Attribution> {
        ensure!(self.body.stage == Stage::Awake, "asleep");
        ensure!(self.wiring.access.report, "report disabled");
        ensure!(self.wiring.access.source_monitor, "source monitor disabled");
        ensure!(
            !text.trim().is_empty() && text.chars().count() <= 160,
            "query must be 1–160 characters"
        );
        Ok(self.perspective.attribute(text, self.body.minute))
    }
    pub(crate) fn register_impression(&mut self, kind: Origin) {
        if !self.wiring.access.source_monitor {
            return;
        }
        let Some(item) = self.workspace.contents.iter().find(|e| e.origin == kind) else {
            return;
        };
        let now = self.body.minute;
        let cfg = &self.wiring.access;
        let cues = self.perspective.cues(
            &item.content,
            now,
            0.52 * item.clarity + 0.48 * item.strength,
            cfg.intention_cue,
        );
        let p = self.perspective.model.estimate(cues);
        let impression = Impression {
            minute: now,
            content: item.content.clone(),
            cues,
            p_external: p,
            judgment: Judgment::decide(p),
            tone: self.experience.tone().into(),
            valence: self.experience.valence,
            agency: self.experience.agency,
            action: None,
        };
        let view = &mut self.perspective;
        let matching = view
            .inquiry
            .as_ref()
            .is_some_and(|q| same(&q.content, &item.content) && now.saturating_sub(q.opened) < 20);
        if !matching && impression.judgment == Judgment::Uncertain {
            view.inquiry = Some(Inquiry {
                content: item.content.clone(),
                opened: now,
                requested: false,
            });
        } else if matching && impression.judgment != Judgment::Uncertain {
            view.inquiry = None;
        }
        view.impressions.push(impression);
        if view.impressions.len() > 48 {
            view.impressions.remove(0);
        }
        // Access provenance is used only after the prediction, as delayed
        // supervision. A mistake can never rewrite the external evidence store.
        if cfg.source_learning {
            view.lessons.push(Lesson {
                x: cues,
                predicted: p,
                observed: kind == Origin::External,
            });
            if view.lessons.len() > 128 {
                view.lessons.remove(0);
            }
        }
    }
    pub(crate) fn inquiry(&self) -> Option<&Inquiry> {
        self.perspective.inquiry.as_ref().filter(|q| {
            self.wiring.access.source_monitor
                && !q.requested
                && self.body.minute.saturating_sub(q.opened) < 20
        })
    }
    pub(crate) fn source_uncertainty(&self) -> f64 {
        if !self.wiring.access.source_monitor {
            return 0.;
        }
        self.perspective
            .latest(self.body.minute)
            .map_or(0., |r| 1. - (2. * r.p_external - 1.).abs())
    }
}
