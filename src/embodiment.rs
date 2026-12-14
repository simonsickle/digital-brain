//! A forward model of the agent's own immediate bodily consequences.
//! The model sees pre/post measures, never the functions that implement actions.
use crate::{Action, Brain, clamp};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const NEEDS: [&str; 6] = [
    "thirst",
    "hunger",
    "isolation",
    "distress",
    "fatigue",
    "tension",
];
pub type Needs = [f64; 6];

/// One regressor per channel predicts a proportional reduction of an existing need
/// plus a positive or negative offset. This permits actions that increase a need.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Effect {
    pub visits: u64,
    pub reduction: Needs,
    pub offset: Needs,
    pub mean_error: f64,
}
impl Effect {
    pub fn forecast(&self, before: Needs) -> Needs {
        std::array::from_fn(|i| clamp(before[i] * (1. - self.reduction[i]) + self.offset[i]))
    }
    fn fit(&mut self, observation: &PredictionError) {
        self.visits += 1;
        self.mean_error += (observation.mae - self.mean_error) / self.visits.min(12) as f64;
        for i in 0..NEEDS.len() {
            let x = observation.before[i];
            let error = observation.observed[i] - observation.expected[i];
            // Normalized LMS; most relief is proportional, so the intercept has a smaller prior.
            let gain = 0.48 / (x * x + 0.025);
            self.reduction[i] = (self.reduction[i] - gain * x * error).clamp(-1., 1.);
            self.offset[i] = (self.offset[i] + gain * 0.018 * error).clamp(-0.5, 0.5);
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PredictionError {
    pub minute: u64,
    pub action: Action,
    pub before: Needs,
    pub expected: Needs,
    pub observed: Needs,
    pub mae: f64,
    pub largest: String,
    pub maximum: f64,
    pub relief: f64,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Embodiment {
    pub effects: BTreeMap<Action, Effect>,
    pub last: Option<PredictionError>,
    pub uncertainty: f64,
}
impl Embodiment {
    pub fn needs(b: &Brain) -> Needs {
        [
            b.body.thirst,
            b.body.hunger,
            b.body.loneliness,
            clamp(
                0.5 * (b.affect.fear + b.affect.anger + b.affect.sadness)
                    + 0.4 * b.experience.social_pain
                    + 0.4 * b.experience.yearning,
            ),
            1. - b.body.energy,
            b.body.sympathetic,
        ]
    }
    pub fn predict(&self, action: Action, before: Needs) -> Needs {
        self.effects
            .get(&action)
            .map_or(before, |m| m.forecast(before))
    }
    /// Counterfactual comparison of available actions, discounted until experienced.
    pub fn value(&self, action: Action, before: Needs) -> f64 {
        let Some(m) = self.effects.get(&action) else {
            return 0.;
        };
        let predicted = m.forecast(before);
        let improvement = loss(before) - loss(predicted);
        improvement.clamp(-1., 1.) * m.visits as f64 / (m.visits as f64 + 2.) * (1. - m.mean_error)
    }
}
fn loss(x: Needs) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>()
}
impl Brain {
    pub(crate) fn predict_action(&self, action: Action) -> Option<PredictionError> {
        if !self.wiring.access.forward_model {
            return None;
        }
        let before = Embodiment::needs(self);
        Some(PredictionError {
            minute: self.body.minute,
            action,
            before,
            expected: self.embodiment.predict(action, before),
            observed: before,
            mae: 0.,
            largest: String::new(),
            maximum: 0.,
            relief: 0.,
        })
    }
    pub(crate) fn observe_action(&mut self, forecast: Option<PredictionError>) {
        let Some(mut p) = forecast else {
            return;
        };
        p.observed = Embodiment::needs(self);
        for (i, name) in NEEDS.iter().enumerate() {
            let e = (p.observed[i] - p.expected[i]).abs();
            p.mae += e / NEEDS.len() as f64;
            if e > p.maximum {
                p.maximum = e;
                p.largest = name.to_string();
            }
        }
        p.relief = loss(p.before) - loss(p.observed);
        let model = &mut self.embodiment;
        model.uncertainty += 0.28 * (p.maximum - model.uncertainty);
        model.effects.entry(p.action).or_default().fit(&p);
        // Immediate outcome only. No language, preference feedback or later events
        // are included in the learning target. A discrepancy is not a reward.
        let exp = &mut self.experience;
        exp.agency = clamp(exp.agency + 0.09 * ((1. - p.maximum) * p.relief - 0.42 * p.maximum));
        exp.activation = clamp(exp.activation + 0.12 * p.maximum);
        exp.valence = (exp.valence + 0.12 * p.relief - 0.035 * p.maximum).clamp(-1., 1.);
        model.last = Some(p);
    }
    pub(crate) fn act(&mut self, action: Action) {
        let pre = self.predict_action(action);
        self.enact(action);
        self.observe_action(pre);
    }
}
