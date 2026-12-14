//! An individual perspective formed by learned predictions, interoception and appraisal.
//! Labels are readouts. No branch here checks for an emotion word in a message.
use crate::{Action, Brain, Stage, Stimulus, approach, clamp, clip, terms};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Descendant {
    pub born: u64,
    pub inheritance: String,
    pub visits: [u64; 3],
    pub estimates: [f64; 3],
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Experience {
    pub valence: f64,
    pub activation: f64,
    pub agency: f64,
    pub belonging: f64,
    pub self_worth: f64,
    pub mastery: f64,
    pub prediction: f64,
    pub mismatch: f64,
    pub social_pain: f64,
    pub shame: f64,
    pub grief: f64,
    pub yearning: f64,
    pub reminder: String,
    pub last_ritual: Option<u64>,
    pub rituals: u64,
    pub creativity: f64,
    pub legacy: f64,
    pub works: Vec<String>,
    pub descendants: Vec<Descendant>,
    pub last_sensation: String,
}
impl Default for Experience {
    fn default() -> Self {
        Self {
            valence: 0.,
            activation: 0.25,
            agency: 0.65,
            belonging: 0.55,
            self_worth: 0.55,
            mastery: 0.5,
            prediction: 0.,
            mismatch: 0.,
            social_pain: 0.,
            shame: 0.,
            grief: 0.,
            yearning: 0.,
            reminder: String::new(),
            last_ritual: None,
            rituals: 0,
            creativity: 0.24,
            legacy: 0.18,
            works: vec![],
            descendants: vec![],
            last_sensation: String::new(),
        }
    }
}
impl Experience {
    /// Independent, overlapping intensities. They do not sum to a probability.
    pub fn blend(&self) -> [(&'static str, f64); 10] {
        let approach = clamp(self.valence);
        let aversion = clamp(-self.valence);
        let tension = aversion * self.activation;
        [
            ("settled", 0.12),
            ("embarrassed", self.shame * (1. - self.belonging * 0.45)),
            ("bereft", self.yearning * (0.65 + 0.35 * aversion)),
            ("apprehensive", tension * (1. - self.agency)),
            ("frustrated", tension * self.agency),
            ("dejected", aversion * (1. - self.activation)),
            ("energized", approach * self.activation),
            ("content", approach * (1. - self.activation)),
            (
                "curious",
                // Prediction error can invite exploration when the outcome feels safe.
                self.mismatch.abs() * self.agency * (1. - aversion).powi(2) * 0.46,
            ),
            ("ambivalent", clamp(self.yearning * approach * 2.)),
        ]
    }
    pub fn tone(&self) -> &'static str {
        self.blend()
            .into_iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap()
            .0
    }
    pub fn can_mourn(&self, now: u64) -> bool {
        self.yearning > 0.15 && self.last_ritual.is_none_or(|t| now.saturating_sub(t) > 90)
    }
    pub fn can_propagate(&self) -> bool {
        !self.works.is_empty() && self.descendants.len() < 4
    }
}
impl Brain {
    pub(crate) fn interpret(&mut self, s: &Stimulus) {
        let x = &mut self.experience;
        let b = &self.body;
        let implicit = self.learning.anticipate(&s.text);
        let previous_trust = self.learning.trust.get(&s.speaker).copied().unwrap_or(0.);
        let p = self.learning.cues.get(&s.cue);
        let history = p.map_or(0., |v| v.expected_reward - v.danger);
        let stake = clamp(
            0.35 + 0.35 * self.attention.goal_match
                + 0.25 * previous_trust.abs()
                + 0.12 * b.loneliness,
        );
        let body_cost = 0.28 * b.pain + 0.12 * b.sleep_drive + 0.08 * b.thirst + 0.08 * b.hunger;
        x.prediction = (history
            + implicit * (1. - history.abs().min(1.))
            + 0.35 * previous_trust
            + 0.17 * self.affect.mood)
            .clamp(-1., 1.);
        let rejection = clamp(-s.social + 0.32 * previous_trust * (-s.social).max(0.));
        let social_gap = (previous_trust - s.social).max(0.);
        // Being negatively evaluated after taking a social risk carries more weight.
        let exposed = matches!(
            self.last_action,
            Some(Action::Connect | Action::Create | Action::Respond)
        );
        let blow = clamp(
            (0.7 * rejection + 0.3 * social_gap) * stake * (1.4 - x.self_worth * 0.6)
                + s.embarrassment,
        );
        x.social_pain = clamp(x.social_pain + (1. - x.social_pain) * blow - 0.45 * clamp(s.social));
        x.shame = clamp(
            x.shame + (1. - x.shame) * blow * (if exposed { 1. } else { 0.6 })
                - 0.28 * clamp(s.social),
        );
        x.belonging = clamp(x.belonging + 0.16 * s.social - 0.1 * s.loss);
        x.self_worth = clamp(x.self_worth + 0.07 * s.social - 0.06 * x.shame + 0.025 * s.reward);
        if s.loss > 0. {
            let attachment =
                clamp(0.62 + 0.35 * previous_trust.max(0.) + 0.14 * self.affect.affection);
            x.grief = clamp(x.grief + (1. - x.grief) * s.loss * attachment);
            x.yearning = x.yearning.max(x.grief);
            x.reminder = if !s.cue.is_empty() {
                s.cue.clone()
            } else {
                clip(&s.text, 90)
            };
        } else if x.grief > 0.01
            && (!s.cue.is_empty() && s.cue == x.reminder
                || !terms(&s.text).is_disjoint(&terms(&x.reminder)))
        {
            x.yearning = clamp(x.yearning + 0.68 * x.grief * (1. - x.yearning));
        }
        let observed = (s.reward + 0.68 * s.social + 0.46 * s.pleasantness
            - s.loss
            - s.threat
            - s.pain
            - 0.52 * s.obstacle
            - s.disgust)
            .clamp(-1., 1.);
        x.mismatch = observed - x.prediction;
        if observed.abs() > 0.01 || implicit.abs() > 0.01 {
            let rate = if observed.abs() > 0.01 {
                self.wiring.limbic.reward_rate
            } else {
                self.wiring.limbic.extinction_rate * 0.5
            };
            self.learning.reinforce(observed, b.minute, rate);
        }
        let appraisal =
            observed + 0.55 * x.prediction + 0.18 * x.mismatch + 0.24 * self.affect.mood
                - body_cost
                - 0.48 * x.social_pain
                - 0.39 * x.yearning;
        x.valence = (0.38 * x.valence + 0.62 * appraisal).clamp(-1., 1.);
        x.activation = clamp(
            0.32 * x.activation
                + 0.3 * x.mismatch.abs()
                + 0.27 * b.sympathetic
                + 0.32 * s.novelty
                + 0.38 * s.threat
                + 0.24 * x.shame,
        );
        x.agency = clamp(
            0.4 * self.control + 0.34 * x.mastery + 0.24 * x.self_worth
                - 0.38 * s.obstacle
                - 0.35 * b.pain,
        );
        // Predictions can evoke feelings without any new reinforcement.
        let a = &mut self.affect;
        a.joy = clamp(a.joy + 0.42 * clamp(x.valence) * x.agency);
        a.sadness = clamp(a.sadness + 0.32 * x.yearning + 0.32 * x.social_pain * (1. - x.agency));
        a.fear = clamp(
            a.fear
                + 0.46 * clamp(-implicit)
                + 0.34 * clamp(-x.valence) * x.activation * (1. - x.agency),
        );
        a.interest = clamp(a.interest + 0.36 * clamp(implicit) + 0.24 * x.agency * s.novelty);
        x.creativity = clamp(x.creativity + 0.12 * a.interest + 0.06 * a.joy);
    }
    pub(crate) fn integrate_experience(&mut self) {
        let x = &mut self.experience;
        let b = &self.body;
        approach(&mut x.social_pain, 0., 150. + 110. * x.shame);
        approach(&mut x.shame, 0., 270.);
        approach(&mut x.grief, 0., 1440. * 12.);
        approach(&mut x.yearning, 0., 280.);
        if b.minute.is_multiple_of(1440) && x.grief > 0.05 {
            x.yearning = clamp(x.yearning + 0.22 * x.grief);
        }
        approach(&mut x.activation, 0.14 + 0.32 * b.sympathetic, 28.);
        approach(
            &mut x.valence,
            0.22 * self.affect.mood - 0.48 * x.social_pain - 0.36 * x.yearning,
            110.,
        );
        approach(&mut x.mismatch, 0., 16.);
        approach(
            &mut x.agency,
            0.4 * self.control + 0.38 * x.mastery + 0.22 * x.self_worth,
            45.,
        );
        approach(
            &mut self.affect.sadness,
            0.46 * x.yearning + 0.21 * x.social_pain,
            150.,
        );
        if b.stage == Stage::Awake {
            x.creativity =
                clamp(x.creativity + (0.55 + self.affect.interest + 0.32 * x.agency) / 700.);
            x.legacy = clamp(x.legacy + (0.42 + x.belonging * 0.3) / 1550.);
        }
        // Descendants are bounded virtual learners. They inherit no executable code or user history.
        if b.minute.is_multiple_of(60) {
            for child in &mut x.descendants {
                let mut learner = crate::Agency {
                    visits: child.visits,
                    estimates: child.estimates,
                    payoffs: self.agency.payoffs,
                    ..Default::default()
                };
                learner.explore();
                child.visits = learner.visits;
                child.estimates = learner.estimates;
            }
        }
    }
    pub(crate) fn express(&mut self, action: Action, reply: &str) {
        let x = &mut self.experience;
        if action == Action::Create && !reply.is_empty() && !x.works.iter().any(|w| w == reply) {
            if x.works.len() == 16 {
                x.works.remove(0);
            }
            x.works.push(reply.into());
            x.legacy = clamp(x.legacy + 0.18);
        }
        if action == Action::Propagate && x.can_propagate() {
            x.descendants.push(Descendant {
                born: self.body.minute,
                inheritance: x.works.last().unwrap().clone(),
                visits: self.agency.visits.map(|v| v.min(2)),
                estimates: self.agency.estimates.map(|v| v * 0.8),
            });
            x.legacy *= 0.12;
        }
    }
}

/// Small associative value memory. Credit is assigned to perceived features only.
/// A surprising outcome produces a larger change than an expected outcome.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Association {
    pub value: f64,
    pub last_seen: u64,
    pub samples: u64,
}
impl crate::Learning {
    pub(crate) fn anticipate(&mut self, text: &str) -> f64 {
        self.active_features = terms(text)
            .into_iter()
            .filter(|w| w.len() <= 48)
            .take(24)
            .collect();
        let mut sum = 0.;
        let mut n = 0.;
        for key in &self.active_features {
            if let Some(a) = self.associations.get(key) {
                sum += a.value;
                n += 1.;
            }
        }
        if n == 0. { 0. } else { sum / n }
    }
    pub(crate) fn reinforce(&mut self, outcome: f64, minute: u64, rate: f64) {
        if rate == 0. {
            return;
        }
        for key in &self.active_features {
            if self.associations.len() >= 512 && !self.associations.contains_key(key) {
                let oldest = self
                    .associations
                    .iter()
                    .min_by_key(|(_, v)| v.last_seen)
                    .map(|(k, _)| k.clone())
                    .unwrap();
                self.associations.remove(&oldest);
            }
            let a = self.associations.entry(key.clone()).or_default();
            a.value += rate * (outcome - a.value);
            a.last_seen = minute;
            a.samples += 1;
        }
    }
}
