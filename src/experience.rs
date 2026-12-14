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
    /// Short-lived response to a gap in knowledge. The notebook holds
    /// the durable question and the original numerical assessment.
    #[serde(default)]
    pub information_gap: f64,
    pub social_pain: f64,
    #[serde(default)]
    pub concern: f64,
    #[serde(default)]
    pub resonance: f64,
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
            information_gap: 0.,
            social_pain: 0.,
            concern: 0.,
            resonance: 0.,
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
    fn openness_to_exploration(&self) -> f64 {
        self.agency * (1. - clamp(-self.valence)).powi(2)
    }
    /// Independent, overlapping intensities. They do not sum to a probability.
    pub fn blend(&self) -> [(&'static str, f64); 11] {
        let approach = clamp(self.valence);
        let aversion = clamp(-self.valence);
        let tension = aversion * self.activation;
        [
            ("settled", 0.12),
            ("concerned", self.concern * (0.75 + 0.25 * self.belonging)),
            ("embarrassed", self.shame * (1. - self.belonging * 0.45)),
            ("bereft", self.yearning * (0.65 + 0.35 * aversion)),
            ("apprehensive", tension * (1. - self.agency)),
            ("frustrated", tension * self.agency),
            ("dejected", aversion * (1. - self.activation)),
            ("energized", approach * self.activation),
            ("content", approach * (1. - self.activation)),
            (
                "curious",
                // A surprise and an unresolved answer can both invite
                // exploration. They share the same control and safety gate.
                clamp(0.46 * self.mismatch.abs() + self.information_gap)
                    * self.openness_to_exploration(),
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
    pub(crate) fn encoding_interest(&self, curiosity: f64) -> f64 {
        let available = (1. - self.body.alarm) * self.control;
        clamp(curiosity * self.wiring.limbic.curiosity_gain * available)
    }

    /// Mark the question itself, never the candidate text. Called once
    /// on synchronous delivery or once when a live response is accepted.
    pub(crate) fn notice_uncertainty(&mut self) {
        let Some(a) = &self.self_model.latest else {
            return;
        };
        if a.forecast.review || a.graded.is_some() || a.evidence == crate::Evidence::Deferred {
            return;
        }
        let Some(j) = a.assessment else { return };
        self.notebook.notice_familiarity(a, &self.memory);
        // A picture can leave the same feeling of unresolved information
        // as a verbal question. Its remedy is a label, never a text search.
        let open_view = a.forecast.domain == crate::self_model::Domain::Vision
            && j.basis == crate::confidence::Basis::Appearance
            && self.sight.current().is_some();
        let interest = if open_view {
            j.curiosity
        } else if let Some(g) = self
            .notebook
            .gaps()
            .iter()
            .find(|g| g.question.eq_ignore_ascii_case(a.question.trim()))
        {
            // A missing detail can make even an unanswered question
            // salient. This must not change the original answer score.
            g.interest()
        } else {
            return;
        };
        let intensity = self.encoding_interest(interest);
        let Some(e) = self.memory.working.last_mut() else {
            return;
        };
        if e.minute != a.minute || e.text != a.question || intensity == 0. {
            return;
        }
        let x = &mut self.experience;
        let activation = 0.7 * intensity;
        x.information_gap = x.information_gap.max(activation);
        let interest = activation * x.openness_to_exploration();
        self.affect.interest += (1. - self.affect.interest) * 0.5 * interest;
        e.salience += (1. - e.salience) * 0.6 * interest;
    }

    /// Give a matching observation one chance to compete more strongly
    /// for retention. Multiple questions cannot stack bonuses on one turn.
    pub(crate) fn notice_evidence(&mut self) {
        let curiosity = self
            .notebook
            .gaps()
            .iter()
            .filter(|g| g.observation == Some(self.body.minute))
            .filter_map(|g| g.assessment.map(|j| j.curiosity))
            .fold(0., f64::max);
        if curiosity == 0. {
            return;
        }
        let interest =
            self.encoding_interest(curiosity) * self.experience.openness_to_exploration();
        if let Some(e) = self.memory.working.last_mut()
            && e.minute == self.body.minute
            && e.speaker.as_deref() == Some("")
        {
            e.salience += (1. - e.salience) * 0.42 * interest;
        }
    }

    pub(crate) fn interpret(&mut self, s: &Stimulus) {
        let implicit = self.learning.anticipate(&s.text);
        let trace = crate::AppraisalTrace::capture(self, s, implicit);
        let reading = trace.evaluate_all();
        self.appraisal = Some(trace);
        let x = &mut self.experience;
        reading.apply(x);
        if s.loss > 0. {
            x.reminder = if !s.cue.is_empty() {
                s.cue.clone()
            } else {
                clip(&s.text, 90)
            };
        }
        let observed = reading.observed;
        if observed.abs() > 0.01 || implicit.abs() > 0.01 {
            let rate = if observed.abs() > 0.01 {
                self.wiring.limbic.reward_rate
            } else {
                self.wiring.limbic.extinction_rate * 0.5
            };
            self.learning.reinforce(observed, self.body.minute, rate);
        }
        // Predictions can evoke feelings without any new reinforcement.
        let a = &mut self.affect;
        // Shared affect can change mood even in the absence of personal
        // reinforcement. Its magnitude comes from the social appraisal.
        let shared = 0.64 * x.resonance;
        a.joy = clamp(a.joy + 0.42 * clamp(x.valence) * x.agency + clamp(shared));
        a.sadness = clamp(
            a.sadness + 0.32 * x.yearning + 0.32 * x.social_pain * (1. - x.agency) + clamp(-shared),
        );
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
        approach(&mut x.concern, 0., 90.);
        approach(&mut x.resonance, 0., 15.);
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
        approach(&mut x.information_gap, 0., 12.);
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
