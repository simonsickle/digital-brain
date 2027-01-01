//! The same numeric transition serves an admitted event and a retrospective
//! contrast. Only the former can change memory, reinforcement or the clock.
use crate::{Action, Brain, Experience, Stimulus, clamp, terms};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, Default, PartialEq)]
pub struct Feelings {
    pub valence: f64,
    pub activation: f64,
    pub agency: f64,
    pub social_pain: f64,
    pub shame: f64,
    pub grief: f64,
    pub yearning: f64,
    #[serde(default)]
    pub concern: f64,
}

impl From<&Experience> for Feelings {
    fn from(x: &Experience) -> Self {
        Self {
            valence: x.valence,
            activation: x.activation,
            agency: x.agency,
            social_pain: x.social_pain,
            shame: x.shame,
            grief: x.grief,
            yearning: x.yearning,
            concern: x.concern,
        }
    }
}

impl Feelings {
    pub fn values(self) -> [f64; 8] {
        [
            self.valence,
            self.activation,
            self.agency,
            self.social_pain,
            self.shame,
            self.grief,
            self.yearning,
            self.concern,
        ]
    }
    fn accumulate(&mut self, with: Self, without: Self, weight: f64) {
        let components = [
            &mut self.valence,
            &mut self.activation,
            &mut self.agency,
            &mut self.social_pain,
            &mut self.shame,
            &mut self.grief,
            &mut self.yearning,
            &mut self.concern,
        ];
        for ((out, a), b) in components
            .into_iter()
            .zip(with.values())
            .zip(without.values())
        {
            *out += (a - b) * weight;
        }
    }
}

/// A factor is an intervention on the appraisal's immediate inputs. All
/// upstream processes, including selective attention, have already happened.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Factor {
    Body,
    History,
    Mood,
    Social,
    Loss,
    Threat,
    Reward,
    Novelty,
}
const FACTORS: [Factor; 8] = [
    Factor::Body,
    Factor::History,
    Factor::Mood,
    Factor::Social,
    Factor::Loss,
    Factor::Threat,
    Factor::Reward,
    Factor::Novelty,
];
const ALL: usize = (1 << FACTORS.len()) - 1;

impl Factor {
    fn label(self) -> &'static str {
        match self {
            Self::Body => "body signals",
            Self::History => "learned expectations",
            Self::Mood => "prior mood and affection",
            Self::Social => "social cues",
            Self::Loss => "loss or a reminder",
            Self::Threat => "threat, disgust or obstruction",
            Self::Reward => "reward and pleasantness",
            Self::Novelty => "novelty",
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Signals {
    body_pain: f64,
    body_sleep_drive: f64,
    body_hunger: f64,
    body_thirst: f64,
    body_loneliness: f64,
    body_sympathetic: f64,
    pain: f64,
    previous_trust: f64,
    history: f64,
    implicit: f64,
    mood: f64,
    affection: f64,
    social: f64,
    #[serde(default)]
    other: f64,
    embarrassment: f64,
    loss: f64,
    reminder: bool,
    threat: f64,
    obstacle: f64,
    disgust: f64,
    pleasantness: f64,
    reward: f64,
    novelty: f64,
}

impl Signals {
    fn remove(&mut self, factor: Factor) {
        match factor {
            Factor::Body => {
                self.body_pain = 0.;
                self.body_sleep_drive = 0.;
                self.body_hunger = 0.;
                self.body_thirst = 0.;
                self.body_loneliness = 0.;
                self.body_sympathetic = 0.;
                self.pain = 0.;
            }
            Factor::History => {
                self.previous_trust = 0.;
                self.history = 0.;
                self.implicit = 0.;
            }
            Factor::Mood => {
                self.mood = 0.;
                self.affection = 0.;
            }
            Factor::Social => {
                self.social = 0.;
                self.other = 0.;
                self.embarrassment = 0.;
            }
            Factor::Loss => {
                self.loss = 0.;
                self.reminder = false;
            }
            Factor::Threat => {
                self.threat = 0.;
                self.obstacle = 0.;
                self.disgust = 0.;
            }
            Factor::Reward => {
                self.reward = 0.;
                self.pleasantness = 0.;
            }
            Factor::Novelty => self.novelty = 0.,
        }
    }
}

/// One bounded, numeric record. No stimulus text, cue, identity or prediction
/// from a later observation is needed to reconstruct this transition.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct AppraisalTrace {
    minute: u64,
    before: Feelings,
    goal_match: f64,
    exposed: bool,
    mastery: f64,
    self_worth: f64,
    belonging: f64,
    control: f64,
    #[serde(default)]
    disclosure: bool,
    signals: Signals,
}

pub(crate) struct Reading {
    feelings: Feelings,
    self_worth: f64,
    belonging: f64,
    prediction: f64,
    mismatch: f64,
    resonance: f64,
    pub(crate) observed: f64,
}

impl Reading {
    pub(crate) fn apply(&self, x: &mut Experience) {
        let f = self.feelings;
        x.valence = f.valence;
        x.activation = f.activation;
        x.agency = f.agency;
        x.social_pain = f.social_pain;
        x.shame = f.shame;
        x.grief = f.grief;
        x.yearning = f.yearning;
        x.concern = f.concern;
        x.resonance = self.resonance;
        x.prediction = self.prediction;
        x.mismatch = self.mismatch;
        x.belonging = self.belonging;
        x.self_worth = self.self_worth;
    }
}

impl AppraisalTrace {
    pub(crate) fn capture(brain: &Brain, s: &Stimulus, implicit: f64) -> Self {
        let x = &brain.experience;
        let b = &brain.body;
        let previous_trust = brain.learning.trust.get(&s.speaker).copied().unwrap_or(0.);
        let history = brain
            .learning
            .cues
            .get(&s.cue)
            .map_or(0., |v| v.expected_reward - v.expected_danger(b.minute));
        let reminder = s.loss == 0.
            && x.grief > 0.01
            && (!s.cue.is_empty() && s.cue == x.reminder
                || !terms(&s.text).is_disjoint(&terms(&x.reminder)));
        Self {
            minute: b.minute,
            before: x.into(),
            goal_match: brain.attention.goal_match,
            exposed: matches!(
                brain.last_action,
                Some(Action::Connect | Action::Create | Action::Respond)
            ),
            mastery: x.mastery,
            self_worth: x.self_worth,
            belonging: x.belonging,
            control: brain.control,
            disclosure: s.expression.is_some() && s.social == 0.,
            signals: Signals {
                other: s.expression.map_or(0., |e| e.valence()) * brain.wiring.limbic.empathy_gain,
                body_pain: b.pain,
                body_sleep_drive: b.sleep_drive,
                body_hunger: b.hunger,
                body_thirst: b.thirst,
                body_loneliness: b.loneliness,
                body_sympathetic: b.sympathetic,
                pain: s.pain,
                previous_trust,
                history,
                implicit,
                mood: brain.affect.mood,
                affection: brain.affect.affection,
                social: s.social,
                embarrassment: s.embarrassment,
                loss: s.loss,
                reminder,
                threat: s.threat,
                obstacle: s.obstacle,
                disgust: s.disgust,
                pleasantness: s.pleasantness,
                reward: s.reward,
                novelty: s.novelty,
            },
        }
    }

    pub fn validate(&self, now: u64) -> Result<()> {
        let s = self.signals;
        let normalized = [
            self.goal_match,
            self.mastery,
            self.self_worth,
            self.belonging,
            self.control,
            s.body_pain,
            s.body_sleep_drive,
            s.body_hunger,
            s.body_thirst,
            s.body_loneliness,
            s.body_sympathetic,
            s.pain,
            s.affection,
            s.embarrassment,
            s.loss,
            s.threat,
            s.obstacle,
            s.disgust,
            s.novelty,
        ];
        let signed = [
            self.before.valence,
            s.previous_trust,
            s.implicit,
            s.mood,
            s.social,
            s.pleasantness,
            s.reward,
        ];
        ensure!(
            self.minute <= now
                && normalized
                    .into_iter()
                    .chain(self.before.values().into_iter().skip(1))
                    .all(|v| (0.0..=1.).contains(&v))
                && signed.into_iter().all(|v| (-1.0..=1.).contains(&v))
                && (-2.0..=1.).contains(&s.history)
                && (-3.0..=3.).contains(&s.other)
                && !(s.reminder && s.loss > 0.),
            "invalid appraisal trace"
        );
        Ok(())
    }

    pub(crate) fn evaluate_all(&self) -> Reading {
        self.evaluate(self.signals)
    }

    fn evaluate(&self, s: Signals) -> Reading {
        let mut x = self.before;
        let mut self_worth = self.self_worth;
        let mut belonging = self.belonging;
        let Signals {
            history,
            implicit,
            previous_trust,
            ..
        } = s;
        let stake = clamp(
            0.35 + 0.35 * self.goal_match + 0.25 * previous_trust.abs() + 0.12 * s.body_loneliness,
        );
        let body_cost = 0.28 * s.body_pain
            + 0.12 * s.body_sleep_drive
            + 0.08 * s.body_thirst
            + 0.08 * s.body_hunger;
        let prediction = (history
            + implicit * (1. - history.abs().min(1.))
            + 0.35 * previous_trust
            + 0.17 * s.mood)
            .clamp(-1., 1.);
        let rejection = clamp(-s.social + 0.32 * previous_trust * (-s.social).max(0.));
        // Hearing a disclosure from someone trusted need not imply they
        // evaluated me less positively than I expected.
        let social_gap = if self.disclosure {
            0.
        } else {
            (previous_trust - s.social).max(0.)
        };
        let relationship = 0.39 + 0.25 * previous_trust + 0.18 * s.affection + 0.16 * belonging;
        let resonance = (s.other * relationship * (1. - 0.35 * s.body_sympathetic)).clamp(-1., 1.);
        x.concern =
            clamp(x.concern + (1. - x.concern) * clamp(-resonance) - 0.2 * clamp(resonance));
        // Being negatively evaluated after taking a social risk carries more weight.
        let exposed = self.exposed;
        let blow = clamp(
            (0.7 * rejection + 0.3 * social_gap) * stake * (1.4 - self_worth * 0.6)
                + s.embarrassment,
        );
        x.social_pain = clamp(x.social_pain + (1. - x.social_pain) * blow - 0.45 * clamp(s.social));
        x.shame = clamp(
            x.shame + (1. - x.shame) * blow * (if exposed { 1. } else { 0.6 })
                - 0.28 * clamp(s.social),
        );
        belonging = clamp(belonging + 0.16 * s.social - 0.1 * s.loss);
        self_worth = clamp(self_worth + 0.07 * s.social - 0.06 * x.shame + 0.025 * s.reward);
        if s.loss > 0. {
            let attachment = clamp(0.62 + 0.35 * previous_trust.max(0.) + 0.14 * s.affection);
            x.grief = clamp(x.grief + (1. - x.grief) * s.loss * attachment);
            x.yearning = x.yearning.max(x.grief);
        } else if s.reminder {
            x.yearning = clamp(x.yearning + 0.68 * x.grief * (1. - x.yearning));
        }
        let observed = (s.reward + 0.68 * s.social + 0.46 * s.pleasantness
            - s.loss
            - s.threat
            - s.pain
            - 0.52 * s.obstacle
            - s.disgust)
            .clamp(-1., 1.);
        let mismatch = observed - prediction;
        let appraisal = observed + 0.55 * prediction + 0.18 * mismatch + 0.24 * s.mood
            - body_cost
            - 0.48 * x.social_pain
            - 0.39 * x.yearning
            + 0.72 * resonance;
        x.valence = (0.38 * x.valence + 0.62 * appraisal).clamp(-1., 1.);
        x.activation = clamp(
            0.32 * x.activation
                + 0.3 * mismatch.abs()
                + 0.27 * s.body_sympathetic
                + 0.32 * s.novelty
                + 0.38 * s.threat
                + 0.24 * x.shame,
        );
        x.agency = clamp(
            0.4 * self.control + 0.34 * self.mastery + 0.24 * self_worth
                - 0.38 * s.obstacle
                - 0.35 * s.body_pain,
        );
        Reading {
            feelings: x,
            self_worth,
            belonging,
            prediction,
            mismatch,
            resonance,
            observed,
        }
    }

    pub(crate) fn explain(&self, now: u64, current: &Experience) -> FeelingReport {
        // Evaluate each coalition once. No clones of live memory, action
        // selection, learning, random draws or model calls in these replays.
        let outcomes: Vec<Feelings> = (0..=ALL)
            .map(|mask| {
                let mut s = self.signals;
                for (index, factor) in FACTORS.into_iter().enumerate() {
                    if mask & (1 << index) == 0 {
                        s.remove(factor);
                    }
                }
                self.evaluate(s).feelings
            })
            .collect();

        // For a factor i and a subset S of the others, the fraction of all
        // orders with exactly S before i is 1 / (n * choose(n - 1, |S|)).
        let n = FACTORS.len();
        let mut weights = [1.0 / FACTORS.len() as f64; FACTORS.len()];
        for k in 1..n {
            weights[k] = weights[k - 1] * k as f64 / (n - k) as f64;
        }
        let factors = std::array::from_fn(|index| {
            let bit = 1 << index;
            let mut contribution = Feelings::default();
            for mask in 0..=ALL {
                if mask & bit == 0 {
                    contribution.accumulate(
                        outcomes[mask | bit],
                        outcomes[mask],
                        weights[mask.count_ones() as usize],
                    );
                }
            }
            Effect {
                factor: FACTORS[index],
                contribution,
                without: outcomes[ALL ^ bit],
            }
        });
        FeelingReport {
            minute: self.minute,
            elapsed: now.saturating_sub(self.minute),
            before: self.before,
            neutral: outcomes[0],
            experienced: outcomes[ALL],
            current: current.into(),
            factors,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Effect {
    pub factor: Factor,
    /// Order-averaged marginal change. These changes add up across factors.
    pub contribution: Feelings,
    /// Absolute reading with just this group removed from the real inputs.
    pub without: Feelings,
}

#[derive(Clone, Debug, Serialize)]
pub struct FeelingReport {
    pub minute: u64,
    pub elapsed: u64,
    pub before: Feelings,
    /// All eight groups absent, previous experience and control held fixed.
    pub neutral: Feelings,
    /// Instant of appraisal, before subsequent action and time integration.
    pub experienced: Feelings,
    pub current: Feelings,
    pub factors: [Effect; FACTORS.len()],
}

impl FeelingReport {
    pub fn describe(&self) -> String {
        const NAMES: [&str; 8] = [
            "valence",
            "activation",
            "sense of control",
            "social pain",
            "shame",
            "grief",
            "yearning",
            "concern",
        ];
        let (effect, dim, share) = self
            .factors
            .iter()
            .flat_map(|effect| {
                effect
                    .contribution
                    .values()
                    .into_iter()
                    .enumerate()
                    .map(move |(index, v)| (effect, index, v))
            })
            .max_by(|a, b| a.2.abs().total_cmp(&b.2.abs()))
            .unwrap();
        if share.abs() < 0.005 {
            return format!(
                "At minute {} no single input made a noticeable contribution to my last appraisal.",
                self.minute
            );
        }
        let name = NAMES[dim];
        let reading = |feelings: Feelings| {
            let v = feelings.values()[dim];
            if v.abs() < 0.005 { 0. } else { v }
        };
        let then = reading(self.experienced);
        let without = reading(effect.without);
        let now = reading(self.current);
        let mut message = format!(
            "At minute {}, {} contributed {share:+.2} to my {name} across the comparisons. It was {then:.2} at that instant",
            self.minute,
            effect.factor.label()
        );
        if (without - then).abs() < 0.005 {
            message.push_str(". Removing that input alone would have made little difference");
        } else {
            message.push_str(&format!(
                " and would have been {without:.2} without that input"
            ));
        }
        message.push_str(&format!(". My {name} is now {now:.2}."));
        message
    }
}
