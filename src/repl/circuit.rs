//! A sparse, signed projection from measured pre-action signals to the
//! competition tier. No paths back to sensory evidence or the reflex gate.
use super::pathways::{Drive, Growth, Pathways, Plasticity};
use crate::{Action, Brain};
use anyhow::{Result, ensure};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const MAX_LINKS: usize = 64;
pub(super) const ACTIONS: usize = crate::PLASTIC_ACTIONS.len();

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum Signal {
    Fear,
    Anger,
    Sadness,
    Interest,
    Surprise,
    Affection,
    Joy,
    Disgust,
    Concern,
    Grief,
    Yearning,
    Shame,
    SocialPain,
    Agency,
    Energy,
    Hunger,
    Thirst,
    Loneliness,
    Pain,
    SleepDrive,
    Arousal,
    Dopamine,
    Oxytocin,
    Cortisol,
    Control,
    GoalMatch,
    Confidence,
    Curiosity,
    Ambiguity,
    Familiarity,
    Internal,
    External,
}
pub(super) const SIGNALS: usize = Signal::External as usize + 1;

pub type Signals = BTreeMap<Signal, f64>;

impl Signal {
    /// Both ranking and inspection use this normalization.
    pub fn read(brain: &Brain, internal: bool) -> Signals {
        use Signal::*;
        let a = &brain.affect;
        let b = &brain.body;
        let c = &brain.chemistry;
        let focus = brain.notebook.focus();
        [
            (Fear, a.fear),
            (Anger, a.anger),
            (Sadness, a.sadness),
            (Interest, a.interest),
            (Surprise, a.surprise),
            (Affection, a.affection),
            (Joy, a.joy),
            (Disgust, a.disgust),
            (Concern, brain.experience.concern),
            (Grief, brain.experience.grief),
            (Yearning, brain.experience.yearning),
            (Shame, brain.experience.shame),
            (SocialPain, brain.experience.social_pain),
            (Agency, brain.experience.agency),
            (Energy, b.energy),
            (Hunger, b.hunger),
            (Thirst, b.thirst),
            (Loneliness, b.loneliness),
            (Pain, b.pain),
            (SleepDrive, b.sleep_drive),
            (Arousal, b.arousal),
            (Dopamine, c.dopamine),
            (Oxytocin, c.oxytocin),
            (Cortisol, c.cortisol),
            (Control, brain.control),
            (GoalMatch, brain.attention.goal_match),
            (
                Confidence,
                brain.assessment().and_then(|j| j.score).unwrap_or_default(),
            ),
            (
                Curiosity,
                focus
                    .filter(|g| g.assessment.is_some())
                    .map_or(0., |g| g.interest()),
            ),
            (
                Ambiguity,
                focus
                    .and_then(|g| g.ambiguity)
                    .map_or(0., |v| v.probability),
            ),
            (
                Familiarity,
                focus
                    .and_then(|g| g.familiarity)
                    .map_or(0., |v| v.intensity()),
            ),
            (Internal, f64::from(internal)),
            (External, f64::from(!internal)),
        ]
        .into_iter()
        .map(|(key, v)| (key, if v.is_finite() { crate::clamp(v) } else { 0. }))
        .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Link {
    pub from: Signal,
    pub to: Action,
    pub weight: f64,
    /// Human edits are fixed unless explicitly made trainable.
    #[serde(default)]
    pub plastic: bool,
}

impl Link {
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            self.to != Action::Orient,
            "orient is reserved for interrupts"
        );
        ensure!(
            (-1.0..=1.0).contains(&self.weight),
            "link weight must be in [-1,1]"
        );
        Ok(())
    }
}

/// The original inputs and weights used for this decision, even if later
/// feedback changes the circuit. Absent for forced decisions and idle circuits.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Trace {
    pub signals: Signals,
    pub links: Vec<Link>,
    /// Links the brain grew for itself, with the inputs they respond to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grown: Option<Drive>,
}

impl Trace {
    pub fn contribution(&self, link: &Link) -> f64 {
        self.signals.get(&link.from).copied().unwrap_or_default() * link.weight
    }

    pub fn bias(&self, target: Action) -> f64 {
        self.biases()[target as usize]
    }

    /// Every target in one pass, indexed by action. Each sum still adds its
    /// links in stored order.
    pub(crate) fn biases(&self) -> [f64; ACTIONS] {
        let mut inputs = [0.; SIGNALS];
        for (&signal, &x) in &self.signals {
            inputs[signal as usize] = x;
        }
        let mut sums = [0.0_f64; ACTIONS];
        for link in &self.links {
            sums[link.to as usize] += inputs[link.from as usize] * link.weight;
        }
        if let Some(grown) = &self.grown {
            for (sum, x) in sums.iter_mut().zip(grown.biases()) {
                *sum += x;
            }
        }
        sums.map(|x| x.clamp(-1., 1.))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Eligibility {
    action: Action,
    signals: Signals,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    grown: Option<Drive>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Change {
    pub from: Signal,
    pub activation: f64,
    /// A new edge has no previous weight.
    pub before: Option<f64>,
    pub after: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Update {
    pub action: Action,
    pub pulse: f64,
    pub changes: Vec<Change>,
    /// Usual payoff of the action before and after, for grown pathways.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payoff: Option<[f64; 2]>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct State {
    links: Vec<Link>,
    learning: bool,
    updates: u64,
    last: Option<Update>,
    eligible: Option<Eligibility>,
    #[serde(skip_serializing_if = "Pathways::is_empty")]
    grown: Pathways,
}

/// Validated on deserialization, including library use outside the CLI. An
/// empty circuit neither allocates a trace nor changes the original scores.
#[derive(Clone, Debug, Default, Serialize)]
#[serde(transparent)]
pub struct Circuit(State);

impl<'de> Deserialize<'de> for Circuit {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let circuit = Self(State::deserialize(d)?);
        circuit.validate().map_err(serde::de::Error::custom)?;
        Ok(circuit)
    }
}

impl Circuit {
    pub fn validate(&self) -> Result<()> {
        let state = &self.0;
        ensure!(state.links.len() <= MAX_LINKS, "too many links");
        let mut keys = BTreeSet::new();
        for link in &state.links {
            link.validate()?;
            ensure!(keys.insert((link.from, link.to)), "duplicate link");
        }
        state.grown.validate()?;
        if let Some(e) = &state.eligible {
            ensure!(
                state.learning
                    && e.action != Action::Orient
                    && e.signals.values().all(|x| (0.0..=1.0).contains(x))
                    && e.grown
                        .iter()
                        .flat_map(|g| g.drive.values())
                        .all(|x| (-1.0..=1.0).contains(x)),
                "invalid eligibility trace"
            );
        }
        if let Some(u) = &state.last {
            ensure!(
                u.action != Action::Orient
                    && (-0.4..=0.6).contains(&u.pulse)
                    && u.changes.len() <= 2 * MAX_LINKS
                    && (u.payoff.is_some() || !u.changes.is_empty())
                    && u.payoff.iter().flatten().all(|x| (-1.0..=1.0).contains(x))
                    && u.changes.iter().all(|change| {
                        (0.0..=1.0).contains(&change.activation)
                            && change.before.is_none_or(|x| (-1.0..=1.0).contains(&x))
                            && (-1.0..=1.0).contains(&change.after)
                    }),
                "invalid circuit update"
            );
        }
        Ok(())
    }

    /// Links set by the operator or grown by the original rule.
    pub fn links(&self) -> &[Link] {
        &self.0.links
    }

    /// Links the brain grew for itself, in conversation and in thought.
    pub fn grown(&self) -> [&[Link]; 2] {
        self.0.grown.links()
    }

    pub fn updates(&self) -> u64 {
        self.0.updates
    }

    pub fn last_update(&self) -> Option<&Update> {
        self.0.last.as_ref()
    }

    pub fn learning(&self) -> bool {
        self.0.learning
    }

    pub fn set_learning(&mut self, enabled: bool) {
        if self.0.learning != enabled {
            self.0.eligible = None;
            self.0.learning = enabled;
        }
    }

    /// Insert or replace a projection. An explicit edit invalidates reward
    /// credit for the previous topology.
    pub fn link(&mut self, link: Link) -> Result<()> {
        link.validate()?;
        let edges = &mut self.0.links;
        if let Some(existing) = edges
            .iter_mut()
            .find(|l| l.from == link.from && l.to == link.to)
        {
            *existing = link;
        } else {
            ensure!(edges.len() < MAX_LINKS, "circuit full ({MAX_LINKS} links)");
            edges.push(link);
        }
        self.0.grown.unlink(link.from, link.to);
        self.0.eligible = None;
        Ok(())
    }

    pub fn unlink(&mut self, from: Signal, to: Action) -> Result<()> {
        let edges = &mut self.0.links;
        let count = edges.len();
        edges.retain(|l| (l.from, l.to) != (from, to));
        let removed = edges.len() < count;
        ensure!(self.0.grown.unlink(from, to) || removed, "no such link");
        self.0.eligible = None;
        Ok(())
    }

    pub fn evaluate(&self, brain: &Brain, internal: bool) -> Option<Trace> {
        let state = &self.0;
        let grown = !state.grown.is_empty();
        (state.learning || grown || !state.links.is_empty()).then(|| {
            let signals = Signal::read(brain, internal);
            let model = &brain.wiring.plasticity;
            let learning = state.learning && model.growth == Growth::Evidence;
            Trace {
                grown: (grown || learning).then(|| state.grown.drive(model, &signals, learning)),
                links: state.links.clone(),
                signals,
            }
        })
    }

    pub(crate) fn select(&mut self, model: &Plasticity, action: Action, trace: Option<&Trace>) {
        let state = &mut self.0;
        state.eligible = trace
            .filter(|_| state.learning && action != Action::Orient)
            .map(|t| Eligibility {
                action,
                signals: t.signals.clone(),
                grown: t.grown.clone(),
            });
        if let Some(e) = &state.eligible
            && model.growth == Growth::Evidence
        {
            state.grown.notice(model, action, &e.signals);
        }
    }

    /// Housekeeping at the start of each period of deep sleep.
    pub(crate) fn sleep(&mut self, model: &Plasticity) {
        if self.0.learning {
            self.0.grown.sleep(model);
        }
    }

    /// One measured outcome or a single explicit preference. Keep the trace
    /// until the next selection so a human can also reward an autonomous act.
    pub(crate) fn reinforce(&mut self, model: &Plasticity, action: Action, pulse: f64, total: f64) {
        let state = &mut self.0;
        let Some(eligible) = &state.eligible else {
            return;
        };
        if !state.learning || eligible.action != action || !(-0.4..=0.6).contains(&pulse) {
            return;
        }
        let evidence = model.growth == Growth::Evidence;
        let (mut changes, mut payoff) = (Vec::new(), None);
        if let Some(seen) = eligible.grown.as_ref().filter(|_| evidence) {
            let set = &state.links;
            (changes, payoff) =
                state
                    .grown
                    .learn(model, action, &eligible.signals, seen, total, |from| {
                        set.iter().any(|l| (l.from, l.to) == (from, action))
                    });
        }
        if pulse.abs() >= 0.01 {
            changes.extend(state.associate(action, pulse, !evidence));
        }
        let payoff = payoff.filter(|[before, after]| before != after);
        if payoff.is_some() || !changes.is_empty() {
            state.updates = state.updates.saturating_add(1);
            state.last = Some(Update {
                action,
                pulse,
                changes,
                payoff,
            });
        }
    }
}

impl State {
    /// The original reward-modulated rule. It still trains links that the
    /// operator marked as plastic, but only grows new ones when asked to.
    fn associate(&mut self, action: Action, pulse: f64, grow: bool) -> Vec<Change> {
        let Some(eligible) = &self.eligible else {
            return Vec::new();
        };
        let signals = &eligible.signals;
        let edges = &mut self.links;
        // Grow at most one connection on a substantial surprise. Context
        // flags are useful for interventions but never win growth by default.
        let mut created = None;
        if grow
            && pulse.abs() >= 0.05
            && edges.len() < MAX_LINKS
            && let Some((&from, _)) = signals
                .iter()
                .filter(|(source, x)| {
                    !matches!(source, Signal::Internal | Signal::External)
                        && **x >= 0.15
                        && !edges.iter().any(|l| l.to == action && l.from == **source)
                })
                .max_by(|a, b| a.1.total_cmp(b.1))
        {
            created = Some(from);
            edges.push(Link {
                from,
                to: action,
                weight: 0.,
                plastic: true,
            });
        }
        // Reward-modulated Hebbian update. Normalize total absolute movement
        // to <= 0.2 * |pulse| per reward, independent of the number of links.
        let activation = |l: &Link| {
            if l.plastic && l.to == action {
                signals.get(&l.from).copied().unwrap_or_default()
            } else {
                0.
            }
        };
        let mass = edges.iter().map(activation).sum::<f64>().max(1.);
        let mut changes = Vec::new();
        for link in edges {
            let x = activation(link);
            let after = (link.weight + 0.2 * pulse * x / mass).clamp(-1., 1.);
            if after != link.weight {
                changes.push(Change {
                    from: link.from,
                    activation: x,
                    before: (created != Some(link.from)).then_some(link.weight),
                    after,
                });
                link.weight = after;
            }
        }
        changes
    }
}
