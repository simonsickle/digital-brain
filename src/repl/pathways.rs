//! Pathways the brain grows for itself.
//!
//! Each grown link predicts how much one action will pay in the present state,
//! and their sum is what the competition sees. An outcome moves the links of
//! the chosen action by the part they failed to predict, so learning stops
//! once the outcome is expected.
//!
//! A link must be earned. Every unconnected signal keeps a running estimate of
//! how well it agrees with that prediction error, and becomes a link when the
//! agreement is strong. Loud signals have no advantage: each one is measured
//! against its own usual level and range. Thoughts and conversations have
//! separate levels and links, so idle days do not overwrite what was taught.
use super::circuit::{ACTIONS, Change, Link, MAX_LINKS, SIGNALS, Signal, Signals};
use crate::Action;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Which rule grows links, and its constants. The switches exist so that each
/// mechanism can be removed on its own in an experiment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Plasticity {
    pub growth: Growth,
    /// Share of the prediction error that one outcome corrects.
    pub rate: f64,
    /// The same for an action's usual payoff.
    pub settle: f64,
    /// Share of the evidence kept from one outcome of an action to its next.
    pub memory: f64,
    /// Evidence that makes a link, in standard errors from chance.
    pub threshold: f64,
    /// Share of a weak link lost at each sleep. Strong links lose less.
    pub downscale: f64,
    /// Measure signals against their own usual level and range.
    pub adapt: bool,
    /// Keep thoughts and conversations apart.
    pub separate: bool,
    /// Learn the usual payoff of each action apart from any signal.
    pub resting: bool,
    /// Start a new link at the strength its evidence suggests.
    pub inherit: bool,
    /// Largest pull towards an action that has long gone untried in thought.
    pub wonder: f64,
}
impl Default for Plasticity {
    fn default() -> Self {
        Self {
            growth: Growth::Evidence,
            rate: 0.3,
            settle: 0.1,
            memory: 0.99,
            threshold: 4.,
            downscale: 0.,
            adapt: true,
            separate: true,
            resting: true,
            inherit: true,
            wonder: 0.8,
        }
    }
}
impl Plasticity {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            [
                self.rate,
                self.settle,
                self.memory,
                self.downscale,
                self.wonder
            ]
            .into_iter()
            .all(|x| (0.0..=1.0).contains(&x)),
            "plasticity rates must be in [0,1]"
        );
        ensure!(
            (0.0..=20.0).contains(&self.threshold),
            "plasticity threshold must be in [0,20]"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Growth {
    /// Connect the signal that best explains the outcomes.
    #[default]
    Evidence,
    /// Connect the strongest signal at the time. The original rule.
    Loudest,
}

/// Decisions after which a neglected action regains half of its novelty.
const PATIENCE: f64 = 1000.;
/// Links below this no longer affect a choice and are removed during sleep.
const FAINT: f64 = 0.02;
/// Smallest range that a signal is measured against, so that a nearly constant
/// signal does not turn rounding into a cue.
const NARROW: f64 = 0.05;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Usual {
    mean: f64,
    variance: f64,
    seen: u64,
}
impl Usual {
    /// Position within the usual range, limited to [-1,1].
    fn place(&self, x: f64) -> f64 {
        ((x - self.mean) / self.variance.sqrt().max(NARROW)).clamp(-1., 1.)
    }
    fn update(&mut self, x: f64) {
        self.seen = self.seen.saturating_add(1);
        // An average over everything at first, then over about fifty decisions.
        let rate = (1. / self.seen as f64).max(0.02);
        let d = x - self.mean;
        self.mean += rate * d;
        self.variance += rate * (d * (x - self.mean) - self.variance);
    }
}

/// Silent evidence about a missing link: how the signal and the prediction
/// error moved together, as a sum, its squared terms and the signal's power.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Evidence {
    sum: f64,
    squares: f64,
    power: f64,
}
impl Evidence {
    fn update(&mut self, memory: f64, signal: f64, error: f64) {
        let product = signal * error;
        self.sum = memory * self.sum + product;
        self.squares = memory * memory * self.squares + product * product;
        self.power = memory * self.power + signal * signal;
    }
    /// Distance from chance in standard errors. A weak but consistent signal
    /// counts as much as a strong one, and a single outcome never exceeds one.
    fn score(&self) -> f64 {
        self.sum.abs() / self.squares.sqrt().max(1e-6)
    }
    /// The weight that would have explained the errors, shrunk towards zero.
    fn slope(&self) -> f64 {
        (self.sum / (self.power + 1.)).clamp(-1., 1.)
    }
    fn valid(&self) -> bool {
        self.sum.is_finite()
            && [self.squares, self.power]
                .into_iter()
                .all(|x| x.is_finite() && x >= 0.)
    }
}

/// What one action's outcomes have shown so far.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Record {
    /// Payoff when every signal is at its usual level.
    resting: f64,
    evidence: BTreeMap<Signal, Evidence>,
    /// Decision at which the action was last chosen.
    chosen: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Mode {
    usual: BTreeMap<Signal, Usual>,
    records: BTreeMap<Action, Record>,
    links: Vec<Link>,
    decisions: u64,
}

/// The inputs a decision used, kept until its outcome is known.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Drive {
    /// Signals relative to their usual range, in [-1,1].
    pub drive: Signals,
    pub links: Vec<Link>,
    /// What each action usually pays, whatever the signals say.
    pub resting: BTreeMap<Action, f64>,
    /// Pull towards actions that have not been tried for a while.
    pub wonder: BTreeMap<Action, f64>,
}
impl Drive {
    pub fn contribution(&self, link: &Link) -> f64 {
        self.drive.get(&link.from).copied().unwrap_or_default() * link.weight
    }
    /// What this adds to the score of every action, indexed by action: the
    /// predicted payoff in the units of a reward, then the pull of the untried.
    pub(super) fn biases(&self) -> [f64; ACTIONS] {
        let mut inputs = [0.; SIGNALS];
        for (&signal, &x) in &self.drive {
            inputs[signal as usize] = x;
        }
        let mut sums = [0.; ACTIONS];
        for (&action, &x) in &self.resting {
            sums[action as usize] = x;
        }
        for link in &self.links {
            sums[link.to as usize] += inputs[link.from as usize] * link.weight;
        }
        for (&action, &x) in &self.wonder {
            sums[action as usize] += x;
        }
        sums
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Pathways {
    spoken: Mode,
    thought: Mode,
}

fn flag(s: Signal) -> bool {
    matches!(s, Signal::Internal | Signal::External)
}

fn internal(signals: &Signals) -> bool {
    signals.get(&Signal::Internal).is_some_and(|x| *x > 0.)
}

impl Pathways {
    fn modes(&self) -> [&Mode; 2] {
        [&self.spoken, &self.thought]
    }
    fn mode(&mut self, thought: bool) -> &mut Mode {
        if thought {
            &mut self.thought
        } else {
            &mut self.spoken
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.modes()
            .iter()
            .all(|m| m.usual.is_empty() && m.records.is_empty() && m.links.is_empty())
    }

    /// Grown links, first those for conversation, then those for thought.
    pub(super) fn links(&self) -> [&[Link]; 2] {
        self.modes().map(|m| m.links.as_slice())
    }

    /// `learning` tells whether `notice` will follow. Otherwise nothing would
    /// reset the pull of an untried action once it is chosen.
    pub(super) fn drive(&self, model: &Plasticity, signals: &Signals, learning: bool) -> Drive {
        let mode = self.modes()[usize::from(model.separate && internal(signals))];
        let drive = signals
            .iter()
            .filter(|(k, _)| !flag(**k))
            .filter_map(|(&k, &x)| {
                let x = if model.adapt {
                    mode.usual.get(&k)?.place(x)
                } else {
                    x
                };
                (x != 0.).then_some((k, x))
            })
            .collect();
        // What was true of an action grows less certain with time. The choice
        // of a reply is left to what is known.
        let wonder = if learning && internal(signals) && model.wonder > 0. {
            crate::PLASTIC_ACTIONS
                .into_iter()
                .map(|a| {
                    let chosen = mode.records.get(&a).map_or(0, |r| r.chosen);
                    let idle = mode.decisions.saturating_sub(chosen) as f64;
                    (a, model.wonder * idle / (idle + PATIENCE))
                })
                .filter(|(a, x)| *a != Action::Orient && *x != 0.)
                .collect()
        } else {
            BTreeMap::new()
        };
        Drive {
            drive,
            wonder,
            links: mode.links.clone(),
            resting: mode
                .records
                .iter()
                .filter(|(_, r)| r.resting != 0.)
                .map(|(a, r)| (*a, r.resting))
                .collect(),
        }
    }

    /// Every decision moves the usual levels, whether or not it is rewarded.
    pub(super) fn notice(&mut self, model: &Plasticity, action: Action, signals: &Signals) {
        let mode = self.mode(model.separate && internal(signals));
        mode.decisions = mode.decisions.saturating_add(1);
        mode.records.entry(action).or_default().chosen = mode.decisions;
        for (&k, &x) in signals.iter().filter(|(k, _)| !flag(**k)) {
            mode.usual.entry(k).or_default().update(x);
        }
    }

    /// One measured outcome. `reserved` pairs belong to the operator.
    pub(super) fn learn(
        &mut self,
        model: &Plasticity,
        action: Action,
        signals: &Signals,
        seen: &Drive,
        payoff: f64,
        reserved: impl Fn(Signal) -> bool,
    ) -> (Vec<Change>, Option<[f64; 2]>) {
        let mode = self.mode(model.separate && internal(signals));
        let record = mode.records.entry(action).or_default();
        let input = |l: &Link| seen.drive.get(&l.from).copied().unwrap_or_default();
        let own = |l: &&Link| l.to == action;
        // Current weights, not those of the decision, since the same action
        // may receive a measured outcome and then a preference.
        let expected = mode
            .links
            .iter()
            .filter(own)
            .fold(record.resting, |sum, l| sum + l.weight * input(l));
        let error = payoff.clamp(-1., 1.) - expected;
        // Sharing the correction out by input power keeps the step stable
        // whatever the number of links.
        let resting = f64::from(model.resting);
        let power = mode
            .links
            .iter()
            .filter(own)
            .fold(resting + 0.05, |sum, l| sum + input(l).powi(2));
        let before = record.resting;
        record.resting = (before + model.settle * error * resting / power).clamp(-1., 1.);
        let payoff = Some([before, record.resting]);
        let mut changes = Vec::new();
        for l in mode.links.iter_mut().filter(|l| l.to == action) {
            let after = (l.weight + model.rate * error * input(l) / power).clamp(-1., 1.);
            if after != l.weight {
                changes.push(Change {
                    from: l.from,
                    activation: signals.get(&l.from).copied().unwrap_or_default(),
                    before: Some(l.weight),
                    after,
                });
                l.weight = after;
            }
        }
        // Grow at most one link per outcome, so that the next one is judged
        // on what this one leaves unexplained.
        let linked: BTreeSet<Signal> = mode.links.iter().filter(own).map(|l| l.from).collect();
        let mut best = (model.threshold, None);
        for (&from, &x) in seen.drive.iter().filter(|(k, _)| !linked.contains(k)) {
            let evidence = record.evidence.entry(from).or_default();
            evidence.update(model.memory, x, error);
            if evidence.score() > best.0 && !reserved(from) {
                best = (evidence.score(), Some(from));
            }
        }
        if let Some(from) = best.1 {
            // A link that is removed later has to be earned again.
            let evidence = record.evidence.remove(&from).unwrap_or_default();
            let weight = if model.inherit { evidence.slope() } else { 0. };
            if mode.links.len() == MAX_LINKS {
                let size = |i: &usize| mode.links[*i].weight.abs();
                let weakest = (0..MAX_LINKS)
                    .min_by(|a, b| size(a).total_cmp(&size(b)))
                    .unwrap();
                mode.links.remove(weakest);
            }
            mode.links.push(Link {
                from,
                to: action,
                weight,
                plastic: true,
            });
            changes.push(Change {
                from,
                activation: signals.get(&from).copied().unwrap_or_default(),
                before: None,
                after: weight,
            });
        }
        (changes, payoff)
    }

    /// Sleep removes links that no longer matter. They must be earned again.
    pub(super) fn sleep(&mut self, model: &Plasticity) {
        for mode in [&mut self.spoken, &mut self.thought] {
            for l in &mut mode.links {
                l.weight *= 1. - model.downscale * (1. - l.weight.abs());
            }
            mode.links.retain(|l| l.weight.abs() >= FAINT);
        }
    }

    pub(super) fn unlink(&mut self, from: Signal, to: Action) -> bool {
        let mut found = false;
        for mode in [&mut self.spoken, &mut self.thought] {
            let before = mode.links.len();
            mode.links.retain(|l| (l.from, l.to) != (from, to));
            found |= mode.links.len() < before;
        }
        found
    }

    pub(super) fn validate(&self) -> Result<()> {
        for mode in self.modes() {
            ensure!(mode.links.len() <= MAX_LINKS, "too many grown links");
            let mut keys = BTreeSet::new();
            for l in &mode.links {
                l.validate()?;
                ensure!(l.plastic, "a grown link must be plastic");
                ensure!(keys.insert((l.from, l.to)), "duplicate grown link");
            }
            ensure!(
                mode.usual
                    .values()
                    .all(|u| (0.0..=1.0).contains(&u.mean) && (0.0..=1.0).contains(&u.variance)),
                "invalid usual signal level"
            );
            ensure!(
                mode.records.iter().all(|(a, r)| *a != Action::Orient
                    && (-1.0..=1.0).contains(&r.resting)
                    && r.evidence.values().all(Evidence::valid)),
                "invalid pathway evidence"
            );
        }
        Ok(())
    }
}
