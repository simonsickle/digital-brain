//! Experimental design in closed, virtual worlds. Compile candidate models
//! into predictions *before* constructing a separate optional simulator.
//! No outcome is learned from an intention, a reply or a model label.
use super::{Model, Query};
use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hypothesis {
    pub label: String,
    pub model: Model,
    #[serde(default = "crate::full")]
    pub weight: f64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Design {
    pub hypotheses: Vec<Hypothesis>,
    /// Allowed binary readings. Either sample a subpopulation or intervene.
    pub tests: Vec<Query>,
    pub budget: u16,
}
fn predictions(model: &Model, tests: &[Query]) -> Result<Vec<f64>> {
    let c = model.compile()?;
    tests
        .iter()
        .map(|q| {
            ensure!(
                q.observed.is_empty() || q.set.is_empty(),
                "a trial can condition or intervene"
            );
            ensure!(
                !q.set.contains_key(&q.target) && !q.observed.contains_key(&q.target),
                "do not fix the measured outcome"
            );
            let a = c.evaluate(q)?;
            if q.observed.is_empty() {
                Ok(a.intervened)
            } else {
                a.observed.context("a proposed subpopulation is absent")
            }
        })
        .collect()
}
fn prob(p: f64) -> bool {
    (0.0..=1.0).contains(&p)
}
pub fn entropy(p: f64) -> f64 {
    if p <= 0. || p >= 1. {
        0.
    } else {
        -p * p.log2() - (1. - p) * (1. - p).log2()
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Choice {
    pub test: usize,
    pub forecast: f64,
    pub information_bits: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Trial {
    pub serial: u64,
    pub choice: Choice,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Reading {
    pub trial: Trial,
    pub value: bool,
    pub probability: f64,
    /// KL divergence from the previous distribution to the updated belief,
    /// evaluated as D_KL(updated || previous).
    pub learned_bits: Option<f64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Learner {
    labels: Vec<String>,
    posterior: Vec<f64>,
    tests: Vec<Query>,
    /// P(positive | hypothesis, test) for independent fresh trials.
    likelihood: Vec<Vec<f64>>,
    budget: u16,
    completed: u16,
    pending: Option<Trial>,
    last: Option<Reading>,
}
impl Learner {
    pub fn new(d: Design) -> Result<Self> {
        ensure!(
            (2..=16).contains(&d.hypotheses.len())
                && (1..=16).contains(&d.tests.len())
                && (1..=4096).contains(&d.budget),
            "expected 2–16 hypotheses, 1–16 tests and 1–4096 trials"
        );
        let mut labels = Vec::new();
        let mut posterior = Vec::new();
        let mut likelihood = Vec::new();
        for h in d.hypotheses {
            ensure!(
                h.weight > 0. && h.weight.is_finite(),
                "hypothesis weights must be positive"
            );
            posterior.push(h.weight);
            labels.push(h.label);
            likelihood.push(predictions(&h.model, &d.tests)?);
        }
        let sum = posterior.iter().sum::<f64>();
        for p in &mut posterior {
            *p /= sum;
            ensure!(*p > 0., "cannot normalize the prior");
        }
        let a = Self {
            labels,
            posterior,
            tests: d.tests,
            likelihood,
            budget: d.budget,
            completed: 0,
            pending: None,
            last: None,
        };
        a.validate()?;
        Ok(a)
    }
    fn validate(&self) -> Result<()> {
        let n = self.labels.len();
        let k = self.tests.len();
        ensure!(
            (2..=16).contains(&n)
                && (1..=16).contains(&k)
                && (1..=4096).contains(&self.budget)
                && self.completed <= self.budget,
            "invalid study dimensions"
        );
        ensure!(
            self.labels.iter().all(|s| super::graph::name_ok(s))
                && self.labels.iter().collect::<BTreeSet<_>>().len() == n,
            "use distinct single-word hypothesis labels"
        );
        ensure!(
            self.posterior.len() == n
                && self.posterior.iter().copied().all(prob)
                && (self.posterior.iter().sum::<f64>() - 1.).abs() < 1e-9,
            "invalid posterior"
        );
        ensure!(
            self.likelihood.len() == n
                && self
                    .likelihood
                    .iter()
                    .all(|r| r.len() == k && r.iter().copied().all(prob)),
            "bad predictive table"
        );
        for q in &self.tests {
            ensure!(
                q.set.len() + q.observed.len() < super::graph::MAX
                    && super::graph::name_ok(&q.target)
                    && q.set
                        .keys()
                        .chain(q.observed.keys())
                        .all(|s| super::graph::name_ok(s) && s != &q.target)
                    && (q.set.is_empty() || q.observed.is_empty()),
                "invalid test description"
            );
        }
        ensure!(
            self.pending.as_ref().is_none_or(|t| t.choice.test < k
                && self.completed < self.budget
                && prob(t.choice.forecast)
                && t.choice.information_bits.is_finite())
                && self.last.as_ref().is_none_or(|r| r.trial.choice.test < k
                    && prob(r.probability)
                    && r.learned_bits.is_none_or(f64::is_finite)),
            "invalid trial record"
        );
        Ok(())
    }
    pub fn beliefs(&self) -> impl Iterator<Item = (&str, f64)> {
        self.labels
            .iter()
            .map(String::as_str)
            .zip(self.posterior.iter().copied())
    }
    pub fn last(&self) -> Option<&Reading> {
        self.last.as_ref()
    }
    pub fn pending(&self) -> Option<&Trial> {
        self.pending.as_ref()
    }
    pub fn tests(&self) -> &[Query] {
        &self.tests
    }
    pub fn completed(&self) -> u16 {
        self.completed
    }
    pub fn contradicted(&self) -> bool {
        self.last.as_ref().is_some_and(|r| r.learned_bits.is_none())
    }
    pub fn available(&self) -> bool {
        self.completed < self.budget && self.pending.is_none() && !self.contradicted()
    }
    pub fn choice(&self, test: usize) -> Option<Choice> {
        if test >= self.tests.len() {
            return None;
        }
        let mut mean = 0.;
        let mut noise = 0.;
        for (&p, row) in self.posterior.iter().zip(&self.likelihood) {
            let q = *row.get(test)?;
            mean += p * q;
            noise += p * entropy(q);
        }
        // Mutual information I(model; reading | test, history).
        Some(Choice {
            test,
            forecast: mean.clamp(0., 1.),
            information_bits: (entropy(mean) - noise).clamp(0., 1.),
        })
    }
    pub fn suggest(&self) -> Option<Choice> {
        if !self.available() {
            return None;
        }
        let mut best = None;
        let mut gain = 1e-12;
        for i in 0..self.tests.len() {
            let c = self.choice(i)?;
            if c.information_bits > gain {
                gain = c.information_bits;
                best = Some(c);
            }
        }
        best
    }
    /// Reserve a trial. Requesting a measurement is not an observation.
    pub fn request(&mut self, serial: u64, index: usize) -> Result<Trial> {
        ensure!(self.available(), "no available trial");
        self.validate()?;
        let choice = self.choice(index).context("unknown test")?;
        let trial = Trial { serial, choice };
        self.pending = Some(trial.clone());
        Ok(trial)
    }
    pub fn observe(&mut self, serial: u64, value: bool) -> Result<Reading> {
        self.validate()?;
        let trial = self.pending.as_ref().context("no outstanding experiment")?;
        ensure!(trial.serial == serial, "stale trial result");
        let test = trial.choice.test;
        let mut next: Vec<f64> = self
            .posterior
            .iter()
            .zip(&self.likelihood)
            .map(|(p, row)| p * if value { row[test] } else { 1. - row[test] })
            .collect();
        let mass = next.iter().sum::<f64>();
        let mut learned_bits = None;
        if mass > 0. {
            for p in &mut next {
                *p /= mass;
            }
            let gain = next
                .iter()
                .zip(&self.posterior)
                .filter(|(q, _)| **q > 0.)
                .map(|(q, p)| q * (q.log2() - p.log2()))
                .sum::<f64>();
            ensure!(gain.is_finite(), "unstable posterior");
            learned_bits = Some(gain.max(0.));
            self.posterior = next;
        }
        // A result all models considered impossible is a model failure.
        // Preserve the last valid posterior for inspection and stop.
        let r = Reading {
            trial: self.pending.take().unwrap(),
            value,
            probability: mass.clamp(0., 1.),
            learned_bits,
        };
        self.last = Some(r.clone());
        self.completed += 1;
        Ok(r)
    }
    pub fn leading(&self) -> Option<(&str, f64)> {
        if self.contradicted() {
            return None;
        }
        self.beliefs().max_by(|a, b| a.1.total_cmp(&b.1))
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Simulator {
    probabilities: Vec<f64>,
    state: u64,
}
impl Simulator {
    fn sample(&mut self, i: usize) -> Option<bool> {
        let p = *self.probabilities.get(i)?;
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        Some(((self.state >> 11) as f64) * 2f64.powi(-53) < p)
    }
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Lab {
    learner: Option<Learner>,
    /// Private to the virtual environment. Deliberately omitted from
    /// LLM state, available in local checkpoints for reproducibility.
    simulator: Option<Simulator>,
    serial: u64,
}
pub(crate) struct Run {
    pub text: String,
    pub note: String,
    pub novelty: f64,
}
impl Lab {
    pub fn validate(&self) -> Result<()> {
        if let Some(l) = &self.learner {
            l.validate()?;
            ensure!(
                l.pending().is_none_or(|t| t.serial == self.serial),
                "trial serial mismatch"
            );
            if let Some(world) = &self.simulator {
                ensure!(
                    l.pending.is_none()
                        && world.probabilities.len() == l.tests.len()
                        && world.probabilities.iter().copied().all(prob),
                    "invalid simulator"
                );
            }
        } else {
            ensure!(self.simulator.is_none(), "no study for simulator");
        }
        Ok(())
    }
    pub fn start(&mut self, design: Design, world: Option<&Model>, seed: u64) -> Result<()> {
        let learner = Learner::new(design)?;
        let simulator = world
            .map(|model| {
                predictions(model, learner.tests()).map(|probabilities| Simulator {
                    probabilities,
                    state: seed,
                })
            })
            .transpose()?;
        self.learner = Some(learner);
        self.simulator = simulator;
        Ok(())
    }
    pub fn clear(&mut self) {
        self.learner = None;
        self.simulator = None;
    }
    pub fn learner(&self) -> Option<&Learner> {
        self.learner.as_ref()
    }
    pub fn observe(&mut self, serial: u64, value: bool) -> Result<Reading> {
        ensure!(self.simulator.is_none(), "this study is self-contained");
        self.learner
            .as_mut()
            .context("no active study")?
            .observe(serial, value)
    }
    pub(crate) fn curiosity(&self) -> f64 {
        if self.serial == u64::MAX {
            return 0.;
        }
        self.learner
            .as_ref()
            .and_then(Learner::suggest)
            .map_or(0., |c| 0.44 + 0.36 * c.information_bits.sqrt())
    }
    pub(crate) fn try_study(&mut self) -> Option<Run> {
        self.validate().ok()?;
        let learner = self.learner.as_mut()?;
        let c = learner.suggest()?;
        let serial = self.serial.checked_add(1)?;
        let t = learner.request(serial, c.test).ok()?;
        self.serial = serial;
        let query = &learner.tests[c.test];
        let values = |a: &super::Values| {
            a.iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let setting = if !query.set.is_empty() {
            format!("set {}", values(&query.set))
        } else if !query.observed.is_empty() {
            format!("sample where {}", values(&query.observed))
        } else {
            "sample naturally".into()
        };
        let prompt = format!(
            "Virtual trial {serial} · {setting} and observe {}",
            query.target
        );
        let note = format!(
            "Selected test {} of {} with {:.4} expected bits. Predicted {:.1}% positive.",
            t.choice.test + 1,
            learner.tests.len(),
            c.information_bits,
            c.forecast * 100.
        );
        let Some(world) = self.simulator.as_mut() else {
            return Some(Run {
                text: format!("{prompt}. Waiting for a reading."),
                note,
                novelty: 0.,
            });
        };
        let value = world.sample(c.test)?;
        let result = learner.observe(serial, value).ok()?;
        let (text, novelty) = match (learner.leading(), result.learned_bits) {
            (Some((name, p)), Some(bits)) => (
                format!(
                    "{prompt}. I observed {value}. Leading hypothesis “{name}” now has {:.1}% probability.",
                    p * 100.
                ),
                reward(bits),
            ),
            _ => (
                format!(
                    "{prompt}. I observed {value}. This conflicts with every remaining model. I need a different explanation."
                ),
                0.,
            ),
        };
        Some(Run {
            text,
            note,
            novelty,
        })
    }
}
pub(crate) fn reward(bits: f64) -> f64 {
    0.38 * (1. - (-bits).exp())
}
