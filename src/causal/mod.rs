//! Finite acyclic binary structural models. Given a row of a conditional
//! table each variable is 1 exactly when its own independent uniform U is
//! below that probability. Re-use the same U across worlds. This coupling
//! is an explicit model assumption, not identifiable from the tables alone.
pub mod experiment;
mod graph;
pub mod reading;
use anyhow::{Result, ensure};
pub use graph::Graph;
use graph::{Set, bit};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub type Values = BTreeMap<String, bool>;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Node {
    pub name: String,
    #[serde(default)]
    pub parents: Vec<String>,
    /// Probability of true. Index the row by the listed parent values
    /// in order, most significant bit first (00, 01, 10, 11).
    pub p: Vec<f64>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub nodes: Vec<Node>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Query {
    pub target: String,
    /// Evidence in the actual world, before any hypothetical intervention.
    #[serde(default)]
    pub observed: Values,
    /// Mechanisms replaced by constants in the alternative world.
    #[serde(default)]
    pub set: Values,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub model: Model,
    pub query: Query,
    /// Also contrast forcing this one variable on versus off, independently
    /// of the observation and intervention supplied in the query.
    #[serde(default)]
    pub contrast: Option<String>,
    #[serde(default)]
    pub mediators: Vec<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Estimate {
    pub prior: f64,
    pub evidence_probability: f64,
    pub observed: Option<f64>,
    pub intervened: f64,
    pub counterfactual: Option<f64>,
    pub pairs: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Effects {
    pub association: Option<f64>,
    pub control: f64,
    pub treatment: f64,
    pub average: f64,
    pub among_treated: Option<f64>,
    pub natural_direct: Option<f64>,
    pub natural_indirect: Option<f64>,
    pub adjustments: Vec<Vec<String>>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Analysis {
    pub target: String,
    pub estimate: Estimate,
    pub effects: Option<Effects>,
}
impl Case {
    pub fn run(&self) -> Result<Analysis> {
        let compiled = self.model.compile()?;
        ensure!(
            self.contrast.is_some() || self.mediators.is_empty(),
            "mediators require a treatment contrast"
        );
        let effects = self
            .contrast
            .as_deref()
            .map(|x| compiled.contrast(x, &self.query.target, &self.mediators))
            .transpose()?;
        Ok(Analysis {
            target: self.query.target.clone(),
            estimate: compiled.evaluate(&self.query)?,
            effects,
        })
    }
}

#[derive(Default, Copy, Clone)]
struct Assignment {
    mask: Set,
    value: Set,
}
impl Assignment {
    fn new(graph: &Graph, v: &Values) -> Result<Self> {
        let mut a = Self::default();
        for (k, &x) in v {
            let i = graph.id(k)?;
            a.mask |= bit(i);
            if x {
                a.value |= bit(i);
            }
        }
        Ok(a)
    }
    fn one(i: usize, on: bool) -> Self {
        Self {
            mask: bit(i),
            value: if on { bit(i) } else { 0 },
        }
    }
    fn matches(self, s: Set) -> bool {
        s & self.mask == self.value
    }
}
impl Model {
    pub fn compile(&self) -> Result<Compiled<'_>> {
        ensure!(
            !self.nodes.is_empty() && self.nodes.len() <= graph::MAX,
            "model outside size limit"
        );
        for node in &self.nodes {
            ensure!(
                node.parents.len() < graph::MAX && node.p.len() == 1 << node.parents.len(),
                "wrong probability table size for {}",
                node.name
            );
            ensure!(
                node.p.iter().all(|p| (0.0..=1.0).contains(p)),
                "expected probabilities in [0,1]"
            );
        }
        let graph = Graph::new(
            &self
                .nodes
                .iter()
                .map(|n| (n.name.clone(), n.parents.clone()))
                .collect::<Vec<_>>(),
        )?;
        Ok(Compiled { model: self, graph })
    }
}
pub struct Compiled<'a> {
    model: &'a Model,
    graph: Graph,
}
#[derive(Default)]
struct Totals {
    mass: f64,
    prior: f64,
    alternative: f64,
    evidence: f64,
    observed: f64,
    counterfactual: f64,
    pairs: usize,
}
struct Worlds<'a> {
    model: &'a Compiled<'a>,
    evidence: Assignment,
    first: Assignment,
    second: Assignment,
    borrowed: Set,
    target: Set,
    totals: Totals,
}
impl Worlds<'_> {
    /// The two Bernoulli thresholds partition the same latent [0,1] into
    /// at most three intervals. Enumerating those gives the joint law of
    /// both worlds with at most 3^10 leaves, without a sampling approximation.
    fn visit(&mut self, depth: usize, a: Set, b: Set, w: f64) {
        if depth == self.model.graph.order.len() {
            let t = &mut self.totals;
            t.mass += w;
            t.pairs += 1;
            if a & self.target != 0 {
                t.prior += w;
            }
            if b & self.target != 0 {
                t.alternative += w;
            }
            if self.evidence.matches(a) {
                t.evidence += w;
                if a & self.target != 0 {
                    t.observed += w;
                }
                if b & self.target != 0 {
                    t.counterfactual += w;
                }
            }
            return;
        }
        let i = self.model.graph.order[depth];
        let p = self.model.threshold(i, a, self.first);
        let q = if self.borrowed & bit(i) != 0 {
            p
        } else {
            self.model.threshold(i, b, self.second)
        };
        let both = p.min(q);
        let neither = 1. - p.max(q);
        if both > 0. {
            self.visit(depth + 1, a | bit(i), b | bit(i), w * both);
        }
        if p > q {
            self.visit(depth + 1, a | bit(i), b, w * (p - q));
        }
        if q > p {
            self.visit(depth + 1, a, b | bit(i), w * (q - p));
        }
        if neither > 0. {
            self.visit(depth + 1, a, b, w * neither);
        }
    }
}
fn conditional(pos: f64, mass: f64) -> Option<f64> {
    (mass > 0.).then(|| (pos / mass).clamp(0., 1.))
}
impl Compiled<'_> {
    pub fn graph(&self) -> &Graph {
        &self.graph
    }
    fn threshold(&self, i: usize, world: Set, fixed: Assignment) -> f64 {
        if fixed.mask & bit(i) != 0 {
            return f64::from(fixed.value & bit(i) != 0);
        }
        let index = self.graph.args[i]
            .iter()
            .fold(0, |n, &j| (n << 1) + usize::from(world & bit(j) != 0));
        self.model.nodes[i].p[index]
    }
    fn pair(
        &self,
        target: usize,
        evidence: Assignment,
        first: Assignment,
        second: Assignment,
        borrowed: Set,
    ) -> Result<Estimate> {
        let mut worlds = Worlds {
            model: self,
            evidence,
            first,
            second,
            borrowed,
            target: bit(target),
            totals: Totals::default(),
        };
        worlds.visit(0, 0, 0, 1.);
        let t = worlds.totals;
        ensure!((t.mass - 1.).abs() < 1e-10, "joint mass check failed");
        Ok(Estimate {
            prior: (t.prior / t.mass).clamp(0., 1.),
            evidence_probability: (t.evidence / t.mass).clamp(0., 1.),
            observed: conditional(t.observed, t.evidence),
            intervened: (t.alternative / t.mass).clamp(0., 1.),
            counterfactual: conditional(t.counterfactual, t.evidence),
            pairs: t.pairs,
        })
    }
    pub fn evaluate(&self, q: &Query) -> Result<Estimate> {
        self.pair(
            self.graph.id(&q.target)?,
            Assignment::new(&self.graph, &q.observed)?,
            Assignment::default(),
            Assignment::new(&self.graph, &q.set)?,
            0,
        )
    }
    pub fn contrast(
        &self,
        treatment: &str,
        outcome: &str,
        mediators: &[String],
    ) -> Result<Effects> {
        let g = &self.graph;
        let (x, y, m) = (g.id(treatment)?, g.id(outcome)?, g.ids(mediators)?);
        ensure!(
            x != y && m & (bit(x) | bit(y)) == 0,
            "treatment, outcome and mediators must be distinct"
        );
        let internal = g.descendants(x, 0) & g.upstream(bit(y), 0);
        ensure!(
            m & !internal == 0,
            "mediators must be on a directed path from treatment to outcome"
        );
        let none = Assignment::default();
        let (off, on) = (Assignment::one(x, false), Assignment::one(x, true));
        let treated = self.pair(y, on, none, off, 0)?;
        let untreated = self.pair(y, off, none, on, 0)?;
        let zero = treated.intervened;
        let one = untreated.intervened;
        // Y(1,M(0)) vs Y(0), and Y(0,M(1)) vs Y(0). In a nonlinear
        // model these two baseline-relative effects need not add to ATE.
        let (mut direct, mut indirect) = (None, None);
        if m != 0 {
            direct = Some(self.pair(y, none, off, on, m)?.intervened - zero);
            indirect = Some(self.pair(y, none, on, off, m)?.intervened - zero);
        }
        Ok(Effects {
            association: treated.observed.zip(untreated.observed).map(|(a, b)| a - b),
            control: zero,
            treatment: one,
            average: one - zero,
            among_treated: treated
                .observed
                .zip(treated.counterfactual)
                .map(|(a, b)| a - b),
            natural_direct: direct,
            natural_indirect: indirect,
            adjustments: g.adjustments(treatment, outcome, &[])?,
        })
    }
}
