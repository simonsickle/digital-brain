//! A controlled English interface for binary causal questions. Keep the words
//! that were shown to an agent separate from any privileged structural model.
mod adjust;
mod bounds;
mod deterministic;
mod inference;
mod parse;
mod rates;

use super::{
    Graph, Model, Query, Values,
    graph::{Set, bit, members},
};
use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub use bounds::Interval;
use parse::{Effect, Event, Problem, Test, World};
use rates::Rates;
const EPS: f64 = 1e-10;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Narrative {
    pub background: String,
    pub given: String,
    pub question: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Basis {
    Graph,
    ReportedRates,
    PartialIdentification,
    DeterministicRules,
    StructuralModel,
    Insufficient,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Finding {
    /// None means no answer was justified by these inputs.
    pub answer: Option<bool>,
    pub basis: Basis,
    /// All probability contrasts use a positive value for an increase.
    /// For treated populations we report the factual minus untreated contrast.
    pub contrast: Option<Interval>,
    pub explanation: String,
    pub caveats: Vec<String>,
}
impl Finding {
    pub fn response(&self) -> String {
        let word = match self.answer {
            Some(true) => "Yes.",
            Some(false) => "No.",
            None => "Undetermined.",
        };
        let number = match self.contrast {
            None => String::new(),
            Some(r) if r.high - r.low < EPS => format!(" Contrast {:+.5}.", r.low),
            Some(r) => format!(" Contrast in [{:+.5}, {:+.5}].", r.low, r.high),
        };
        let mut text = format!("{word} {}{number}", self.explanation);
        for caveat in &self.caveats {
            text.push(' ');
            text.push_str(caveat);
        }
        text
    }
    fn logic(answer: Option<bool>, basis: Basis, why: impl Into<String>) -> Self {
        Self {
            answer,
            basis,
            contrast: None,
            explanation: why.into(),
            caveats: vec![],
        }
    }
    fn unknown(why: impl Into<String>) -> Self {
        Self::logic(None, Basis::Insufficient, why)
    }
    fn estimate(range: Interval, positive: bool, why: impl Into<String>) -> Self {
        let basis = if range.high - range.low < EPS {
            Basis::ReportedRates
        } else {
            Basis::PartialIdentification
        };
        let answer = if positive {
            if range.low > EPS {
                Some(true)
            } else if range.high <= EPS {
                Some(false)
            } else {
                None
            }
        } else if range.high < -EPS {
            Some(true)
        } else if range.low >= -EPS {
            Some(false)
        } else {
            None
        };
        let mut f = Self::logic(answer, basis, why);
        f.contrast = Some(range);
        f
    }
    fn point(value: f64, positive: bool, why: impl Into<String>) -> Self {
        Self::estimate(Interval::point(value), positive, why)
    }
    fn model(value: f64, positive: bool, why: &str) -> Self {
        let mut f = Self::point(value, positive, why);
        f.basis = Basis::StructuralModel;
        f
    }
}

impl Narrative {
    /// The text-only solver can consult only the supplied graph, rates and
    /// deterministic rules. Missing information is a first-class result.
    pub fn solve(&self) -> Result<Finding> {
        self.read(None)
    }
    /// Separate experiment with all the mechanisms and their probabilities.
    /// Validate the DAG against the story even when the full model is known.
    pub fn with_model(&self, model: &Model) -> Result<Finding> {
        let mut lower = model.clone();
        for n in &mut lower.nodes {
            n.name.make_ascii_lowercase();
            for p in &mut n.parents {
                p.make_ascii_lowercase();
            }
        }
        self.read(Some(&lower))
    }
    fn read(&self, model: Option<&Model>) -> Result<Finding> {
        ensure!(
            self.background.len() <= 4096
                && self.given.len() <= 16384
                && self.question.len() <= 1024,
            "narrative too long"
        );
        let w = World::parse(&self.background)?;
        let q = Problem::parse(&w.g, &self.question)?;
        let given = parse::clean(&self.given);
        let compiled = model.map(Model::compile).transpose()?;
        if let Some(m) = &compiled {
            w.matches(m.graph())?;
        }
        match q.test {
            Test::Adjust => return w.compare(&q, &given),
            Test::Path { condition } => {
                w.check_association(&q, condition, &given)?;
                let path = w.g.descendants(q.x, 0) & bit(q.y) != 0;
                return Ok(Finding::logic(
                    Some(path == q.positive),
                    Basis::Graph,
                    if path {
                        "The graph contains a directed path. Its size and sign require additional information."
                    } else {
                        "There is no directed path to the outcome. Selecting a shared effect can induce a correlation."
                    },
                ));
            }
            Test::Counterfactual { set } => {
                return deterministic::solve(&w, &q, set, &given, compiled.as_ref());
            }
            _ => {}
        }
        let rates = Rates::parse(&w.g, &given)?;
        if let Some(m) = &compiled {
            return w.known(&q, m);
        }
        let mut result = w.infer(&q, &rates)?;
        if result.contrast.is_some() && rates.percent {
            result.caveats.push("This uses the printed percentages as given. Rounding can change small differences.".into());
        }
        Ok(result)
    }
}

impl World {
    fn known(&self, q: &Problem, m: &super::Compiled<'_>) -> Result<Finding> {
        let name = |i: usize| self.g.names[i].clone();
        let cond = |event: Event| -> Result<Option<f64>> {
            Ok(m.evaluate(&Query {
                target: name(q.y),
                observed: event.values(&self.g),
                set: Values::new(),
            })?
            .observed)
        };
        let (value, why) = match q.test {
            Test::Marginal => (
                2. * cond(Event::default())?.context("no population")? - 1.,
                "Compared the outcome with its complement in the full model.",
            ),
            Test::Association { given } => {
                let a = cond(given.with(q.x, true)?)?;
                let b = cond(given.with(q.x, false)?)?;
                let Some((a, b)) = a.zip(b) else {
                    return Ok(Finding::unknown("A requested conditional group is empty."));
                };
                (
                    a - b,
                    "Compared the outcome in the two observed groups in the full model.",
                )
            }
            Test::Effect(effect) => {
                let med: Vec<_> = members(effect.mediators()).map(name).collect();
                let e = m.contrast(&name(q.x), &name(q.y), &med)?;
                match effect {
                    Effect::Total => (
                        e.average,
                        "Compared forcing treatment on and off in the full model.",
                    ),
                    Effect::Treated => {
                        let Some(diff) = e.among_treated else {
                            return Ok(Finding::unknown("No treated individuals are represented."));
                        };
                        (
                            diff,
                            "Among treated individuals, compared the factual outcome with withholding treatment.",
                        )
                    }
                    Effect::Direct(_) => (
                        e.natural_direct.context("missing mediator")?,
                        "Held the mediators at their untreated values in both worlds.",
                    ),
                    Effect::Indirect(_) => (
                        e.natural_indirect.context("missing mediator")?,
                        "Kept treatment off and substituted the mediators' treated values.",
                    ),
                }
            }
            _ => unreachable!(),
        };
        Ok(Finding::model(value, q.positive, why))
    }
}

impl Narrative {
    /// Three explicit fields in a chat turn. Do not parse quoted phrases or
    /// unrelated questions as instructions to instantiate a causal model.
    pub fn from_text(text: &str) -> Result<Self> {
        let mut fields = text.split('|').map(str::trim);
        let mut next = || {
            fields
                .next()
                .context("expected graph | information | question")
                .map(String::from)
        };
        let parts = Self {
            background: next()?,
            given: next()?,
            question: next()?,
        };
        ensure!(fields.next().is_none(), "expected exactly three fields");
        Ok(parts)
    }
}

pub(crate) fn route(c: &crate::cortex::Context) -> crate::Answer {
    use crate::{Answer, Audit, Evidence, cortex::Proposal};
    let result = Narrative::from_text(&c.input.trim_start()[7..]).and_then(|n| n.solve());
    let (reply, audit) = match result {
        Ok(f) => {
            let grade = if f.answer.is_some() {
                Evidence::Exact
            } else {
                Evidence::Insufficient
            };
            (
                f.response(),
                Audit::new("causal_text", grade, 0).checked(format!(
                    "Used {:?}. Conclusions are conditional on the stated graph and inputs.",
                    f.basis
                )),
            )
        }
        Err(e) => (
            format!("I could not interpret that causal problem. {e}"),
            Audit::new("causal_text", Evidence::Insufficient, 0)
                .checked("Could not validate the controlled English input."),
        ),
    };
    Answer {
        proposal: Proposal {
            action: c.preferred,
            reply,
        },
        audit,
    }
}
