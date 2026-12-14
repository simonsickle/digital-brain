//! Interpret deterministic clauses as complete truth functions, with each
//! factual root assignment shared by the actual and the changed world.
use super::*;

#[derive(Clone, Copy)]
struct Gate {
    inputs: Event,
    any: bool,
    output: bool,
}
impl Gate {
    fn eval(self, world: Set) -> bool {
        let holds = !(world ^ self.inputs.on) & self.inputs.mask;
        let value = if self.any {
            holds != 0
        } else {
            holds == self.inputs.mask
        };
        value == self.output
    }
}
struct Rules {
    gates: Vec<Option<Gate>>,
    observed: Event,
}
impl Rules {
    fn parse(g: &Graph, info: &str) -> Result<Self> {
        let mut observed = Event::default();
        let mut gates = vec![None; g.names.len()];
        for s in parse::statements(info).flat_map(|s| s.split(", and we know that ")) {
            if let Some(obs) = s
                .strip_prefix("we observed an individual is ")
                .or_else(|| s.strip_prefix("observed "))
            {
                observed = observed.join(Event::parse(
                    g,
                    &obs.replace(" and an individual is ", " and "),
                )?)?;
                continue;
            }
            let s = s.strip_prefix("we know that ").unwrap_or(s);
            let (condition, effects) = s
                .split_once(" causes ")
                .or_else(|| s.split_once(" cause "))
                .context("unknown deterministic rule")?;
            let any = condition.contains(" or ");
            ensure!(
                !any || !condition.contains(" and "),
                "mixed conjunction and disjunction"
            );
            let inputs = Event::parse(g, &condition.replace(" or ", " and "))?;
            let targets = Event::parse(g, effects)?;
            for k in members(targets.mask) {
                ensure!(
                    g.parents[k] == inputs.mask,
                    "rule disagrees with the parents of {}",
                    g.names[k]
                );
                let gate = Gate {
                    inputs,
                    any,
                    output: targets.on & bit(k) != 0,
                };
                ensure!(
                    gates[k].replace(gate).is_none(),
                    "repeated rule for {}",
                    g.names[k]
                );
            }
        }
        Ok(Self { gates, observed })
    }
    fn run(&self, g: &Graph, roots: Set, change: Event) -> Set {
        let mut w = roots;
        for &i in &g.order {
            if change.mask & bit(i) != 0 {
                w = (w & !bit(i)) | (change.on & bit(i));
            } else if let Some(gate) = self.gates[i]
                && gate.eval(w)
            {
                w |= bit(i);
            }
        }
        w
    }
}

pub(super) fn solve(
    w: &World,
    q: &Problem,
    set: bool,
    info: &str,
    model: Option<&super::super::Compiled<'_>>,
) -> Result<Finding> {
    let g = &w.g;
    let rules = Rules::parse(g, info)?;
    // "If X instead of not X" identifies two candidate interventions.
    // Only the explicit observations constrain latent root assignments.
    let observed = rules.observed;
    let action = Event::one(q.x, set);
    if let Some(model) = model {
        let result = model.evaluate(&Query {
            target: g.names[q.y].clone(),
            observed: observed.values(g),
            set: action.values(g),
        })?;
        let Some(p) = result.counterfactual else {
            return Ok(Finding::unknown(
                "The factual observation has probability zero in the supplied model.",
            ));
        };
        let answer = if p >= 1. - EPS {
            Some(q.positive)
        } else if p <= EPS {
            Some(!q.positive)
        } else {
            None
        };
        return Ok(Finding::logic(
            answer,
            Basis::StructuralModel,
            format!(
                "Shared the exogenous variables across both worlds. The probability of the requested outcome is {:.5}.",
                if q.positive { p } else { 1. - p }
            ),
        ));
    }
    let mut roots = 0;
    for (k, parents) in g.parents.iter().enumerate() {
        if *parents == 0 {
            roots |= bit(k);
        } else if rules.gates[k].is_none() {
            return Ok(Finding::unknown(format!(
                "The rule for {} is missing.",
                g.names[k]
            )));
        }
    }
    let (mut cases, mut matches) = (0, 0);
    for assignment in 0..=g.all() {
        if assignment & !roots != 0 {
            continue;
        }
        let actual = rules.run(g, assignment, Event::default());
        if actual & observed.mask != observed.on {
            continue;
        }
        cases += 1;
        let changed = rules.run(g, assignment, action);
        matches += usize::from((changed & bit(q.y) != 0) == q.positive);
    }
    if cases == 0 {
        return Ok(Finding::unknown(
            "No root assignment fits the factual observations and the deterministic rules.",
        ));
    }
    let answer = if matches == 0 {
        Some(false)
    } else if matches == cases {
        Some(true)
    } else {
        None
    };
    Ok(Finding::logic(
        answer,
        Basis::DeterministicRules,
        format!(
            "Treated the rules as complete truth functions. After changing only {}, the requested outcome holds in {matches} of {cases} compatible root assignments.",
            g.names[q.x]
        ),
    ))
}
