//! Bounded positive-cost STRIPS planning for finite puzzles.
//! Facts are opaque tokens. A proposed plan is data, never executed in the real world.
use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, BinaryHeap},
};

type Facts = Vec<String>;
fn one() -> u32 {
    1
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Operator {
    pub name: String,
    #[serde(default)]
    pub requires: Facts,
    #[serde(default)]
    pub unless: Facts,
    #[serde(default)]
    pub add: Facts,
    #[serde(default)]
    pub remove: Facts,
    #[serde(default = "one")]
    pub cost: u32,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Problem {
    pub start: Facts,
    pub goal: Facts,
    #[serde(default)]
    pub avoid: Facts,
    pub actions: Vec<Operator>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Plan {
    Optimal {
        steps: Vec<String>,
        cost: u64,
        examined: usize,
    },
    Impossible {
        examined: usize,
    },
    BudgetExhausted {
        examined: usize,
    },
}
type State = u64;
struct Rule {
    positive: State,
    negative: State,
    add: State,
    remove: State,
    cost: u64,
}
impl Rule {
    fn step(&self, x: State) -> Option<State> {
        (x & self.positive == self.positive && x & self.negative == 0)
            .then_some((x & !self.remove) | self.add)
    }
}
struct Indexed {
    start: State,
    goal: State,
    avoid: State,
    rules: Vec<Rule>,
}
impl Problem {
    fn index(&self) -> Result<Indexed> {
        ensure!(self.actions.len() <= 64, "at most 64 actions");
        ensure!(
            !self.goal.is_empty() || !self.avoid.is_empty(),
            "missing goal"
        );
        let mut names = BTreeSet::new();
        let mut ids = BTreeMap::new();
        let mut encode = |xs: &[String]| -> Result<State> {
            ensure!(xs.len() <= 64, "at most 64 facts");
            let mut bits = 0;
            for x in xs {
                ensure!(
                    !x.trim().is_empty()
                        && x.trim() == x
                        && x.len() <= 48
                        && !x.chars().any(char::is_control),
                    "bad fact"
                );
                let count = ids.len();
                let i = *ids.entry(x.clone()).or_insert(count);
                ensure!(i < 64, "at most 64 distinct facts");
                bits |= 1 << i;
            }
            Ok(bits)
        };
        let start = encode(&self.start)?;
        let goal = encode(&self.goal)?;
        let avoid = encode(&self.avoid)?;
        ensure!(goal & avoid == 0, "contradictory goal");
        let mut rules = vec![];
        for action in &self.actions {
            let name = &action.name;
            ensure!(
                !name.trim().is_empty()
                    && name.trim() == name
                    && name.len() <= 64
                    && !name.chars().any(char::is_control)
                    && names.insert(name),
                "action names must be unique and nonempty"
            );
            ensure!(action.cost > 0, "cost must be positive");
            let r = Rule {
                positive: encode(&action.requires)?,
                negative: encode(&action.unless)?,
                add: encode(&action.add)?,
                remove: encode(&action.remove)?,
                cost: action.cost as u64,
            };
            ensure!(
                r.positive & r.negative == 0 && r.add & r.remove == 0,
                "conflicting requirements or effects"
            );
            rules.push(r);
        }
        Ok(Indexed {
            start,
            goal,
            avoid,
            rules,
        })
    }
    /// Independent replay using sets rather than the integer representation used by search.
    pub fn verify(&self, steps: &[String]) -> Result<u64> {
        self.index()?;
        ensure!(steps.len() <= 32768, "plan too long");
        let mut state: BTreeSet<_> = self.start.iter().collect();
        let mut cost = 0;
        for name in steps {
            let r = self
                .actions
                .iter()
                .find(|a| a.name == *name)
                .context("unknown action")?;
            ensure!(
                r.requires.iter().all(|k| state.contains(k))
                    && r.unless.iter().all(|k| !state.contains(k)),
                "unmet precondition"
            );
            for key in &r.remove {
                state.remove(key);
            }
            state.extend(&r.add);
            cost += r.cost as u64;
        }
        ensure!(
            self.goal.iter().all(|k| state.contains(k))
                && self.avoid.iter().all(|k| !state.contains(k)),
            "goal unmet"
        );
        Ok(cost)
    }
    /// Uniform-cost search. A budget exhaustion is deliberately distinct from unreachability.
    pub fn solve(&self, max_states: usize) -> Result<Plan> {
        ensure!(
            (1..=32768).contains(&max_states),
            "state budget must be 1–32768"
        );
        let task = self.index()?;
        let mut frontier = BinaryHeap::from([Reverse((0, task.start))]);
        let mut best = BTreeMap::from([(task.start, (0, None::<(State, usize)>))]);
        let mut examined = 0;
        while let Some(Reverse((cost, state))) = frontier.pop() {
            if cost != best[&state].0 {
                continue;
            }
            examined += 1;
            if state & task.goal == task.goal && state & task.avoid == 0 {
                let mut q = state;
                let mut path = vec![];
                while let Some((prev, index)) = best[&q].1 {
                    path.push(self.actions[index].name.clone());
                    q = prev;
                }
                path.reverse();
                ensure!(
                    self.verify(&path)? == cost,
                    "plan failed independent replay"
                );
                return Ok(Plan::Optimal {
                    steps: path,
                    cost,
                    examined,
                });
            }
            for (i, r) in task.rules.iter().enumerate() {
                if let Some(next) = r.step(state) {
                    let candidate = cost + r.cost;
                    if best.get(&next).is_none_or(|(old, _)| candidate < *old) {
                        if (!best.contains_key(&next) && best.len() >= max_states)
                            || frontier.len() >= 4 * max_states
                        {
                            return Ok(Plan::BudgetExhausted { examined });
                        }
                        best.insert(next, (candidate, Some((state, i))));
                        frontier.push(Reverse((candidate, next)));
                    }
                }
            }
        }
        Ok(Plan::Impossible { examined })
    }
}
impl Plan {
    pub fn summary(&self) -> String {
        match self {
            Plan::Optimal {
                steps,
                cost,
                examined,
            } => {
                let actions = if steps.is_empty() {
                    "The goal already holds".to_owned()
                } else {
                    steps.join(" → ")
                };
                format!(
                    "{actions}. Minimum cost {cost}. Verified by replay after examining {examined} states."
                )
            }
            Plan::Impossible { examined } => {
                format!("Unreachable under these rules. Exhausted {examined} reachable states.")
            }
            Plan::BudgetExhausted { examined } => format!(
                "Unresolved after examining {examined} states. The search ran out of budget."
            ),
        }
    }
}

/// Opt-in translation of a small, explicitly specified puzzle. Show the interpreted
/// problem so the user can check it separately from the search certificate.
pub(crate) fn translate(
    model: &crate::cortex::Chat,
    c: &crate::cortex::Context,
) -> Result<crate::Answer> {
    use crate::{Answer, Audit, Evidence, cortex::Proposal};
    use serde_json::json;
    let names = json!({"type":"array","items":{"type":"string"}});
    let schema = json!({"type":"object","properties":{"start":names,"goal":names,"avoid":names,"actions":{"type":"array","items":{"type":"object","properties":{"name":{"type":"string"},"requires":names,"unless":names,"add":names,"remove":names,"cost":{"type":"integer","minimum":1}},"additionalProperties":false,"required":["name","requires","add","remove","cost"]}}},"additionalProperties":false,"required":["start","goal","actions"]});
    let prompt = "Translate this finite puzzle into a planning problem. Use short, consistent fact names. start lists true facts. goal lists facts that must be true at the end. avoid lists facts required false at the end. Only use actions specified in the puzzle, with positive preconditions in requires and negative preconditions in unless. List all additions and removals. Default cost is one. Unmentioned facts stay unchanged. Never add a shortcut or solve the puzzle yourself. If information is missing, leave goal and avoid empty.";
    let req = json!({"model":model.model,"temperature":0.0,"max_tokens":384,"messages":[{"role":"system","content":prompt},{"role":"user","content":c.input}],
        "response_format":{"type":"json_schema","json_schema":{"name":"problem","strict":true,"schema":schema}}});
    let text = model.complete(req)?;
    let problem: Problem = serde_json::from_str(&text)?;
    let (reply, evidence, detail) = match problem.solve(16384) {
        Ok(plan) => {
            let proven = !matches!(plan, Plan::BudgetExhausted { .. });
            (
                format!("Under the interpreted rules, {}", plan.summary()),
                if proven {
                    Evidence::Translated
                } else {
                    Evidence::Insufficient
                },
                "The model translated the rules. Verify them separately in the audit.".into(),
            )
        }
        Err(e) => (
            String::from(
                "I need clearer initial facts, goals and action effects before searching.",
            ),
            Evidence::Insufficient,
            format!("Translation invalid. {e}"),
        ),
    };
    let mut audit = Audit::new("planner", evidence, 1).checked(detail);
    audit.translation = Some(problem);
    Ok(Answer {
        proposal: Proposal {
            action: c.preferred,
            reply: crate::clip(&reply, 798),
        },
        audit,
    })
}
