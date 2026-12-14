//! Bounded, function-free Horn rules with explicit negative literals.
//! A missing proof is not evidence for the opposite. A contradiction
//! supports both sides locally without implying unrelated claims.
mod english;
use anyhow::{Context as _, Result, ensure};
pub use english::parse_claim;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

const MAX_GROUND: usize = 8192;
const MAX_DOMAIN: usize = 64;
const MAX_PROOF: usize = 512;
const MAX_TRIALS: usize = 256;
const MAX_OUTPUT: usize = 2048;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Literal {
    pub subject: String,
    /// A unary property or a binary verb.
    pub predicate: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    #[serde(default)]
    pub negative: bool,
}
impl Literal {
    pub fn opposite(&self) -> Self {
        Self {
            negative: !self.negative,
            ..self.clone()
        }
    }
    fn arguments(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.subject.as_str()).chain(self.object.as_deref())
    }
    fn validate(&self, ground: bool) -> Result<()> {
        for word in self.arguments().chain([self.predicate.as_str()]) {
            let name = word.strip_prefix('?').unwrap_or(word);
            ensure!(
                !name.is_empty()
                    && word.len() <= 52
                    && name
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | ' '))
                    && word.trim() == word,
                "invalid identifier"
            );
            ensure!(!ground || !word.starts_with('?'), "expected a ground fact");
        }
        ensure!(!self.predicate.starts_with('?'), "variable predicate");
        Ok(())
    }
    fn substitute(&self, vars: &[&str], args: &[&str]) -> Self {
        let lookup = |x: &str| {
            vars.iter()
                .position(|v| *v == x)
                .map_or(x, |i| args[i])
                .to_owned()
        };
        Self {
            subject: lookup(&self.subject),
            object: self.object.as_deref().map(lookup),
            predicate: self.predicate.clone(),
            negative: self.negative,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rule {
    pub requires: Vec<Literal>,
    pub concludes: Literal,
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Theory {
    pub facts: Vec<Literal>,
    pub rules: Vec<Rule>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Supported,
    Refuted,
    Unknown,
    Both,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "by", rename_all = "snake_case", deny_unknown_fields)]
pub enum Justification {
    Given { fact: usize },
    Apply { rule: usize, premises: Vec<usize> },
    Hypothesis,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Step {
    pub claim: Literal,
    pub reason: Justification,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Proof {
    pub steps: Vec<Step>,
    pub depth: usize,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Explanation {
    pub added: Literal,
    pub proof: Proof,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Report {
    pub query: Literal,
    pub verdict: Verdict,
    pub supporting: Option<Proof>,
    pub opposing: Option<Proof>,
    pub conflicts: usize,
    pub known: usize,
    pub grounded_rules: usize,
    /// None means additional evidence was not sought.
    pub alternatives: Option<Vec<Explanation>>,
    pub trials: usize,
}

/// A separate, local proof checker. No access to the prover's grounded
/// rule table or its closure. Bind variables afresh for every rule use.
impl Proof {
    pub fn verify(&self, theory: &Theory, goal: &Literal, extra: Option<&Literal>) -> Result<()> {
        ensure!(
            !self.steps.is_empty() && self.steps.len() <= MAX_PROOF,
            "invalid proof size"
        );
        let mut depth = Vec::new();
        let mut used = vec![false; self.steps.len()];
        let mut assumed = false;
        let mut unique = BTreeSet::new();
        for (i, step) in self.steps.iter().enumerate() {
            step.claim.validate(true)?;
            ensure!(unique.insert(&step.claim), "duplicate proof step");
            let level = match &step.reason {
                Justification::Given { fact } => {
                    ensure!(
                        theory.facts.get(*fact) == Some(&step.claim),
                        "wrong source fact"
                    );
                    0
                }
                Justification::Hypothesis => {
                    ensure!(
                        Some(&step.claim) == extra && &step.claim != goal,
                        "invalid hypothesis"
                    );
                    assumed = true;
                    0
                }
                Justification::Apply { rule, premises } => {
                    let r = theory.rules.get(*rule).context("missing rule")?;
                    ensure!(
                        !premises.is_empty()
                            && premises.len() == r.requires.len()
                            && premises.len() <= 8,
                        "wrong number of premises"
                    );
                    let mut d = 0;
                    let mut bound = BTreeMap::<String, String>::new();
                    let mut matches = |pattern: &Literal, claim: &Literal, head: bool| -> bool {
                        pattern.negative == claim.negative
                            && pattern.predicate == claim.predicate
                            && pattern.object.is_some() == claim.object.is_some()
                            && pattern
                                .arguments()
                                .zip(claim.arguments())
                                .all(|(symbol, value)| {
                                    if !symbol.starts_with('?') {
                                        symbol == value
                                    } else if let Some(old) = bound.get(symbol) {
                                        old == value
                                    } else if head {
                                        false
                                    } else {
                                        bound.insert(symbol.to_owned(), value.to_owned());
                                        true
                                    }
                                })
                    };
                    for (&n, pattern) in premises.iter().zip(&r.requires) {
                        ensure!(n < i, "forward reference in proof");
                        ensure!(
                            matches(pattern, &self.steps[n].claim, false),
                            "invalid rule premise"
                        );
                        used[n] = true;
                        d = d.max(depth[n]);
                    }
                    ensure!(
                        matches(&r.concludes, &step.claim, true),
                        "invalid conclusion"
                    );
                    d + 1
                }
            };
            depth.push(level);
        }
        ensure!(assumed == extra.is_some(), "unused hypothesis");
        ensure!(
            used[..used.len() - 1].iter().all(|x| *x),
            "unrelated proof steps"
        );
        ensure!(
            self.steps.last().is_some_and(|s| &s.claim == goal)
                && depth.last() == Some(&self.depth),
            "wrong proof target or depth"
        );
        Ok(())
    }
}

type Id = usize;
struct Edge {
    source: usize,
    inputs: Vec<Id>,
    output: Id,
}
#[derive(Clone, Copy)]
enum Cause {
    Input(usize),
    Rule(usize),
    Assumed,
}
#[derive(Clone, Copy)]
struct Found {
    depth: usize,
    cause: Cause,
}
struct Closure {
    known: Vec<Option<Found>>,
    count: usize,
    conflicts: usize,
}
struct Program<'a> {
    theory: &'a Theory,
    ids: BTreeMap<Literal, Id>,
    atoms: Vec<Literal>,
    roots: Vec<Id>,
    edges: Vec<Edge>,
    consumers: Vec<Vec<usize>>,
    producers: Vec<Vec<usize>>,
    opposites: Vec<Option<Id>>,
}
impl<'a> Program<'a> {
    fn intern(&mut self, fact: Literal) -> Id {
        if let Some(&id) = self.ids.get(&fact) {
            return id;
        }
        let id = self.atoms.len();
        self.ids.insert(fact.clone(), id);
        self.atoms.push(fact);
        self.consumers.push(vec![]);
        self.producers.push(vec![]);
        id
    }
    fn compile(theory: &'a Theory, query: &Literal) -> Result<Self> {
        query.validate(true)?;
        ensure!(
            theory.facts.len() <= 128 && theory.rules.len() <= 64,
            "too many statements"
        );
        let mut names = BTreeSet::new();
        for fact in theory.facts.iter().chain([query]) {
            fact.validate(true)?;
            names.extend(fact.arguments());
        }
        for rule in &theory.rules {
            ensure!(
                (1..=8).contains(&rule.requires.len()),
                "rule requires 1–8 premises"
            );
            for literal in rule.requires.iter().chain([&rule.concludes]) {
                literal.validate(false)?;
                names.extend(literal.arguments().filter(|x| !x.starts_with('?')));
            }
        }
        ensure!(names.len() <= MAX_DOMAIN, "too many individuals");
        let names = names.into_iter().collect::<Vec<_>>();
        let mut p = Self {
            theory,
            ids: BTreeMap::new(),
            atoms: vec![],
            roots: vec![],
            edges: vec![],
            consumers: vec![],
            producers: vec![],
            opposites: vec![],
        };
        p.intern(query.clone());
        p.intern(query.opposite());
        for fact in &theory.facts {
            let id = p.intern(fact.clone());
            p.roots.push(id);
        }
        for (source, r) in theory.rules.iter().enumerate() {
            let vars: Vec<_> = r
                .requires
                .iter()
                .flat_map(|t| t.arguments())
                .filter(|x| x.starts_with('?'))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            ensure!(vars.len() <= 3, "at most three variables per rule");
            ensure!(
                r.concludes
                    .arguments()
                    .all(|v| !v.starts_with('?') || vars.contains(&v)),
                "unbound conclusion"
            );
            let n = names.len().pow(vars.len() as u32);
            ensure!(
                n + p.edges.len() <= MAX_GROUND,
                "rule expansion budget exceeded"
            );
            for mut index in 0..n {
                let args: Vec<_> = vars
                    .iter()
                    .map(|_| {
                        let x = names[index % names.len()];
                        index /= names.len();
                        x
                    })
                    .collect();
                let inputs: Vec<_> = r
                    .requires
                    .iter()
                    .map(|lit| p.intern(lit.substitute(&vars, &args)))
                    .collect();
                let output = p.intern(r.concludes.substitute(&vars, &args));
                let e = p.edges.len();
                for &i in &inputs {
                    p.consumers[i].push(e);
                }
                p.producers[output].push(e);
                p.edges.push(Edge {
                    source,
                    inputs,
                    output,
                });
            }
        }
        p.opposites = p
            .atoms
            .iter()
            .map(|a| p.ids.get(&a.opposite()).copied())
            .collect();
        Ok(p)
    }
    /// Forward chain once per ground fact. FIFO order gives the minimum
    /// derivation depth, counting facts at zero and rules at max(input)+1.
    fn close(&self, extra: Option<Id>) -> Closure {
        let mut known = vec![None; self.atoms.len()];
        let mut queue = VecDeque::new();
        for (i, &id) in self.roots.iter().enumerate() {
            if known[id].is_none() {
                known[id] = Some(Found {
                    depth: 0,
                    cause: Cause::Input(i),
                });
                queue.push_back(id);
            }
        }
        if let Some(id) = extra {
            known[id] = Some(Found {
                depth: 0,
                cause: Cause::Assumed,
            });
            queue.push_back(id);
        }
        let mut left = self
            .edges
            .iter()
            .map(|e| e.inputs.len())
            .collect::<Vec<_>>();
        let mut count = 0;
        let mut conflicts = 0;
        while let Some(id) = queue.pop_front() {
            count += 1;
            for &index in &self.consumers[id] {
                let e = &self.edges[index];
                left[index] -= 1;
                if left[index] == 0 && known[e.output].is_none() {
                    known[e.output] = Some(Found {
                        depth: known[id].unwrap().depth + 1,
                        cause: Cause::Rule(index),
                    });
                    queue.push_back(e.output);
                }
            }
        }
        for (i, other) in self.opposites.iter().enumerate() {
            if known[i].is_some() && other.is_some_and(|j| i < j && known[j].is_some()) {
                conflicts += 1;
            }
        }
        Closure {
            known,
            count,
            conflicts,
        }
    }
    fn proof(&self, closure: &Closure, goal: Id, extra: Option<Id>) -> Result<Option<Proof>> {
        let Some(end) = closure.known[goal] else {
            return Ok(None);
        };
        let mut pending = vec![goal];
        let mut trace = BTreeSet::new();
        while let Some(id) = pending.pop() {
            let node = closure.known[id].context("missing proof node")?;
            if !trace.insert((node.depth, id)) {
                continue;
            }
            ensure!(trace.len() <= MAX_PROOF, "certificate size exceeded");
            if let Cause::Rule(e) = node.cause {
                pending.extend(self.edges[e].inputs.iter().copied())
            }
        }
        let mut steps = vec![];
        let mut indices = BTreeMap::new();
        for (_, id) in trace {
            let reason = match closure.known[id].unwrap().cause {
                Cause::Input(fact) => Justification::Given { fact },
                Cause::Assumed => Justification::Hypothesis,
                Cause::Rule(n) => {
                    let e = &self.edges[n];
                    Justification::Apply {
                        rule: e.source,
                        premises: e.inputs.iter().map(|i| indices[i]).collect(),
                    }
                }
            };
            indices.insert(id, steps.len());
            steps.push(Step {
                claim: self.atoms[id].clone(),
                reason,
            });
        }
        let p = Proof {
            steps,
            depth: end.depth,
        };
        p.verify(
            self.theory,
            &self.atoms[goal],
            extra.map(|x| &self.atoms[x]),
        )?;
        Ok(Some(p))
    }
    /// Any helpful single extra fact has to be an unmet ancestor of
    /// the query. Search backwards, then test each proposal in isolation.
    fn explain(&self, base: &Closure, goal: Id) -> Result<(Vec<Explanation>, usize)> {
        if base.known[goal].is_some() {
            return Ok((vec![], 0));
        }
        let mut candidates = BTreeSet::new();
        let mut pending = vec![goal];
        while let Some(id) = pending.pop() {
            for &index in &self.producers[id] {
                for &i in &self.edges[index].inputs {
                    if i != goal && base.known[i].is_none() && candidates.insert(i) {
                        ensure!(candidates.len() <= MAX_TRIALS, "hypothesis budget exceeded");
                        pending.push(i);
                    }
                }
            }
        }
        let mut results = vec![];
        let mut steps = 0;
        for &candidate in &candidates {
            let extension = self.close(Some(candidate));
            if extension.conflicts > base.conflicts {
                continue;
            }
            if let Some(proof) = self.proof(&extension, goal, Some(candidate))? {
                steps += proof.steps.len();
                ensure!(steps <= MAX_OUTPUT, "hypothesis output budget exceeded");
                results.push(Explanation {
                    added: self.atoms[candidate].clone(),
                    proof,
                });
            }
        }
        results.sort_by(|a, b| {
            a.proof
                .steps
                .len()
                .cmp(&b.proof.steps.len())
                .then(a.added.cmp(&b.added))
        });
        Ok((results, candidates.len()))
    }
}

impl Theory {
    pub fn solve(&self, query: &Literal, abduce: bool) -> Result<Report> {
        let p = Program::compile(self, query)?;
        let closure = p.close(None);
        let yes = p.ids[query];
        let no = p.ids[&query.opposite()];
        let supporting = p.proof(&closure, yes, None)?;
        let opposing = p.proof(&closure, no, None)?;
        let verdict = match (supporting.is_some(), opposing.is_some()) {
            (true, false) => Verdict::Supported,
            (false, true) => Verdict::Refuted,
            (true, true) => Verdict::Both,
            (false, false) => Verdict::Unknown,
        };
        let (alternatives, trials) = if abduce {
            let (solutions, trials) = p.explain(&closure, yes)?;
            (Some(solutions), trials)
        } else {
            (None, 0)
        };
        Ok(Report {
            query: query.clone(),
            verdict,
            supporting,
            opposing,
            known: closure.count,
            conflicts: closure.conflicts,
            grounded_rules: p.edges.len(),
            alternatives,
            trials,
        })
    }
}
