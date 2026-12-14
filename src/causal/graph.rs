//! Operations on a small acyclic causal graph. Node order is independent
//! of the parent order used to index each probability table.
use anyhow::{Context as _, Result, ensure};
use std::collections::{BTreeMap, BTreeSet};

pub const MAX: usize = 10;
pub(super) type Set = u16;
pub(super) fn bit(i: usize) -> Set {
    1 << i
}
pub(super) fn members(mut set: Set) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if set == 0 {
            return None;
        }
        let i = set.trailing_zeros() as usize;
        set &= set - 1;
        Some(i)
    })
}
pub(super) fn name_ok(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 32
        && s.as_bytes()[0].is_ascii_alphabetic()
        && s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
}
#[derive(Clone, Debug)]
pub struct Graph {
    pub(super) names: Vec<String>,
    index: BTreeMap<String, usize>,
    pub(super) args: Vec<Vec<usize>>,
    pub(super) parents: Vec<Set>,
    pub(super) order: Vec<usize>,
}
impl Graph {
    pub fn new(nodes: &[(String, Vec<String>)]) -> Result<Self> {
        ensure!((1..=MAX).contains(&nodes.len()), "expected 1–{MAX} nodes");
        let mut index = BTreeMap::new();
        let mut names = vec![];
        for (i, (name, inputs)) in nodes.iter().enumerate() {
            ensure!(
                name_ok(name),
                "expected a name of 1–32 ASCII letters, digits or underscores starting with a letter"
            );
            ensure!(
                index.insert(name.clone(), i).is_none(),
                "duplicate node {name}"
            );
            ensure!(inputs.len() < nodes.len(), "too many parents");
            names.push(name.clone());
        }
        let mut args = vec![];
        let mut parents = vec![];
        for (_, inputs) in nodes {
            let mut seen = 0;
            let mut list = vec![];
            for input in inputs {
                let &i = index.get(input).context("unknown parent")?;
                ensure!(seen & bit(i) == 0, "duplicate parent");
                list.push(i);
                seen |= bit(i);
            }
            args.push(list);
            parents.push(seen);
        }
        let mut order = vec![];
        let mut done = 0;
        while order.len() < nodes.len() {
            let i = (0..nodes.len())
                .find(|&i| done & bit(i) == 0 && parents[i] & !done == 0)
                .context("cycle in causal graph")?;
            order.push(i);
            done |= bit(i);
        }
        Ok(Self {
            names,
            index,
            args,
            parents,
            order,
        })
    }
    pub(super) fn id(&self, s: &str) -> Result<usize> {
        self.index
            .get(s)
            .copied()
            .with_context(|| format!("unknown variable {s}"))
    }
    pub(super) fn ids(&self, ss: &[String]) -> Result<Set> {
        let mut set = 0;
        for s in ss {
            let i = self.id(s)?;
            ensure!(set & bit(i) == 0, "duplicate variable {s}");
            set |= bit(i);
        }
        Ok(set)
    }
    pub(super) fn all(&self) -> Set {
        bit(self.names.len()) - 1
    }
    pub(super) fn upstream(&self, set: Set, cut_out: Set) -> Set {
        let mut keep = set;
        for &i in self.order.iter().rev() {
            if keep & bit(i) != 0 {
                keep |= self.parents[i] & !cut_out;
            }
        }
        keep
    }
    pub(super) fn descendants(&self, x: usize, blocked: Set) -> Set {
        let mut reached = bit(x);
        for &i in &self.order {
            if blocked & bit(i) == 0 && self.parents[i] & reached != 0 {
                reached |= bit(i);
            }
        }
        reached & !bit(x)
    }
    /// Remove outgoing arrows from cut_out. Moralize only the ancestors
    /// of the query and evidence, then test reachability after deleting
    /// conditioned variables. A collider can open a path through a child.
    pub(super) fn independent(&self, x: usize, y: usize, z: Set, cut_out: Set) -> bool {
        let relevant = self.upstream(z | bit(x) | bit(y), cut_out);
        let mut adjacent = [0; MAX];
        for i in members(relevant) {
            let family = (self.parents[i] & !cut_out) | bit(i);
            for member in members(family) {
                adjacent[member] |= family;
            }
        }
        let mut reach = bit(x);
        loop {
            let old = reach;
            for j in members(old) {
                reach |= adjacent[j] & !z;
            }
            if reach == old {
                return reach & bit(y) == 0;
            }
        }
    }
    pub(super) fn backdoor(&self, x: usize, y: usize, given: Set) -> bool {
        given & (bit(x) | bit(y) | self.descendants(x, 0)) == 0
            && self.independent(x, y, given, bit(x))
    }
    pub(super) fn frontdoor(&self, x: usize, y: usize, m: usize) -> bool {
        m != x
            && m != y
            && self.descendants(x, 0) & bit(m) != 0
            && self.descendants(m, 0) & bit(y) != 0
            && self.descendants(x, bit(m)) & bit(y) == 0
            && self.backdoor(x, m, 0)
            && self.independent(m, y, bit(x), bit(m))
    }
    pub fn valid_frontdoor(&self, treatment: &str, outcome: &str, mediator: &str) -> Result<bool> {
        let (x, y, m) = (self.id(treatment)?, self.id(outcome)?, self.id(mediator)?);
        Ok(x != y && self.frontdoor(x, y, m))
    }
    /// Can a directed path from a reach b?
    pub fn influences(&self, a: &str, b: &str) -> Result<bool> {
        Ok(self.descendants(self.id(a)?, 0) & bit(self.id(b)?) != 0)
    }
    pub fn separated(&self, a: &str, b: &str, conditioned: &[String]) -> Result<bool> {
        let (x, y, z) = (self.id(a)?, self.id(b)?, self.ids(conditioned)?);
        ensure!(
            x != y && z & (bit(x) | bit(y)) == 0,
            "overlapping variables"
        );
        Ok(self.independent(x, y, z, 0))
    }
    /// All inclusion-minimal observed sets that satisfy the back-door
    /// criterion. An empty list means no such adjustment was found. A
    /// list containing the empty set means no adjustment is needed.
    pub fn adjustments(
        &self,
        treatment: &str,
        outcome: &str,
        hidden: &[String],
    ) -> Result<Vec<Vec<String>>> {
        let (x, y, h) = (self.id(treatment)?, self.id(outcome)?, self.ids(hidden)?);
        ensure!(
            x != y && h & (bit(x) | bit(y)) == 0,
            "overlapping variables"
        );
        let mut sets = BTreeSet::new();
        for s in 0..=self.all() {
            if s & h != 0 || sets.iter().any(|&prev| s & prev == prev) {
                continue;
            }
            if self.backdoor(x, y, s) {
                sets.insert(s);
            }
        }
        Ok(sets
            .into_iter()
            .map(|s| members(s).map(|i| self.names[i].clone()).collect())
            .collect())
    }
}
