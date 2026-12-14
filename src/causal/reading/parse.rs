use super::*;
use anyhow::bail;
use std::collections::BTreeSet;

pub(super) fn clean(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}
pub(super) fn statements(s: &str) -> impl Iterator<Item = &str> {
    s.strip_suffix('.')
        .unwrap_or(s)
        .split(". ")
        .filter(|s| !s.is_empty())
}

#[derive(Debug)]
pub(super) struct World {
    pub g: Graph,
    pub hidden: Set,
}
impl World {
    pub fn parse(text: &str) -> Result<Self> {
        let text = clean(text);
        let graph=text.strip_prefix("imagine a self-contained, hypothetical world with only the following conditions, and without any unmentioned factors or causal relationships: ").unwrap_or(&text);
        let mut nodes = BTreeMap::<String, Vec<String>>::new();
        let mut unobserved = vec![];
        for sentence in statements(graph) {
            if let Some(a) = sentence
                .strip_suffix(" is unobserved")
                .or_else(|| sentence.strip_suffix(" is hidden"))
            {
                unobserved.push(a.to_owned());
                continue;
            }
            let (parent, children) = sentence
                .split_once(" has a direct effect on ")
                .or_else(|| sentence.split_once(" -> "))
                .context("use 'a has a direct effect on b' or 'a -> b'")?;
            nodes.entry(parent.into()).or_default();
            for child in children.split(" and ") {
                nodes.entry(child.into()).or_default().push(parent.into());
            }
        }
        let g = Graph::new(&nodes.into_iter().collect::<Vec<_>>())?;
        let hidden = g.ids(&unobserved)?;
        Ok(Self { g, hidden })
    }
    pub fn matches(&self, other: &Graph) -> Result<()> {
        ensure!(
            self.g.names.len() == other.names.len(),
            "model variable count differs from text"
        );
        let parents = |g: &Graph, i: usize| {
            members(g.parents[i])
                .map(|k| g.names[k].to_ascii_lowercase())
                .collect::<BTreeSet<_>>()
        };
        for (i, name) in self.g.names.iter().enumerate() {
            let j = other.id(name)?;
            ensure!(
                parents(&self.g, i) == parents(other, j),
                "parent set disagrees for {name}"
            );
        }
        Ok(())
    }
    pub fn compare(&self, q: &Problem, info: &str) -> Result<Finding> {
        let (a, b) = info
            .trim_end_matches('.')
            .strip_prefix("method 1: ")
            .and_then(|s| s.split_once(". method 2: "))
            .context("expected two adjustment methods")?;
        let x = &self.g.names[q.x];
        let y = &self.g.names[q.y];
        let method = |s: &str| -> Result<Set> {
            if s == format!("we look directly at how {x} correlates with {y} in general")
                || s == "unadjusted"
            {
                return Ok(0);
            }
            let names = s
                .strip_prefix(&format!(
                    "we look at how {x} correlates with {y} case by case according to "
                ))
                .or_else(|| {
                    s.strip_prefix("we look at this correlation case by case according to ")
                })
                .or_else(|| s.strip_prefix("adjust for "))
                .context("unrecognized adjustment method")?;
            let e = Event::parse(&self.g, names)?;
            ensure!(
                e.on == e.mask && e.mask & (bit(q.x) | bit(q.y)) == 0,
                "use covariates only"
            );
            Ok(e.mask)
        };
        let (a, b) = (method(a)?, method(b)?);
        let valid = |z| self.g.backdoor(q.x, q.y, z);
        // If the sets nest and both work, prefer the smaller sufficient
        // adjustment. Do not assign a ranking to unrelated valid sets.
        if valid(a) && valid(b) && a != b && (a & b == a || a & b == b) {
            return Ok(Finding::logic(
                Some(a & b == a),
                Basis::Graph,
                "Both methods block all back-door paths. I prefer the smaller sufficient set because the extra measurement is unnecessary for identification.",
            ));
        }
        let preferred = match (valid(a), valid(b)) {
            (true, false) => Some(true),
            (false, true) => Some(false),
            _ => None,
        };
        let Some(first) = preferred else {
            return Ok(Finding::unknown(if valid(a) {
                "Both adjustments meet the back-door criterion."
            } else {
                "Neither adjustment meets the back-door criterion."
            }));
        };
        let mut f = Finding::logic(
            Some(first),
            Basis::Graph,
            format!(
                "Only method {} blocks every back-door path without conditioning on a descendant of treatment.",
                if first { 1 } else { 2 }
            ),
        );
        if (if first { a } else { b }) & self.hidden != 0 {
            f.caveats.push("This is a theoretical adjustment. A required variable is unobserved, so the proposed estimate is unavailable.".into());
        }
        Ok(f)
    }
    pub fn check_association(&self, q: &Problem, z: usize, given: &str) -> Result<()> {
        if given.is_empty() {
            return Ok(());
        }
        let (pair, value) = given
            .trim_end_matches('.')
            .strip_prefix(&format!(
                "for those who are {}, the correlation between ",
                self.g.names[z]
            ))
            .and_then(|s| s.split_once(" is "))
            .context("expected a correlation conditional on the named group")?;
        ensure!(
            (-1.0..=1.0).contains(&value.parse::<f64>()?),
            "invalid correlation"
        );
        let pair = Event::parse(&self.g, pair)?;
        ensure!(
            pair.mask == bit(q.x) | bit(q.y) && pair.on == pair.mask,
            "different correlation variables"
        );
        Ok(())
    }
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Event {
    pub mask: Set,
    pub on: Set,
}
impl Event {
    pub fn one(i: usize, on: bool) -> Self {
        Self {
            mask: bit(i),
            on: if on { bit(i) } else { 0 },
        }
    }
    pub fn with(self, i: usize, on: bool) -> Result<Self> {
        self.join(Self::one(i, on))
    }
    pub fn join(self, other: Self) -> Result<Self> {
        ensure!(self.mask & other.mask == 0, "repeated variable in event");
        Ok(Self {
            mask: self.mask | other.mask,
            on: self.on | other.on,
        })
    }
    pub fn values(self, g: &Graph) -> Values {
        members(self.mask)
            .map(|i| (g.names[i].clone(), self.on & bit(i) != 0))
            .collect()
    }
    pub fn parse(g: &Graph, s: &str) -> Result<Self> {
        let mut event = Event::default();
        for word in s.split(" and ") {
            let name = word.strip_prefix("are ").unwrap_or(word);
            let (i, v) = atom(g, name)?;
            event = event.with(i, v)?;
        }
        Ok(event)
    }
}
pub(super) fn atom(g: &Graph, s: &str) -> Result<(usize, bool)> {
    let (name, val) = s.strip_prefix("not ").map_or((s, true), |v| (v, false));
    Ok((g.id(name)?, val))
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Effect {
    Total,
    Treated,
    Direct(Set),
    Indirect(Set),
}
impl Effect {
    pub fn mediators(self) -> Set {
        match self {
            Self::Direct(m) | Self::Indirect(m) => m,
            _ => 0,
        }
    }
}
#[derive(Debug, Clone, Copy)]
pub(super) enum Test {
    Marginal,
    Association { given: Event },
    Effect(Effect),
    Path { condition: usize },
    Adjust,
    Counterfactual { set: bool },
}
#[derive(Debug)]
pub(super) struct Problem {
    pub x: usize,
    pub y: usize,
    pub positive: bool,
    pub test: Test,
}
fn direction<'a>(s: &'a str, yes: &str, no: &str) -> Result<(&'a str, &'a str, bool)> {
    if let Some((a, b)) = s.split_once(yes) {
        return Ok((a, b, true));
    }
    if let Some((a, b)) = s.split_once(no) {
        return Ok((a, b, false));
    }
    bail!("unknown direction of comparison")
}
impl Problem {
    pub fn parse(g: &Graph, text: &str) -> Result<Self> {
        let lower = clean(text);
        let s = lower.strip_suffix('?').unwrap_or(&lower);
        let xy = |a: &str, b: &str, positive, test: Test| -> Result<Self> {
            let (x, y) = (g.id(a)?, g.id(b)?);
            ensure!(x != y, "expected distinct treatment and outcome");
            if let Test::Effect(e) = test {
                let allowed = g.descendants(x, 0) & g.upstream(bit(y), 0);
                ensure!(
                    e.mediators() & !allowed == 0,
                    "mediator is outside the directed path"
                );
            }
            Ok(Self {
                x,
                y,
                positive,
                test,
            })
        };
        let via = |s: &str| -> Result<Set> {
            let e = Event::parse(g, s)?;
            ensure!(e.on == e.mask, "list positive mediator names");
            Ok(e.mask)
        };
        if let Some(t) = s.strip_prefix("is the chance of ") {
            let (y, x, positive) =
                direction(t, " larger when observing ", " smaller when observing ")?;
            return xy(
                x,
                y,
                positive,
                Test::Association {
                    given: Event::default(),
                },
            );
        }
        if let Some(t) = s
            .strip_prefix("is ")
            .and_then(|v| v.strip_suffix(" overall"))
        {
            let (a, b, positive) =
                direction(t, " more likely than not ", " less likely than not ")?;
            ensure!(a == b, "marginal comparison requires complements");
            let y = g.id(a)?;
            return Ok(Self {
                x: y,
                y,
                positive,
                test: Test::Marginal,
            });
        }
        if let Some(t) = s.strip_prefix("will ") {
            let (x, y, positive) =
                direction(t, " increase the chance of ", " decrease the chance of ")?;
            return xy(x, y, positive, Test::Effect(Effect::Total));
        }
        if let Some(t) = s.strip_prefix("for those who are ") {
            let (x, tail, positive) = direction(
                t,
                ", would it be less likely to see ",
                ", would it be more likely to see ",
            )?;
            let (y, alternative) = tail
                .split_once(" if the individual was not ")
                .context("expected untreated alternative")?;
            ensure!(x == alternative, "alternative must negate treatment");
            return xy(x, y, positive, Test::Effect(Effect::Treated));
        }
        if let Some(t) = s.strip_prefix("does ") {
            let (x, tail, positive) = direction(t, " positively affect ", " negatively affect ")?;
            let (y, m) = tail.split_once(" through ").context("missing mediator")?;
            return xy(x, y, positive, Test::Effect(Effect::Indirect(via(m)?)));
        }
        if let Some(t) = s.strip_prefix("if we disregard the mediation effect through ") {
            let (m, tail) = t
                .split_once(", would ")
                .context("missing mediation comparison")?;
            let (x, y, positive) = direction(tail, " positively affect ", " negatively affect ")?;
            return xy(x, y, positive, Test::Effect(Effect::Direct(via(m)?)));
        }
        if let Some(t) = s
            .strip_prefix("to understand how ")
            .and_then(|s| s.strip_suffix(", is it more correct to use the method 1 than method 2"))
        {
            let (x, y) = t
                .split_once(" affects ")
                .context("expected treatment and outcome")?;
            return xy(x, y, true, Test::Adjust);
        }
        if let Some(t) = s.strip_prefix("if we look at those who are ") {
            let (group, tail) = t
                .split_once(", does ")
                .context("expected a selected subpopulation")?;
            let z = g.id(group)?;
            let q = if let Some(edge) = tail.strip_prefix("it mean that ") {
                let (x, y, p) = direction(edge, " affects ", " does not affect ")?;
                xy(x, y, p, Test::Path { condition: z })?
            } else {
                let (y, x, p) = direction(
                    tail.strip_prefix("the chance of ")
                        .context("missing probability comparison")?,
                    " increase when ",
                    " decrease when ",
                )?;
                xy(
                    x,
                    y,
                    p,
                    Test::Association {
                        given: Event::one(z, true),
                    },
                )?
            };
            ensure!(q.x != z && q.y != z, "selection overlaps comparison");
            return Ok(q);
        }
        if let Some(t) = s
            .strip_prefix("would an individual be ")
            .or_else(|| s.strip_prefix("would an individual is "))
        {
            let (y, tail) = t
                .split_once(" if ")
                .context("missing hypothetical intervention")?;
            let (change, actual) = tail
                .split_once(" instead of ")
                .context("missing factual exposure")?;
            let (x, set) = atom(g, change)?;
            ensure!(
                atom(g, actual)? == (x, !set),
                "expected opposite treatment alternatives"
            );
            let (y, positive) = atom(g, y)?;
            return xy(
                &g.names[x],
                &g.names[y],
                positive,
                Test::Counterfactual { set },
            );
        }
        bail!("unrecognized causal question")
    }
}
