//! Exact deductions for controlled language. Unrecognized constraints must fall through.
//! Separate the semantics of a formal problem from its (fallible) translation from text.
use anyhow::{Context, Result, ensure};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::LazyLock};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Deduction {
    pub route: String,
    pub reply: String,
    pub check: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Entailed,
    Impossible,
    Undetermined,
    Inconsistent,
}

// A monadic categorical premise restricts the possible attributes of each individual,
// or requires at least one witness with those attributes. No uniqueness assumption.
#[derive(Copy, Clone)]
enum Quantifier {
    All,
    None,
    Some,
    SomeNot,
}
#[derive(Copy, Clone)]
struct Clause {
    q: Quantifier,
    a: u16,
    b: u16,
}
impl Clause {
    fn negate(self) -> Self {
        use Quantifier::*;
        Self {
            q: match self.q {
                All => SomeNot,
                SomeNot => All,
                None => Some,
                Some => None,
            },
            ..self
        }
    }
    fn permits(self, individual: u16) -> bool {
        let a = individual & self.a != 0;
        let b = individual & self.b != 0;
        match self.q {
            Quantifier::All => !a || b,
            Quantifier::None => !a || !b,
            Quantifier::Some => a && b,
            Quantifier::SomeNot => a && !b,
        }
    }
    fn universal(self) -> bool {
        matches!(self.q, Quantifier::All | Quantifier::None)
    }
}
fn satisfiable(clauses: &[Clause], predicates: usize) -> bool {
    let required = clauses.iter().filter(|p| !p.universal()).count();
    if required == 0 {
        return true;
    }
    let mut found = 0u64;
    for individual in 0..(1u16 << predicates) {
        if clauses
            .iter()
            .any(|c| c.universal() && !c.permits(individual))
        {
            continue;
        }
        for (i, c) in clauses.iter().filter(|p| !p.universal()).enumerate() {
            if c.permits(individual) {
                found |= 1 << i;
            }
        }
        if found.count_ones() as usize == required {
            return true;
        }
    }
    false
}
fn formal(s: &str, ids: &mut BTreeMap<String, u16>) -> Result<Clause> {
    static FORM: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)^(all|some|no) ([a-z][a-z_0-9-]*) (?:are|is) (not )?([a-z][a-z_0-9-]*)$")
            .unwrap()
    });
    let caps = FORM
        .captures(s.trim())
        .context("expected all, no or some A are B")?;
    let mut bit = |name: &str| -> Result<u16> {
        let k = name.to_ascii_lowercase();
        let n = ids.len();
        ensure!(n < 12 || ids.contains_key(&k), "at most twelve categories");
        Ok(*ids.entry(k).or_insert(1 << n))
    };
    let a = bit(&caps[2])?;
    let b = bit(&caps[4])?;
    use Quantifier::*;
    let q = match (caps[1].to_ascii_lowercase().as_str(), caps.get(3).is_some()) {
        ("all", false) => All,
        ("no", false) => None,
        ("some", false) => Some,
        ("some", true) => SomeNot,
        _ => anyhow::bail!("ambiguous negation"),
    };
    Ok(Clause { q, a, b })
}
/// Under classical, non-existential 'all'. Both the query and its logical negation are tested.
pub fn entails(premises: &[&str], query: &str) -> Result<Verdict> {
    ensure!(premises.len() <= 32, "too many premises");
    let mut ids = BTreeMap::new();
    let mut p = premises
        .iter()
        .map(|s| formal(s, &mut ids))
        .collect::<Result<Vec<_>>>()?;
    let q = formal(query, &mut ids)?;
    p.push(q);
    let yes = satisfiable(&p, ids.len());
    p.pop();
    p.push(q.negate());
    let no = satisfiable(&p, ids.len());
    Ok(match (yes, no) {
        (true, false) => Verdict::Entailed,
        (false, true) => Verdict::Impossible,
        (true, true) => Verdict::Undetermined,
        (false, false) => Verdict::Inconsistent,
    })
}

fn syllogism(text: &str) -> Option<Deduction> {
    let (facts, query) = text.trim_end_matches('?').rsplit_once('.')?;
    let query = query.trim();
    let normalized;
    let query = if let Some(must) = query.strip_prefix("must ") {
        normalized = must.replacen(" be ", " are ", 1);
        &normalized
    } else {
        query.strip_prefix("does it follow that ")?
    };
    let facts = facts.split(['.', ';']).map(str::trim).collect::<Vec<_>>();
    let verdict = entails(&facts, query).ok()?;
    let reply = match verdict {
        Verdict::Entailed => {
            "Yes. No assignment satisfies the premises and the negation of the claim."
        }
        Verdict::Impossible => "No. The claim contradicts the premises.",
        Verdict::Undetermined => {
            "It does not follow. The premises allow both the claim and its negation."
        }
        Verdict::Inconsistent => {
            "The premises are inconsistent, so they cannot support a reliable conclusion."
        }
    };
    Some(Deduction {
        route: "logic".into(),
        reply: reply.into(),
        check: format!(
            "{} premises, claim and negation checked. {verdict:?}",
            facts.len()
        ),
    })
}

/// Lower and upper positions in every topological ordering. Reject contradictory relations.
pub fn positions(edges: &[(&str, &str)]) -> Result<BTreeMap<String, (usize, usize)>> {
    ensure!(
        !edges.is_empty() && edges.len() <= 128,
        "expected 1–128 constraints"
    );
    let mut ids = BTreeMap::new();
    for &(a, b) in edges {
        for k in [a, b] {
            ensure!(!k.is_empty() && k.len() <= 64, "bad name");
            let n = ids.len();
            ids.entry(k).or_insert(n);
        }
    }
    let n = ids.len();
    ensure!(n <= 64, "at most 64 items");
    let mut after = vec![0u64; n];
    for &(a, b) in edges {
        after[ids[a]] |= 1 << ids[b];
    }
    for k in 0..n {
        for i in 0..n {
            if after[i] & (1 << k) != 0 {
                after[i] |= after[k];
            }
        }
    }
    let mut ranges = BTreeMap::new();
    for (&name, &i) in &ids {
        ensure!(after[i] & (1 << i) == 0, "cyclic constraints");
        let before = after.iter().filter(|v| **v & (1 << i) != 0).count();
        ranges.insert(
            name.to_owned(),
            (1 + before, n - after[i].count_ones() as usize),
        );
    }
    Ok(ranges)
}
fn order(text: &str) -> Option<Deduction> {
    static EDGE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^([a-z][\w-]*) (?:is |arrived |comes |finished )?(before|after) ([a-z][\w-]*)(?: (?:but|and) (before|after) ([a-z][\w-]*))?$").unwrap()
    });
    static ASK: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^(?:who|what) (?:arrived|is|comes|finished) (first|second|third|fourth|fifth|last)\??$").unwrap()
    });
    let (rules, question) = text.rsplit_once('.')?;
    let mut edges = vec![];
    for line in rules.split(['.', ';']) {
        let c = EDGE.captures(line.trim())?;
        let a = c.get(1)?.as_str();
        for i in [2, 4] {
            if let Some(dir) = c.get(i) {
                let b = c.get(i + 1)?.as_str();
                edges.push(if dir.as_str() == "before" {
                    (a, b)
                } else {
                    (b, a)
                });
            }
        }
    }
    let caps = ASK.captures(question.trim())?;
    let ranges = positions(&edges).ok()?;
    let pos = match &caps[1] {
        "first" => 1,
        "second" => 2,
        "third" => 3,
        "fourth" => 4,
        "fifth" => 5,
        _ => ranges.len(),
    };
    if pos > ranges.len() {
        return None;
    }
    let names = ranges
        .iter()
        .filter(|(_, r)| r.0 <= pos && pos <= r.1)
        .map(|(n, _)| n.clone())
        .collect::<Vec<_>>();
    let reply = if names.len() == 1 {
        let mut name = names[0].clone();
        name[..1].make_ascii_uppercase();
        name
    } else {
        format!(
            "Underdetermined. Possible choices are {}.",
            names.join(", ")
        )
    };
    Some(Deduction {
        route: "order".into(),
        reply,
        check: format!(
            "Transitive closure of {} constraints leaves {} candidates at position {pos}.",
            edges.len(),
            names.len()
        ),
    })
}
/// Wait to the next departure, including the current minute. Times are elapsed minutes.
pub fn wait_minutes(first: u32, period: u32, arrival: u32) -> Option<u32> {
    if period == 0 {
        return None;
    }
    if arrival <= first {
        return Some(first - arrival);
    }
    Some((period - (arrival - first) % period) % period)
}
fn schedule(text: &str) -> Option<Deduction> {
    static RULE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"\bevery ([1-9][0-9]{0,3}) (minutes?|hours?) (?:starting (?:at )?|beginning (?:at )?|from )(\d{1,2}:\d\d)").unwrap()
    });
    static TIME: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\b([0-9]{1,2}):([0-9]{2})\b").unwrap());
    if !text.contains("wait")
        || !text.contains("how many minutes")
        || [
            " am",
            " pm",
            "delay",
            "late",
            "except",
            "midnight",
            "night",
            "tomorrow",
            "miss",
            "cancel",
            "yesterday",
            "transfer",
            "strictly",
        ]
        .iter()
        .any(|word| text.contains(word))
    {
        return None;
    }
    let c = RULE.captures(text)?;
    let period = c[1].parse::<u32>().ok()? * if c[2].starts_with("hour") { 60 } else { 1 };
    let times = TIME.captures_iter(text).collect::<Vec<_>>();
    if times.len() != 2 || times[0][0] != c[3] || text.matches("every ").count() != 1 {
        return None;
    }
    let minute = |i: usize| -> Option<u32> {
        let h = times[i][1].parse::<u32>().ok()?;
        let m = times[i][2].parse::<u32>().ok()?;
        (h < 24 && m < 60).then_some(h * 60 + m)
    };
    let first = minute(0)?;
    let arrival = minute(1)?;
    let wait = wait_minutes(first, period, arrival)?;
    let depart = arrival + wait;
    if depart >= 1440 {
        return None;
    }
    if depart < first
        || !(depart - first).is_multiple_of(period)
        || depart >= first + period && depart - period >= arrival
    {
        return None;
    }
    let clock = format!("{:02}:{:02}", depart / 60, depart % 60);
    let reply = if text.contains("only the") || text.contains("just the number") {
        wait.to_string()
    } else {
        let unit = if wait == 1 { "minute" } else { "minutes" };
        format!(
            "{wait} {unit}. The next departure is at {clock}, assuming same-day service and boarding at the departure minute."
        )
    };
    Some(Deduction {
        route: "schedule".into(),
        reply,
        check: format!(
            "Same-day fixed interval of {period} min. Checked that {clock} is the first departure at or after arrival."
        ),
    })
}

pub(crate) fn from_text(input: &str) -> Option<Deduction> {
    if let Some(answer) = crate::operations::solve(input) {
        return Some(answer);
    }
    if let Some(d) = crate::belief::solve_text(input, crate::belief::PerspectiveMode::Witnesses) {
        return Some(d);
    }
    if let Some(d) = crate::ordering::solve_text(input) {
        return Some(d);
    }
    let text = input.trim().to_ascii_lowercase();
    if text.contains("every ")
        && let Some(d) = schedule(&text)
    {
        return Some(d);
    }
    if text.contains(" are ")
        && let Some(d) = syllogism(&text)
    {
        return Some(d);
    }
    if (text.contains("before ") || text.contains("after "))
        && let Some(d) = order(&text)
    {
        return Some(d);
    }
    None
}
