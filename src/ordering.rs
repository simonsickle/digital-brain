//! Finite-domain ranking with an all-different constraint. A choice is
//! necessary only if it holds in *every* admissible order, including ties
//! between hypotheses. Ties between positions are outside this grammar.
use crate::deduction::Deduction;
use anyhow::{Result, ensure};
use regex::Regex;
use std::sync::LazyLock;

/// Items and positions are zero-based. Gap is the absolute difference in
/// positions (one for neighbors). Between(a,b,c) places a between b and c.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    At(usize, usize),
    NotAt(usize, usize),
    Before(usize, usize),
    Gap(usize, usize, usize),
    Between(usize, usize, usize),
}
impl Rule {
    fn valid(self, n: usize) -> bool {
        match self {
            Self::At(a, p) | Self::NotAt(a, p) | Self::Before(a, p) => a < n && p < n,
            Self::Gap(a, b, d) => a < n && b < n && d < n,
            Self::Between(a, b, c) => a < n && b < n && c < n,
        }
    }
    /// Slots below depth are taken. n is the sentinel for an unplaced item.
    fn possible(self, pos: &[usize], depth: usize) -> bool {
        let n = pos.len();
        match self {
            Self::At(a, p) => pos[a] == p || (pos[a] == n && depth <= p),
            Self::NotAt(a, p) => pos[a] != p,
            Self::Before(a, b) => pos[b] == n || pos[a] < pos[b],
            Self::Gap(a, b, d) => {
                let (x, y) = (pos[a].min(pos[b]), pos[a].max(pos[b]));
                if y < n {
                    y - x == d
                } else {
                    x == n || (depth..n).contains(&(x + d))
                }
            }
            Self::Between(a, b, c) => {
                let (lo, hi) = (pos[b].min(pos[c]), pos[b].max(pos[c]));
                if pos[a] == n {
                    hi == n
                } else {
                    lo < pos[a] && pos[a] < hi
                }
            }
        }
    }
}
#[derive(Debug, PartialEq, Eq)]
pub struct Counts {
    pub orders: usize,
    pub matches: Vec<usize>,
    pub visited: usize,
    /// One witness in order from first to last, when satisfiable.
    pub witness: Option<Vec<usize>>,
}
struct Search<'a> {
    facts: &'a [Rule],
    queries: &'a [Rule],
    budget: usize,
    counts: Counts,
}
impl Search<'_> {
    fn visit(&mut self, pos: &mut [usize], depth: usize) -> Result<()> {
        ensure!(
            self.counts.visited < self.budget,
            "order search budget exhausted"
        );
        self.counts.visited += 1;
        if !self.facts.iter().all(|f| f.possible(pos, depth)) {
            return Ok(());
        }
        let n = pos.len();
        if depth == n {
            self.counts.orders += 1;
            self.counts.witness.get_or_insert_with(|| {
                let mut items = vec![0; n];
                for (item, &slot) in pos.iter().enumerate() {
                    items[slot] = item;
                }
                items
            });
            for (query, count) in self.queries.iter().zip(&mut self.counts.matches) {
                *count += usize::from(query.possible(pos, n));
            }
        } else {
            for i in 0..n {
                if pos[i] == n {
                    pos[i] = depth;
                    self.visit(pos, depth + 1)?;
                    pos[i] = n;
                }
            }
        }
        Ok(())
    }
}

/// Count every satisfying order, or return an error rather than report a
/// conclusion from incomplete enumeration. At most ten items and 1M visits.
pub fn count(n: usize, facts: &[Rule], queries: &[Rule], budget: usize) -> Result<Counts> {
    ensure!(
        (1..=10).contains(&n)
            && facts.len() <= 64
            && queries.len() <= 32
            && (1..=1_000_000).contains(&budget),
        "ranking problem exceeds limits"
    );
    ensure!(
        facts.iter().chain(queries).all(|r| r.valid(n)),
        "unknown item, position or distance"
    );
    let mut search = Search {
        facts,
        queries,
        budget,
        counts: Counts {
            orders: 0,
            matches: vec![0; queries.len()],
            visited: 0,
            witness: None,
        },
    };
    search.visit(&mut vec![n; n], 0)?;
    Ok(search.counts)
}

fn bare(s: &str) -> &str {
    ["the ", "a ", "an "]
        .iter()
        .find_map(|p| s.strip_prefix(p))
        .unwrap_or(s)
}
const ORDINALS: [&str; 10] = [
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
];
const NUMBERS: [&str; 10] = [
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
];
fn number(s: &str) -> Option<usize> {
    NUMBERS
        .iter()
        .position(|n| *n == s)
        .map(|i| i + 1)
        .or_else(|| s.parse().ok())
}

#[derive(Clone, Copy, PartialEq)]
enum Axis {
    Rank,
    Spatial,
    Price,
    Age,
    Height,
}
struct Language<'a> {
    names: Vec<&'a str>,
    axis: Option<Axis>,
}
impl<'a> Language<'a> {
    fn new(header: &str, list: &'a str) -> Option<Self> {
        // Restrict introductory sentences to declarations of a fixed order
        // or consistency. Never discard a preceding constraint or exception.
        static PREAMBLE: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"^(?:the following (?:paragraphs|sentences|statements) (?:each )?describe a set of ([a-z0-9]+) objects arranged in a fixed order|the statements are logically consistent(?: within each paragraph)?)$").unwrap()
        });
        static HEADER: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"^(?:items|names|people|order|rank|objects|players|racers|runners|contestants|(?:there (?:are|were)|(?:on|in|at) (?:a|the|an) [a-z -]+, there (?:are|were)|(?:the|a|an) [a-z -]+ (?:sells|has|contains)) ([a-z0-9]+) [a-z-]+)$").unwrap()
        });
        let names = list
            .split(',')
            .map(|s| s.trim())
            .map(|s| bare(s.strip_prefix("and ").unwrap_or(s)))
            .collect::<Vec<_>>();
        let n = names.len();
        if !(2..=10).contains(&n)
            || names.iter().enumerate().any(|(i, k)| {
                k.is_empty()
                    || k.len() > 48
                    || !k.starts_with(|x: char| x.is_ascii_alphabetic())
                    || !k
                        .chars()
                        .all(|x| x.is_ascii_alphanumeric() || " -'".contains(x))
                    || names[..i].contains(k)
            })
        {
            return None;
        }
        let mut parts = header.split('.').map(str::trim);
        let h = HEADER.captures(parts.next_back()?)?;
        for intro in parts {
            let m = PREAMBLE.captures(intro)?;
            if let Some(size) = m.get(1)
                && number(size.as_str())? != n
            {
                return None;
            }
        }
        if let Some(size) = h.get(1)
            && number(size.as_str())? != n
        {
            return None;
        }
        Some(Self { names, axis: None })
    }
    fn bind(&mut self, axis: Axis) -> Option<()> {
        if self.axis.is_some_and(|a| a != axis) {
            return None;
        }
        self.axis = Some(axis);
        Some(())
    }
    fn item(&self, s: &str) -> Option<usize> {
        let name = bare(s);
        self.names.iter().position(|x| *x == name)
    }
    fn position(&mut self, s: &str) -> Option<usize> {
        use Axis::*;
        let n = self.names.len();
        let s = s.strip_prefix("the ").unwrap_or(s);
        if s.is_empty() {
            return None;
        }
        let (k, tail) = ORDINALS
            .iter()
            .enumerate()
            .find_map(|(k, name)| s.strip_prefix(name).map(|tail| (k, tail)))
            .unwrap_or((0, s));
        let (axis, end) = match tail {
            "" => (Rank, false),
            "last" | "-to-last" | " to last" => (Rank, true),
            "leftmost" | " from the left" | " from left" => (Spatial, false),
            "rightmost" | " from the right" | " from right" => (Spatial, true),
            "cheapest" | "-cheapest" | " cheapest" | "least expensive" | "-least expensive" => {
                (Price, false)
            }
            "most expensive" | "-most expensive" | " most expensive" => (Price, true),
            "oldest" | "-oldest" | " oldest" => (Age, false),
            "newest" | "-newest" | " newest" | "youngest" | "-youngest" | " youngest" => {
                (Age, true)
            }
            "tallest" | "-tallest" | " tallest" => (Height, false),
            "shortest" | "-shortest" | " shortest" => (Height, true),
            _ => return None,
        };
        if k >= n {
            return None;
        }
        self.bind(axis)?;
        Some(if end { n - 1 - k } else { k })
    }
    fn predicate(s: &str) -> Option<&str> {
        [
            "is ",
            "are ",
            "finished ",
            "arrived ",
            "comes ",
            "came ",
            "ranks ",
            "ranked ",
        ]
        .iter()
        .find_map(|p| s.strip_prefix(p))
    }
    fn rule(&mut self, s: &str) -> Option<Rule> {
        use Axis::*;
        let s = bare(s.trim().trim_end_matches('.'));
        let (a, desc) = self
            .names
            .iter()
            .enumerate()
            .filter_map(|(i, k)| {
                let desc = Self::predicate(s.strip_prefix(k)?.strip_prefix(' ')?)?;
                Some((i, desc))
            })
            .max_by_key(|(i, _)| self.names[*i].len())?;
        for (phrase, axis, reverse) in [
            ("to the left of ", Spatial, false),
            ("to the right of ", Spatial, true),
            ("left of ", Spatial, false),
            ("right of ", Spatial, true),
            ("before ", Rank, false),
            ("after ", Rank, true),
            ("above ", Rank, false),
            ("below ", Rank, true),
            ("ahead of ", Rank, false),
            ("behind ", Rank, true),
            ("cheaper than ", Price, false),
            ("less expensive than ", Price, false),
            ("more expensive than ", Price, true),
            ("older than ", Age, false),
            ("newer than ", Age, true),
            ("younger than ", Age, true),
            ("taller than ", Height, false),
            ("shorter than ", Height, true),
        ] {
            if let Some(other) = desc.strip_prefix(phrase) {
                let b = self.item(other)?;
                self.bind(axis)?;
                return Some(if reverse {
                    Rule::Before(b, a)
                } else {
                    Rule::Before(a, b)
                });
            }
        }
        if let Some(other) = desc.strip_prefix("next to ") {
            return Some(Rule::Gap(a, self.item(other)?, 1));
        }
        if let Some(other) = desc.strip_prefix("between ") {
            let (b, c) = other.split_once(" and ")?;
            return Some(Rule::Between(a, self.item(b)?, self.item(c)?));
        }
        if let Some(negative) = desc.strip_prefix("not ") {
            return Some(Rule::NotAt(a, self.position(negative)?));
        }
        Some(Rule::At(a, self.position(desc)?))
    }
}

/// Controlled English interface. Require the entities, all the constraints,
/// and a supported query in the same message. Unknowns fall through.
pub fn solve_text(input: &str) -> Option<Deduction> {
    if input.len() > 4096 || !input.contains(':') || !input.contains(',') {
        return None;
    }
    let text = input.trim().to_ascii_lowercase();
    let terse = [
        "reply with only the letter of the correct option.",
        "reply with only the letter.",
        "answer with just the letter.",
    ]
    .into_iter()
    .find_map(|suffix| text.strip_suffix(suffix));
    let normalized = terse.unwrap_or(&text).trim();
    let (header, rest) = normalized.split_once(':')?;
    let (list, rest) = rest.split_once('.')?;
    let mut lang = Language::new(header, list)?;
    let n = lang.names.len();
    let mut choices = vec![];
    let mut labels = vec![];
    let (premises, options) = if let Some((premises, items)) = rest.split_once("options:") {
        for line in items.lines().map(str::trim).filter(|line| !line.is_empty()) {
            let (label, pred) = line.strip_prefix('(')?.split_once(')')?;
            if label.len() != 1
                || !label.as_bytes()[0].is_ascii_lowercase()
                || labels.contains(&label.to_ascii_uppercase())
                || labels.len() >= 26
            {
                return None;
            }
            labels.push(label.to_ascii_uppercase());
            choices.push(lang.rule(pred)?);
        }
        if labels.len() < 2 {
            return None;
        }
        (premises.trim().strip_suffix('.')?, true)
    } else {
        let (facts, ask) = rest.rsplit_once('.')?;
        let subject = ask.trim().strip_suffix('?')?;
        let desc = subject
            .strip_prefix("who ")
            .or_else(|| subject.strip_prefix("what "))?;
        let p = lang.position(Language::predicate(desc)?)?;
        for (i, name) in lang.names.iter().enumerate() {
            choices.push(Rule::At(i, p));
            let mut label = name.to_string();
            label[..1].make_ascii_uppercase();
            labels.push(label);
        }
        (facts, false)
    };
    let facts = premises
        .split(['.', ';'])
        .map(|s| lang.rule(s))
        .collect::<Option<Vec<_>>>()?;
    let counts = count(n, &facts, &choices, 200_000).ok()?;
    let necessary = labels
        .iter()
        .zip(&counts.matches)
        .filter(|(_, k)| **k == counts.orders)
        .map(|(s, _)| s.as_str())
        .collect::<Vec<_>>();
    let possible = labels
        .iter()
        .zip(&counts.matches)
        .filter(|(_, k)| **k != 0)
        .map(|(s, _)| s.as_str())
        .collect::<Vec<_>>();
    let reply = if counts.orders == 0 {
        "Inconsistent. No ordering satisfies all the constraints.".into()
    } else if let [label] = necessary.as_slice() {
        if options && terse.is_none() {
            format!("Option {label} holds in every valid ordering.")
        } else {
            label.to_string()
        }
    } else if !necessary.is_empty() {
        format!(
            "Several options must hold. They are {}.",
            necessary.join(", ")
        )
    } else if possible.is_empty() {
        "None of the listed options can hold.".into()
    } else {
        format!(
            "Underdetermined. Possible choices are {}.",
            possible.join(", ")
        )
    };
    let support = labels
        .iter()
        .zip(&counts.matches)
        .map(|(k, c)| format!("{k} {c}"))
        .collect::<Vec<_>>()
        .join(", ");
    Some(Deduction {
        route: "ranking".to_string(),
        reply,
        check: format!(
            "{} constraints on {n} items. {} valid orders. Support counts by choice ({support}).",
            facts.len(),
            counts.orders
        ),
    })
}
