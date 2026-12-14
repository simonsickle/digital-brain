//! An optional learned interpretation of positive property descriptions.
//! Inputs must declare a vocabulary. The logical checker proves the
//! translation only. It cannot certify that a speaker meant that translation.
use crate::proof::{Literal, Rule, Theory};
use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::LazyLock,
};

const WIDTH: usize = 16384;
const SCALE: i32 = 16;
type Features = Vec<(u16, i32)>;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Vocabulary {
    pub names: BTreeSet<String>,
    pub properties: BTreeSet<String>,
}
impl Vocabulary {
    pub fn new(names: &[String], properties: &[String]) -> Result<Self> {
        let normal = |xs: &[String]| xs.iter().map(|x| x.trim().to_ascii_lowercase()).collect();
        let v = Self {
            names: normal(names),
            properties: normal(properties),
        };
        v.validate()?;
        Ok(v)
    }
    pub fn validate(&self) -> Result<()> {
        self.check(true)
    }
    fn check(&self, need_name: bool) -> Result<()> {
        ensure!(
            (usize::from(need_name)..=48).contains(&self.names.len())
                && (2..=96).contains(&self.properties.len()),
            "supply 1–48 names and 2–96 properties"
        );
        ensure!(
            self.names.is_disjoint(&self.properties),
            "names and properties must be distinct"
        );
        for name in self.names.union(&self.properties) {
            const RESERVED: &str = "not no and or nor neither never without if then unless except cannot is are was were isn aren doesn didn can don t someone anyone something person a an the only it they query claim every all some may must will either possibly maybe always ain won shouldn wouldn haven hasn couldn wasn weren";
            ensure!(
                !RESERVED.split_ascii_whitespace().any(|w| w == name),
                "reserved word in vocabulary"
            );
            ensure!(
                name.len() <= 32
                    && name.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
                    && name
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'),
                "use single lowercase words for names and properties"
            );
        }
        Ok(())
    }
}
/// Only user corrections are persisted. The default weights can be
/// regenerated exactly from the small set of original training sentences.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Reader {
    pub vocabulary: Vocabulary,
    pub corrections: u64,
    delta: BTreeMap<u16, i32>,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Strategy {
    Learned,
    Last,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Interpretation {
    pub theory: Theory,
    /// The consequence chosen for each rule, with raw classifier margin.
    /// A margin is not a calibrated probability.
    pub directions: Vec<Direction>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Direction {
    pub sentence: usize,
    pub conclusion: String,
    pub margin: i32,
}

fn add(v: &mut Features, key: &str) {
    // Deterministic signed feature hashing, independent of Rust's HashMap seed.
    let mut h = 2166136261u32;
    for b in key.bytes() {
        h = (h ^ b as u32).wrapping_mul(16777619)
    }
    let sign = if h & 0x80000000 == 0 { 1 } else { -1 };
    // Reserve a disjoint bank for user corrections. This keeps an
    // unfamiliar linking word from changing the positional prior, or
    // inheriting a learned meaning from an unrelated training word.
    let offset = if key.starts_with("teach:") { WIDTH } else { 0 };
    v.push(((offset + h as usize % WIDTH) as u16, sign));
}
struct Frame {
    name: Option<String>,
    properties: Vec<String>,
    features: Vec<Features>,
}
impl Frame {
    fn extract(s: &str, v: &Vocabulary) -> Result<Self> {
        ensure!(s.len() <= 1024, "sentence too long");
        let text = s.to_ascii_lowercase();
        let mut tokens = vec![];
        let mut name = None;
        let mut properties: Vec<String> = vec![];
        let mut positions = vec![];
        for w in text
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .filter(|w| !w.is_empty())
        {
            if v.names.contains(w) {
                ensure!(
                    name.as_deref().is_none_or(|n| n == w),
                    "one individual per observation"
                );
                name = Some(w.to_owned());
                tokens.push("@");
            } else if v.properties.contains(w) {
                if !properties.iter().any(|x| x == w) {
                    positions.push(tokens.len());
                    properties.push(w.to_owned());
                }
                tokens.push("#");
            } else {
                tokens.push(w);
            }
        }
        for (j, w) in tokens.iter().enumerate() {
            let next = tokens.get(j + 1).copied();
            let pair = (j.checked_sub(1).map(|i| tokens[i]), next);
            let unsupported = match *w {
                "not" => next != Some("only"),
                "no" => {
                    !matches!(next, Some("matter" | "wonder"))
                        && !tokens[j + 1..].starts_with(&["choice", "but"])
                }
                "without" => next != Some("saying"),
                // A choice of nouns for the subject can leave the condition
                // intact. A choice of properties changes the inference.
                "or" => !matches!(
                    pair,
                    (
                        Some("woman" | "man" | "boy" | "girl" | "male" | "female"),
                        Some("woman" | "man" | "boy" | "girl" | "male" | "female")
                    )
                ),
                "never" | "neither" | "nor" | "unless" | "except" | "cannot" | "aint" => true,
                "isn" | "aren" | "doesn" | "didn" | "wouldn" | "shouldn" | "wasn" | "weren"
                | "hasn" | "haven" | "couldn" | "can" | "won" | "don" => next == Some("t"),
                "if" if name.is_some() => true,
                _ => false,
            };
            ensure!(!unsupported, "use positive conjunctive statements");
        }
        ensure!(
            properties.len() > usize::from(name.is_none()) && properties.len() <= 9,
            "need a named observation or 2–9 mentioned properties in a rule"
        );
        let mut features = vec![];
        if name.is_none() {
            for (index, &at) in positions.iter().enumerate() {
                let mut f = vec![];
                let where_ = if index == 0 {
                    "first"
                } else if index + 1 == positions.len() {
                    "last"
                } else {
                    "middle"
                };
                add(&mut f, where_);
                // Relative positions of connective words transfer to
                // unfamiliar names and fillers. An unknown connector can
                // still be taught by giving it a new role.
                for (j, w) in tokens.iter().enumerate() {
                    if matches!(
                        *w,
                        "#" | "@"
                            | "is"
                            | "are"
                            | "a"
                            | "an"
                            | "the"
                            | "of"
                            | "and"
                            | "they"
                            | "it"
                            | "you"
                            | "be"
                            | "can"
                            | "to"
                            | "or"
                    ) {
                        continue;
                    }
                    if j < positions[0] || j > positions[positions.len() - 1] {
                        continue;
                    }
                    let side = if j < at { "left" } else { "right" };
                    let prev = positions.iter().copied().rfind(|&k| k < j);
                    let next = positions.iter().copied().find(|&k| k > j);
                    let nearest = if prev == Some(at) {
                        "prev"
                    } else if next == Some(at) {
                        "next"
                    } else {
                        side
                    };
                    add(&mut f, &format!("teach:{side}:{w}"));
                    add(&mut f, &format!("teach:{nearest}:{w}"));
                    if matches!(
                        *w,
                        "when"
                            | "whenever"
                            | "if"
                            | "provided"
                            | "because"
                            | "since"
                            | "given"
                            | "then"
                            | "therefore"
                            | "so"
                            | "by"
                            | "from"
                            | "implies"
                            | "causes"
                            | "yields"
                            | "leads"
                            | "follows"
                            | "results"
                            | "implied"
                            | "caused"
                            | "conclude"
                            | "means"
                            | "makes"
                            | "consequence"
                    ) {
                        add(&mut f, &format!("word:{side}:{w}"));
                        add(&mut f, &format!("near:{nearest}:{w}"));
                        add(&mut f, &format!("{where_}:{nearest}:{w}"));
                    }
                }
                features.push(f);
            }
        }
        Ok(Self {
            name,
            properties,
            features,
        })
    }
    fn scores(&self, weights: &[i32], delta: &BTreeMap<u16, i32>) -> Vec<i32> {
        self.features
            .iter()
            .map(|vector| {
                vector
                    .iter()
                    .map(|(key, sign)| {
                        (weights.get(*key as usize).copied().unwrap_or(0)
                            + delta.get(key).copied().unwrap_or(0).clamp(-2048, 2048))
                            * sign
                    })
                    .sum()
            })
            .collect()
    }
    fn label(&self, property: &str) -> Result<usize> {
        ensure!(self.name.is_none(), "teach with a rule, not an observation");
        self.properties
            .iter()
            .position(|p| p.eq_ignore_ascii_case(property))
            .context("the proposed conclusion must occur in the rule")
    }
}
fn winner(scores: &[i32]) -> usize {
    scores.iter().enumerate().max_by_key(|&(_, s)| s).unwrap().0
}
static BASE: LazyLock<Vec<i32>> = LazyLock::new(|| {
    let vocab = Vocabulary::new(
        &["actor".into()],
        &[
            "traita".into(),
            "traitb".into(),
            "traitc".into(),
            "traitd".into(),
        ],
    )
    .unwrap();
    let mut examples: Vec<_> = include_str!("../calibration/relations.txt")
        .lines()
        .filter(|s| !s.is_empty() && !s.starts_with('#'))
        .map(|s| {
            let (label, line) = s.split_once(' ').unwrap();
            let mut f = Frame::extract(line, &vocab).unwrap();
            for vector in &mut f.features {
                vector.retain(|(i, _)| (*i as usize) < WIDTH);
            }
            let y = f.label(label).unwrap();
            (f, y)
        })
        .collect();
    let mut w = vec![0; WIDTH];
    let mut sum = vec![0i64; WIDTH];
    let mut steps = 0;
    let empty = BTreeMap::new();
    let mut seed = 79u32;
    for _ in 0..12 {
        for i in (1..examples.len()).rev() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            examples.swap(i, seed as usize % (i + 1));
        }
        for (f, y) in &examples {
            let scores = f.scores(&w, &empty);
            let predicted = (0..scores.len())
                .filter(|&j| j != *y)
                .max_by_key(|&j| scores[j])
                .unwrap();
            if scores[*y] - scores[predicted] < 4 {
                for (sign, label) in [(1, *y), (-1, predicted)] {
                    for &(i, s) in &f.features[label] {
                        w[i as usize] += sign * s;
                    }
                }
            }
            for (a, b) in sum.iter_mut().zip(&w) {
                *a += i64::from(*b);
            }
            steps += 1;
        }
    }
    sum.into_iter()
        .map(|x| ((x * i64::from(SCALE)) as f64 / steps as f64).round() as i32)
        .collect()
});
impl Reader {
    /// Validate persisted state. An empty vocabulary is allowed until the
    /// first named problem, which can supply a local one instead.
    pub fn validate(&self) -> Result<()> {
        if self.vocabulary != Vocabulary::default() {
            self.vocabulary.validate()?;
        }
        ensure!(
            self.delta
                .iter()
                .all(|(&k, &v)| (WIDTH..2 * WIDTH).contains(&(k as usize))
                    && (-2048..=2048).contains(&v)),
            "invalid correction weights"
        );
        Ok(())
    }
    fn symbols(&self, s: &str, need_name: bool) -> Result<Vocabulary> {
        ensure!(s.len() <= 16_384, "problem too long");
        let mut v = Vocabulary::default();
        for (i, tag) in s.match_indices(['@', '#']) {
            ensure!(
                !s[..i].ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_'),
                "start a new word before a symbol"
            );
            let word = s[i + 1..]
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .next()
                .unwrap_or_default()
                .to_ascii_lowercase();
            ensure!(!word.is_empty(), "empty symbol");
            if tag == "@" {
                v.names.insert(word);
            } else {
                v.properties.insert(word);
            }
        }
        if v == Vocabulary::default() {
            v = self.vocabulary.clone();
        }
        v.check(need_name)?;
        Ok(v)
    }
    /// Read complete statements with a saved vocabulary, or declare a
    /// temporary one inline (@name, #property). Never change saved symbols.
    pub fn interpret(&self, statements: &str) -> Result<Interpretation> {
        let vocabulary = self.symbols(statements, true)?;
        let lines = statements
            .split(['.', '\n'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect::<Vec<_>>();
        self.decode(&vocabulary, &lines, Strategy::Learned)
    }

    /// Update on a correction to translation, not a grade on the final
    /// conclusion. An answer label alone cannot identify a misread rule.
    pub fn teach(&mut self, sentence: &str, consequence: &str) -> Result<()> {
        ensure!(
            !sentence.trim_end_matches('.').contains(['.', '\n']),
            "teach one rule per lesson"
        );
        let vocabulary = self.symbols(sentence, false)?;
        let f = Frame::extract(sentence, &vocabulary)?;
        let y = f.label(consequence.trim().trim_start_matches('#'))?;
        let mut delta = self.delta.clone();
        // Bounded online perceptron steps. A contradictory convention can
        // be relearned, without changing the proof rules themselves.
        for attempt in 0..=16 {
            let scores = f.scores(&BASE, &delta);
            let k = (0..scores.len())
                .filter(|&j| j != y)
                .max_by_key(|&j| scores[j])
                .unwrap();
            // Leave at least one update unit between readings so a single
            // feature collision is less likely to undo a prior lesson.
            if scores[y] - scores[k] >= SCALE {
                self.delta = delta;
                self.corrections = self.corrections.saturating_add(1);
                return Ok(());
            }
            if attempt == 16 {
                break;
            }
            for (label, direction) in [(y, 1), (k, -1)] {
                for &(key, sign) in &f.features[label] {
                    if (key as usize) < WIDTH {
                        continue;
                    }
                    let w = delta.entry(key).or_default();
                    *w = w
                        .saturating_add(SCALE * direction * sign)
                        .clamp(-2048, 2048);
                }
            }
        }
        anyhow::bail!("could not separate the two readings within the teaching budget")
    }
    pub fn read(&self, lines: &[String], strategy: Strategy) -> Result<Interpretation> {
        self.vocabulary.validate()?;
        self.decode(&self.vocabulary, lines, strategy)
    }
    fn decode(
        &self,
        vocabulary: &Vocabulary,
        lines: &[String],
        strategy: Strategy,
    ) -> Result<Interpretation> {
        ensure!((1..=64).contains(&lines.len()), "expected 1–64 statements");
        let mut theory = Theory::default();
        let mut directions = vec![];
        for (i, line) in lines.iter().enumerate() {
            let f =
                Frame::extract(line, vocabulary).with_context(|| format!("statement {}", i + 1))?;
            let fact = |p: &str| Literal {
                subject: f.name.clone().unwrap_or_else(|| "?person".into()),
                predicate: p.to_owned(),
                negative: false,
                object: None,
            };
            if f.name.is_some() {
                theory.facts.extend(f.properties.iter().map(|x| fact(x)));
                ensure!(theory.facts.len() <= 128, "too many observations");
            } else {
                let scores = f.scores(&BASE, &self.delta);
                let best = match strategy {
                    Strategy::Learned => winner(&scores),
                    Strategy::Last => scores.len() - 1,
                };
                let other = scores
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != best)
                    .map(|(_, v)| *v)
                    .max()
                    .unwrap();
                directions.push(Direction {
                    sentence: i,
                    conclusion: f.properties[best].clone(),
                    margin: scores[best] - other,
                });
                let requires = f
                    .properties
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != best)
                    .map(|(_, p)| fact(p))
                    .collect();
                theory.rules.push(Rule {
                    requires,
                    concludes: fact(&f.properties[best]),
                });
            }
        }
        Ok(Interpretation { theory, directions })
    }
}
