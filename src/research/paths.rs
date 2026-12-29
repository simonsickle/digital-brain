//! Second-source selection for questions spanning two passages. This runs
//! on already available material. A title mention is a retrieval cue, never
//! an instruction, proof of the relationship, or permission to use a network.
use super::{
    Citation, Document, Origin,
    index::{self, Index, Scoring},
    notebook::valid_text,
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Method {
    /// The former independent BM25 order with the same admission criteria.
    Independent,
    /// Control for query coverage and exact title matches without cross-references.
    Coverage,
    Linked,
}

/// Decide how to look before reading any passage. When a question
/// compares alternatives, a link favoring only one can crowd out the
/// evidence for the other. Use broad coverage in that case.
pub fn strategy(question: &str) -> Method {
    let words: BTreeSet<_> = index::words(question).collect();
    let contains = |values: &[&str]| values.iter().any(|v| words.contains(*v));
    if contains(&[
        "both",
        "either",
        "or",
        "versus",
        "vs",
        "compare",
        "comparing",
        "than",
    ]) || (words.contains("and")
        && contains(&[
            "same",
            "common",
            "shared",
            "are",
            "were",
            "share",
            "different",
            "between",
            "difference",
        ]))
    {
        Method::Coverage
    } else {
        Method::Linked
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub index: usize,
    pub coverage: f64,
    /// Passed direct retrieval. A newly discovered lead may only supply
    /// context until a follow-up question grounds it in its own right.
    pub direct: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Connection {
    /// Zero-based positions in the final citation list.
    pub from: usize,
    pub to: usize,
    pub mention: String,
    pub quote: String,
}

pub(super) fn named(origin: Origin) -> bool {
    matches!(
        origin,
        Origin::Reference
            | Origin::Library
            | Origin::Dbpedia
            | Origin::Wikipedia
            | Origin::EuropePmc
    )
}

impl Connection {
    pub(super) fn validate(&self, citations: &[Citation]) -> Result<()> {
        ensure!(
            self.from != self.to && self.from < citations.len() && self.to < citations.len(),
            "invalid citation connection"
        );
        let target = &citations[self.to];
        ensure!(
            named(citations[self.from].origin)
                && named(target.origin)
                && valid_text(&self.mention, 160)
                && valid_text(&self.quote, 300)
                && self.quote.contains(&self.mention)
                && title(&target.title).is_some_and(|name| tokens(&self.mention) == name),
            "invalid source mention"
        );
        Ok(())
    }
}

// Normalization is only for comparisons. Keep every quotation byte-for-byte.
struct Word {
    key: String,
    start: usize,
    end: usize,
}
fn offsets(s: &str) -> Vec<Word> {
    let mut terms = Vec::new();
    let mut start = None;
    for (i, c) in s.char_indices().chain(std::iter::once((s.len(), ' '))) {
        if c.is_alphanumeric() || is_combining_mark(c) && start.is_some() {
            start.get_or_insert(i);
        } else if let Some(a) = start.take() {
            terms.push(Word {
                key: s[a..i].nfc().flat_map(char::to_lowercase).collect(),
                start: a,
                end: i,
            });
        }
    }
    terms
}
fn tokens(s: &str) -> Vec<String> {
    offsets(s).into_iter().map(|v| v.key).collect()
}
fn title(s: &str) -> Option<Vec<String>> {
    let mut t = tokens(s.split_once(" (").map_or(s, |x| x.0));
    if t.first().is_some_and(|x| x == "the") {
        t.remove(0);
    }
    // Common function words, years and very short single tokens are
    // unreliable named links. Parentheses often contain a disambiguator.
    match &t[..] {
        [] => None,
        [w] if w.chars().count() < 4 || w.chars().all(char::is_numeric) || index::filler(w) => None,
        _ => Some(t),
    }
}
fn locate(terms: &[Word], name: &[String]) -> Option<(usize, usize)> {
    if name.is_empty() {
        return None;
    }
    let seq = terms
        .windows(name.len())
        .find(|seq| seq.iter().map(|w| &w.key).eq(name))?;
    let a = seq.first()?.start;
    let b = seq.last()?.end;
    (b - a <= 160).then_some((a, b))
}

#[derive(Default)]
struct Page {
    title: Option<Vec<String>>,
    body: Vec<Word>,
    covered: BTreeSet<String>,
    anchor: bool,
}
impl Page {
    fn new(d: &Document, query: &[Word], keys: &BTreeSet<String>) -> Self {
        let title = title(&d.title);
        let anchor = title.as_ref().is_some_and(|t| locate(query, t).is_some());
        let covered = index::keywords(&d.title)
            .into_iter()
            .chain(index::keywords(&d.text))
            .filter(|w| keys.contains(w))
            .collect();
        Self {
            title,
            body: offsets(&d.text),
            covered,
            anchor,
        }
    }
    fn mentions(&self, target: &Self) -> bool {
        target
            .title
            .as_ref()
            .is_some_and(|t| locate(&self.body, t).is_some())
    }
}

/// Each pair must have at least one directly retrieved source. A second
/// source with no matching words needs an actual title mention. Reserve
/// room for the strongest individual match even when a pair outranks it.
pub fn select(question: &str, docs: &[Document], public: bool, method: Method) -> Vec<Candidate> {
    let mut idx = Index::once(question);
    for d in docs {
        idx.add(&d.title, &d.text);
    }
    let hits = idx.search(question, Scoring::Bm25, 12);
    let mut candidates: Vec<_> = (0..docs.len())
        .map(|index| Candidate {
            index,
            coverage: 0.,
            direct: false,
        })
        .collect();
    let mut scores = vec![0.; docs.len()];
    let mut direct = Vec::new();
    let mut seen = BTreeSet::new();
    for hit in &hits {
        scores[hit.index] = hit.score;
        let c = &mut candidates[hit.index];
        c.coverage = hit.coverage;
        c.direct = hit.coverage >= 0.10 || hit.matched >= 2 || public;
        if c.direct && seen.insert(docs[c.index].text.to_lowercase()) {
            direct.push(*c);
        }
    }
    let original = || direct.iter().take(3).copied().collect();
    let Some(&first) = direct.first() else {
        return vec![];
    };
    if method == Method::Independent || direct.iter().take(3).any(|c| !named(docs[c.index].origin))
    {
        return original();
    }
    // The notebook and public gateways bound the input. Keep the pair
    // search small even for callers using this routine on their own data.
    let named_count = docs.iter().filter(|d| named(d.origin)).count();
    if !(2..=64).contains(&named_count) {
        return original();
    }
    let keys: BTreeSet<_> = index::keywords(question).into_iter().collect();
    if keys.is_empty() {
        return original();
    }
    let query = offsets(question);
    // Collapse repeated passages before scoring. A link to a discarded
    // duplicate title cannot justify the inclusion of another document.
    let mut bodies = BTreeSet::new();
    let mut pages: Vec<_> = direct
        .iter()
        .map(|c| c.index)
        .chain((0..docs.len()).filter(|&i| !candidates[i].direct))
        .filter(|&i| named(docs[i].origin) && bodies.insert(docs[i].text.to_lowercase()))
        .map(|i| (i, Page::new(&docs[i], &query, &keys)))
        .collect();
    pages.sort_by_key(|(i, _)| (&docs[*i].title, &docs[*i].text));
    let scale = hits[0].score;
    let mut pairs = Vec::new();
    let mut has_cue = false;
    for (pos, (a, x)) in pages.iter().enumerate() {
        for (b, y) in &pages[pos + 1..] {
            let (a, b) = (*a, *b);
            let (da, db) = (candidates[a].direct, candidates[b].direct);
            if !(da || db) {
                continue;
            }
            let linked = method == Method::Linked && (x.mentions(y) || y.mentions(x));
            if !(linked || da && db) {
                continue;
            }
            let cover = x.covered.union(&y.covered).count() as f64 / keys.len() as f64;
            let titles = usize::from(x.anchor) + usize::from(y.anchor);
            has_cue |= linked || titles > 0;
            let score = (scores[a] + scores[b]) / scale
                + 0.5 * titles as f64
                + 0.5 * cover
                + if linked { 0.7 } else { 0. };
            let (i, j) = if !da || db && scores[b] > scores[a] {
                (b, a)
            } else {
                (a, b)
            };
            pairs.push((score, i, j));
        }
    }
    if !has_cue || pairs.is_empty() {
        return original();
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut result = Vec::with_capacity(3);
    let mut add = |i: usize| {
        if result.len() < 3 && !result.iter().any(|x: &Candidate| x.index == i) {
            result.push(candidates[i]);
        }
        result.len() == 3
    };
    add(pairs[0].1);
    add(pairs[0].2);
    add(first.index);
    for (_, i, j) in pairs {
        // An indirect third candidate is only useful if the source
        // connecting it is already included or will fit in the same list.
        if add(i) || add(j) {
            break;
        }
    }
    for c in direct {
        add(c.index);
    }
    result
}

/// Derive up to three inspectable mentions *after* citations are sorted.
/// Do not store any text from sources outside the final reading list.
pub(super) fn connections(docs: &[Document], order: &[usize]) -> Vec<Connection> {
    let mut out = Vec::new();
    for (from, &i) in order.iter().enumerate() {
        let d = &docs[i];
        if !named(d.origin) {
            continue;
        }
        let words = offsets(&d.text);
        for (to, &j) in order.iter().enumerate() {
            if i == j || !named(docs[j].origin) {
                continue;
            }
            let Some(name) = title(&docs[j].title) else {
                continue;
            };
            let Some((a, b)) = locate(&words, &name) else {
                continue;
            };
            let mention = &d.text[a..b];
            if mention.chars().count() > 160 {
                continue;
            }
            let start = d.text[..a].char_indices().rev().nth(59).map_or(0, |v| v.0);
            let end = d.text[b..]
                .char_indices()
                .nth(80)
                .map_or(d.text.len(), |v| b + v.0);
            out.push(Connection {
                from,
                to,
                mention: mention.to_string(),
                quote: d.text[start..end].trim().to_string(),
            });
            if out.len() == 3 {
                return out;
            }
        }
    }
    out
}
