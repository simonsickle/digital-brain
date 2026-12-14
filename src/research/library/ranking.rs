//! Combine two candidate lists without consulting any accepted answers.
//! The fitted target is the presence of an answer string in a passage.
//! Relevance alone must never license an answer.
use super::super::index::words;
use super::{Article, Library, Source, subject};
use anyhow::{Result, ensure};
use std::{collections::BTreeSet, sync::LazyLock};

pub const FEATURES: usize = 21;
pub static WEIGHTS: LazyLock<[f64; FEATURES]> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../calibration/library.json"))
        .expect("reference ranker weights")
});

#[derive(Debug, serde::Serialize)]
pub struct Passage {
    pub article: Article,
    /// One-based rank in the lookup by name, or zero for absent.
    pub name_rank: usize,
    /// One-based rank in the word search, or zero for absent.
    pub word_rank: usize,
    pub coverage: f64,
    pub score: f64,
    #[serde(skip)]
    pub features: [f64; FEATURES],
}

/// Cues describe likely sources. A question about a screenwriter often
/// needs a film article even when only the words "written by" appear.
fn expansion(key: &str) -> Option<&'static str> {
    Some(match key {
        "author" | "wrote" | "written" => {
            "wrote written authored author writer novelist novel book poem poetry play manga comic literature short literary published"
        }
        "director" | "directed" => {
            "directed director movie film television documentary drama comedy series anime"
        }
        "producer" | "produced" => "produced producer film television album directed song recorded",
        "screenwriter" => {
            "screenwriter written screenplay script film movie directed television comedy"
        }
        "composer" | "composed" => {
            "composed music musical song opera written composer released film soundtrack"
        }
        "genre" => "music album song studio band singer released film genre rock musical book game",
        "born" | "birthplace" => "born birth",
        "father" => "father parents child daughter son family",
        "mother" => "mother parents child daughter son family",
        "religion" => "religious religion church",
        "sport" => "sport player played plays club team athletic professional league",
        "capital" => "capital",
        _ => return None,
    })
}

fn reciprocal(rank: usize) -> f64 {
    if rank == 0 { 0. } else { 1. / rank as f64 }
}
fn position(s: &[String], value: &[String]) -> Option<usize> {
    if value.is_empty() {
        return None;
    }
    s.windows(value.len()).position(|x| x == value)
}

struct Scope {
    entity: Vec<String>,
    terms: BTreeSet<String>,
    related: BTreeSet<String>,
}
impl Scope {
    fn new(q: &str, name: &str) -> Self {
        let entity: Vec<_> = words(name).collect();
        let keys: Vec<_> = words(q)
            .filter(|w| {
                !entity.contains(w)
                    && !matches!(
                        w.as_str(),
                        "a" | "an"
                            | "of"
                            | "on"
                            | "in"
                            | "is"
                            | "are"
                            | "was"
                            | "were"
                            | "and"
                            | "the"
                            | "does"
                            | "do"
                            | "for"
                            | "with"
                            | "at"
                            | "or"
                            | "can"
                            | "you"
                            | "me"
                            | "what"
                            | "when"
                            | "where"
                            | "why"
                            | "which"
                            | "who"
                            | "whose"
                            | "how"
                    )
            })
            .collect();
        let mut related: BTreeSet<_> = keys
            .iter()
            .find_map(|w| expansion(w))
            .map(words)
            .into_iter()
            .flatten()
            .collect();
        let terms: BTreeSet<_> = keys.into_iter().collect();
        related.extend(terms.iter().cloned());
        Self {
            entity,
            terms,
            related,
        }
    }
    fn predictors(&self, doc: &Passage) -> [f64; FEATURES] {
        let title: Vec<_> = words(&doc.article.title).collect();
        let body: Vec<_> = words(&doc.article.text).collect();
        let at = position(&body, &self.entity);
        let cue = |s: &String| self.related.contains(s);
        let qualifier = doc
            .article
            .title
            .rsplit_once(" (")
            .is_some_and(|(_, label)| words(label).any(|s| cue(&s)));
        let mut terms = BTreeSet::new();
        let mut literal = false;
        for w in &body {
            if cue(w) {
                terms.insert(w);
                literal |= self.terms.contains(w);
            }
        }
        let near = at.is_some_and(|i| {
            let end = i + self.entity.len();
            body[end..]
                .iter()
                .take(15)
                .chain(body[..i].iter().rev().take(12))
                .any(cue)
        });
        let related = !terms.is_empty();
        let named = doc.name_rank > 0;
        [
            1.,
            f64::from(named),
            reciprocal(doc.name_rank),
            f64::from(doc.word_rank > 0),
            reciprocal(doc.word_rank),
            doc.coverage,
            f64::from(!self.entity.is_empty() && title == self.entity),
            f64::from(position(&title, &self.entity).is_some()),
            f64::from(at.is_some()),
            f64::from(at == Some(0)),
            (body.len() as f64).ln_1p() / 5.,
            f64::from(qualifier),
            f64::from(related),
            f64::from(body.iter().take(30).any(cue)),
            f64::from(literal),
            terms.len().min(4) as f64 / 4.,
            f64::from(near),
            f64::from(named && related),
            f64::from(named && qualifier),
            f64::from(named && literal),
            f64::from(related && at.is_some()),
        ]
    }
}
impl Passage {
    fn new(article: Article, name_rank: usize) -> Self {
        Self {
            article,
            name_rank,
            word_rank: 0,
            coverage: 0.,
            score: 0.,
            features: [0.; FEATURES],
        }
    }
    fn compute(&mut self, scope: &Scope, calibrated: bool) {
        self.features = scope.predictors(self);
        self.score = if calibrated {
            let z = self
                .features
                .iter()
                .zip(WEIGHTS.iter())
                .map(|(x, w)| x * w)
                .sum::<f64>();
            1. / (1. + (-z).exp())
        } else {
            // There is no fitted model for arbitrary personal references.
            reciprocal(self.name_rank) + 0.8 * reciprocal(self.word_rank)
        };
    }
}
impl Library {
    /// A local collection can have very different title conventions.
    /// Keep the fitted coefficients specific to the measured corpus.
    pub fn calibrated_ranking(&self) -> bool {
        self.stats().source == Source::Dbpedia
            && self.stats().entries == 4_635_921
            && self.stats().fingerprint == 8_516_139_085_992_187_912
    }
    /// Union in stable title-then-word order, before applying the learned
    /// ordering. A repeated identifier with different text is preserved.
    pub fn pool(&self, q: &str) -> Result<Vec<Passage>> {
        ensure!(q.chars().count() <= 512, "question too long");
        let name = subject(q).unwrap_or_default();
        let scope = Scope::new(q, name);
        let mut candidates: Vec<_> = self
            .titles(name, 12)?
            .into_iter()
            .enumerate()
            .map(|(i, a)| Passage::new(a, i + 1))
            .collect();
        for (i, hit) in self.search(q, 10)?.into_iter().enumerate() {
            let row = if let Some(pos) = candidates.iter().position(|v| v.article == hit.article) {
                if candidates[pos].word_rank != 0 {
                    continue;
                }
                &mut candidates[pos]
            } else {
                candidates.push(Passage::new(hit.article, 0));
                candidates.last_mut().unwrap()
            };
            row.word_rank = i + 1;
            row.coverage = hit.coverage;
        }
        for c in &mut candidates {
            c.compute(&scope, self.calibrated_ranking());
        }
        Ok(candidates)
    }
    /// Rank at most 22 short references for a question.
    pub fn passages(&self, q: &str, limit: usize) -> Result<Vec<Passage>> {
        ensure!(limit <= 100, "result limit too large");
        let mut candidates = self.pool(q)?;
        candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
        candidates.truncate(limit);
        Ok(candidates)
    }
}
