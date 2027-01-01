//! Deterministic inverted index. The ranker never receives document IDs,
//! answer keys, citations, the source of a query or the model's own answer.
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
};

pub fn words(text: &str) -> impl Iterator<Item = String> + '_ {
    lowercase(text).map(Cow::into_owned)
}
/// Borrow the common case of an ASCII word without capitals.
pub(crate) fn lowercase(text: &str) -> impl Iterator<Item = Cow<'_, str>> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty() && s.len() <= 128)
        .map(|s| {
            if s.bytes().all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9')) {
                Cow::Borrowed(s)
            } else {
                Cow::Owned(s.to_lowercase())
            }
        })
}
pub(crate) fn filler(w: &str) -> bool {
    w.len() == 1 && !w.as_bytes()[0].is_ascii_digit()
        || matches!(
            w,
            "a" | "about"
                | "according"
                | "also"
                | "an"
                | "and"
                | "are"
                | "as"
                | "at"
                | "be"
                | "been"
                | "by"
                | "can"
                | "could"
                | "did"
                | "do"
                | "does"
                | "explain"
                | "find"
                | "for"
                | "from"
                | "give"
                | "had"
                | "has"
                | "have"
                | "how"
                | "i"
                | "if"
                | "in"
                | "into"
                | "is"
                | "it"
                | "may"
                | "me"
                | "my"
                | "of"
                | "on"
                | "or"
                | "please"
                | "should"
                | "some"
                | "tell"
                | "than"
                | "that"
                | "the"
                | "their"
                | "then"
                | "there"
                | "they"
                | "this"
                | "those"
                | "to"
                | "was"
                | "we"
                | "were"
                | "what"
                | "when"
                | "where"
                | "which"
                | "who"
                | "whom"
                | "whose"
                | "why"
                | "will"
                | "with"
                | "would"
                | "you"
                | "your"
        )
}
pub(crate) fn stem(word: &str) -> String {
    let mut w = word;
    if w.len() > 4 && w.ends_with("ies") {
        return format!("{}y", &w[..w.len() - 3]);
    }
    if w.len() > 4
        && w.ends_with('s')
        && !w.ends_with("ss")
        && !w.ends_with("us")
        && !w.ends_with("is")
    {
        w = &w[..w.len() - 1];
    }
    if w.len() > 6 && w.ends_with("ing") {
        w = &w[..w.len() - 3];
    } else if w.len() > 5 && w.ends_with("ed") {
        w = &w[..w.len() - 2];
    }
    w.to_owned()
}
pub fn keywords(text: &str) -> Vec<String> {
    stems(text).collect()
}
/// The same terms on demand, for a search that can stop at the first match.
pub(crate) fn stems(text: &str) -> impl Iterator<Item = String> + '_ {
    lowercase(text).filter(|w| !filler(w)).map(|w| stem(&w))
}
#[derive(Clone, Copy, Debug)]
struct Posting {
    index: usize,
    title: u32,
    body: u32,
}
#[derive(Default)]
pub struct Index {
    postings: BTreeMap<String, Vec<Posting>>,
    lengths: Vec<f64>,
    total: f64,
    /// Terms of the only query this index will ever be asked, if known.
    only: Option<BTreeSet<String>>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scoring {
    Overlap,
    Bm25,
}
#[derive(Clone, Debug)]
pub struct Hit {
    pub index: usize,
    pub score: f64,
    pub matched: usize,
    /// Fraction of query content words covered, weighted by inverse
    /// document frequency. Unseen words count against the candidate.
    pub coverage: f64,
}
impl Index {
    /// An index for one search. Other terms still count towards the lengths
    /// but get no postings, so it must not be searched for anything else.
    pub(crate) fn once(query: &str) -> Self {
        Self {
            only: Some(stems(query).collect()),
            ..Default::default()
        }
    }
    pub fn add(&mut self, title: &str, body: &str) -> usize {
        let index = self.lengths.len();
        let mut length = 0.;
        for (in_title, text) in [(true, title), (false, body)] {
            for word in stems(text) {
                length += 1.;
                if self.only.as_ref().is_some_and(|q| !q.contains(&word)) {
                    continue;
                }
                let list = self.postings.entry(word).or_default();
                if list.last().is_none_or(|v| v.index != index) {
                    list.push(Posting {
                        index,
                        title: 0,
                        body: 0,
                    });
                }
                let v = list.last_mut().unwrap();
                if in_title {
                    v.title += 1;
                } else {
                    v.body += 1;
                }
            }
        }
        self.lengths.push(length);
        self.total += length;
        index
    }
    pub fn search(&self, query: &str, method: Scoring, limit: usize) -> Vec<Hit> {
        let n = self.lengths.len();
        if n == 0 || limit == 0 {
            return vec![];
        }
        let mean = (self.total / n as f64).max(1.);
        let mut total = 0.;
        let mut scores = vec![(0., 0usize, 0.); n];
        for word in keywords(query).into_iter().collect::<BTreeSet<_>>() {
            let list = self.postings.get(&word).map_or(&[][..], Vec::as_slice);
            let idf = ((n as f64 + 1.) / (list.len() as f64 + 0.5)).ln();
            total += idf;
            for p in list {
                let score = &mut scores[p.index];
                let tf = p.body as f64 + 2.2 * p.title as f64;
                let length = self.lengths[p.index] / mean;
                score.0 += match method {
                    Scoring::Bm25 => idf * tf * 2.2 / (tf + 1.2 * (0.35 + 0.65 * length)),
                    Scoring::Overlap => 1.,
                };
                score.1 += 1;
                score.2 += idf;
            }
        }
        let mut hits = scores
            .into_iter()
            .enumerate()
            .filter(|(_, (_, n, _))| *n != 0)
            .map(|(index, (score, matched, weight))| Hit {
                index,
                score,
                matched,
                coverage: weight / total,
            })
            .collect::<Vec<_>>();
        let compare = |a: &Hit, b: &Hit| b.score.total_cmp(&a.score).then(a.index.cmp(&b.index));
        if limit < hits.len() {
            hits.select_nth_unstable_by(limit, compare);
            hits.truncate(limit);
        }
        hits.sort_by(compare);
        hits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_index_for_one_question_ranks_like_a_complete_one() {
        let docs = [
            ("Clocks", "The brass clock ticks beside the library window."),
            ("Library", "Clocks and lanterns were repaired in 1924."),
            ("", "Walking stories; a story walked by the BRASS bridge."),
            (
                "Éloise",
                "ÉLOISE designed the straße lantern, and the lanterns.",
            ),
            ("Empty", ""),
        ];
        for question in [
            "Who repaired the brass clocks in the library?",
            "Éloise's lantern story",
            "What is the?",
            "unseen brass words",
        ] {
            let mut all = Index::default();
            let mut one = Index::once(question);
            for (title, body) in docs {
                assert_eq!(all.add(title, body), one.add(title, body));
            }
            for method in [Scoring::Bm25, Scoring::Overlap] {
                let list = |x: &Index| format!("{:?}", x.search(question, method, 12));
                assert_eq!(list(&all), list(&one), "{question}");
            }
        }
    }
}
