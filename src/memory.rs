//! Bounded, source-attributed memory. Never promote generated text to user facts.
pub(crate) mod personal;
use crate::clamp;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    sync::{Arc, OnceLock},
};

/// Search terms of one stored text, computed on first use and shared by clones.
#[derive(Clone, Debug, Default)]
pub(crate) struct Index(Arc<OnceLock<Words>>);
#[derive(Debug)]
struct Words {
    /// Union of the `bit` of each term. An absent bit rules a term out
    /// without following any pointers. A present bit still needs a lookup.
    mask: u64,
    terms: BTreeSet<String>,
}
impl Index {
    fn words(&self, text: &str) -> &Words {
        self.0.get_or_init(|| {
            let terms = terms(text);
            Words {
                mask: terms.iter().fold(0, |m, w| m | bit(w)),
                terms,
            }
        })
    }
    pub(crate) fn terms(&self, text: &str) -> &BTreeSet<String> {
        &self.words(text).terms
    }
}
fn bit(word: &str) -> u64 {
    let hash = word.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    1 << (hash % 64)
}

// docs/research/forgetting.md gives the source and the limits of each number.
const EXPOSURES: usize = 8;
/// Decay of a first exposure, the forgetting curve's exponent.
const FORGETTING: f64 = 0.167;
/// Extra decay per unit of activation still present at a repetition or a recall.
const RESTUDY: f64 = 0.232;
const RETRIEVAL: f64 = 0.05;
/// Share of the decay that the most salient event is spared.
const EMOTION: f64 = 0.15;
/// Share of a minute asleep that does not age a memory.
const SHELTER: f64 = 0.9;
/// Folding an old exposure preserves the activation this much later, and
/// eviction compares traces by it.
const MONTH: u64 = 30 * 1440;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Episode {
    pub minute: u64,
    /// None for memories made before speaker attribution was recorded.
    /// Some("") is the ordinary single-speaker conversation.
    #[serde(default)]
    pub speaker: Option<String>,
    pub text: String,
    pub reply: String,
    pub salience: f64,
    pub valence: f64,
    #[serde(skip)]
    pub(crate) index: Index,
}
/// One hearing or rehearsal. Its activation is a power of its age.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Exposure {
    pub minute: u64,
    /// Reading of `Memory::slept` at that minute.
    pub slept: u64,
    pub decay: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Trace {
    /// When this was last heard. A rehearsal leaves it alone.
    pub minute: u64,
    /// None for memories made before speaker attribution was recorded.
    /// Some("") is the ordinary single-speaker conversation.
    #[serde(default)]
    pub speaker: Option<String>,
    pub gist: String,
    #[serde(default)]
    pub truncated: bool,
    /// Activation within [0,1] as of the last exposure or consolidation.
    pub strength: f64,
    pub count: u64,
    pub valence: f64,
    /// Oldest first, at most eight.
    #[serde(default)]
    pub exposures: Vec<Exposure>,
    /// Exposures that no longer fit, in multiples of the first one.
    #[serde(default)]
    pub folded: f64,
    #[serde(skip)]
    pub(crate) index: Index,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Memory {
    pub working: Vec<Episode>,
    pub episodic: Vec<Episode>,
    #[serde(deserialize_with = "restore")]
    pub long_term: Vec<Trace>,
    /// Minutes asleep so far. Most of them do not age a memory.
    #[serde(default)]
    pub slept: u64,
    pub compactions: u64,
    pub replays: u64,
    pub last_replay: Vec<String>,
    pub evicted: u64,
}

pub fn terms(s: &str) -> BTreeSet<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| {
            w.chars().count() > 1
                && !matches!(
                    *w,
                    "the"
                        | "this"
                        | "are"
                        | "that"
                        | "of"
                        | "was"
                        | "what"
                        | "how"
                        | "you"
                        | "your"
                        | "my"
                        | "is"
                        | "do"
                        | "me"
                        | "to"
                        | "in"
                        | "and"
                        | "it"
                        | "can"
                        | "for"
                        | "please"
                        | "remember"
                )
        })
        .map(String::from)
        .collect()
}
pub fn clip(s: &str, n: usize) -> String {
    let end = s.char_indices().nth(n).map_or(s.len(), |(i, _)| i);
    s[..end].to_owned()
}
/// Whether a text asks and tells nothing. When in doubt it may tell something,
/// as in "The key is here, okay?" or "Did you know the shop is shut?"
fn only_asks(s: &str) -> bool {
    let opens = |w: &str| {
        matches!(
            w,
            "who" | "whom" | "whose" | "what" | "where" | "when" | "why" | "which" | "how"
        )
    };
    let helps = |w: &str| {
        // "Will" and "May" are also names.
        matches!(
            w,
            "is" | "are"
                | "am"
                | "was"
                | "were"
                | "do"
                | "does"
                | "did"
                | "has"
                | "have"
                | "had"
                | "can"
                | "could"
                | "would"
                | "shall"
                | "should"
                | "might"
                | "must"
        )
    };
    let tells = |w: &str| {
        matches!(
            w,
            "know"
                | "knew"
                | "remember"
                | "recall"
                | "forget"
                | "note"
                | "tell"
                | "told"
                | "say"
                | "said"
                | "mention"
                | "mentioned"
                | "hear"
                | "heard"
                | "remind"
        )
    };
    s.trim_end().ends_with('?')
        && !s.contains([',', ';', ':', '(', '\u{2013}', '\u{2014}'])
        && s.split(['.', '!', '?', '\n'])
            .filter(|part| part.contains(char::is_alphanumeric))
            .all(|part| {
                let part = part.to_lowercase();
                let words: Vec<_> = part
                    .split_whitespace()
                    .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
                    .filter(|w| !w.is_empty())
                    .collect();
                let first = words[0].split(['\'', '\u{2019}']).next().unwrap_or("");
                let first = first
                    .strip_suffix('n')
                    .filter(|w| helps(w))
                    .unwrap_or(first);
                (opens(first) || helps(first))
                    && words
                        .iter()
                        .enumerate()
                        .all(|(i, w)| !tells(w) || words.get(i + 1).is_some_and(|next| opens(next)))
            })
}
/// Older files kept a count and the last minute, never the times between.
/// Read them as one sitting, which claims no benefit from spacing.
fn restore<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<Trace>, D::Error> {
    let mut traces = Vec::<Trace>::deserialize(d)?;
    for t in traces.iter_mut().filter(|t| t.exposures.is_empty()) {
        for _ in 0..t.count.clamp(1, EXPOSURES as u64) {
            t.expose(t.minute, 0, RESTUDY, 0.);
        }
    }
    Ok(traces)
}
fn spared(salience: f64) -> f64 {
    1. - EMOTION * salience
}
impl Exposure {
    /// The exposure an episode becomes once it is stored on its own.
    fn first(e: &Episode, slept: u64) -> Self {
        Self {
            minute: e.minute,
            slept,
            decay: FORGETTING * spared(e.salience),
        }
    }
    fn activation(&self, now: u64, slept: u64) -> f64 {
        let age = now.saturating_sub(self.minute) as f64
            - SHELTER * slept.saturating_sub(self.slept) as f64;
        // age^-decay. This form costs less than powf in every recall.
        (-self.decay * age.max(1.).ln()).exp()
    }
}
impl Trace {
    fn activation(&self, now: u64, slept: u64) -> f64 {
        let mut past = (self.exposures.iter())
            .filter(|e| e.minute <= now)
            .map(|e| e.activation(now, slept));
        (1. + self.folded) * past.next().unwrap_or(0.) + past.sum::<f64>()
    }
    fn refresh(&mut self, now: u64, slept: u64) {
        self.strength = clamp(self.activation(now, slept));
    }
    /// The more active the trace still is, the sooner this exposure fades.
    fn expose(&mut self, minute: u64, slept: u64, crowding: f64, salience: f64) {
        let decay = FORGETTING + crowding * self.activation(minute, slept);
        // A rehearsal can precede the folding of something heard before it.
        let i = self.exposures.partition_point(|e| e.minute <= minute);
        self.exposures.insert(
            i,
            Exposure {
                minute,
                slept,
                decay: (decay * spared(salience)).min(1.),
            },
        );
        if self.exposures.len() > EXPOSURES {
            let old = self.exposures.remove(1);
            let later = minute + MONTH;
            self.folded +=
                old.activation(later, slept) / self.exposures[0].activation(later, slept);
        }
    }
    /// Slows forgetting as if the event had been more salient by this share.
    pub(crate) fn engrave(&mut self, gain: f64, now: u64, slept: u64) {
        for e in &mut self.exposures {
            e.decay = (e.decay * spared(gain)).max(FORGETTING * spared(1.));
        }
        self.refresh(now, slept);
    }
}
impl Memory {
    pub fn validate(&self, now: u64) -> anyhow::Result<()> {
        let mut episodes = self.working.iter().chain(&self.episodic);
        anyhow::ensure!(
            self.slept <= now
                && episodes.all(|e| e.minute <= now && (0.0..=1.0).contains(&e.salience))
                && self.long_term.iter().all(|t| {
                    (1..=EXPOSURES).contains(&t.exposures.len())
                        && t.folded.is_finite()
                        && t.folded >= 0.
                        && t.exposures.iter().all(|e| {
                            e.minute <= now
                                && e.slept <= self.slept
                                && e.decay > 0.
                                && e.decay <= 1.
                        })
                }),
            "invalid memory history"
        );
        Ok(())
    }
    /// Unclipped activation of a trace, `Σ age^-decay` with age in minutes.
    pub fn activation(&self, trace: &Trace, now: u64) -> f64 {
        trace.activation(now, self.slept)
    }
    pub fn encode(&mut self, episode: Episode, capacity: usize) {
        let now = episode.minute;
        self.working.push(episode);
        while self.working.len() > capacity {
            self.episodic.push(self.working.remove(0));
        }
        if self.episodic.len() >= 64 {
            self.fold(now);
        }
    }
    fn fold(&mut self, now: u64) {
        for e in self.episodic.drain(..) {
            let gist = clip(&e.text, 200);
            let truncated = gist.len() != e.text.len();
            if let Some(t) = self.long_term.iter_mut().find(|t| {
                t.speaker == e.speaker
                    && t.truncated == truncated
                    && t.gist.eq_ignore_ascii_case(&gist)
            }) {
                t.count += 1;
                t.minute = e.minute;
                t.valence = (t.valence + e.valence) * 0.5;
                t.expose(e.minute, self.slept, RESTUDY, e.salience);
            } else {
                let mut t = Trace {
                    minute: e.minute,
                    speaker: e.speaker,
                    truncated,
                    gist,
                    strength: 0.,
                    count: 1,
                    valence: e.valence,
                    exposures: vec![],
                    folded: 0.,
                    index: Index::default(),
                };
                t.expose(e.minute, self.slept, RESTUDY, e.salience);
                self.long_term.push(t);
            }
        }
        self.refresh(now);
        // Fresh talk is briefly stronger than anything older. Judge what to
        // give up by what would be left of it later.
        let kept = |t: Trace| (t.activation(now + MONTH, self.slept), t);
        let mut traces: Vec<_> = self.long_term.drain(..).map(kept).collect();
        traces.sort_by(|(x, a), (y, b)| y.total_cmp(x).then(b.minute.cmp(&a.minute)));
        self.evicted += traces.len().saturating_sub(128) as u64;
        self.long_term
            .extend(traces.into_iter().take(128).map(|(_, t)| t));
        self.compactions += 1;
    }
    fn refresh(&mut self, now: u64) {
        for t in &mut self.long_term {
            t.refresh(now, self.slept);
        }
    }
    pub fn consolidate(&mut self, now: u64) {
        self.episodic.append(&mut self.working);
        if self.episodic.is_empty() {
            self.refresh(now);
        } else {
            self.fold(now);
        }
    }
    /// Practises the most lasting of these recollections. Returns its text and
    /// how strong it was beforehand. Nothing new was heard, so `count` and
    /// the observation's minute stay as they were.
    pub(crate) fn rehearse(&mut self, recalled: &[String], now: u64) -> Option<(String, f64)> {
        let slept = self.slept;
        let t = self
            .long_term
            .iter_mut()
            .find(|t| recalled.contains(&t.gist))?;
        t.refresh(now, slept);
        let before = t.strength;
        t.expose(now, slept, RETRIEVAL, 0.);
        t.refresh(now, slept);
        Some((t.gist.clone(), before))
    }
    /// Chooses what a dream is made of. It is not an exposure.
    pub fn replay(&mut self, now: u64) {
        self.last_replay.clear();
        if self.long_term.is_empty() {
            return;
        }
        let i = (self.replays as usize) % self.long_term.len();
        self.last_replay.push(self.long_term[i].gist.clone());
        if self.long_term.len() > 1 {
            let j =
                (i + 1 + ((now / 90) as usize % (self.long_term.len() - 1))) % self.long_term.len();
            self.last_replay.push(self.long_term[j].gist.clone());
        }
        self.replays += 1;
    }
    /// Recall as of the newest event in memory, for a caller without a clock.
    pub fn recall(&self, query: &str, mood: f64, limit: usize) -> Vec<String> {
        let events = self.working.iter().chain(&self.episodic).map(|e| e.minute);
        let now = events.chain(self.long_term.iter().map(|t| t.minute)).max();
        self.recall_for(now.unwrap_or(0), query, mood, limit, None)
    }
    pub(crate) fn recall_for<'a>(
        &'a self,
        now: u64,
        query: &str,
        mood: f64,
        limit: usize,
        speaker: Option<&str>,
    ) -> Vec<String> {
        let mut keys = terms(query);
        if let Some(field) = personal::field(query) {
            keys.extend(terms(&field));
        }
        let keys = keys.iter().map(|k| (bit(k), k)).collect::<Vec<_>>();
        let visible = |who: &Option<String>| speaker.is_none_or(|s| who.as_deref() == Some(s));
        // Having been asked something before does not answer it. Such a memory
        // comes after every statement, unless the question is about asking.
        let asks = query.trim_end().ends_with('?')
            && !(keys.iter()).any(|(_, k)| matches!(k.as_str(), "ask" | "asked" | "question"));
        let mut candidates = vec![];
        let mut score = |s: &'a str, index: &Index, strength: &dyn Fn() -> f64, v: f64, time| {
            let words = index.words(s);
            let matches = keys
                .iter()
                .filter(|(bit, k)| words.mask & bit != 0 && words.terms.contains(*k))
                .count();
            if matches > 0 {
                let rank = matches as f64 + 0.42 * clamp(strength()) + 0.16 * mood * v;
                candidates.push((asks && only_asks(s), rank, time, s));
            }
        };
        for t in self.long_term.iter().filter(|t| visible(&t.speaker)) {
            let strength = || t.activation(now, self.slept);
            score(&t.gist, &t.index, &strength, t.valence, t.minute);
        }
        for e in self.episodic.iter().filter(|e| visible(&e.speaker)) {
            let strength = || Exposure::first(e, self.slept).activation(now, self.slept);
            score(&e.text, &e.index, &strength, e.valence, e.minute);
        }
        candidates.sort_by(|a, b| {
            (a.0.cmp(&b.0))
                .then(b.1.total_cmp(&a.1))
                .then(b.2.cmp(&a.2))
        });
        let mut seen = BTreeSet::new();
        candidates
            .into_iter()
            .map(|(_, _, _, s)| clip(s, 200))
            .filter(|s| seen.insert(s.clone()))
            .take(limit)
            .collect()
    }
}
