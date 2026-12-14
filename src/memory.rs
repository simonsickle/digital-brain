//! Bounded, source-attributed memory. Never promote generated text to user facts.
pub(crate) mod personal;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    sync::{Arc, OnceLock},
};
type Index = Arc<OnceLock<BTreeSet<String>>>;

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
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Trace {
    pub minute: u64,
    /// None for memories made before speaker attribution was recorded.
    /// Some("") is the ordinary single-speaker conversation.
    #[serde(default)]
    pub speaker: Option<String>,
    pub gist: String,
    #[serde(default)]
    pub truncated: bool,
    pub strength: f64,
    pub count: u64,
    pub valence: f64,
    #[serde(skip)]
    pub(crate) index: Index,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Memory {
    pub working: Vec<Episode>,
    pub episodic: Vec<Episode>,
    pub long_term: Vec<Trace>,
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
    s.chars().take(n).collect()
}
impl Memory {
    pub fn encode(&mut self, episode: Episode, capacity: usize) {
        self.working.push(episode);
        while self.working.len() > capacity {
            self.episodic.push(self.working.remove(0));
        }
        if self.episodic.len() >= 64 {
            self.fold();
        }
    }
    fn fold(&mut self) {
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
                t.strength = (t.strength.max(e.salience) + 0.13).min(1.);
                t.valence = (t.valence + e.valence) * 0.5;
            } else {
                self.long_term.push(Trace {
                    minute: e.minute,
                    speaker: e.speaker,
                    truncated,
                    gist,
                    strength: e.salience,
                    count: 1,
                    valence: e.valence,
                    index: Index::default(),
                });
            }
        }
        self.long_term.sort_by(|a, b| {
            b.strength
                .total_cmp(&a.strength)
                .then(b.minute.cmp(&a.minute))
        });
        self.evicted += self.long_term.len().saturating_sub(128) as u64;
        self.long_term.truncate(128);
        self.compactions += 1;
    }
    pub fn consolidate(&mut self, now: u64) {
        for t in &mut self.long_term {
            if now.saturating_sub(t.minute) > 1440 {
                t.strength *= 0.97;
            }
        }
        self.episodic.append(&mut self.working);
        if !self.episodic.is_empty() {
            self.fold();
        }
    }
    pub fn replay(&mut self, now: u64) {
        self.last_replay.clear();
        if self.long_term.is_empty() {
            return;
        }
        let i = (self.replays as usize) % self.long_term.len();
        let t = &mut self.long_term[i];
        t.strength = (t.strength + 0.04).min(1.);
        self.last_replay.push(t.gist.clone());
        if self.long_term.len() > 1 {
            let j =
                (i + 1 + ((now / 90) as usize % (self.long_term.len() - 1))) % self.long_term.len();
            self.last_replay.push(self.long_term[j].gist.clone());
        }
        self.replays += 1;
    }
    pub fn recall(&self, query: &str, mood: f64, limit: usize) -> Vec<String> {
        self.recall_for(query, mood, limit, None)
    }
    pub(crate) fn recall_for(
        &self,
        query: &str,
        mood: f64,
        limit: usize,
        speaker: Option<&str>,
    ) -> Vec<String> {
        let mut keys = terms(query);
        if let Some(field) = personal::field(query) {
            keys.extend(terms(&field));
        }
        let visible = |who: &Option<String>| speaker.is_none_or(|s| who.as_deref() == Some(s));
        let mut candidates = vec![];
        let mut score = |s: &str, index: &Index, strength: f64, v: f64, time: u64| {
            let words = index.get_or_init(|| terms(s));
            let matches = keys.intersection(words).count();
            if matches > 0 {
                let rank = matches as f64 + 0.42 * strength + 0.16 * mood * v;
                candidates.push((rank, time, clip(s, 200)));
            }
        };
        for t in self.long_term.iter().filter(|t| visible(&t.speaker)) {
            score(&t.gist, &t.index, t.strength, t.valence, t.minute);
        }
        for e in self.episodic.iter().filter(|e| visible(&e.speaker)) {
            score(&e.text, &e.index, e.salience, e.valence, e.minute);
        }
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
        let mut seen = BTreeSet::new();
        candidates
            .into_iter()
            .map(|(_, _, s)| s)
            .filter(|s| seen.insert(s.clone()))
            .take(limit)
            .collect()
    }
}
