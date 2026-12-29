//! Read what was observed, keeping speaker, origin and time attached.
//! Model completions, mental imagery and replays are not observations.
use super::{
    Document, Gap, Notebook, Origin,
    index::{keywords, lowercase, stems},
    notebook::valid_text,
};
use crate::{Memory, clip, self_model::Domain};
use std::collections::BTreeSet;

pub(super) fn statements<'a>(
    memory: &'a Memory,
    speaker: &'a str,
) -> impl Iterator<Item = (u64, &'a str, Origin)> {
    memory
        .working
        .iter()
        .rev()
        .chain(memory.episodic.iter().rev())
        .filter(|e| e.speaker.as_deref() == Some(speaker))
        .map(|e| (e.minute, e.text.as_str(), Origin::Observation))
        .chain(
            memory
                .long_term
                .iter()
                .filter(|t| !t.truncated && t.speaker.as_deref() == Some(speaker))
                .map(|t| (t.minute, t.gist.as_str(), Origin::Gist)),
        )
}

// A question from a named speaker or from an old checkpoint without
// attribution never gives a background job access to another speaker.
pub(super) fn solo(memory: &Memory, g: &Gap) -> bool {
    statements(memory, "")
        .any(|(stamp, text, _)| stamp == g.opened && text.trim().eq_ignore_ascii_case(&g.question))
}

fn relevant(q: &BTreeSet<String>, text: &str) -> bool {
    if q.len() < 2
        || lowercase(text).any(|w| {
            matches!(
                w.as_ref(),
                "i" | "me" | "my" | "mine" | "we" | "our" | "us" | "you" | "your"
            )
        })
    {
        return false;
    }
    let shared: BTreeSet<_> = stems(text).filter(|w| q.contains(w)).collect();
    let n = shared.len();
    n >= 2 && n * 2 >= q.len()
}

pub(super) fn eligible(text: &str, question: &str, terms: Option<&BTreeSet<String>>) -> bool {
    // Topical relevance rejects most of the memory, so it runs before the
    // slower classification of the text.
    if !valid_text(text, if terms.is_some() { 800 } else { 4096 })
        || text.contains('?')
        || text.eq_ignore_ascii_case(question.trim())
        || terms.is_some_and(|q| !relevant(q, text))
    {
        return false;
    }
    // A quotation inside a task is part of the task. It cannot
    // become independent evidence after compaction.
    let domain = Domain::of(text);
    !matches!(
        domain,
        Domain::Knowledge | Domain::Creative | Domain::Text | Domain::Selection
    ) && (terms.is_none() || domain == Domain::Conversation)
}

impl Notebook {
    /// Only a new turn can cue a reply to our question. During compaction
    /// and before a lookup, drop cues whose original texts are gone.
    pub(crate) fn refresh_observations(&mut self, memory: &Memory, new: Option<u64>) {
        let pending = new.and_then(|_| self.checking_reply());
        let mut superseded = false;
        for g in &mut self.gaps {
            let checking = pending
                .as_ref()
                .is_some_and(|q| q.eq_ignore_ascii_case(&g.question));
            if !checking
                && (!g.awaiting_observation() || (new.is_none() && g.observation.is_none()))
            {
                continue;
            }
            let previous = g.observation.take();
            if !solo(memory, g) {
                continue;
            }
            let terms = keywords(&g.question).into_iter().collect();
            g.observation = statements(memory, "")
                .filter(|(t, _, _)| *t > g.opened && (Some(*t) == new || Some(*t) == previous))
                .filter(|(_, text, _)| eligible(text.trim(), &g.question, Some(&terms)))
                .map(|(t, _, _)| t)
                .max();
            if checking && g.observation.is_some() {
                // A second matching statement arrived before the worker
                // returned. Reopen the single check, retaining both sources.
                g.checks = g.checks.saturating_sub(1);
                superseded = true;
            }
        }
        if superseded && let Some(q) = pending {
            self.retire_question(&q);
        }
    }
}

/// A deliberate lookup can use the current speaker's history. A
/// spontaneous lookup gets only complete, topically matching statements.
pub(super) fn documents<'a>(
    memory: &'a Memory,
    speaker: &'a str,
    q: &'a str,
    spontaneous: bool,
) -> impl Iterator<Item = Document> + 'a {
    let terms = spontaneous.then(|| keywords(q).into_iter().collect());
    let mut seen = BTreeSet::new();
    statements(memory, speaker).filter_map(move |(stamp, raw, origin)| {
        let text = raw.trim();
        if !eligible(text, q, terms.as_ref()) || !seen.insert(text.to_lowercase()) {
            return None;
        }
        Some(Document {
            origin,
            title: format!("Observation at minute {stamp}"),
            text: clip(text, 800),
            url: None,
        })
    })
}
