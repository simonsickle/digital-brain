//! Read what was observed, keeping speaker, origin and time attached.
//! Model completions, mental imagery and replays are not observations.
use super::{
    Document, Gap, Origin,
    index::{keywords, words},
    notebook::valid_text,
};
use crate::{Memory, clip, self_model::Domain};
use std::collections::BTreeSet;

fn statements<'a>(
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
        || words(text).any(|w| {
            matches!(
                w.as_str(),
                "i" | "me" | "my" | "mine" | "we" | "our" | "us" | "you" | "your"
            )
        })
    {
        return false;
    }
    let items: BTreeSet<_> = keywords(text).into_iter().collect();
    let n = q.intersection(&items).count();
    n >= 2 && n * 2 >= q.len()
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
        if !valid_text(text, if spontaneous { 800 } else { 4096 })
            || text.contains('?')
            || text.eq_ignore_ascii_case(q.trim())
            || !seen.insert(text.to_lowercase())
        {
            return None;
        }
        // A quotation inside a task is part of the task. It cannot
        // become independent evidence after compaction.
        let domain = Domain::of(text);
        if matches!(
            domain,
            Domain::Knowledge | Domain::Creative | Domain::Text | Domain::Selection
        ) || terms
            .as_ref()
            .is_some_and(|q| domain != Domain::Conversation || !relevant(q, text))
        {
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
