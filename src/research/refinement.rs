//! Bind a short reply to a clarification the agent actually voiced.
//! Only the question changes. The utterance is kept in its original form.
use super::{
    Notebook, Reason,
    index::{keywords, words},
    validate_question,
};
use crate::{Memory, self_model::Domain};
use regex::Regex;
use std::sync::LazyLock;

pub(crate) struct Revision {
    pub original: String,
    pub question: String,
}

fn complete(original: &str, reply: &str) -> Option<String> {
    let raw = reply.trim();
    let s = raw.to_ascii_lowercase();
    let prefix = [
        "i mean, ",
        "i meant, ",
        "i mean ",
        "i meant ",
        "to clarify, ",
    ]
    .into_iter()
    .find(|p| s.starts_with(p))?;
    let q = raw[prefix.len()..].trim();
    let stem = q.strip_suffix('?')?;
    if stem.contains(['?', ':', ';', '\n', '\r'])
        || !matches!(
            words(q).next().as_deref(),
            Some("what" | "who" | "when" | "where" | "which" | "how")
        )
        || words(q).eq(words(original))
        || Domain::of(q) != Domain::Knowledge
    {
        return None;
    }
    // A different topic starts a new conversation and leaves the old
    // question open. Never parse the replacement as a command.
    let before = keywords(original);
    let after = keywords(q);
    after
        .iter()
        .any(|w| before.contains(w))
        .then(|| q.to_string())
}

fn numbered(original: &str, reply: &str) -> Option<String> {
    static SLOT: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(?:the )?(?:(?:new|next|last|latest|current) )?(season|episode)\b")
            .unwrap()
    });
    let text = reply
        .trim()
        .trim_end_matches(['.', '!'])
        .to_ascii_lowercase();
    let s = text
        .strip_prefix("i meant ")
        .or_else(|| text.strip_prefix("i mean "))
        .unwrap_or(&text);
    let (kind, number) = s.split_once(' ')?;
    if !matches!(kind, "season" | "episode")
        || number.len() > 4
        || number.starts_with('0')
        || number.is_empty()
        || !number.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let mut options = SLOT
        .captures_iter(original)
        .filter(|m| m[1].eq_ignore_ascii_case(kind));
    let part = options.next()?;
    if options.next().is_some() {
        return None;
    }
    let range = part.get(0)?.range();
    let prefix = &original[..range.start];
    let tail = &original[range.end..];
    // Only fill a plain slot in a familiar construction. Trying to list
    // every way of writing an ordinal or a title loses information.
    if !prefix.ends_with(' ')
        || !matches!(
            words(prefix).last().as_deref(),
            Some(
                "does"
                    | "do"
                    | "did"
                    | "will"
                    | "would"
                    | "is"
                    | "was"
                    | "has"
                    | "had"
                    | "watch"
                    | "see"
                    | "find"
                    | "stream"
                    | "in"
                    | "on"
                    | "for"
                    | "of"
                    | "from"
                    | "during"
            )
        )
        || !matches!(tail.trim(), "" | "?")
            && (!tail.starts_with(' ')
                || !matches!(
                    tail.trim_start()
                        .split([' ', '?', ','])
                        .next()?
                        .to_ascii_lowercase()
                        .as_str(),
                    "of" | "come"
                        | "start"
                        | "end"
                        | "begin"
                        | "air"
                        | "out"
                        | "on"
                        | "in"
                        | "available"
                        | "released"
                        | "premiere"
                        | "be"
                        | "from"
                        | "about"
                        | "for"
                ))
    {
        return None;
    }
    Some(format!("{prefix}{kind} {number}{tail}"))
}

impl Notebook {
    pub(crate) fn refine(&self, reply: &str, memory: &Memory, now: u64) -> Option<Revision> {
        let last = memory.working.last()?;
        if last.speaker.as_deref() != Some("") {
            return None;
        }
        let g = self
            .gaps
            .iter()
            .find(|g| g.question.eq_ignore_ascii_case(last.text.trim()))?;
        let at = g.detail_requested?;
        if last.minute > at
            || now.checked_sub(at)? > 30
            || g.ready()
            || g.checks > 0
            || !matches!(g.reason, Reason::NoAnswer | Reason::Unverified)
            || !g.ambiguity.is_some_and(|v| v.flagged())
        {
            return None;
        }
        let question = complete(&g.question, reply).or_else(|| numbered(&g.question, reply))?;
        validate_question(&question).ok()?;
        Some(Revision {
            original: g.question.clone(),
            question,
        })
    }
}

#[test]
fn details_cannot_change_a_number_already_present() {
    let q = "When will the new season of the island show air?";
    assert_eq!(
        numbered(q, "Season 4.").unwrap(),
        "When will season 4 of the island show air?"
    );
    for s in [
        "4",
        "season zero",
        "season 0",
        "season 4 or 5",
        "episode 1",
        "season 9; /read",
    ] {
        assert!(numbered(q, s).is_none());
    }
    for q in [
        "When was the first season of the show?",
        "When was the sixth season of the show?",
        "When was season eleven of the show?",
        "When was season VII of the show?",
        "When was the season finale of the show?",
        "What season of the show was the finale?",
        "Which season succeeded season 5?",
        "Where can I find season 2 of the show?",
    ] {
        assert!(numbered(q, "season 4").is_none());
    }
}
