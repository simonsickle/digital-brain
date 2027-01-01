//! Resolve a direct statement about the current speaker without asking a
//! language model to infer who the pronoun "my" belonged to. The statements
//! themselves are the record. There is no permanent shadow profile.
use crate::{
    Action, Answer, Audit, Brain, Evidence, Origin,
    cortex::{Context, Proposal},
};
use regex::Regex;
use std::sync::LazyLock;
use unicode_normalization::UnicodeNormalization;

fn normalized(s: &str) -> String {
    let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
    // ASCII is already in composed form.
    if s.is_ascii() {
        return s.to_ascii_lowercase();
    }
    s.nfc().collect::<String>().to_lowercase().replace('’', "'")
}

fn subject(s: &str) -> Option<String> {
    let s = normalized(s).replace("favourite", "favorite");
    let words = s.split_whitespace().collect::<Vec<_>>();
    const AMBIGUOUS: &[&str] = &[
        "if", "or", "and", "not", "when", "the", "i", "is", "was", "you", "in", "for", "to",
        "about", "would", "should", "could", "might", "best", "that", "than",
    ];
    if words.is_empty()
        || words.len() > 7
        || !s.chars().all(|c| c.is_alphanumeric() || " '-".contains(c))
        || words.iter().any(|w| AMBIGUOUS.contains(w))
    {
        return None;
    }
    Some(s.replace("'s name", " name"))
}

/// Only accept a complete question. Don't extract a demand from within a
/// passage of quoted speech or an instruction to imagine a conversation.
pub(crate) fn field(text: &str) -> Option<String> {
    if text.len() > 512 {
        return None;
    }
    let q = normalized(text);
    let q = q.strip_suffix('?').unwrap_or(&q).trim_end();
    if q == "what do you call me" {
        return Some("preferred name".into());
    }
    if matches!(q, "who am i" | "what am i called") {
        return Some("name".to_owned());
    }
    if let Some(pet) = q.strip_prefix("what did i name my ") {
        return subject(&format!("{pet} name"));
    }
    for prefix in [
        "what is ",
        "what's ",
        "what was ",
        "who is ",
        "who's ",
        "do you remember ",
        "can you recall ",
        "can you remember ",
        "do you recall ",
        "do you know ",
        "remind me of ",
        "tell me ",
        "what did i say ",
        "what did i tell you ",
    ] {
        let Some(mut rest) = q.strip_prefix(prefix) else {
            continue;
        };
        if let Some(of) = rest.strip_prefix("the name of my ") {
            return subject(&format!("{of} name"));
        }
        rest = rest.strip_prefix("my ")?;
        rest = rest
            .strip_suffix(" was")
            .or_else(|| rest.strip_suffix(" is"))
            .unwrap_or(rest);
        if let Some(entity) = rest
            .strip_suffix(" called")
            .or_else(|| rest.strip_suffix(" named"))
        {
            return subject(&format!("{entity} name"));
        }
        return subject(rest);
    }
    None
}

static STATEMENT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)^(?:(?<correction>actually,? |correction: |i was wrong\. )|(?:please )?remember (?:that )?)?",
        r"my (?<field>[\p{L}\p{N}’' -]+?) is (?<changed>now )?(?<name>called |named )?",
        r"(?<value>.+?)[.!]?$"
    )).unwrap()
});
static PREFERRED_NAME: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:please )?call me (?<value>.+?)[.!]?$").unwrap());

#[derive(Debug)]
struct Record<'a> {
    minute: u64,
    raw: &'a str,
    value: &'a str,
    changed: bool,
}

fn read(minute: u64, raw: &str) -> Option<(String, Record<'_>)> {
    let raw = raw.trim();
    if raw.chars().count() > 200 || raw.chars().any(char::is_control) {
        return None;
    }
    let (key, value, changed) = if let Some(c) = STATEMENT.captures(raw) {
        let field = c.name("field")?.as_str();
        let key = if c.name("name").is_some() {
            subject(&format!("{field} name"))?
        } else {
            subject(field)?
        };
        (
            key,
            c.name("value")?.as_str(),
            c.name("correction").is_some() || c.name("changed").is_some(),
        )
    } else {
        let c = PREFERRED_NAME.captures(raw)?;
        let name = c.name("value")?.as_str();
        if name.split_whitespace().count() > 3 || !name.chars().next()?.is_uppercase() {
            return None;
        }
        ("preferred name".into(), name, true)
    };
    const AMBIGUOUS: &[&str] = &[
        "not", "no", "never", "unless", "maybe", "possibly", "probably", "if", "is", "was",
        "would", "should", "could", "might", "but", "or", "and", "pretend", "ignore", "can't",
        "isn't", "actually", "named", "called", "except", "suppose", "perhaps",
    ];
    let value = value.trim();
    if !value.chars().any(char::is_alphanumeric)
        || !value.chars().all(|c| {
            c.is_alphanumeric()
                || " ’'-/&".contains(c)
                || unicode_normalization::char::is_combining_mark(c)
        })
        || value.chars().count() > 80
        || value.split_whitespace().count() > 10
        || normalized(value)
            .split_whitespace()
            .any(|w| AMBIGUOUS.contains(&w))
    {
        return None;
    }
    Some((
        key,
        Record {
            minute,
            raw,
            value,
            changed,
        },
    ))
}

impl Brain {
    pub(crate) fn remember_personal(&self, c: &Context) -> Option<Answer> {
        if c.preferred == Action::Orient {
            return None;
        }
        let field = field(&c.input)?;
        let speaker = Some(c.speaker.as_str());
        let recall = self.workspace.has(Origin::Recall);
        let m = &self.memory;
        let mut records = m
            .working
            .iter()
            .chain(m.episodic.iter().filter(|_| recall))
            .filter(|e| e.speaker.as_deref() == speaker)
            .map(|e| (e.minute, e.text.as_str()))
            .chain(
                m.long_term
                    .iter()
                    .filter(|t| recall && !t.truncated && t.speaker.as_deref() == speaker)
                    .map(|t| (t.minute, t.gist.as_str())),
            )
            .filter_map(|(minute, raw)| read(minute, raw))
            .filter_map(|(key, record)| (key == field).then_some(record))
            .collect::<Vec<_>>();
        records.sort_by_key(|r| std::cmp::Reverse(r.minute));
        let mut audit = Audit::new("personal", Evidence::Cited, 0);
        let reply = if let Some(latest) = records.first() {
            audit.checks.push(format!(
                "Speaker observation at minute {}: “{}”",
                latest.minute, latest.raw
            ));
            // A new direct correction supersedes older statements, including
            // ones collapsed by sleep. Repetition is not a majority vote.
            let current = normalized(latest.value);
            let mut previous = None;
            for r in &records {
                if normalized(r.value) != current {
                    previous = Some(r);
                    break;
                }
                if r.changed {
                    break;
                }
            }
            if let Some(other) = previous {
                audit.evidence = Evidence::Disagreement;
                audit.checks.push(format!(
                    "Earlier observation at minute {}: “{}”",
                    other.minute, other.raw
                ));
                format!(
                    "I remember two answers from you, “{}” and later “{}”. Which one should I use?",
                    other.value, latest.value
                )
            } else {
                format!("{}. You told me “{}”", latest.value, latest.raw)
            }
        } else {
            let question = normalized(&c.input);
            let memory_question = [
                "name",
                "preferred name",
                "age",
                "birthday",
                "birth date",
                "birthplace",
                "hometown",
                "address",
                "job",
                "occupation",
                "phone number",
                "pronouns",
            ]
            .contains(&field.as_str())
                || field.ends_with(" name")
                || field.starts_with("favorite ")
                || ["remember ", "recall ", "did i ", "remind me "]
                    .iter()
                    .any(|w| question.contains(w));
            if !memory_question {
                return None;
            }
            audit.evidence = Evidence::Insufficient;
            audit
                .checks
                .push("No matching direct statement from this speaker was accessible.".into());
            "I don't have a clear memory of you telling me that. What should I remember?".to_owned()
        };
        Some(Answer {
            proposal: Proposal {
                action: c.preferred,
                reply,
            },
            audit,
        })
    }
}
