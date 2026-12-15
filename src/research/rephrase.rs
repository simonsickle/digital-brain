//! A single, meaning-preserving second reading of a borderline answer.
//! The reader must select the identical byte span again. The two readings
//! use the same weights and the same source and are not independent votes.
use super::{Citation, index, notebook::valid_text};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

pub(super) const THRESHOLD: f64 = 0.80;
pub(super) const REVIEW: f64 = 0.55;

/// Only a complete, explicit role statement may qualify for a second
/// reading down to even odds. Both readings must select identical bytes.
pub(super) fn review_floor(q: &str) -> f64 {
    if super::attribution::Role::parse(q).is_some() {
        0.50
    } else {
        REVIEW
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Recheck {
    pub question: String,
    pub initial_estimate: f64,
}
impl Recheck {
    pub(super) fn validate(&self, q: &str, c: &Citation) -> Result<()> {
        ensure!(
            (review_floor(q)..THRESHOLD).contains(&self.initial_estimate)
                && valid_text(&self.question, 512)
                && alternative(q).as_deref() == Some(self.question.as_str())
                && c.exact.is_some_and(|p| p >= THRESHOLD)
                && !c.truncated
                && c.answer
                    .as_deref()
                    .is_some_and(|answer| grounded(q, &c.quote, answer))
                && !c.indirect,
            "invalid second reading"
        );
        Ok(())
    }
}

pub(super) fn starts<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    s.get(..prefix.len())?
        .eq_ignore_ascii_case(prefix)
        .then(|| s[prefix.len()..].trim())
}
pub(super) fn ends<'a>(s: &'a str, suffix: &str) -> Option<&'a str> {
    let k = s.len().checked_sub(suffix.len())?;
    s.get(k..)?
        .eq_ignore_ascii_case(suffix)
        .then(|| s[..k].trim())
}

/// A quoted answer may be substituted only as a short name. The result
/// is supplied to the extractive reader, never the command dispatcher.
pub(super) fn name(s: &str) -> bool {
    let raw = s.trim();
    !raw.is_empty()
        && raw.chars().count() <= 90
        && raw.chars().next().is_some_and(char::is_alphanumeric)
        && raw.chars().any(char::is_alphabetic)
        && raw.chars().all(|c| {
            c.is_alphanumeric()
                || unicode_normalization::char::is_combining_mark(c)
                || " .'-’".contains(c)
        })
        && raw.split_whitespace().count() <= 9
        && !index::words(raw).any(|w| {
            matches!(
                w.as_str(),
                "and"
                    | "or"
                    | "who"
                    | "where"
                    | "when"
                    | "what"
                    | "why"
                    | "how"
                    | "born"
                    | "died"
                    | "is"
                    | "are"
                    | "was"
                    | "were"
                    | "not"
                    | "unknown"
            )
        })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Property {
    Birthplace,
    BirthDate,
    DeathPlace,
    DeathDate,
}

impl Property {
    pub(super) fn parse(q: &str) -> Option<(Self, &str)> {
        use Property::*;
        let s = q.trim().strip_suffix('?').unwrap_or(q.trim()).trim();
        for (kind, start, end) in [
            (Birthplace, "where was ", " born"),
            (BirthDate, "when was ", " born"),
            (DeathPlace, "where did ", " die"),
            (DeathDate, "when did ", " die"),
        ] {
            if let Some(subject) = starts(s, start).and_then(|v| ends(v, end))
                && !subject.is_empty()
            {
                return Some((kind, subject));
            }
        }
        None
    }
    pub(super) fn question(self, n: &str) -> String {
        match self {
            Self::Birthplace => format!("Where was {n} born?"),
            Self::BirthDate => format!("When was {n} born?"),
            Self::DeathPlace => format!("Where did {n} die?"),
            Self::DeathDate => format!("When did {n} die?"),
        }
    }
    fn reword(self, n: &str) -> String {
        match self {
            Self::Birthplace => format!("What is the birthplace of {n}?"),
            Self::BirthDate => format!("What is the date of birth of {n}?"),
            Self::DeathPlace => format!("What was the place of death of {n}?"),
            Self::DeathDate => format!("What was the date of death of {n}?"),
        }
    }
    fn anchors(self) -> &'static [&'static str] {
        match self {
            Self::Birthplace | Self::BirthDate => &["born", "birthplace", "birth"],
            Self::DeathPlace | Self::DeathDate => &["died", "death"],
        }
    }
    fn plausible(self, answer: &str) -> bool {
        match self {
            Self::BirthDate | Self::DeathDate => answer.chars().any(|c| c.is_ascii_digit()),
            Self::Birthplace | Self::DeathPlace => {
                answer.chars().any(char::is_alphabetic)
                    && !answer.chars().any(|c| c.is_ascii_digit())
            }
        }
    }
}

fn entity_tokens(s: &str) -> Vec<String> {
    let nfc = s.nfc().collect::<String>();
    index::words(&nfc).collect()
}
pub(super) fn contains(s: &str, entity: &str) -> bool {
    let need = entity_tokens(entity);
    !need.is_empty() && entity_tokens(s).windows(need.len()).any(|w| w == need)
}

fn individual(q: &str) -> Option<(Property, &str)> {
    let (kind, n) = Property::parse(q)?;
    if !name(n)
        || index::words(n).next().is_some_and(|w| {
            matches!(
                w.as_str(),
                "the"
                    | "this"
                    | "that"
                    | "a"
                    | "an"
                    | "my"
                    | "your"
                    | "her"
                    | "he"
                    | "she"
                    | "they"
                    | "it"
                    | "i"
                    | "we"
            )
        })
    {
        return None;
    }
    Some((kind, n))
}
pub(super) fn alternative(q: &str) -> Option<String> {
    if let Some(role) = super::attribution::Role::parse(q) {
        return Some(role.question());
    }
    let (kind, n) = individual(q)?;
    Some(kind.reword(n))
}

pub(super) fn alternative_for_passage(q: &str, text: &str, excerpt: &str) -> Option<String> {
    use super::attribution::Role;
    if Role::parse(q).is_some() && (text.trim() != excerpt.trim() || !Role::single(text)) {
        return None;
    }
    alternative(q)
}

pub(super) fn unqualified(quote: &str) -> bool {
    !index::words(quote).any(|w| {
        matches!(
            w.as_str(),
            "not"
                | "never"
                | "nobody"
                | "neither"
                | "incorrect"
                | "false"
                | "unknown"
                | "unclear"
                | "allegedly"
                | "rumoured"
                | "rumored"
                | "possibly"
                | "perhaps"
                | "supposedly"
                | "instead"
                | "reportedly"
                | "if"
                | "might"
                | "maybe"
                | "wasn"
                | "didn"
                | "isn"
        )
    })
}

/// On a second reading, require the subject, an event and the proposed
/// answer within the same short statement. Reject common qualifications.
pub(super) fn grounded(q: &str, quote: &str, answer: &str) -> bool {
    if let Some(role) = super::attribution::Role::parse(q) {
        return role.stated(quote, answer);
    }
    let Some((kind, subject)) = individual(q) else {
        return false;
    };
    kind.plausible(answer)
        && !contains(subject, answer)
        && quote.split(['.', '!', '?', ';', '\n']).any(|s| {
            contains(s, answer)
                && contains(s, subject)
                && unqualified(s)
                && index::words(s).any(|w| kind.anchors().contains(&w.as_str()))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn verify_only_an_explicit_person_and_event() {
        let q = "Where was Maren Voss born?";
        assert_eq!(
            alternative(q).unwrap(),
            "What is the birthplace of Maren Voss?"
        );
        assert!(grounded(
            q,
            "Maren Voss was born in Ghent in 1954.",
            "Ghent"
        ));
        for text in [
            "Maren Voss was not born in Ghent.",
            "Maren Voss was born in Rome. She lived in Ghent.",
            "Elena Voss was born in Ghent.",
            "Maren Voss was born near Ghentwood.",
            "Maren Voss died in Ghent.",
        ] {
            assert!(!grounded(q, text, "Ghent"), "{text}");
        }
        for q in [
            "Where was he born?",
            "Where was the author of Vale born?",
            "Where was Maren; :rust run born?",
            "Who is Maren Voss?",
            "When was Maren or Cora born?",
        ] {
            assert!(alternative(q).is_none());
        }
    }
}
