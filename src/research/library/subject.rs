//! Extract a lookup hint from a simple question. A name match can suggest
//! which article to read. It is never itself an answer or a confidence score.
fn inside(q: &str) -> Option<&str> {
    let lower = q.to_ascii_lowercase();
    let (first, rest) = lower.split_once(' ')?;
    if !matches!(
        first,
        "in" | "who" | "what" | "where" | "when" | "which" | "whose" | "how"
    ) {
        return None;
    }
    // "Who wrote X?", "Who directed X?" and other transitive verbs.
    if first == "who"
        && let Some((verb, _)) = rest.split_once(' ')
        && matches!(
            verb,
            "wrote"
                | "created"
                | "composed"
                | "directed"
                | "produced"
                | "painted"
                | "designed"
                | "built"
                | "founded"
                | "invented"
                | "discovered"
                | "published"
                | "plays"
                | "played"
                | "sang"
        )
    {
        return Some(&q[first.len() + verb.len() + 2..]);
    }
    let mut offset = 0;
    lower.split_inclusive(' ').take(6).find(|token| {
        offset += token.len();
        matches!(
            token.trim(),
            "was" | "is" | "are" | "were" | "does" | "did" | "do"
        )
    })?;
    if offset >= q.len() {
        return None;
    }
    let s = q[offset..].trim();
    let lowered = s.to_ascii_lowercase();
    if lowered.starts_with("the ")
        && [" of", " for", " behind"]
            .iter()
            .any(|v| lowered.ends_with(v))
    {
        return None;
    }
    // Remove a general role in "the writer of X". Do not break a name
    // such as "The Lord of the Rings" at the first internal preposition.
    if lowered.starts_with("the ")
        && let Some(i) = [" of ", " for ", " behind "]
            .iter()
            .filter_map(|prep| lowered.find(prep).map(|i| (i, prep.len())))
            .min()
        && i.0 > 4
        && s[4..i.0].split_whitespace().count() <= 5
        && s[4..i.0]
            .chars()
            .all(|c| c.is_lowercase() || matches!(c, ' ' | '-'))
    {
        return Some(&s[i.0 + i.1..]);
    }
    if matches!(first, "what" | "who" | "where")
        && (lower.starts_with("what is ")
            || lower.starts_with("what was ")
            || lower.starts_with("where is ")
            || lower.starts_with("who is "))
    {
        for suffix in ["'s ", "’s "] {
            if let Some(i) = lowered.rfind(suffix)
                && i > 0
                && s[i + suffix.len()..]
                    .chars()
                    .all(|c| c.is_lowercase() || matches!(c, ' ' | '-'))
            {
                return Some(&s[..i]);
            }
        }
    }
    if lowered.ends_with(" of")
        && let Some(i) = lowered.rfind(" the ")
    {
        return Some(&s[..i]);
    }
    for suffix in [
        " born",
        " die",
        " live",
        " play",
        " founded",
        " situated",
        " located",
        " built",
        " published",
        " written",
        " released",
        " take place",
        " based",
        " located in",
        " in",
        " from",
        " known for",
    ] {
        if let Some(prefix) = lowered.strip_suffix(suffix) {
            return Some(&s[..prefix.len()]);
        }
    }
    Some(s)
}

pub fn subject(question: &str) -> Option<&str> {
    let q = question.trim().trim_end_matches('?').trim();
    if q.len() > 2048 || q.contains(['?', '\n', '\r', ';']) {
        return None;
    }
    let raw = inside(q)?.trim();
    let hint = raw.trim_matches(['"', '“', '”']).trim();
    let quoted = raw.starts_with(['"', '“']) && raw.ends_with(['"', '”']);
    (!hint.is_empty()
        && hint.chars().count() <= 160
        && hint.split_whitespace().count() <= 18
        && hint.chars().any(char::is_alphanumeric)
        && (quoted
            || !hint.split_whitespace().any(|s| {
                matches!(
                    s.to_ascii_lowercase().as_str(),
                    "i" | "me"
                        | "my"
                        | "we"
                        | "you"
                        | "your"
                        | "our"
                        | "it"
                        | "he"
                        | "she"
                        | "they"
                        | "his"
                        | "her"
                        | "their"
                        | "its"
                )
            })))
    .then_some(hint)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn find_the_entity_without_receiving_the_answer_or_a_database_id() {
        for (q, name) in [
            ("Who wrote Pride and Prejudice?", "Pride and Prejudice"),
            ("Where was Marie Curie born?", "Marie Curie"),
            (
                "Who is the author of The Lord of the Rings?",
                "The Lord of the Rings",
            ),
            ("What is the capital of the Netherlands?", "the Netherlands"),
            (
                "In which city was J. R. R. Tolkien born?",
                "J. R. R. Tolkien",
            ),
            ("What is João’s occupation?", "João"),
            ("Who directed The King's Speech?", "The King's Speech"),
            ("What is Canberra the capital of?", "Canberra"),
            ("In what country is Reykjavík located?", "Reykjavík"),
            ("What color is chalk?", "chalk"),
            ("Where is The Isle of Wight?", "The Isle of Wight"),
            (
                "What sport does Canada's women's team play?",
                "Canada's women's team",
            ),
            ("Who wrote “It”?", "It"),
        ] {
            assert_eq!(subject(q), Some(name), "{q}");
        }
        for q in [
            "Who is she?",
            "Where is my dog?",
            "What is it?",
            "What? Why?",
            "Hi!",
            "How are you?",
            "Who is the author of ?",
        ] {
            assert!(subject(q).is_none(), "{q}");
        }
        assert_eq!(subject("What is the of Athens?"), Some("the of Athens"));
    }
}
