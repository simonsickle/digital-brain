use super::{Deduction, prefix, result, suffix};
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};
use unicode_segmentation::UnicodeSegmentation;

#[derive(Clone, Copy)]
pub(super) enum Operation<'a> {
    Reverse(&'a str),
    ReverseWords(&'a str),
    Count(&'a str, Unit),
    Occurrences(&'a str, &'a str),
    Index(&'a str, Index, Unit),
    Sort(&'a str),
    Palindrome(&'a str),
}
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Unit {
    Character,
    Letter,
    Word,
}
#[derive(Clone, Copy)]
pub(super) enum Index {
    Ordinal(usize),
    Last,
}

fn literal(s: &str) -> Option<&str> {
    let s = prefix(
        s,
        &[
            "the word ",
            "the string ",
            "the text ",
            "the sentence ",
            "the phrase ",
        ],
    )
    .unwrap_or(s)
    .trim();
    let closer = match s.chars().next()? {
        '"' => '"',
        '\'' => '\'',
        '“' => '”',
        '‘' => '’',
        '`' => '`',
        _ => {
            let valid = s.chars().all(|c| {
                c.is_alphanumeric() || is_combining_mark(c) || matches!(c, '-' | '\'' | '’')
            });
            return (valid || s.graphemes(true).count() == 1).then_some(s);
        }
    };
    let inner = s[s.chars().next()?.len_utf8()..].strip_suffix(closer)?;
    (!inner.is_empty() && !inner.contains(closer) && !inner.chars().any(char::is_control))
        .then_some(inner)
}

fn ordinal(s: &str) -> Option<Index> {
    if s.eq_ignore_ascii_case("last") || s.eq_ignore_ascii_case("final") {
        return Some(Index::Last);
    }
    let n = match s {
        "first" => 1,
        "second" => 2,
        "third" => 3,
        "fourth" => 4,
        "fifth" => 5,
        "sixth" => 6,
        "seventh" => 7,
        "eighth" => 8,
        "ninth" => 9,
        "tenth" => 10,
        _ => {
            let (digits, ending) = s.split_at_checked(s.len().checked_sub(2)?)?;
            if !digits.bytes().all(|v| v.is_ascii_digit()) {
                return None;
            }
            let n = digits.parse::<usize>().ok()?;
            let expected = match (n % 100, n % 10) {
                (11..=13, _) => "th",
                (_, 1) => "st",
                (_, 2) => "nd",
                (_, 3) => "rd",
                _ => "th",
            };
            if ending != expected {
                return None;
            }
            n
        }
    };
    (n > 0).then_some(Index::Ordinal(n))
}

fn indexed(s: &str) -> Option<Operation<'_>> {
    let (position, rest) = s.split_once(' ')?;
    let index = ordinal(&position.to_ascii_lowercase())?;
    let (unit, rest) = rest.split_once(' ')?;
    let unit = match unit.to_ascii_lowercase().as_str() {
        "word" => Unit::Word,
        "letter" => Unit::Letter,
        "character" => Unit::Character,
        _ => return None,
    };
    let value = literal(prefix(rest, &["in ", "of "])?)?;
    Some(Operation::Index(value, index, unit))
}

fn count(s: &str) -> Option<Operation<'_>> {
    let lower = s.to_ascii_lowercase();
    let (i, sep) = [
        " are there in ",
        " are in ",
        " in ",
        " is in ",
        " appear in ",
        " occur in ",
    ]
    .into_iter()
    .filter_map(|p| lower.find(p).map(|i| (i, p)))
    .min_by_key(|(i, _)| *i)?;
    let key = s[..i].trim();
    let value = literal(&s[i + sep.len()..])?;
    let unit = match key.to_ascii_lowercase().as_str() {
        "words" | "the words" => Unit::Word,
        "characters" | "the characters" => Unit::Character,
        "letters" | "the letters" => Unit::Letter,
        _ => {
            let key = prefix(
                key,
                &[
                    "the letter ",
                    "letter ",
                    "the character ",
                    "character ",
                    "times is the letter ",
                    "times is ",
                    "times does the letter ",
                    "times does ",
                ],
            )
            .unwrap_or(key);
            let key = suffix(key, &["’s", "'s"]).unwrap_or(key);
            // English plurals such as Rs or "r"s refer to a single letter.
            let target = literal(key)
                .filter(|v| v.graphemes(true).count() == 1)
                .or_else(|| {
                    let singular = suffix(key, &["s"])?;
                    literal(singular).filter(|v| v.chars().any(char::is_alphabetic))
                })?;
            return (target.graphemes(true).count() == 1)
                .then_some(Operation::Occurrences(value, target));
        }
    };
    Some(Operation::Count(value, unit))
}

pub(super) fn parse(s: &str) -> Option<Operation<'_>> {
    if let Some(raw) = prefix(s, &["reverse the words in ", "reverse the word order in "]) {
        return Some(Operation::ReverseWords(literal(raw)?));
    }
    if let Some(raw) = prefix(s, &["reverse the letters in ", "reverse:", "reverse "]) {
        if matches!(
            raw.to_ascii_lowercase().as_str(),
            "it" | "this" | "that" | "course" | "direction" | "back" | "now" | "please"
        ) {
            return None;
        }
        return Some(Operation::Reverse(literal(raw)?));
    }
    if let Some(raw) = prefix(s, &["write ", "spell ", "say "]) {
        let raw = suffix(
            raw,
            &[
                " backward",
                " backwards",
                " in reverse",
                " in reverse order",
            ],
        )?;
        return Some(Operation::Reverse(literal(raw)?));
    }
    if let Some(raw) = prefix(
        s,
        &[
            "how many ",
            "count the number of ",
            "what is the number of ",
            "count ",
        ],
    ) {
        return count(raw);
    }
    if let Some(raw) = prefix(s, &["what is the ", "what's the ", "give me the "]) {
        return indexed(raw);
    }
    if let Some(raw) = prefix(s, &["is "]) {
        return Some(Operation::Palindrome(literal(suffix(
            raw,
            &[" a palindrome"],
        )?)?));
    }
    if let Some(raw) = prefix(
        s,
        &[
            "sort the following words alphabetically:",
            "sort these words alphabetically:",
            "sort alphabetically:",
            "sort words:",
            "alphabetize:",
        ],
    ) {
        let raw = prefix(raw, &["list:"]).unwrap_or(raw);
        if !raw
            .chars()
            .all(|c| c.is_alphanumeric() || is_combining_mark(c) || " ,&-'’".contains(c))
        {
            return None;
        }
        let valid_item = |word: &str| word.chars().any(char::is_alphanumeric);
        if !(2..=128).contains(&sort_items(raw).count()) || !sort_items(raw).all(valid_item) {
            return None;
        }
        return Some(Operation::Sort(raw));
    }
    None
}

// Commas delimit whole items (including spaces), otherwise each
// whitespace-delimited word is a separate item.
fn sort_items(s: &str) -> impl Iterator<Item = &str> {
    let comma = s.contains(',');
    s.split(move |c: char| if comma { c == ',' } else { c.is_whitespace() })
        .map(str::trim)
        .filter(move |word| comma || !word.is_empty())
}
fn key(s: &str) -> String {
    s.nfc().flat_map(char::to_lowercase).nfc().collect()
}

impl Unit {
    fn items(self, s: &str) -> Vec<&str> {
        match self {
            Self::Character => s.graphemes(true).collect(),
            Self::Letter => s
                .graphemes(true)
                .filter(|x| x.chars().any(char::is_alphabetic))
                .collect(),
            Self::Word => s.unicode_words().collect(),
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::Character => "graphemes",
            Self::Letter => "alphabetic graphemes",
            Self::Word => "words",
        }
    }
}

impl Operation<'_> {
    pub(super) fn run(self) -> Option<Deduction> {
        match self {
            Self::Reverse(s) => {
                let items = Unit::Character.items(s);
                let reversed = items.iter().rev().copied().collect::<String>();
                let reversed = if reversed.trim() != reversed {
                    format!("“{reversed}”")
                } else {
                    reversed
                };
                result(
                    "text",
                    reversed,
                    format!(
                        "Reversed {} Unicode grapheme clusters in order.",
                        items.len()
                    ),
                )
            }
            Self::ReverseWords(s) => {
                let parts = s.split_whitespace().rev().collect::<Vec<_>>();
                result(
                    "text",
                    parts.join(" "),
                    format!("Reversed {} whitespace-separated words.", parts.len()),
                )
            }
            Self::Count(s, unit) => {
                let n = unit.items(s).len();
                result(
                    "text",
                    n,
                    format!("Counted {} using Unicode boundaries.", unit.label()),
                )
            }
            Self::Occurrences(s, needle) => {
                let needle = key(needle);
                let mut hits = 0;
                let mut positions = Vec::new();
                for (i, v) in s.graphemes(true).enumerate() {
                    if key(v) == needle {
                        hits += 1;
                        if positions.len() < 8 {
                            positions.push(i + 1);
                        }
                    }
                }
                result(
                    "text",
                    hits,
                    format!(
                        "Matched after canonical normalization and lowercasing. First positions, counting from 1, were {positions:?}."
                    ),
                )
            }
            Self::Index(s, index, unit) => {
                let items = unit.items(s);
                let n = match index {
                    Index::Ordinal(k) => k,
                    Index::Last => items.len(),
                };
                let part = *items.get(n.checked_sub(1)?)?;
                let reply = if part.trim().is_empty() {
                    format!("“{part}”")
                } else {
                    part.to_owned()
                };
                result(
                    "text",
                    reply,
                    format!(
                        "Selected item {n} of {} {} using one-based indexing.",
                        items.len(),
                        unit.label()
                    ),
                )
            }
            Self::Sort(s) => {
                let mut words = sort_items(s).collect::<Vec<_>>();
                words.sort_by_cached_key(|w| key(w));
                let sep = if s.contains(',') { ", " } else { " " };
                result(
                    "text",
                    words.join(sep),
                    format!(
                        "Sorted {} lowercased canonical keys stably, retaining duplicates.",
                        words.len()
                    ),
                )
            }
            Self::Palindrome(s) => {
                let normalized = key(s);
                let chars = normalized
                    .graphemes(true)
                    .filter(|v| v.chars().any(char::is_alphanumeric))
                    .collect::<Vec<_>>();
                if chars.is_empty() {
                    return None;
                }
                let yes = chars.iter().eq(chars.iter().rev());
                result(
                    "text",
                    if yes { "Yes" } else { "No" },
                    "Compared alphanumeric graphemes after normalization and lowercasing.",
                )
            }
        }
    }
}
