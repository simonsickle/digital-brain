//! Exact operations on literal language, balanced delimiters, truth values
//! and paths. Only complete parses are executed. No user string is code.
use crate::deduction::Deduction;

mod logic;
mod text;
mod walk;

pub(crate) fn prefix<'a>(text: &'a str, phrases: &[&str]) -> Option<&'a str> {
    phrases.iter().find_map(|p| {
        text.get(..p.len())
            .filter(|v| v.eq_ignore_ascii_case(p))
            .map(|_| text[p.len()..].trim_start())
    })
}
pub(crate) fn suffix<'a>(text: &'a str, phrases: &[&str]) -> Option<&'a str> {
    phrases.iter().find_map(|p| {
        let n = text.len().checked_sub(p.len())?;
        text.get(n..)
            .filter(|v| v.eq_ignore_ascii_case(p))
            .map(|_| text[..n].trim_end())
    })
}
fn result(route: &str, reply: impl ToString, check: impl Into<String>) -> Option<Deduction> {
    let reply = reply.to_string();
    if reply.is_empty()
        || reply.trim() != reply
        || reply.chars().count() > 800
        || reply.chars().any(char::is_control)
    {
        return None;
    }
    Some(Deduction {
        route: route.into(),
        reply,
        check: check.into(),
    })
}

/// Recognize the literal operand of a text task before interpreting speech.
/// A later bounds check can still fail, for example on a missing character.
pub fn literal_task(text: &str) -> bool {
    if text.len() > 4800 || (text.len() > 1200 && text.chars().count() > 1200) {
        return false;
    }
    text::parse(clean(text)).is_some()
}
/// Identify the task family using only the words and notation available
/// before a solution attempt. An ill-formed problem still belongs to a skill.
pub(crate) fn reasoning_task(input: &str) -> bool {
    let text = clean(input);
    if prefix(text, logic::BRACKETS).is_some()
        || prefix(text, walk::ROUTES).is_some()
        || prefix(text, &["boolean:"]).is_some()
    {
        return true;
    }
    let s = prefix(text, &["evaluate ", "what is ", "evaluate:"]).unwrap_or(text);
    let mut proposition = false;
    let mut op = s.contains(['!', '&', '|', '=']);
    for w in s
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
    {
        if w.eq_ignore_ascii_case("true") || w.eq_ignore_ascii_case("false") {
            proposition = true;
        } else if ["and", "not", "or", "is"]
            .iter()
            .any(|p| w.eq_ignore_ascii_case(p))
        {
            op = true;
        } else {
            return false;
        }
    }
    proposition && op
}
fn clean(s: &str) -> &str {
    let s = s.trim();
    let s = prefix(s, &["please ", "can you ", "could you "]).unwrap_or(s);
    s.strip_suffix(['?', '!', '.']).unwrap_or(s).trim_end()
}
pub fn solve(input: &str) -> Option<Deduction> {
    if input.len() > 4800 || input.chars().count() > 1200 {
        return None;
    }
    let text = clean(input);
    if let Some(op) = text::parse(text) {
        return op.run();
    }
    logic::solve(text).or_else(|| walk::solve(text))
}
