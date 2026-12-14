use super::{Deduction, prefix, result, suffix};

pub(super) const BRACKETS: &[&str] = &[
    "close the brackets:",
    "close brackets:",
    "complete the brackets:",
    "complete the parentheses:",
    "balance the brackets:",
    "complete the rest of the sequence, making sure that the parentheses are closed properly. input:",
];

/// Return the unique shortest suffix for a prefix of a balanced bracket
/// sequence. A mismatched or unmatched closing bracket cannot be repaired
/// by appending more characters.
pub fn complete(input: &str) -> Option<String> {
    let mut stack = Vec::new();
    if input.len() > 4800 {
        return None;
    }
    for c in input.chars().filter(|v| !v.is_whitespace()) {
        match c {
            '(' => stack.push(')'),
            '[' => stack.push(']'),
            '{' => stack.push('}'),
            '<' => stack.push('>'),
            ')' | ']' | '}' | '>' if stack.pop() == Some(c) => {}
            _ => return None,
        }
    }
    Some(stack.into_iter().rev().collect())
}

struct Truth<'a> {
    input: &'a [u8],
    operations: usize,
}
impl Truth<'_> {
    fn read(&mut self, token: &[u8]) -> bool {
        self.input = self.input.trim_ascii_start();
        if let Some(tail) = self.input.strip_prefix(token) {
            if token[0].is_ascii_alphabetic() && tail.first().is_some_and(u8::is_ascii_alphanumeric)
            {
                return false;
            }
            self.input = tail;
            true
        } else {
            false
        }
    }
    fn atom(&mut self, depth: usize) -> Option<bool> {
        if depth >= 48 {
            return None;
        }
        if self.read(b"not") || self.read(b"!") {
            self.operations += 1;
            Some(!self.atom(depth + 1)?)
        } else if self.read(b"(") {
            let v = self.or(depth + 1)?;
            self.read(b")").then_some(v)
        } else if self.read(b"true") {
            Some(true)
        } else if self.read(b"false") {
            Some(false)
        } else {
            None
        }
    }
    fn and(&mut self, depth: usize) -> Option<bool> {
        let mut v = self.atom(depth)?;
        while self.read(b"and") || self.read(b"&&") {
            self.operations += 1;
            v &= self.atom(depth)?;
        }
        Some(v)
    }
    fn or(&mut self, depth: usize) -> Option<bool> {
        let mut v = self.and(depth)?;
        while self.read(b"or") || self.read(b"||") {
            self.operations += 1;
            v |= self.and(depth)?;
        }
        Some(v)
    }
}

pub(super) fn solve(text: &str) -> Option<Deduction> {
    if let Some(s) = prefix(text, BRACKETS) {
        if s.is_empty() {
            return None;
        }
        let appended = complete(s)?;
        let answer = if appended.is_empty() {
            "Already balanced.".to_string()
        } else if s.contains(char::is_whitespace) {
            appended
                .chars()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        } else {
            appended.clone()
        };
        return result(
            "brackets",
            answer,
            format!(
                "Matched delimiters in stack order. {} closing symbols remain.",
                appended.len()
            ),
        );
    }
    let marked = prefix(text, &["evaluate ", "what is ", "boolean:", "evaluate:"]);
    let body = marked.unwrap_or(text);
    let expression = suffix(body, &[" is", " =", "="])
        .unwrap_or(body)
        .to_ascii_lowercase();
    let mut p = Truth {
        input: expression.as_bytes(),
        operations: 0,
    };
    let value = p.or(0)?;
    if !p.input.trim_ascii().is_empty()
        || (p.operations == 0 && marked.is_none() && expression.len() == body.len())
    {
        return None;
    }
    result(
        "boolean",
        if value { "True" } else { "False" },
        format!(
            "Checked {} operators. NOT binds before AND, then OR. Parentheses override precedence.",
            p.operations
        ),
    )
}
