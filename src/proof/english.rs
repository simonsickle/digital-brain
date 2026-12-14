//! A small controlled English front end. Reject trailing conditions instead
//! of dropping words that could change the meaning.
use super::{Literal, Rule, Theory};
use anyhow::{Context, Result, ensure};
use std::fmt;

fn word(x: &str) -> Result<&str> {
    ensure!(
        x.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
            && x.bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
            && x.len() <= 32,
        "expected a single name or property"
    );
    ensure!(
        !matches!(
            x,
            "every"
                | "all"
                | "no"
                | "or"
                | "and"
                | "if"
                | "then"
                | "not"
                | "the"
                | "a"
                | "is"
                | "are"
                | "some"
                | "may"
                | "must"
                | "will"
                | "can"
                | "unless"
                | "either"
                | "only"
                | "except"
                | "possibly"
                | "maybe"
                | "always"
                | "never"
        ),
        "unsupported word {x}"
    );
    Ok(x)
}
fn noun(x: &str, allow_var: bool) -> Result<String> {
    let alias = match x {
        "someone" | "they" => Some("?person"),
        "something" | "it" => Some("?thing"),
        _ if x.starts_with('?') => Some(x),
        _ => None,
    };
    if let Some(name) = alias {
        ensure!(allow_var, "unbound variable");
        word(&name[1..])?;
        return Ok(name.into());
    }
    if let Some(name) = x.strip_prefix("the ") {
        ensure!(
            !name.is_empty() && name.split_whitespace().count() <= 3,
            "expected an individual"
        );
        for w in name.split_whitespace() {
            word(w)?;
        }
        return Ok(x.into());
    }
    Ok(word(x)?.into())
}
fn property(subject: String, rest: &str) -> Result<Literal> {
    let negative = rest.starts_with("not ");
    let adjective = word(rest.strip_prefix("not ").unwrap_or(rest))?;
    Ok(Literal {
        subject,
        predicate: adjective.into(),
        object: None,
        negative,
    })
}

fn verb(wording: &str, base: bool) -> Result<String> {
    let w = word(wording)?;
    if base {
        return Ok(w.into());
    }
    let root = if w == "has" {
        "have"
    } else if let Some(stem) = w.strip_suffix("ies") {
        return Ok(format!("{stem}y"));
    } else if ["ches", "shes", "sses", "xes", "zzes", "oes"]
        .iter()
        .any(|s| w.ends_with(s))
    {
        &w[..w.len() - 2]
    } else {
        w.strip_suffix('s')
            .context("expected a third-person verb")?
    };
    Ok(word(root)?.to_owned())
}
fn inflect(verb: &str) -> String {
    if verb == "have" {
        "has".into()
    } else if let Some(stem) = verb.strip_suffix('y')
        && !stem.ends_with(['a', 'e', 'i', 'o', 'u'])
    {
        format!("{stem}ies")
    } else if ["ch", "sh", "ss", "x", "zz", "o"]
        .iter()
        .any(|s| verb.ends_with(s))
    {
        format!("{verb}es")
    } else {
        format!("{verb}s")
    }
}
impl fmt::Display for Literal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (&self.object, self.negative) {
            (Some(o), false) => write!(f, "{} {} {o}", self.subject, inflect(&self.predicate)),
            (Some(o), true) => write!(f, "{} does not {} {o}", self.subject, self.predicate),
            (None, false) => write!(f, "{} is {}", self.subject, self.predicate),
            (None, true) => write!(f, "{} is not {}", self.subject, self.predicate),
        }
    }
}

fn literal(s: &str, allow_var: bool) -> Result<Literal> {
    if let Some((who, rest)) = s.split_once(" is ").or_else(|| s.split_once(" are ")) {
        return property(noun(who, allow_var)?, rest);
    }
    let neg = s
        .split_once(" does not ")
        .or_else(|| s.split_once(" do not "));
    let (who, verb_form, obj) = if let Some((who, rest)) = neg {
        let (v, o) = rest.split_once(' ').context("expected verb and object")?;
        (who, v, o)
    } else if let Some((left, right)) = s.split_once(" the ") {
        let (who, v) = left.rsplit_once(' ').context("expected subject and verb")?;
        (who, v, &s[s.len() - right.len() - 4..])
    } else {
        let (left, o) = s.rsplit_once(' ').context("expected object")?;
        let (who, v) = left.rsplit_once(' ').context("expected subject and verb")?;
        (who, v, o)
    };
    let subject = noun(who, allow_var)?;
    let predicate = verb(verb_form, neg.is_some() || who == "they")?;
    let object = Some(noun(obj, allow_var)?);
    Ok(Literal {
        subject,
        predicate,
        object,
        negative: neg.is_some(),
    })
}
fn normalize(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}
pub fn parse_claim(text: &str) -> Result<Literal> {
    ensure!(text.len() <= 320, "query too long");
    let normalized = normalize(text);
    let s = normalized.trim_end_matches(['.', '?']);
    if let Some(rest) = s.strip_prefix("is ") {
        let (left, _) = rest.rsplit_once(' ').context("expected property")?;
        let who = left.strip_suffix(" not").unwrap_or(left);
        return property(noun(who, false)?, &rest[who.len() + 1..]);
    }
    if let Some(rest) = s.strip_prefix("does ") {
        let mut words = rest.split_whitespace();
        let who = words.next().context("expected subject")?;
        let n = if who == "the" {
            if let Some((left, _)) = rest.split_once(" the ") {
                left.rsplit_once(' ').context("expected verb")?.0.len()
            } else {
                rest.rsplit_once(' ')
                    .and_then(|(left, _)| left.rsplit_once(' '))
                    .context("expected verb")?
                    .0
                    .len()
            }
        } else {
            who.len()
        };
        ensure!(n < rest.len(), "missing verb and object");
        let neg = literal(
            &format!("{} does not {}", &rest[..n], &rest[n + 1..]),
            false,
        )?;
        return Ok(neg.opposite());
    }
    literal(s, false)
}

fn conditional(body: &str, head: &str) -> Result<Rule> {
    let mut requires = Vec::<Literal>::new();
    for condition in body.split(" and ") {
        let c = condition.trim_end_matches(',');
        let next = if let Some(prev) = requires.last()
            && prev.object.is_none()
            && !c.strip_prefix("not ").unwrap_or(c).contains(' ')
        {
            property(prev.subject.clone(), c)?
        } else {
            literal(c, true)?
        };
        requires.push(next);
    }
    Ok(Rule {
        requires,
        concludes: literal(head, true)?,
    })
}
impl Theory {
    pub fn parse(text: &str) -> Result<Self> {
        ensure!(text.len() <= 16384, "theory too long");
        let mut t = Theory::default();
        for (i, part) in text.split(['.', ';', '\n']).enumerate() {
            let s = normalize(part);
            if s.is_empty() {
                continue;
            }
            t.append(&s)
                .with_context(|| format!("statement {}", i + 1))?;
        }
        ensure!(!t.facts.is_empty() || !t.rules.is_empty(), "no premises");
        Ok(t)
    }
    fn append(&mut self, s: &str) -> Result<()> {
        if let Some(rest) = s.strip_prefix("if ") {
            let (left, right) = rest.split_once(" then ").context("expected then")?;
            self.rules.push(conditional(left, right)?);
        } else if let Some((adjectives, head)) = s
            .split_once(" people are ")
            .or_else(|| s.split_once(" things are "))
        {
            let mut requires = vec![];
            for adj in adjectives
                .strip_prefix("all ")
                .unwrap_or(adjectives)
                .split(',')
                .flat_map(|c| c.split(" and "))
            {
                requires.push(property("?x".into(), adj.trim())?);
            }
            self.rules.push(Rule {
                requires,
                concludes: property("?x".into(), head)?,
            });
        } else {
            self.facts.push(literal(s, false)?);
        }
        Ok(())
    }
}
