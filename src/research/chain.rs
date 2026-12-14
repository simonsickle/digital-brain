//! A two-part biographical question. The first reading can supply a name
//! for the second reading only. Neither step can issue a command or request
//! more documents from a provider.
use super::{
    Citation, Document, Extractor, Finding, Request, Verdict, assess, paths,
    rephrase::{self, Property, THRESHOLD, contains, starts},
    validate_question,
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Chain {
    pub first_question: String,
    /// Index of the citation that supplied the name, if any. A supported
    /// final answer is always at zero, as for a single-question finding.
    pub name_citation: Option<usize>,
    pub follow_up: Option<String>,
}

pub(super) struct Plan<'a> {
    property: Property,
    role: &'static str,
    active: &'static str,
    passive: &'static str,
    item: &'a str,
}
impl<'a> Plan<'a> {
    pub(super) fn parse(q: &'a str) -> Option<Self> {
        let (property, subject) = Property::parse(q)?;
        let subject = starts(subject, "the ")?;
        for (role, active, passive) in [
            ("author", "wrote", "written"),
            ("writer", "wrote", "written"),
            ("designer", "designed", "designed"),
            ("architect", "designed", "designed"),
            ("director", "directed", "directed"),
            ("inventor", "invented", "invented"),
            ("composer", "composed", "composed"),
            ("creator", "created", "created"),
            ("founder", "founded", "founded"),
            ("painter", "painted", "painted"),
            ("discoverer", "discovered", "discovered"),
        ] {
            if let Some(item) = starts(subject, &format!("{role} of "))
                && !item.is_empty()
                && item.chars().count() <= 180
                && item
                    .chars()
                    .all(|c| c.is_alphanumeric() || " ,.'-’&".contains(c))
                && !super::index::keywords(item).is_empty()
            {
                return Some(Self {
                    property,
                    role,
                    active,
                    passive,
                    item,
                });
            }
        }
        None
    }

    fn first(&self) -> String {
        format!("Who {} {}?", self.active, self.item)
    }

    fn subject(&self) -> &str {
        starts(self.item, "the ").unwrap_or(self.item)
    }

    fn follow(&self, c: &Citation) -> Option<String> {
        let n = c.answer.as_deref()?;
        if !asserted(c)
            || !rephrase::name(n)
            || !n.chars().next()?.is_uppercase()
            || contains(self.item, n)
        {
            return None;
        }
        // A nearby name is insufficient. Require a direct relation in the
        // same statement, in either direction. Avoid treating a co-credit
        // as a unique referent in this singular question.
        let supported = c.quote.split(['.', '?', '!', ';', '\n']).any(|s| {
            if !rephrase::unqualified(s) || contains(s, "and") || contains(s, "or") {
                return false;
            }
            let item = self.subject();
            let p = self.passive;
            let a = self.active;
            let role = self.role;
            [
                format!("{n} {a} {item}"),
                format!("{n} {a} the {item}"),
                format!("{item} was {p} by {n}"),
                format!("{item} is {p} by {n}"),
                format!("{item} {p} by {n}"),
                format!("{n} was the {role} of {item}"),
                format!("{n} is the {role} of {item}"),
                format!("{n} was the {role} of the {item}"),
                format!("{n} is the {role} of the {item}"),
                format!("{role} of {item} was {n}"),
                format!("{role} of {item} is {n}"),
            ]
            .iter()
            .any(|phrase| contains(s, phrase))
        });
        let q = self.property.question(n);
        (supported && rephrase::alternative(&q).is_some()).then_some(q)
    }
    pub(super) fn read(
        &self,
        req: &Request,
        docs: &[Document],
        reader: Option<&Extractor>,
        mut notes: Vec<String>,
    ) -> Finding {
        let mut chain = Chain {
            first_question: self.first(),
            name_citation: None,
            follow_up: None,
        };
        // Each step uses its own query and ranked reading budget. Keep the
        // original source indices to give the final report one citation list.
        let first = read_step(req, &chain.first_question, docs, reader, |d| {
            contains(&d.text, self.subject())
        });
        let (mut verdict, mut selected) = first;
        if verdict == Verdict::Supported {
            let (i, name) = selected.remove(0);
            selected.clear();
            if let Some(q) = self.follow(&name) {
                let n = name.answer.as_deref().unwrap();
                (verdict, selected) = read_step(req, &q, docs, reader, |d| {
                    !d.title.eq_ignore_ascii_case(&name.title)
                        && d.text != docs[i].text
                        && contains(&d.text, n)
                });
                if verdict == Verdict::Missing {
                    verdict = Verdict::Related;
                }
                selected.truncate(if verdict == Verdict::Conflict { 2 } else { 1 });
                chain.name_citation = Some(selected.len());
                chain.follow_up = Some(q);
            } else {
                verdict = Verdict::Related;
            }
            selected.push((i, name));
        }
        // A free-standing name cannot be the requested place or date.
        if chain.name_citation.is_none() && verdict != Verdict::Conflict {
            for (_, c) in &mut selected {
                c.answer = None;
                c.recheck = None;
            }
        }
        let (order, citations): (Vec<_>, Vec<_>) = selected.into_iter().unzip();
        let connections = paths::connections(docs, &order);
        notes.truncate(7);
        let note = match verdict {
            Verdict::Supported => {
                "I found a name, then checked a separate passage for the requested place or date. Both readings matter."
            }
            Verdict::Conflict => "The passages disagree. I need a way to resolve the conflict.",
            _ if chain.follow_up.is_some() => {
                "The first reading gave me a name. I still need a source for the follow-up."
            }
            _ => {
                "I need a named source that establishes who was responsible before I can look for the date or place."
            }
        };
        notes.push(note.into());
        Finding {
            minute: req.minute,
            collection: None,
            question: req.question.clone(),
            public_topic: req.public_topic().map(String::from),
            documents: docs.len(),
            verdict,
            notes,
            citations,
            connections,
            chain: Some(chain),
            revision: req.revision,
            background: req.background,
        }
    }
}

fn read_step(
    req: &Request,
    q: &str,
    docs: &[Document],
    reader: Option<&Extractor>,
    eligible: impl Fn(&Document) -> bool,
) -> (Verdict, Vec<(usize, Citation)>) {
    let (ids, pool): (Vec<_>, Vec<_>) = docs
        .iter()
        .enumerate()
        .filter(|(_, d)| paths::named(d.origin) && eligible(d))
        .map(|(i, d)| (i, d.clone()))
        .unzip();
    let (f, order) = assess::direct(req, q, &pool, reader, vec![]);
    let retained = order
        .into_iter()
        .zip(f.citations)
        .filter(|(_, c)| !c.indirect)
        .map(|(i, c)| (ids[i], c))
        .collect();
    (f.verdict, retained)
}

fn asserted(c: &Citation) -> bool {
    c.answer.is_some()
        && c.exact.is_some_and(|p| p >= THRESHOLD)
        && !c.indirect
        && !c.truncated
        && paths::named(c.origin)
}

impl Chain {
    pub(super) fn question_for(&self, i: usize) -> &str {
        match (&self.follow_up, self.name_citation) {
            (Some(q), Some(k)) if i != k => q,
            _ => &self.first_question,
        }
    }
    pub(super) fn validate(&self, f: &Finding) -> Result<()> {
        let plan = Plan::parse(&f.question)
            .ok_or_else(|| anyhow::anyhow!("unrecognized composite question"))?;
        ensure!(
            plan.first() == self.first_question
                && f.citations
                    .iter()
                    .all(|c| paths::named(c.origin) && !c.indirect),
            "invalid first question or citation"
        );
        match (&self.follow_up, self.name_citation) {
            (None, None) => {
                ensure!(
                    f.verdict != Verdict::Supported
                        && if f.verdict == Verdict::Conflict {
                            f.citations.len() >= 2
                        } else {
                            f.citations.iter().all(|c| c.answer.is_none())
                        },
                    "no grounded name"
                );
            }
            (Some(q), Some(i)) => {
                validate_question(q)?;
                let c = f
                    .citations
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("invalid name citation"))?;
                ensure!(
                    i + 1 == f.citations.len() && plan.follow(c).as_deref() == Some(q.as_str()),
                    "invalid follow-up"
                );
                let n = c.answer.as_deref().unwrap();
                let step = &f.citations[..i];
                ensure!(
                    step.iter().all(|s| !s.title.eq_ignore_ascii_case(&c.title)
                        && s.answer.as_deref().is_none_or(|a| asserted(s)
                            && rephrase::grounded(q, &s.quote, a)
                            && contains(&s.quote, n))),
                    "ungrounded follow-up citation"
                );
                ensure!(
                    match f.verdict {
                        Verdict::Supported => i == 1 && asserted(&step[0]),
                        Verdict::Conflict => i == 2,
                        Verdict::Related => i <= 1 && step.iter().all(|s| s.answer.is_none()),
                        Verdict::Tentative
                        | Verdict::Ambiguous
                        | Verdict::Missing
                        | Verdict::Mismatch => false,
                    },
                    "invalid two-step verdict"
                );
            }
            _ => anyhow::bail!("incomplete pair of questions"),
        }
        Ok(())
    }
    pub(super) fn summary(&self, f: &Finding) -> Option<String> {
        if f.verdict == Verdict::Conflict {
            return None;
        }
        let Some(i) = self.name_citation else {
            return Some(format!(
                "I need to answer “{}” first. I don’t have a reliable name yet.",
                self.first_question
            ));
        };
        let name = f.citations.get(i)?.answer.as_deref()?;
        if f.verdict == Verdict::Supported {
            let answer = f.citations.first()?.answer.as_deref()?;
            return Some(format!(
                "{answer} [1]. I identified {name} [{}] and looked up the requested detail in a second source.",
                i + 1
            ));
        }
        Some(format!(
            "I found {name} [{}]. I still need to answer “{}”",
            i + 1,
            self.follow_up.as_deref()?
        ))
    }
}
