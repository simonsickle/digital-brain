//! An inverse lookup for explicit definitions. A question about a country
//! may be answered by the opening sentence of a city article, even if that
//! article would be buried in the results of a relevance search.
use super::{Article, Library};
use crate::research::index::words;
use anyhow::{Result, ensure};

#[derive(Debug)]
pub struct Definition {
    article: Article,
    /// End of the answer, which must begin the passage. Both offsets are
    /// UTF-8 byte boundaries in the original text.
    answer_end: usize,
    statement_end: usize,
}
impl Definition {
    pub fn article(&self) -> &Article {
        &self.article
    }
    pub fn answer(&self) -> &str {
        &self.article.text[..self.answer_end]
    }
    pub fn statement(&self) -> &str {
        &self.article.text[..self.statement_end]
    }
}

#[derive(Debug)]
pub struct Search {
    pub examined: usize,
    pub capital: bool,
    pub definitions: Vec<Definition>,
}

struct Relation {
    role: String,
    subject: String,
}

fn unqualified(s: &str) -> &str {
    s.strip_suffix(')')
        .and_then(|v| v.rsplit_once(" ("))
        .map_or(s, |(base, _)| base)
}

fn skip_note(rest: &str) -> Option<&str> {
    if let Some(note) = rest.strip_prefix('/') {
        let (ipa, after) = note.split_once('/')?;
        return (ipa.len() <= 100 && !ipa.contains(['\n', '?', '!'])).then(|| after.trim_start());
    }
    if !rest.starts_with('(') {
        return None;
    }
    let mut depth = 0usize;
    for (offset, c) in rest.char_indices() {
        if offset > 512 {
            return None;
        }
        if c == '(' {
            depth += 1;
        }
        if c == ')' {
            depth = depth.checked_sub(1)?;
            if depth == 0 {
                return Some(rest[offset + 1..].trim_start());
            }
        }
    }
    None
}
pub(crate) fn body<'a>(text: &'a str, title: &str) -> Option<(&'a str, &'a str)> {
    let name = unqualified(title);
    if name.is_empty() {
        return None;
    }
    // The name must be copied from the text itself. Avoid matching a
    // person's surname inside an unrelated title or later sentence.
    let answer = if text.starts_with(name) {
        name
    } else {
        name.split_once(',')?.0
    };
    let mut rest = text.strip_prefix(answer)?;
    let answer = &text[..answer.len()];
    if !rest.starts_with(char::is_whitespace) && !rest.starts_with(", ") {
        return None;
    }
    rest = rest.trim_start();
    // Many abstracts give pronunciation or an alternate name in parentheses.
    for _ in 0..3 {
        if let Some(tail) = skip_note(rest) {
            rest = tail;
        } else {
            break;
        }
    }
    // Skip only conventional naming clauses. "X, whose mayor is the
    // director of Y" must never license the claim that X directed Y.
    if [", officially ", ", formerly known as ", ", also known as "]
        .iter()
        .any(|s| rest.starts_with(s))
    {
        let (clause, after) = rest[2..].split_once(", ")?;
        if clause.len() > 110 || clause.contains([';', '?', '!']) || clause.contains(" is ") {
            return None;
        }
        rest = after;
    }
    let predicate = rest.strip_prefix("is ")?;
    Some((answer, predicate))
}

impl Relation {
    fn parse(question: &str) -> Option<Self> {
        let q = question.trim().trim_end_matches('?').to_lowercase();
        let relation = q
            .strip_prefix("what is the ")
            .or_else(|| q.strip_prefix("who is the "))?;
        let (role, subject) = relation.split_once(" of ")?;
        if role.trim().is_empty()
            || role.split_whitespace().count() > 4
            || !role
                .chars()
                .all(|c| c.is_alphabetic() || matches!(c, ' ' | '-'))
            || subject.is_empty()
            || subject.chars().count() > 100
            || subject.contains(['?', '\n', '\r', ';', ':'])
            || words(subject).any(|w| {
                matches!(
                    w.as_str(),
                    "my" | "our" | "your" | "or" | "not" | "it" | "its"
                )
            })
        {
            return None;
        }
        let role = if role == "capital city" {
            "capital"
        } else {
            role
        };
        let subject = subject.strip_prefix("the ").unwrap_or(subject);
        words(subject).next()?;
        Some(Self {
            role: role.into(),
            subject: subject.into(),
        })
    }

    fn predicate(&self, raw: &str) -> Option<usize> {
        // Use complete phrase boundaries. "Republic of ..." and "Republic
        // of ... County" cannot supply evidence for one another.
        let rest = raw.strip_prefix("the ")?;
        let after = rest.strip_prefix(&self.role)?;
        let place = if self.role == "capital" {
            let place = [" of ", " city of "]
                .into_iter()
                .find_map(|link| after.strip_prefix(link))
                .or_else(|| {
                    let more = after.trim_start_matches(',').strip_prefix(" and ")?;
                    let more = more.strip_prefix("the ").unwrap_or(more);
                    let city = [
                        "largest",
                        "most populous",
                        "most-populous",
                        "second most populous",
                        "second-most populous",
                        "second largest",
                        "second-largest",
                    ]
                    .into_iter()
                    .find_map(|word| more.strip_prefix(word))?
                    .strip_prefix(" city")?
                    .trim_start_matches(',');
                    city.strip_prefix(" of ")
                        .or_else(|| city.strip_prefix(" in "))
                })?;
            [
                "the U.S. state of ",
                "the US state of ",
                "the state of ",
                "the nation of ",
                "the Republic of ",
                "the Canadian province of ",
                "the Canadian territory of ",
            ]
            .into_iter()
            .find_map(|prefix| place.strip_prefix(prefix))
            .unwrap_or(place)
        } else {
            after.strip_prefix(" of ")?
        };
        let place = place
            .strip_prefix("the ")
            .or_else(|| place.strip_prefix("The "))
            .unwrap_or(place);
        let named = place.get(..self.subject.len())?;
        if named.to_lowercase() != self.subject {
            return None;
        }
        let tail = &place[named.len()..];
        // Some exports concatenate sentences, as in "France.It ...".
        // A lowercase continuation can be part of a dotted name.
        let period = tail.strip_prefix('.').is_some_and(|s| {
            s.is_empty() || s.starts_with(char::is_whitespace) || s.starts_with(char::is_uppercase)
        });
        let boundary = tail.is_empty()
            || period
            || tail.starts_with([',', ';', '\n', '('])
            || [
                " and the ",
                " and its ",
                " and seat ",
                " and is ",
                " with ",
                " located ",
            ]
            .iter()
            .any(|m| tail.starts_with(m));
        boundary.then_some(raw.len() - place.len() + named.len())
    }
    fn extract(&self, article: Article) -> Option<Definition> {
        let (name, predicate) = body(&article.text, &article.title)?;
        let end = article.text.len() - predicate.len() + self.predicate(predicate)?;
        if article.text[..end].chars().count() > 440 || name.chars().count() > 160 {
            return None;
        }
        let answer_end = name.len();
        Some(Definition {
            article,
            answer_end,
            statement_end: end,
        })
    }
}

impl Library {
    /// Return None outside the grammar and when the bounded search
    /// could have missed a conflicting definition.
    pub fn definitions(&self, question: &str) -> Result<Option<Search>> {
        ensure!(question.chars().count() <= 512, "question too long");
        let Some(form) = Relation::parse(question) else {
            return Ok(None);
        };
        let Some(articles) = self.conjunction(&format!("{} {}", form.role, form.subject))? else {
            return Ok(None);
        };
        let examined = articles.len();
        let mut definitions: Vec<Definition> = vec![];
        for article in articles {
            if let Some(d) = form.extract(article)
                && !definitions
                    .iter()
                    .any(|s| s.answer().eq_ignore_ascii_case(d.answer()))
            {
                definitions.push(d);
                if definitions.len() == 3 {
                    break;
                }
            }
        }
        Ok(Some(Search {
            examined,
            definitions,
            capital: form.role == "capital",
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn article(title: &str, body: &str) -> Article {
        Article {
            title: title.into(),
            text: body.into(),
            id: String::new(),
        }
    }
    #[test]
    fn require_a_complete_affirmative_relation_with_exact_arguments() {
        let q = Relation::parse("What is the capital of Ória?").unwrap();
        for title in ["Rome", "Paris", "Mår"] {
            for v in [
                "is the capital of Ória",
                "is the capital and largest city of Ória",
                "(formerly Á) is the capital city of the state of Ória",
            ] {
                let d = q
                    .extract(article(title, &format!("{title} {v}. Another sentence.")))
                    .unwrap();
                assert_eq!(d.answer(), title);
                assert_eq!(d.statement(), format!("{title} {v}"));
            }
        }
        for v in [
            "was the capital of Ória",
            "may be the capital of Ória",
            "is not the capital of Ória",
            "is the former capital of Ória",
            "is the capital of Ória County",
            "is the capital of North Ória",
            "is the capital of Ória and Barbuda",
            "is the capital of Ória's eastern province",
            "is the capital of Ória.county",
            "and Thebes are the capitals of Ória",
            "is the capital of Óriac",
            "is old. Rome is the capital of Ória",
            "(unfinished is the capital of Ória",
        ] {
            assert!(
                q.extract(article("Mår", &format!("Mår {v}."))).is_none(),
                "{v}"
            );
        }
        assert!(
            q.extract(article("Mår", "Mårk is the capital of Ória."))
                .is_none()
        );
        assert!(
            q.extract(article(
                "Mår",
                "Mår is the capital of Ória.It is also on the coast."
            ))
            .is_some()
        );
        assert!(Relation::parse("What is the capital of my country?").is_none());
    }
    #[test]
    fn subject_is_the_title_of_a_different_article_than_the_target() {
        let q = Relation::parse("Who is the architect of Green Hall?").unwrap();
        let d = q
            .extract(article(
                "Éva Green (architect)",
                "Éva Green is the architect of Green Hall.",
            ))
            .unwrap();
        assert_eq!(d.answer(), "Éva Green");
        assert!(
            q.extract(article(
                "Green Hall",
                "Green Hall is the project of Éva Green."
            ))
            .is_none()
        );
        let q = Relation::parse("Who is the director of The Mission?").unwrap();
        assert!(
            q.extract(article("Rae", "Rae is the director of The Mission."))
                .is_some()
        );
    }
}
