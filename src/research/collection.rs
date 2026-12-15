//! Only the research worker reads articles. The fast path reserves the
//! question and emits the reflex before any disk or inference work.
use super::{
    Citation,
    library::{
        answers::{self, Estimate, Reading},
        subject,
    },
};
use super::{
    Document, Extractor, Finding, Origin, Request, Verdict, assess,
    library::{Article, Library, Source},
    web,
};
use crate::clip;

pub(super) fn document(article: Article, source: Source) -> Option<Document> {
    if article.text.trim().is_empty() {
        return None;
    }
    let (origin, url) = match source {
        Source::Local => (Origin::Library, None),
        Source::Dbpedia => (Origin::Dbpedia, Some(web::resource_url(&article.id)?)),
    };
    Some(Document {
        origin,
        url,
        title: clip(article.title.trim(), 160),
        text: article.text,
    })
}
fn search(library: &Library, q: &str) -> anyhow::Result<Vec<Document>> {
    Ok(library
        .passages(q, 8)?
        .into_iter()
        .filter_map(|p| document(p.article, library.stats().source))
        .collect())
}

fn citation(readings: &[Reading], estimate: &Estimate, show: bool) -> Option<Citation> {
    let r = readings.get(estimate.index)?;
    let span = r.span.as_ref()?;
    let text = &r.passage.article.text;
    let value = r.candidate()?;
    let quote = assess::quote(text, span.start, span.end);
    let title = clip(r.passage.article.title.trim(), 160);
    if !super::notebook::valid_text(&title, 160) || !quote.contains(value) {
        return None;
    }
    Some(Citation {
        origin: Origin::Dbpedia,
        title,
        url: Some(web::resource_url(&r.passage.article.id)?),
        quote,
        coverage: r.passage.coverage,
        answer: show.then(|| value.to_owned()),
        answerable: assess::answerable(span.margin),
        exact: Some(estimate.score),
        margin: Some(span.margin),
        truncated: false,
        indirect: false,
        recheck: None,
    })
}

fn select(
    question: &str,
    readings: &[Reading],
    selected: bool,
) -> Option<(Verdict, Vec<Citation>)> {
    let ranked = answers::estimates(question, readings);
    // Preserve the scores from the full set of candidates. Selecting
    // a name gives us no new evidence that an extraction is correct.
    let first = if selected {
        let title = subject(question)?;
        ranked
            .iter()
            .find(|r| readings[r.index].passage.article.title == title)?
    } else {
        ranked.first()?
    };
    // A clarification can select a particular version or person. Never
    // substitute another namesake just because it has a higher margin.
    if subject(question).is_some_and(|name| name.ends_with(')') && name.contains(" ("))
        && readings[first.index].passage.name_rank == 0
    {
        return None;
    }
    // A higher probability cannot settle which namesake the user meant.
    if !selected && let Some(rival) = first.namesake {
        let second = ranked.iter().find(|r| r.index == rival)?;
        let a = citation(readings, first, false)?;
        let b = citation(readings, second, false)?;
        return (a.url != b.url).then_some((Verdict::Ambiguous, vec![a, b]));
    }
    let verdict = if first.score >= answers::THRESHOLD {
        Verdict::Supported
    } else if first.score >= answers::LEAD {
        Verdict::Tentative
    } else {
        Verdict::Related
    };
    Some((
        verdict,
        vec![citation(readings, first, verdict != Verdict::Related)?],
    ))
}

fn archive(
    library: &Library,
    reader: &Extractor,
    mut result: Finding,
    source_notes: &[String],
    selected: bool,
) -> Finding {
    let q = &result.question;
    result.collection = Some(library.stats().fingerprint);
    if !selected && let Some(choices) = super::clarify::versions(library, q) {
        result.documents += choices.len();
        result.connections.clear();
        result.notes = source_notes.to_owned();
        result.citations = choices;
        result.verdict = Verdict::Ambiguous;
        return result;
    }
    let readings = if selected {
        library.readings(q, reader)
    } else {
        library.check_readings(q, reader)
    };
    let note = match readings {
        Err(_) => "I couldn't read the local index. Check its integrity.".to_string(),
        Ok(readings) => {
            let n = readings.len();
            result.documents += n;
            if let Some((verdict, citations)) = select(q, &readings, selected)
                && (verdict != Verdict::Related || result.verdict == Verdict::Missing)
            {
                result.verdict = verdict;
                result.citations = citations;
                result.connections.clear();
                result.notes = source_notes.to_owned();
            }
            match n {
                0 => "The archive returned no passages.".into(),
                1 => "I checked one historical abstract. The account may be out of date.".into(),
                4 | 5 => format!(
                    "My first three readings left me uncertain. I checked {n} historical abstracts in all. Their accounts may be out of date."
                ),
                _ => format!(
                    "I checked {n} historical abstracts. Their accounts may be out of date."
                ),
            }
        }
    };
    if result.notes.len() < 8 {
        result.notes.push(note);
    }
    super::category::check(library, &mut result);
    result
}

/// A checkpoint can be reopened without the reader. Even then, only
/// quote the selected title, including when it had no distinguishing suffix.
fn selected_quote(library: &Library, mut result: Finding) -> Finding {
    result.collection = Some(library.stats().fingerprint);
    if let Some(name) = subject(&result.question)
        && let Ok(articles) = library.titles(name, 12)
        && let Some(article) = articles.into_iter().find(|a| a.title == name)
        && let Some(doc) = document(article, library.stats().source)
    {
        result.documents += 1;
        result.verdict = Verdict::Related;
        result.citations = vec![assess::assess(&result.question, &doc, 1., None)];
        result.notes =
            vec!["I can show the selected entry, but I couldn't verify an answer in it.".into()];
    }
    result
}

/// A direct statement can occur in an article named after the answer.
/// Only the capital relation has enough examples here to promote a lead.
fn look_for_definition(library: &Library, mut result: Finding, source_notes: &[String]) -> Finding {
    if result.chain.is_some()
        || matches!(
            result.verdict,
            Verdict::Conflict | Verdict::Ambiguous | Verdict::Mismatch
        )
        || (library.stats().source == Source::Dbpedia && !library.calibrated_ranking())
    {
        return result;
    }
    let Ok(Some(found)) = library.definitions(&result.question) else {
        return result;
    };
    if found.definitions.is_empty() {
        return result;
    }
    let mut citations = vec![];
    for definition in &found.definitions {
        let Some(doc) = document(definition.article().clone(), library.stats().source) else {
            return result;
        };
        let mut citation = assess::assess(&result.question, &doc, 1., None);
        citation.quote = clip(&doc.text, 460);
        if found.capital {
            citation.answer = Some(definition.answer().to_owned());
        }
        citations.push(citation);
    }
    let note = if !found.capital {
        if !matches!(result.verdict, Verdict::Related | Verdict::Missing) {
            return result;
        }
        result.verdict = Verdict::Related;
        "I found a possible definition. I still need to check the intended subject."
    } else {
        if result.verdict == Verdict::Supported && citations.len() == 1 {
            let Some(neural) = result.citations.first() else {
                return result;
            };
            if neural.answer.as_deref().is_some_and(|s| {
                super::index::words(s).eq(super::index::words(found.definitions[0].answer()))
            }) {
                // Reading the same fact twice provides no independent grade.
                return result;
            }
            citations.push(neural.clone());
        }
        if citations.len() > 1 {
            result.verdict = Verdict::Conflict;
            "I found more than one proposed capital. I need an independent check."
        } else {
            result.verdict = Verdict::Supported;
            "I found a direct definition in the city's own entry. The statement can be out of date."
        }
    };
    result.citations = citations;
    result.connections.clear();
    result.documents += found.examined;
    result.collection = Some(library.stats().fingerprint);
    // Keep provider warnings. Drop the previous search's verdict or notes
    // about quotations once a different passage has settled the question.
    result.notes = source_notes.iter().take(7).cloned().collect();
    result.notes.push(note.into());
    result
}

pub(super) fn read(
    req: &Request,
    mut docs: Vec<Document>,
    reader: Option<&Extractor>,
    notes: Vec<String>,
) -> Finding {
    let Some(library) = &req.library else {
        return assess::find(req, &docs, reader, notes);
    };
    // User-provided observations and notes can resolve a question without
    // consulting a collection of historical abstracts about other people.
    let initial = assess::find(req, &docs, reader, notes.clone());
    if matches!(initial.verdict, Verdict::Supported | Verdict::Conflict) {
        return initial;
    }
    if let Some(reader) = reader
        && library.calibrated_ranking()
        && initial.chain.is_none()
        && (subject(&req.question).is_some() || super::intent::eligible(&req.question))
    {
        let result = archive(library, reader, initial, &notes, req.selected);
        return if !req.selected {
            look_for_definition(library, result, &notes)
        } else if result.verdict == Verdict::Missing {
            selected_quote(library, result)
        } else {
            result
        };
    }
    if req.selected {
        return selected_quote(library, initial);
    }
    let id = library.stats().fingerprint;
    let (mut result, label) = match search(library, &req.question) {
        Err(_) => (
            initial,
            "The local index could not be read. Check its integrity.".to_string(),
        ),
        Ok(found) if found.is_empty() => (
            initial,
            "The local reference library returned no passages.".to_string(),
        ),
        Ok(found) => {
            let label = if found.len() == 1 {
                "I checked one passage in the offline library.".into()
            } else {
                format!("I checked {} passages in the offline library.", found.len())
            };
            let answer = if library.stats().source == Source::Dbpedia {
                // No calibrated reader for this request. Offer quotations only.
                let candidate = assess::find(req, &found, None, notes.clone());
                if initial.verdict == Verdict::Missing {
                    candidate
                } else {
                    initial
                }
            } else {
                docs.extend(found);
                assess::find(req, &docs, reader, notes.clone())
            };
            (answer, label)
        }
    };
    result.collection = Some(id);
    if result.notes.len() < 8 {
        result.notes.push(label);
    }
    look_for_definition(library, result, &notes)
}
