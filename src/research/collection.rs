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

fn select(question: &str, readings: &[Reading]) -> Option<(Verdict, Vec<Citation>)> {
    let ranked = answers::estimates(question, readings);
    let first = ranked.first()?;
    // A clarification can select a particular version or person. Never
    // substitute another namesake just because it has a higher margin.
    if subject(question).is_some_and(|name| name.ends_with(')') && name.contains(" ("))
        && readings[first.index].passage.name_rank == 0
    {
        return None;
    }
    // A higher probability cannot settle which namesake the user meant.
    if let Some(rival) = first.namesake {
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

fn archive(library: &Library, reader: &Extractor, mut result: Finding) -> Finding {
    let q = &result.question;
    result.collection = Some(library.stats().fingerprint);
    if let Some(choices) = super::clarify::versions(library, q) {
        result.documents += choices.len();
        result.connections.clear();
        result.citations = choices;
        result.verdict = Verdict::Ambiguous;
        return result;
    }
    let note = match library.readings(q, reader) {
        Err(_) => "I couldn't read the local index. Check its integrity.".to_string(),
        Ok(readings) => {
            let n = readings.len();
            result.documents += n;
            if let Some((verdict, citations)) = select(q, &readings)
                && (verdict != Verdict::Related || result.verdict == Verdict::Missing)
            {
                result.verdict = verdict;
                result.citations = citations;
                result.connections.clear();
            }
            match n {
                0 => "The archive returned no passages.".into(),
                1 => "I checked one historical abstract. The account may be out of date.".into(),
                _ => format!(
                    "I checked {n} historical abstracts. Their accounts may be out of date."
                ),
            }
        }
    };
    if result.notes.len() < 8 {
        result.notes.push(note);
    }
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
        && subject(&req.question).is_some()
    {
        return archive(library, reader, initial);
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
                let candidate = assess::find(req, &found, None, notes);
                if initial.verdict == Verdict::Missing {
                    candidate
                } else {
                    initial
                }
            } else {
                docs.extend(found);
                assess::find(req, &docs, reader, notes)
            };
            (answer, label)
        }
    };
    result.collection = Some(id);
    if result.notes.len() < 8 {
        result.notes.push(label);
    }
    result
}
