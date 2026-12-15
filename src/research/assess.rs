//! Select exact quotations and retain conflicting evidence. A retrieval
//! score affects reading order only. It is never an accuracy estimate.
use super::{Citation, Document, Extractor, Finding, Request, Verdict, index, paths, support};
use crate::clip;
use std::{collections::BTreeSet, sync::LazyLock};

static LEXICAL: LazyLock<support::Coefficients> = LazyLock::new(|| {
    let data: serde_json::Value =
        serde_json::from_str(include_str!("../../calibration/support.json")).unwrap();
    serde_json::from_value(data["model"].clone()).unwrap()
});

#[derive(serde::Deserialize)]
struct Curve {
    slope: f64,
    offset: f64,
}
impl Curve {
    fn predict(&self, margin: f32) -> f64 {
        1. / (1. + (-self.offset - self.slope * f64::from(margin)).exp())
    }
}
#[derive(serde::Deserialize)]
struct Calibration {
    answerable: Curve,
    exact: Curve,
}
static CALIBRATION: LazyLock<Calibration> =
    LazyLock::new(|| serde_json::from_str(include_str!("../../calibration/reader.json")).unwrap());

pub(super) fn answerable(margin: f32) -> f64 {
    CALIBRATION.answerable.predict(margin)
}

pub(super) fn quote(text: &str, start: usize, end: usize) -> String {
    let left = &text[..start];
    let right = &text[end..];
    let a = left.char_indices().rev().nth(119).map_or(0, |(i, _)| i);
    let b = right
        .char_indices()
        .nth(140)
        .map_or(text.len(), |(i, _)| end + i);
    text[a..b].trim().to_owned()
}

pub(super) fn assess(
    q: &str,
    doc: &Document,
    coverage: f64,
    reader: Option<&Extractor>,
) -> Citation {
    let text = &doc.text;
    let lexical = support::evaluate(q, text);
    let mut c = Citation {
        origin: doc.origin,
        title: doc.title.clone(),
        url: doc.url.clone(),
        coverage,
        quote: clip(
            if lexical.excerpt.trim().is_empty() {
                text
            } else {
                lexical.excerpt.trim()
            },
            460,
        ),
        answer: None,
        answerable: LEXICAL.estimate(&lexical.vector),
        exact: None,
        margin: None,
        truncated: false,
        indirect: false,
        recheck: None,
    };
    if let Some(model) = reader
        && let Some(s) = model.read(q, text)
    {
        use super::rephrase;
        let answer = &text[s.start..s.end];
        let mut margin = s.margin;
        let initial = CALIBRATION.exact.predict(margin);
        let mut exact = initial;
        let excerpt = quote(text, s.start, s.end);
        let valid = !s.truncated && super::notebook::valid_text(answer, 200);
        let alternative = rephrase::alternative_for_passage(q, text, &excerpt);
        let grounded = alternative.is_none() || rephrase::grounded(q, &excerpt, answer);
        if valid
            && grounded
            && (rephrase::review_floor(q)..rephrase::THRESHOLD).contains(&initial)
            && let Some(question) = alternative
            && let Some(second) = model.read(&question, text)
            && (s.start, s.end) == (second.start, second.end)
            && !second.truncated
            && CALIBRATION.exact.predict(second.margin) >= rephrase::THRESHOLD
        {
            margin = second.margin;
            exact = CALIBRATION.exact.predict(margin);
            c.recheck = Some(rephrase::Recheck {
                question,
                initial_estimate: initial,
            });
        }
        c.margin = Some(margin);
        c.truncated = s.truncated;
        c.exact = Some(exact);
        c.answerable = CALIBRATION.answerable.predict(margin);
        if valid && grounded && exact >= rephrase::THRESHOLD {
            c.quote = excerpt;
            c.answer = Some(answer.to_owned());
        }
    }
    c
}

fn numbers(text: &str) -> BTreeSet<String> {
    index::words(text)
        .filter(|w| w.bytes().all(|c| c.is_ascii_digit()))
        .collect()
}

/// Compare the actual wording surrounding a previously accepted span.
/// The second reading can cause abstention, but it cannot supply an answer.
fn changed_span(q: &str, strong: &Citation, weaker: &Citation) -> bool {
    let Some(answer) = &strong.answer else {
        return false;
    };
    if strong.truncated
        || weaker.truncated
        || weaker.indirect
        || weaker.exact.is_none_or(|p| p < super::rephrase::REVIEW)
    {
        return false;
    }
    let value = index::words(answer).collect::<Vec<_>>();
    if !(1..=8).contains(&value.len()) {
        return false;
    }
    let first = index::words(&strong.quote).collect::<Vec<_>>();
    let mut positions = first
        .windows(value.len())
        .enumerate()
        .filter_map(|(pos, v)| (v == value).then_some(pos));
    let Some(start) = positions.next() else {
        return false;
    };
    if positions.next().is_some() {
        return false;
    }
    let left = &first[..start];
    let right = &first[start + value.len()..];
    let second = index::words(&weaker.quote).collect::<Vec<_>>();
    let Some(other) = second
        .strip_prefix(left)
        .and_then(|s| s.strip_suffix(right))
    else {
        return false;
    };
    if !(1..=8).contains(&other.len())
        || other.windows(value.len()).any(|v| v == value)
        || value.windows(other.len()).any(|v| v == other)
    {
        return false;
    }
    let context = left
        .iter()
        .chain(right)
        .map(|v| index::stem(v))
        .collect::<BTreeSet<_>>();
    let query = index::keywords(q).into_iter().collect::<BTreeSet<_>>();
    query.intersection(&context).count() >= 2
}

fn disagreement(q: &str, a: &Citation, b: &Citation) -> bool {
    if a.quote.eq_ignore_ascii_case(&b.quote) {
        return false;
    }
    let lower = q.trim().to_lowercase();
    let asks = |keys: &[&str]| keys.iter().any(|k| lower.starts_with(k));
    let specific = asks(&[
        "who ",
        "whose ",
        "where ",
        "when ",
        "which city ",
        "which country ",
        "what year ",
        "how many ",
        "how much ",
    ]);
    // An unrelated number in a rejected passage cannot veto an extract.
    // An otherwise identical sentence that changes just the answer can.
    if (a.margin.is_some() || b.margin.is_some()) && (a.answer.is_none() || b.answer.is_none()) {
        return specific && (changed_span(q, a, b) || changed_span(q, b, a));
    }
    if let (Some(x), Some(y)) = (&a.answer, &b.answer) {
        let (x, y) = (x.to_lowercase(), y.to_lowercase());
        if x == y || x.contains(&y) || y.contains(&x) {
            return false;
        }
        if specific {
            return true;
        }
    }
    if asks(&[
        "when ",
        "what year ",
        "in what year ",
        "how many ",
        "how much ",
        "what date ",
    ]) {
        let query = numbers(q);
        let nums = |c: &Citation| {
            numbers(c.answer.as_deref().unwrap_or(&c.quote))
                .difference(&query)
                .cloned()
                .collect::<Vec<_>>()
        };
        let (x, y) = (nums(a), nums(b));
        if x.len() == 1 && y.len() == 1 && x != y {
            return true;
        }
    }
    let proposition = |c: &Citation| {
        let mut terms = index::keywords(&c.quote);
        let n = terms.len();
        terms.retain(|v| !matches!(v.as_str(), "no" | "not" | "never"));
        (n != terms.len(), terms)
    };
    let (na, x) = proposition(a);
    let (nb, y) = proposition(b);
    na != nb && x == y && x.len() > 1
}

pub(super) fn find(
    req: &Request,
    docs: &[Document],
    reader: Option<&Extractor>,
    notes: Vec<String>,
) -> Finding {
    if let Some(plan) = super::chain::Plan::parse(&req.question) {
        return plan.read(req, docs, reader, notes);
    }
    direct(req, &req.question, docs, reader, notes).0
}

/// Return source positions along with the citations so a composite answer
/// can rebuild its cross-references after sorting and de-duplication.
pub(super) fn direct(
    req: &Request,
    q: &str,
    docs: &[Document],
    reader: Option<&Extractor>,
    mut notes: Vec<String>,
) -> (Finding, Vec<usize>) {
    let method = paths::strategy(q);
    let candidates = paths::select(q, docs, req.permission.is_some(), method);
    if method == paths::Method::Coverage && !candidates.is_empty() && notes.len() < 5 {
        notes.push(
            "I read this as a comparison and searched for evidence about each subject.".into(),
        );
    }
    let mut ranked: Vec<_> = candidates
        .iter()
        .map(|h| {
            let mut citation = assess(
                q,
                &docs[h.index],
                h.coverage,
                if h.direct { reader } else { None },
            );
            citation.indirect = !h.direct;
            (h.index, citation)
        })
        .collect();
    // Prefer an actual extraction to a high-scoring keyword match.
    ranked.sort_by(|(_, a), (_, b)| {
        b.answer.is_some().cmp(&a.answer.is_some()).then_with(|| {
            if a.answer.is_some() {
                b.margin.unwrap().total_cmp(&a.margin.unwrap())
            } else {
                std::cmp::Ordering::Equal
            }
        })
    });
    let (mut order, mut citations): (Vec<_>, Vec<_>) = ranked.into_iter().unzip();
    let verdict = if let Some(first) = citations.first() {
        if let Some(i) = (1..citations.len())
            .find(|&i| !citations[i].indirect && disagreement(q, first, &citations[i]))
        {
            citations.swap(1, i);
            order.swap(1, i);
            notes.push(
                "Possible conflict between sources. Check their dates, assumptions and units."
                    .into(),
            );
            Verdict::Conflict
        } else if first.answer.is_some() {
            notes.push(
                "Extracted from the cited text. A source can be wrong or out of date.".into(),
            );
            Verdict::Supported
        } else {
            notes.push(
                if reader.is_some() {
                    "No span passed the reading threshold."
                } else {
                    "Keyword search found a related passage. This lookup used quotations only."
                }
                .into(),
            );
            Verdict::Related
        }
    } else {
        Verdict::Missing
    };
    if citations.iter().any(|c| c.truncated) {
        notes.push("At least one input exceeded the reader window budget.".into())
    }
    if citations.iter().any(|s| s.recheck.is_some()) && notes.len() < 8 {
        notes.push("A second phrasing selected the same words and cleared the reading threshold. Both readings used one source.".into());
    }
    let connections = paths::connections(docs, &order);
    if !connections.is_empty() && notes.len() < 8 {
        notes.push(
            "A source mentions another title. Check the relationship before relying on it.".into(),
        );
    }
    (
        Finding {
            chain: None,
            collection: None,
            connections,
            minute: req.minute,
            question: q.to_owned(),
            public_topic: req.public_topic().map(String::from),
            documents: docs.len(),
            verdict,
            notes,
            citations,
            revision: req.revision,
            background: req.background,
        },
        order,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_rejected_passage_is_not_counterevidence() {
        let make = |answer: Option<&str>, quote: &str| Citation {
            origin: super::super::Origin::Wikipedia,
            title: "Example".into(),
            url: None,
            quote: quote.into(),
            answer: answer.map(String::from),
            coverage: 1.,
            answerable: 0.5,
            exact: None,
            margin: Some(if answer.is_some() { 14. } else { -5. }),
            truncated: false,
            indirect: false,
            recheck: None,
        };
        let discovery = make(Some("1958"), "The discovery was in 1958.");
        let song = make(None, "This song came out in 2026.");
        let dispute = make(Some("1960"), "It was discovered in 1960.");
        assert!(!disagreement("When was it discovered?", &discovery, &song));
        assert!(disagreement(
            "When was it discovered?",
            &discovery,
            &dispute
        ));
        let q = "Where was the telescope built?";
        let a = make(
            Some("Marseille"),
            "The telescope was built in Marseille in 1924.",
        );
        let mut b = make(None, "The telescope was built in London in 1924.");
        assert!(!disagreement(q, &a, &b));
        b.exact = Some(0.75);
        assert!(disagreement(q, &a, &b));
        assert!(disagreement(q, &b, &a));
        assert!(!disagreement("When was this story published?", &a, &b));
        for quote in [
            "The telescope was built in Marseille in 1923.",
            "The telescope was built in Marseille, France in 1924.",
            "The telescope was shown in London in 1924.",
            "The telescope was built in Marseille in 1924!",
            "The telescope was built in 1924.",
        ] {
            let mut other = b.clone();
            other.quote = quote.into();
            assert!(!disagreement(q, &a, &other), "{quote}");
        }
        b.exact = Some(0.1);
        assert!(!disagreement(q, &a, &b));
        b.exact = Some(0.75);
        b.truncated = true;
        assert!(!disagreement(q, &a, &b));
    }
}
