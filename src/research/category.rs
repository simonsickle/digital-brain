//! A plausible phrase can still be the wrong kind of answer. Check the
//! subject of a second article before treating the phrase as an answer.
use super::{
    Citation, Finding, Origin, Verdict, assess, collection,
    library::{Library, Source, statements},
};
use crate::clip;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    Country,
    City,
    State,
    Province,
    County,
    Town,
}

impl Place {
    fn name(self) -> &'static str {
        match self {
            Self::Country => "country",
            Self::City => "city",
            Self::State => "state",
            Self::Province => "province",
            Self::County => "county",
            Self::Town => "town",
        }
    }
    fn requested(q: &str) -> Option<Self> {
        let q = q.trim().to_ascii_lowercase();
        let q = q.strip_suffix('?').unwrap_or(&q);
        let places = [("country", Self::Country), ("city", Self::City)];
        for (noun, value) in places {
            for start in ["in what", "in which"] {
                if let Some(rest) = q.strip_prefix(&format!("{start} {noun} "))
                    && ["is ", "was ", "did ", "does "]
                        .iter()
                        .any(|v| rest.starts_with(v))
                {
                    return Some(value);
                }
            }
            if q.ends_with(" in")
                && ["what", "which"]
                    .iter()
                    .any(|s| q.starts_with(&format!("{s} {noun} is ")))
            {
                return Some(value);
            }
        }
        None
    }
    fn described(text: &str, title: &str) -> Option<Self> {
        let (name, body) = statements::body(text, title)?;
        if name != title {
            return None;
        }
        let plain = body.replace("U.S.", "US");
        let body = plain
            .split_once(". ")
            .map_or(plain.as_str(), |(first, _)| first);
        let s = body.chars().take(190).collect::<String>();
        // Skip sovereign states, mixed descriptions and appositives.
        if s.contains("city-state")
            || s.contains("sovereign")
            || s.contains(" and a country")
            || s.contains(" and country")
            || s.contains(" and city")
        {
            return None;
        }
        for (phrase, place) in [
            ("a country", Self::Country),
            ("an island country", Self::Country),
            ("a city", Self::City),
            ("the largest city", Self::City),
            ("the most populous city", Self::City),
            ("a town", Self::Town),
            ("a province", Self::Province),
            ("a county", Self::County),
            ("a US state", Self::State),
        ] {
            if let Some(tail) = s.strip_prefix(phrase)
                && (tail.is_empty()
                    || tail.starts_with([',', '.', ';'])
                    || [
                        " of ",
                        " in ",
                        " on ",
                        " located ",
                        " situated ",
                        " with ",
                        " bordering ",
                    ]
                    .iter()
                    .any(|v| tail.starts_with(v)))
            {
                return Some(place);
            }
        }
        // The word "state" alone can also refer to a country. Require an
        // explicit parent in the same predicate before calling it a state.
        if let Some((rank, after)) = s.split_once(" state ")
            && rank.split_whitespace().all(|w| {
                matches!(
                    w,
                    "the"
                        | "a"
                        | "first"
                        | "second"
                        | "third"
                        | "most"
                        | "least"
                        | "largest"
                        | "smallest"
                        | "populous"
                        | "extensive"
                        | "and"
                        | "densely"
                        | "populated"
                )
            })
            && (after.starts_with("of the United States")
                || after.starts_with("in the ") && after.contains(" of the United States"))
        {
            return Some(Self::State);
        }
        None
    }
}

struct Difference {
    wanted: Place,
    found: Place,
}
fn difference(question: &str, first: &Citation, second: &Citation) -> Option<Difference> {
    if first.url == second.url || second.title.len() > 160 || !first.quote.contains(&second.title) {
        return None;
    }
    let wanted = Place::requested(question)?;
    let found = Place::described(&second.quote, &second.title)?;
    // City/town terminology varies. A second title is evidence of a
    // potential mismatch, never proof that two places cannot share a name.
    if wanted == found || (wanted == Place::City && found == Place::Town) {
        return None;
    }
    Some(Difference { wanted, found })
}

pub(super) fn explanation(f: &Finding) -> Option<String> {
    let [first, second] = f.citations.as_slice() else {
        return None;
    };
    let d = difference(&f.question, first, second)?;
    let follow_up = if d.wanted == Place::Country {
        format!("Which country contains {}?", second.title)
    } else {
        format!("I still need the {}.", d.wanted.name())
    };
    Some(format!(
        "I found “{}” in [1]. Its entry [2] describes a {}. {follow_up}",
        second.title,
        d.found.name()
    ))
}

pub(super) fn check(library: &Library, f: &mut Finding) {
    if !matches!(f.verdict, Verdict::Supported | Verdict::Tentative)
        || f.chain.is_some()
        || Place::requested(&f.question).is_none()
    {
        return;
    }
    let [first] = f.citations.as_mut_slice() else {
        return;
    };
    if first.origin != Origin::Dbpedia || first.exact.is_none() {
        return;
    }
    let Some(name) = first
        .answer
        .as_deref()
        .filter(|s| (4..=160).contains(&s.len()))
    else {
        return;
    };
    let Ok(options) = library.titles(name, 3) else {
        return;
    };
    let mut exact = options.into_iter().filter(|d| d.title == name);
    let Some(article) = exact.next() else {
        return;
    };
    if exact.next().is_some() {
        return;
    }
    let Some(doc) = collection::document(article, Source::Dbpedia) else {
        return;
    };
    let mut second = assess::assess(&f.question, &doc, 1., None);
    second.quote = clip(&doc.text, 460);
    if difference(&f.question, first, &second).is_none() {
        return;
    }
    // Keep both quotations. The original reader score concerns a withdrawn
    // phrase and cannot rate a different guess about its parent.
    first.answer = None;
    first.margin = None;
    first.exact = None;
    first.answerable = 0.;
    f.documents += 1;
    f.citations.push(second);
    f.verdict = Verdict::Mismatch;
}

#[cfg(test)]
mod tests {
    use super::Place;
    use super::Place::*;
    #[test]
    fn check_first_predicate_and_preserve_ambiguous_uses_of_state() {
        assert_eq!(
            Place::requested("In what country is Port of Beaumont?"),
            Some(Country)
        );
        assert_eq!(Place::requested("In which city was Ada born?"), Some(City));
        assert_eq!(
            Place::requested("What country is the city in?"),
            Some(Country)
        );
        assert_eq!(Place::requested("What state is the country in?"), None);
        for (definition, kind) in [
            ("a country", Country),
            ("a city located in Nevada", City),
            ("a province in France", Province),
            ("a U.S. state", State),
            ("a U.S. state located in the Midwest", State),
            (
                "the second most populous and second largest state of the United States of America",
                State,
            ),
            ("a state in the western regions of the United States", State),
        ] {
            assert_eq!(
                Place::described(&format!("Rila is {definition}."), "Rila"),
                Some(kind)
            );
        }
        for definition in [
            "a sovereign state",
            "a country and city",
            "a city-state",
            "a state",
            "a state in Europe",
            "a member state of the United Nations",
            "a state of mind",
            "a musician from a city in France",
            "a small town. Its neighbour is a country",
            "a city planner",
            "a county seat in Canada",
            "a country singer",
            "not a city",
        ] {
            assert_eq!(
                Place::described(&format!("Rila is {definition}."), "Rila"),
                None,
                "{definition}"
            );
        }
    }
}
