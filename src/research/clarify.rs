//! Resolve the meaning of a name separately from confidence in a fact.
//! A clarification narrows one local lookup. It grants no public search.
use super::{
    Citation, Finding, Notebook, Verdict, assess, collection,
    index::words,
    library::{Library, Source, subject},
    validate_question,
};
use crate::Memory;

fn qualifier(title: &str) -> Option<&str> {
    title.strip_suffix(')')?.rsplit_once(" (").map(|(_, v)| v)
}

fn year(s: &str) -> Option<&str> {
    s.split_whitespace()
        .find(|w| w.len() == 4 && w.bytes().all(|b| b.is_ascii_digit()))
}

/// A low word rank can hide a second film with the same title. Check
/// the title index before limiting the neural reader to three passages.
pub(super) fn versions(library: &Library, question: &str) -> Option<Vec<Citation>> {
    let name = subject(question)?;
    if qualifier(name).is_some() {
        return None;
    }
    let prefix = question.strip_suffix('?').unwrap_or(question);
    let role = prefix.strip_suffix(name)?.to_ascii_lowercase();
    let media: &[&str] = if words(&role).any(|w| {
        matches!(
            w.as_str(),
            "director" | "directed" | "screenwriter" | "filmed" | "cast"
        )
    }) {
        &["film"]
    } else if words(&role).any(|w| matches!(w.as_str(), "author" | "wrote" | "writer")) {
        &["novel", "book"]
    } else if words(&role).any(|w| matches!(w.as_str(), "sang" | "recorded" | "songwriter")) {
        &["song"]
    } else {
        return None;
    };
    let mut options = vec![];
    for article in library.titles(name, 12).ok()? {
        let Some(label) = qualifier(&article.title) else {
            continue;
        };
        if year(label).is_none() || !words(label).any(|w| media.contains(&w.as_str())) {
            continue;
        }
        let Some(d) = collection::document(article, Source::Dbpedia) else {
            continue;
        };
        if !options
            .iter()
            .any(|c: &Citation| c.url == d.url || c.title == d.title)
        {
            options.push(assess::assess(question, &d, 1., None));
        }
        if options.len() == 3 {
            break;
        }
    }
    options.sort_by_key(|c| {
        qualifier(&c.title)
            .and_then(year)
            .unwrap_or_default()
            .to_owned()
    });
    (options.len() >= 2).then_some(options)
}

fn replace_subject(q: &str, title: &str) -> Option<String> {
    let name = subject(q)?;
    if qualifier(name).is_some()
        || (qualifier(title).is_none() && !title.eq_ignore_ascii_case(name))
        || title.contains(['?', ';', '\n', '\r'])
    {
        return None;
    }
    let (start, _) = q
        .match_indices(name)
        .find(|(_, v)| std::ptr::eq(*v, name))?;
    let mut next = q.to_owned();
    next.replace_range(start..start + name.len(), title);
    validate_question(&next).ok()?;
    (subject(&next)? == title).then_some(next)
}

impl Finding {
    pub(super) fn clarification(&self) -> String {
        let mut names = self
            .citations
            .iter()
            .enumerate()
            .map(|(i, s)| format!("“{}” [{}]", s.title, i + 1))
            .collect::<Vec<_>>();
        let last = names.pop().unwrap_or_default();
        let mut answer = format!("Did you mean {} or {last}?", names.join(", "));
        if let Some(example) = self.citations.iter().find_map(|c| {
            replace_subject(&self.question, &c.title)?;
            qualifier(&c.title)
        }) {
            let article = if example.starts_with(char::is_uppercase) {
                ""
            } else {
                "the "
            };
            answer.push_str(&format!(" You can say “I meant {article}{example}.”"));
        }
        answer
    }
    fn choice(&self, text: &str) -> Option<String> {
        let s = text
            .trim()
            .trim_end_matches(['.', '!'])
            .trim()
            .to_lowercase();
        let choice = ["i meant ", "i mean ", "the "]
            .into_iter()
            .find_map(|p| s.strip_prefix(p))
            .unwrap_or(&s);
        let choice = choice.strip_prefix("the ").unwrap_or(choice).trim();
        if choice.is_empty() {
            return None;
        }
        let mut options = self.citations.iter().enumerate().filter_map(|(i, c)| {
            let label = qualifier(&c.title).map(str::to_lowercase);
            let full = c.title.to_lowercase();
            let matches = full == s
                || choice == format!("[{}]", i + 1)
                || full == choice
                || full.strip_prefix("the ") == Some(choice)
                || label.as_deref() == Some(choice)
                || label.as_deref().and_then(year) == Some(choice);
            if !matches {
                return None;
            }
            replace_subject(&self.question, &c.title)
        });
        let first = options.next()?;
        options.next().is_none().then_some(first)
    }
}

impl Notebook {
    fn unresolved_name(&self) -> Option<&Finding> {
        let f = self.latest()?;
        (f.verdict == Verdict::Ambiguous
            && f.collection == Some(self.library()?.stats().fingerprint)
            && self
                .gaps
                .iter()
                .any(|g| g.question.eq_ignore_ascii_case(&f.question)))
        .then_some(f)
    }
    /// Retain the actual utterance in memory. Use the longer question only
    /// for the private search and for estimating skill on that question.
    pub(crate) fn clarify(&self, text: &str, memory: &Memory, minute: u64) -> Option<String> {
        let f = self.unresolved_name()?;
        let previous = memory.working.last()?;
        if previous.speaker.as_deref() != Some("")
            || !previous.text.trim().eq_ignore_ascii_case(&f.question)
            || previous.minute > f.minute
            || minute.checked_sub(f.minute)? > 30
        {
            return None;
        }
        f.choice(text)
    }
    pub(super) fn resolved_question(&self, question: &str) -> Option<String> {
        let f = self.unresolved_name()?;
        if f.question.eq_ignore_ascii_case(question) {
            return None;
        }
        f.citations
            .iter()
            .any(|c| {
                replace_subject(&f.question, &c.title)
                    .is_some_and(|q| q.eq_ignore_ascii_case(question))
            })
            .then(|| f.question.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Brain, Command, Stimulus,
        cortex::{Context, Cortex, Proposal, Reflex},
        live::Live,
        research::{Permission, Provider, Request},
    };
    use std::{
        fs,
        sync::{Arc, LazyLock},
    };
    #[test]
    fn replace_only_the_named_subject_and_leave_punctuation_intact() {
        for (q, title, next) in [
            (
                "Who directed Who?",
                "Who (1988 film)",
                "Who directed Who (1988 film)?",
            ),
            (
                "Where was Éloise born?",
                "Éloise (singer)",
                "Where was Éloise (singer) born?",
            ),
            ("Who wrote “It”?", "It (novel)", "Who wrote “It (novel)”?"),
        ] {
            assert_eq!(replace_subject(q, title).as_deref(), Some(next));
        }
        for invalid in [
            "Unqualified",
            "Who? (1988 film)",
            "Name; (novel)",
            "Name\n(x)",
        ] {
            assert!(replace_subject("Who directed Who?", invalid).is_none());
        }
    }
    const Q: &str = "Who was the director of River?";
    const NEXT: &str = "Who was the director of River (1994 film)?";
    static INDEX: LazyLock<Arc<Library>> = LazyLock::new(|| {
        let data = r#"{"id":"<dbpedia:River1>","title":"River (2020 film)","text":"River is a film directed by A."}
{"id":"<dbpedia:River2>","title":"River (1994 film)","text":"River is a drama directed by B."}
{"id":"<dbpedia:River3>","title":"River (1994 song)","text":"River is also a song."}"#;
        let p = std::env::temp_dir().join(format!("clarify-{}.idx", std::process::id()));
        Library::build(data.as_bytes(), &p, Source::Dbpedia).unwrap();
        let result = Arc::new(Library::open(&p).unwrap());
        fs::remove_file(p).unwrap();
        result
    });
    // An uncalibrated three-record index can exercise the same title
    // checks without needing the historical collection or a neural reader.
    struct Titles;
    impl Cortex for Titles {
        fn name(&self) -> &str {
            "test"
        }
        fn propose(&self, c: &Context) -> anyhow::Result<Proposal> {
            Reflex.propose(c)
        }
        fn lookup(&self, request: &Request) -> anyhow::Result<Option<Finding>> {
            let mut f = request.read(None, None);
            if let Some(choices) = versions(&INDEX, request.question()) {
                f.citations = choices;
                f.connections.clear();
                f.verdict = Verdict::Ambiguous;
            }
            Ok(Some(f))
        }
    }
    fn unresolved() -> Brain {
        let mut b = Brain::default();
        b.notebook.attach_library(Some(INDEX.clone()));
        let result = b
            .execute(
                Command::Research {
                    question: Q.into(),
                    provider: Provider::Wikipedia,
                    public_topic: None,
                },
                &Titles,
            )
            .unwrap();
        assert!(result.turn.unwrap().reply.contains("Did you mean"));
        let f = b.notebook.latest().unwrap();
        assert_eq!(f.citations.len(), 2);
        assert!(f.citations.iter().all(|c| c.title.ends_with("film)")));
        assert!(b.notebook.question_to_ask().is_none());
        b.notebook.validate().unwrap();
        b
    }
    #[test]
    fn a_short_reply_refines_the_query_without_inventing_a_memory_or_using_a_grant() {
        let mut b = unresolved();
        b.notebook
            .allow_once(Permission::new("River", Provider::Wikipedia).unwrap())
            .unwrap();
        for s in ["I meant the 1994 film.", "River (1994 film)", "1994", "[1]"] {
            let mut copy = b.clone();
            let out = copy
                .execute(Command::Say { text: s.into() }, &Titles)
                .unwrap();
            assert_eq!(out.turn.unwrap().source, "research");
            let f = copy.notebook.latest().unwrap();
            assert_eq!(f.question, NEXT);
            assert_eq!(f.verdict, Verdict::Related);
            assert_eq!(f.citations.len(), 1);
            assert_eq!(f.citations[0].title, "River (1994 film)");
            assert!(f.public_topic.is_none());
            assert_eq!(copy.memory.working.last().unwrap().text, s);
            assert_eq!(copy.self_model.latest.as_ref().unwrap().question, NEXT);
            assert!(copy.notebook.gaps().iter().all(|g| g.question != Q));
            assert!(copy.notebook.take_grant(Q).is_some());
            copy.notebook.validate().unwrap();
        }
    }
    #[test]
    fn stale_replies_and_other_speakers_cannot_resolve_an_old_name() {
        let b = unresolved();
        for text in [
            "[0]",
            "[3]",
            "[1] or [2]",
            "film",
            "1994 or 2020",
            "I meant 1995",
            "River",
            "Who was born in 1994?",
        ] {
            assert_eq!(b.notebook.clarify(text, &b.memory, b.body.minute), None);
        }
        let mut old = b.clone();
        assert_eq!(b.clarification_titles().len(), 2);
        old.advance(31);
        assert!(old.clarification_titles().is_empty());
        assert_eq!(
            old.notebook.clarify("1994", &old.memory, old.body.minute),
            None
        );
        let mut other = b.clone();
        let mut s = Stimulus::parse("1994");
        s.speaker = "Harper".into();
        other.perceive(s, &Reflex).unwrap();
        assert_eq!(other.notebook.findings().len(), 1);
        assert_eq!(
            other
                .notebook
                .clarify("1994", &other.memory, other.body.minute),
            None
        );
        let mut c = b.clone();
        c.notebook.dismiss(Q);
        assert!(c.clarification_titles().is_empty());
        assert_eq!(c.notebook.clarify("1994", &c.memory, c.body.minute), None);
    }
    #[test]
    fn a_button_is_bound_to_a_specific_live_question() {
        let mut b = unresolved();
        let minute = b.notebook.latest().unwrap().minute;
        let checkpoint = serde_json::to_vec(&b).unwrap();
        b = serde_json::from_slice(&checkpoint).unwrap();
        b.notebook.validate().unwrap();
        assert!(b.clarification_titles().is_empty());
        b.notebook.attach_library(Some(INDEX.clone()));
        assert_eq!(
            b.clarification_titles(),
            ["River (1994 film)", "River (2020 film)"]
        );
        let choose = |minute| Command::Clarify {
            minute,
            question: Q.into(),
            title: "River (1994 film)".into(),
        };
        assert!(b.execute(choose(minute + 1), &Reflex).is_err());
        let mut live = Live::default();
        let (_, job) = live.step(&mut b, choose(minute), true).unwrap();
        let job = job.unwrap();
        assert!(job.research());
        let speech = job.speak(&Titles).unwrap();
        live.receive(&mut b, speech);
        assert_eq!(b.notebook.latest().unwrap().question, NEXT);
        assert!(b.clarification_titles().is_empty());
        assert!(b.execute(choose(minute), &Reflex).is_err());
        let restored: Brain = serde_json::from_slice(&serde_json::to_vec(&b).unwrap()).unwrap();
        restored.notebook.validate().unwrap();
        restored.self_model.validate().unwrap();
    }
}
