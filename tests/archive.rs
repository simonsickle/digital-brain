use brain::research::{
    library::{
        Article, FEATURES, Passage,
        answers::{Reading, THRESHOLD, estimates},
    },
    reader::Span,
};

fn reading(name: &str, answer: &str, margin: f32, score: f64) -> Reading {
    let lead = "In the county archive, the place of birth was listed as ";
    let text = format!("{lead}{answer}.");
    let article = Article {
        title: name.into(),
        id: format!("<dbpedia:{name}>"),
        text,
    };
    let span = Some(Span {
        start: lead.len(),
        end: lead.len() + answer.len(),
        windows: 1,
        margin,
        truncated: false,
    });
    Reading {
        span,
        passage: Passage {
            article,
            name_rank: 1,
            word_rank: 0,
            score,
            coverage: 0.6,
            features: [0.; FEATURES],
        },
    }
}

#[test]
fn a_partial_window_nonfinite_margin_or_split_character_is_never_an_answer() {
    let mut a = reading("First", "Évreux", 8., 0.85);
    assert_eq!(a.candidate(), Some("Évreux"));
    a.span.as_mut().unwrap().start += 1;
    assert!(a.candidate().is_none());
    let mut b = reading("Second", "City", 18., 0.98);
    b.span.as_mut().unwrap().truncated = true;
    let c = reading("Third", "Sydney", f32::NAN, 0.99);
    assert!(estimates("Where was Neil born?", &[a, b, c]).is_empty());
    for answer in ["", "!", "    ", &"a".repeat(201)] {
        assert!(reading("Invalid", answer, 20., 0.8).candidate().is_none());
    }
}

#[test]
fn agreement_changes_the_estimate_but_a_namesake_needs_a_clarification() {
    let question = "Where was River Lane born?";
    let case = |answer| {
        estimates(
            question,
            &[
                reading("River Lane (painter)", "Leeds", 14., 0.9),
                reading("River Lane (singer)", answer, 13., 0.8),
            ],
        )
    };
    let agreed = case("LEEDS.");
    let other = case("Vienna");
    assert!(agreed.iter().all(|s| s.namesake.is_none()));
    assert!(agreed[0].score > other[0].score);
    assert_eq!(other.len(), 2);
    assert!(other.iter().all(|s| s.namesake == Some(1 - s.index)));
    let mut a = reading("A", "Leeds", 16., 0.97);
    a.span = None;
    let b = reading("B", "Leeds", 12., 0.85);
    let mut c = reading("C", "Oslo", 9., 0.63);
    c.passage.name_rank = 0;
    let estimates = estimates(question, &[a, b, c]);
    assert!(estimates.iter().all(|s| s.index != 0
        && s.namesake.is_none()
        && (0.0..=1.0).contains(&s.score)
        && s.features.iter().all(|v| v.is_finite())));
    assert_eq!(estimates.len(), 2);
}

#[test]
#[ignore = "requires scripts/library.sh and scripts/reader.sh"]
fn the_installed_archive_can_answer_seek_clarification_and_reread_without_a_chat_model() {
    use brain::{
        Brain, Command, ConfidenceLevel,
        confidence::Basis,
        cortex::Reflex,
        research::{Equipped, Origin, Provider, Verdict, library::Library, reader::Extractor},
    };
    use std::{path::Path, sync::Arc};
    let library = Arc::new(Library::open(Path::new(".local/references/dbpedia.idx")).unwrap());
    let model = Equipped {
        inner: Box::new(Reflex),
        reader: Some(Extractor::load(Path::new(".local/reader")).unwrap()),
        web: None,
    };
    let mut b = Brain::default();
    b.notebook.attach_library(Some(library));
    let ask = |q: &str| Command::Research {
        question: q.into(),
        public_topic: None,
        provider: Provider::Wikipedia,
    };
    let where_born = "In what city was Matt Hamilton born?";
    let result = b.execute(ask(where_born), &model).unwrap().turn.unwrap();
    assert_eq!(result.source, "research");
    let f = b.notebook.latest().unwrap();
    assert_eq!(f.verdict, Verdict::Ambiguous);
    assert!(f.summary().contains("Did you mean"));
    assert!(
        f.citations
            .iter()
            .all(|s| s.origin == Origin::Dbpedia && s.answer.is_none())
    );
    assert_eq!(f.citations.len(), 2);
    assert_eq!(b.assessment().unwrap().basis, Basis::Ambiguity);
    assert!(b.assessment().unwrap().score.is_none());
    b.notebook.validate().unwrap();
    let mut racing = b.clone();
    racing
        .execute(
            Command::Say {
                text: "the racing driver".into(),
            },
            &model,
        )
        .unwrap();
    let f = racing.notebook.latest().unwrap();
    assert_eq!(
        f.question,
        "In what city was Matt Hamilton (racing driver) born?"
    );
    assert_eq!(f.citations[0].title, "Matt Hamilton (racing driver)");
    assert_eq!(f.citations[0].answer.as_deref(), Some("Hemel Hempstead"));
    assert_eq!(
        racing.memory.working.last().unwrap().text,
        "the racing driver"
    );
    racing.notebook.validate().unwrap();

    let mut films = Brain::default();
    films.notebook.attach_library(b.notebook.library().cloned());
    let question = "Who was the director of The Getaway?";
    films.execute(ask(question), &model).unwrap();
    let minute = films.notebook.latest().unwrap().minute;
    assert_eq!(
        films.clarification_titles(),
        [
            "The Getaway (1941 film)",
            "The Getaway (1972 film)",
            "The Getaway (1994 film)"
        ]
    );
    assert!(films.assessment().unwrap().score.is_none());
    for (year, director) in [(1972, "Sam Peckinpah"), (1994, "Roger Donaldson")] {
        let mut copy = films.clone();
        let title = format!("The Getaway ({year} film)");
        let command = if year == 1994 {
            Command::Clarify {
                minute,
                question: question.into(),
                title: title.clone(),
            }
        } else {
            Command::Say {
                text: format!("{year}"),
            }
        };
        let follow = copy.execute(command, &model).unwrap().turn.unwrap();
        assert_eq!(follow.source, "research");
        let found = copy.notebook.latest().unwrap();
        assert_eq!(found.question, format!("Who was the director of {title}?"));
        assert_eq!(found.citations[0].title, title);
        assert_eq!(found.citations[0].answer.as_deref(), Some(director));
        assert!(copy.assessment().unwrap().score.unwrap() >= THRESHOLD);
        assert!(copy.clarification_titles().is_empty());
        assert!(copy.notebook.gaps().iter().all(|g| g.question != question));
        copy.notebook.validate().unwrap();
    }
    let river = "In what country is Carson River?";
    let mut rivers = Brain::default();
    rivers
        .notebook
        .attach_library(b.notebook.library().cloned());
    let turn = rivers.execute(ask(river), &model).unwrap().turn.unwrap();
    assert!(turn.reply.contains("I meant Western Australia."));
    let titles = ["Carson River", "Carson River (Western Australia)"];
    assert_eq!(rivers.clarification_titles(), titles);
    let original = rivers.notebook.latest().unwrap();
    for (i, text) in ["[1]", "I meant Western Australia.", "Carson River", "[2]"]
        .iter()
        .enumerate()
    {
        let mut copy = rivers.clone();
        let reader = if i < 2 {
            &model as &dyn brain::cortex::Cortex
        } else {
            &Reflex
        };
        let result = copy
            .execute(
                Command::Say {
                    text: (*text).into(),
                },
                reader,
            )
            .unwrap()
            .turn
            .unwrap();
        assert_eq!(result.source, "research");
        let f = copy.notebook.latest().unwrap();
        assert_ne!(f.verdict, Verdict::Ambiguous);
        assert_eq!(f.citations[0].title, titles[i % 2]);
        assert!(copy.clarification_titles().is_empty());
        if i == 0 && f.verdict != Verdict::Mismatch {
            assert_eq!(f.citations[0].exact, original.citations[0].exact);
        }
        if i >= 2 {
            assert_eq!(f.verdict, Verdict::Related);
            assert!(f.citations[0].answer.is_none());
        }
        copy.notebook.validate().unwrap();
    }
    let q = "What is the capital of Connecticut?";
    for command in [ask(q), Command::Say { text: q.into() }] {
        let result = b.execute(command, &model).unwrap().turn.unwrap();
        let audit = result.audit.unwrap();
        assert_eq!(audit.calls, 0);
        let f = audit.finding.unwrap();
        assert_eq!(f.verdict, Verdict::Supported);
        let c = &f.citations[0];
        assert_eq!(c.answer.as_deref(), Some("Hartford"));
        assert!(c.quote.contains("Hartford"));
        assert_eq!(c.origin, Origin::Dbpedia);
        let confidence = b.assessment().unwrap();
        assert_eq!(confidence.basis, Basis::Archive);
        assert_eq!(confidence.score, c.exact);
        assert!(confidence.score.unwrap() >= THRESHOLD);
        assert!(matches!(
            confidence.level,
            ConfidenceLevel::Likely | ConfidenceLevel::Strong
        ));
        b.notebook.validate().unwrap();
    }
    for (question, state) in [
        ("In what country is Port of Beaumont?", "Texas"),
        ("In what country is Philadelphia?", "Pennsylvania"),
    ] {
        let mut places = Brain::default();
        places
            .notebook
            .attach_library(b.notebook.library().cloned());
        let turn = places.execute(ask(question), &model).unwrap().turn.unwrap();
        assert_eq!(turn.source, "research");
        let found = places.notebook.latest().unwrap();
        assert_eq!(found.verdict, Verdict::Mismatch, "{found:#?}");
        assert_eq!(found.citations[1].title, state);
        assert!(
            found
                .citations
                .iter()
                .all(|s| s.answer.is_none() && s.quote.contains(state))
        );
        assert!(turn.reply.contains("state") && turn.reply.contains("country"));
        assert_eq!(places.assessment().unwrap().basis, Basis::Mismatch);
        assert!(places.assessment().unwrap().score.is_none());
        assert!(
            places
                .notebook
                .gaps()
                .iter()
                .any(|g| g.question == question)
        );
        places.notebook.validate().unwrap();
        let mut forged = found.clone();
        forged.citations[1].quote = format!("{state} is a country.");
        assert!(forged.validate().is_err());
    }
    for model in [&model as &dyn brain::cortex::Cortex, &Reflex] {
        let mut france = Brain::default();
        france
            .notebook
            .attach_library(b.notebook.library().cloned());
        france
            .execute(ask("What is the capital of France?"), model)
            .unwrap();
        let f = france.notebook.latest().unwrap();
        assert_eq!(f.verdict, Verdict::Supported);
        assert_eq!(f.citations[0].answer.as_deref(), Some("Paris"));
        assert!(
            f.citations[0]
                .quote
                .contains("capital and most-populous city of France")
        );
        assert_eq!(france.assessment().unwrap().basis, Basis::Statement);
        france.notebook.validate().unwrap();
    }
}
