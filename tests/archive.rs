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
}
