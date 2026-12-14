use brain::research::reader::Extractor;

#[test]
#[ignore = "run scripts/reader.sh first and test in release mode"]
fn spans_and_no_answer_match_independent_forward_pass() {
    let model = Extractor::load(std::path::Path::new(".local/reader")).unwrap();
    let p = "The telescope was built in Marseille in 1924.";
    for (q, passage, expected, margin) in [
        ("Where was the telescope built?", p, "Marseille", 13.336472),
        ("Who built the telescope?", p, "Marseille", -0.97405624),
        (
            "What does melatonin do?",
            "Melatonin is a hormone produced by the pineal gland. It regulates the sleep-wake cycle in humans.",
            "regulates the sleep-wake cycle",
            14.040269,
        ),
        ("When did he leave the army?", p, "1924", -14.544467),
        (
            "Which city hosted the summit?",
            "More than 200 visitors came to the annual summit, held in São Paulo in early autumn.",
            "São Paulo",
            16.831104,
        ),
    ] {
        let s = model.read(q, passage).unwrap();
        assert_eq!(&passage[s.start..s.end], expected);
        assert!((s.margin - margin).abs() < 0.002, "{q} {s:?}");
        assert!(!s.truncated);
    }
    assert!(model.read("   ", p).is_none());
    assert!(model.read("Where?", "").is_none());
    assert!(model.read("When?", &"word ".repeat(14000)).is_none());
    let s = model
        .read(
            "Where was the telescope built?",
            &format!("{} {p}", "A mysterious device. ".repeat(102)),
        )
        .unwrap();
    assert_eq!(s.windows, 2);
    assert!(!s.truncated);
    assert!(s.margin > 0.);
}

fn equipped() -> brain::research::Equipped {
    brain::research::Equipped {
        inner: Box::new(brain::cortex::Reflex),
        reader: Some(Extractor::load(std::path::Path::new(".local/reader")).unwrap()),
        web: None,
    }
}

fn research(
    b: &mut brain::Brain,
    model: &brain::research::Equipped,
    q: &str,
) -> brain::research::Finding {
    let cmd = brain::Command::Research {
        question: q.into(),
        public_topic: None,
        provider: brain::research::Provider::Wikipedia,
    };
    let turn = b.execute(cmd, model).unwrap().turn.unwrap();
    assert_eq!(turn.source, "research");
    *turn.audit.unwrap().finding.unwrap()
}

#[test]
#[ignore = "run scripts/reader.sh first and test in release mode"]
fn a_rewording_may_confirm_the_same_span_but_never_promote_a_negation() {
    use brain::research::Verdict;
    let model = equipped();
    let q = "Where was Maren Voss born?";
    let mut b = brain::Brain::default();
    let line = "Maren Voss was born in Ghent in 1954.";
    b.notebook.read("Maren Voss (engineer)", line).unwrap();
    let report = research(&mut b, &model, q);
    assert_eq!(report.verdict, Verdict::Supported);
    let c = &report.citations[0];
    assert_eq!(c.answer.as_deref(), Some("Ghent"));
    let again = c.recheck.as_ref().unwrap();
    assert_eq!(again.question, "What is the birthplace of Maren Voss?");
    assert!((0.55..0.80).contains(&again.initial_estimate));
    assert!(c.exact.unwrap() >= 0.80);
    let r = model.reader.as_ref().unwrap();
    let first = r.read(q, line).unwrap();
    let second = r.read(&again.question, line).unwrap();
    assert_eq!((first.start, first.end), (second.start, second.end));
    let mut forged = report.clone();
    forged.citations[0].recheck.as_mut().unwrap().question = "Who was her tutor?".into();
    assert!(forged.validate().is_err());
    for bad in [
        "Maren Voss was not born in Ghent.",
        "Maren Voss is an engineer. Aaron Voss was born in Ghent.",
        "Maren Voss died in Ghent in 1954.",
        "Maren Voss moved to Ghent in 1954.",
    ] {
        b.notebook.read("Maren Voss (engineer)", bad).unwrap();
        let f = research(&mut b, &model, q);
        assert_ne!(f.verdict, Verdict::Supported, "{bad}");
        assert!(f.citations.iter().all(|c| c.answer.is_none()));
    }
}
