use brain::{
    Brain, Command, Evidence, Stage, Stimulus, Turn,
    cortex::Reflex,
    live::Live,
    proof::{Verdict, parse_claim},
    semantics::{Reader, Strategy, Vocabulary},
};

fn read(brain: &mut Brain, s: &str) -> Turn {
    let (result, worker) = Live::default()
        .step(brain, Command::Say { text: s.into() }, true)
        .unwrap();
    assert!(worker.is_none());
    result.turn.unwrap()
}
const EX: &str = "Notes: @Iris is #rested. #alert talek #rested. Query: Is Iris alert?";
fn teach() -> Command {
    Command::TeachRule {
        sentence: "#warm talek #sunny".into(),
        consequence: "warm".into(),
    }
}

#[test]
fn opposite_phrasings_and_a_middle_conclusion() {
    let mut r = Reader::default();
    r.vocabulary = Vocabulary::new(
        &["Dee".into()],
        &["blue".into(), "fresh".into(), "quick".into()],
    )
    .unwrap();
    for (line, goal) in [
        (
            "If someone is quick and fresh then the person is blue.",
            "blue",
        ),
        (
            "People are always blue if they are quick and fresh.",
            "blue",
        ),
        ("blue follows from quick", "blue"),
        ("blue leads to quick", "quick"),
        ("A quick person is blue whenever they are fresh.", "blue"),
        ("blue results from quick", "blue"),
        ("blue is implied by quick", "blue"),
        ("blue implies quick", "quick"),
    ] {
        let result = r.read(&[line.into()], Strategy::Learned).unwrap();
        assert_eq!(
            result.directions[0].conclusion, goal,
            "{line} {:?}",
            result.directions
        );
    }
}
#[test]
fn an_explicit_correction_transfers_without_changing_the_existing_problem() {
    let mut b = Brain::default();
    let t = read(&mut b, EX);
    assert_eq!(t.audit.unwrap().evidence, Evidence::Insufficient);
    assert_eq!(b.investigation.as_ref().unwrap().verdict, Verdict::Unknown);
    let original = b.reader.clone();
    b.execute(Command::Grade { correct: false }, &Reflex)
        .unwrap();
    assert_eq!(b.reader, original);
    b.execute(teach(), &Reflex).unwrap();
    assert_eq!(b.reader.corrections, 1);
    let saved = serde_json::to_vec(&b).unwrap();
    let mut b: Brain = serde_json::from_slice(&saved).unwrap();
    b.reader.validate().unwrap();
    assert!(b.reader.vocabulary.names.is_empty());
    assert_eq!(
        read(&mut b, "Check claim: Is Iris alert?")
            .audit
            .unwrap()
            .evidence,
        Evidence::Insufficient
    );
    let t = read(&mut b, EX);
    assert!(t.reply.to_lowercase().contains("my reading"));
    let a = t.audit.unwrap();
    assert_eq!(a.evidence, Evidence::Translated);
    assert!(a.checks.iter().any(|s| s.contains("rested → alert")));
    assert_eq!(
        b.investigation.as_ref().unwrap().verdict,
        Verdict::Supported
    );
    assert_eq!(
        read(&mut b, "Check claim: Is Iris not alert?")
            .audit
            .unwrap()
            .evidence,
        Evidence::Translated
    );
    assert_eq!(
        read(&mut b, "Add premise: Iris is not alert.")
            .audit
            .unwrap()
            .evidence,
        Evidence::Insufficient
    );
    assert_eq!(b.investigation.as_ref().unwrap().verdict, Verdict::Both);
    assert_eq!(
        read(&mut b, "Rules: Jae is ready. Is Jae ready?")
            .audit
            .unwrap()
            .evidence,
        Evidence::Exact
    );
    assert!(b.investigation.as_ref().unwrap().interpretation.is_none());
}
#[test]
fn private_review_retains_uncertainty_about_language() {
    let mut b = Brain::default();
    let t = read(
        &mut b,
        "Notes: @Vera is #calm. People are #alert if they are both #rested and #calm. Is Vera alert?",
    );
    assert_eq!(t.audit.unwrap().evidence, Evidence::Insufficient);
    let t = b.think(&Reflex).unwrap();
    assert!(t.reply.contains("vera is rested"), "{}", t.reply);
    assert_eq!(t.audit.unwrap().route, "notes");
    assert_eq!(b.investigation.as_ref().unwrap().theory.facts.len(), 1);
    let t = read(&mut b, "Add premise: Vera is rested.");
    assert_eq!(t.audit.unwrap().evidence, Evidence::Translated);
}
#[test]
fn unsupported_language_and_invalid_corrections_do_not_become_evidence() {
    let mut b = Brain::default();
    read(&mut b, EX);
    let old = b.investigation.as_ref().unwrap().theory.clone();
    for bad in [
        "#sunny or #warm",
        "not #warm but #sunny",
        "neither #warm nor #sunny",
        "a #warm person if #sunny",
        "not only #warm but never #sunny",
        "never #warm or #sunny",
        "a person who can't be #warm and #sunny",
        "with @Gus who is #sunny and #warm",
        "a #not person who is #warm and #sunny",
    ] {
        let t = read(&mut b, &format!("Notes: @Lee is {bad}. Is Lee warm?"));
        assert_eq!(t.audit.unwrap().route, "rule_input", "{bad}");
        assert_eq!(b.investigation.as_ref().unwrap().theory, old);
    }
    for cmd in [
        Command::TeachRule {
            sentence: "#warm if #sunny".into(),
            consequence: "wet".into(),
        },
        Command::Vocabulary {
            names: vec!["Kai".into()],
            properties: vec!["kai".into(), "safe".into()],
        },
    ] {
        assert!(b.execute(cmd, &Reflex).is_err());
    }
    assert_eq!(b.reader, Reader::default());
    b.body.stage = Stage::Nrem;
    assert!(b.execute(teach(), &Reflex).is_err());
}
#[test]
fn tags_are_local_and_salient_alarms_bypass_the_reader() {
    let mut b = Brain::default();
    b.execute(
        Command::Vocabulary {
            names: vec!["Ira".into()],
            properties: vec!["present".into(), "ready".into()],
        },
        &Reflex,
    )
    .unwrap();
    let v = b.reader.vocabulary.clone();
    let demo = "Notes: @Adi seems #ready. #present people are always #ready. Is Adi ready?";
    let mut copy = b.clone();
    copy.perceive(
        Stimulus {
            pain: 0.97,
            text: demo.into(),
            ..Stimulus::default()
        },
        &Reflex,
    )
    .unwrap();
    assert!(copy.investigation.is_none());
    read(&mut b, demo);
    assert_eq!(b.reader.vocabulary, v);
    let r = b
        .reader
        .interpret("Ira is present. A present person is ready.")
        .unwrap();
    let q = parse_claim("Is Ira ready?").unwrap();
    let p = r.theory.solve(&q, false).unwrap();
    p.supporting.unwrap().verify(&r.theory, &q, None).unwrap();
}

#[test]
fn a_convention_can_be_revised_but_an_inseparable_reading_is_atomic() {
    let mut r = Reader::default();
    let p = "@Lea is #bright. #warm telum #bright.";
    for target in ["warm", "bright", "warm"] {
        r.teach("#warm telum #bright", target).unwrap();
        let v = r.interpret(p).unwrap();
        assert_eq!(v.directions[0].conclusion, target);
    }
    let saved = r.clone();
    assert!(r.teach("#warm and #bright", "warm").is_err());
    assert!(
        r.teach("#warm if #bright. #alert if #calm.", "warm")
            .is_err()
    );
    assert_eq!(r, saved);
    assert_eq!(
        r.interpret("@Lea is #warm. #warm implies #bright.")
            .unwrap()
            .directions[0]
            .conclusion,
        "bright"
    );
}
