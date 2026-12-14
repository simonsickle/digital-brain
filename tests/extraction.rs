use brain::research::reader::Extractor;

#[test]
#[ignore = "run scripts/reader.sh first and test in release mode"]
fn a_repeat_rereads_accessible_evidence_and_notices_a_changed_answer() {
    use brain::{
        Brain, Command, ConfidenceLevel, Stimulus,
        confidence::Basis,
        research::{Origin, Verdict},
    };
    let model = equipped();
    let q = "Where was the telescope built?";
    let say = |s: &str| Command::Say { text: s.into() };
    let mut b = Brain::default();
    for (i, line) in include_str!("../scripts/revisit.jsonl").lines().enumerate() {
        let result = b
            .execute(serde_json::from_str(line).unwrap(), &model)
            .unwrap();
        if matches!(i, 1 | 2 | 4) {
            let t = result.turn.unwrap();
            assert_eq!(t.source, "research");
            let f = t.audit.unwrap().finding.unwrap();
            assert_eq!(f.verdict, Verdict::Supported);
            assert_eq!(
                f.citations[0].origin,
                if i == 4 {
                    Origin::Gist
                } else {
                    Origin::Observation
                }
            );
            assert_eq!(f.citations[0].answer.as_deref(), Some("Marseille"));
            assert_eq!(b.assessment().unwrap().basis, Basis::Observation);
        }
    }
    b.notebook.validate().unwrap();
    let mut forgotten = b.clone();
    forgotten
        .memory
        .long_term
        .retain(|t| !t.gist.contains("Marseille"));
    assert_ne!(
        forgotten
            .execute(say(q), &model)
            .unwrap()
            .turn
            .unwrap()
            .source,
        "research"
    );
    let mut rejected = b.clone();
    rejected
        .execute(Command::Grade { correct: false }, &model)
        .unwrap();
    assert_ne!(
        rejected
            .execute(say(q), &model)
            .unwrap()
            .turn
            .unwrap()
            .source,
        "research"
    );
    let mut other = b.clone();
    let t = other
        .execute(
            Command::Sense {
                stimulus: Stimulus {
                    speaker: "Mira".into(),
                    ..Stimulus::parse(q)
                },
            },
            &model,
        )
        .unwrap()
        .turn
        .unwrap();
    assert_ne!(t.source, "research");
    assert!(!t.reply.contains("Marseille"));
    let mut restored: Brain = serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
    let new = "The telescope was built in London in 1924.";
    restored.execute(say(new), &model).unwrap();
    let t = restored.execute(say(q), &model).unwrap().turn.unwrap();
    assert_eq!(t.source, "research");
    let f = t.audit.unwrap().finding.unwrap();
    assert_eq!(f.verdict, Verdict::Conflict);
    assert!(t.reply.contains("disagree"));
    assert_eq!(f.citations[1].quote, new);
    assert_eq!(f.citations[1].answer, None);
    assert!(f.citations[1].exact.unwrap() < 0.80);
    let j = restored.assessment().unwrap();
    assert_eq!(j.level, ConfidenceLevel::Conflicted);
    assert_eq!(j.score, None);
    assert_eq!(restored.notebook.gaps()[0].assessment, Some(j));
    restored.notebook.validate().unwrap();
}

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

#[test]
#[ignore = "run scripts/reader.sh first and test in release mode"]
fn a_named_lead_can_resolve_after_sleep_without_grading_the_initial_response() {
    use brain::{
        Aspect, Brain, Command, ConfidenceLevel as Level, confidence::Basis, cortex::Reflex,
        research::Verdict,
    };
    let model = equipped();
    let mut b = Brain::default();
    let commands: Vec<Command> = include_str!("../scripts/curious-reader.jsonl")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let q = "Where was the designer of the copper barometer born?";
    let follow = "Where was Maren Voss born?";
    for (i, cmd) in commands.into_iter().enumerate() {
        let out = b.execute(cmd, &model).unwrap();
        b.notebook.validate().unwrap();
        match i {
            1 => {
                let f = b.notebook.latest().unwrap();
                assert_eq!(f.verdict, Verdict::Related);
                assert_eq!(b.notebook.follow_up(q), Some(follow));
                assert_eq!(b.assessment().unwrap().level, Level::Partial);
                assert_eq!(b.assessment().unwrap().score, None);
                assert_eq!(f.chain.as_ref().unwrap().name_citation, Some(0));
                assert!(f.summary().contains(follow));
                let mut bad = f.clone();
                bad.verdict = Verdict::Supported;
                assert!(bad.validate().is_err());
            }
            2 => assert!(out.self_report.unwrap().description.contains(follow)),
            3 => {
                let t = out.turn.unwrap();
                assert_eq!(t.source, "curiosity");
                assert!(t.reply.contains(follow));
                assert_eq!(b.notebook.findings().len(), 1);
            }
            4 => {
                assert!(b.memory.compactions > 0);
                b = serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
            }
            5 => assert_eq!(b.notebook.ready(), 0),
            6 => {
                assert_eq!(b.notebook.ready(), 1);
                let mut forgotten = b.clone();
                forgotten.notebook.forget("Instrument catalogue").unwrap();
                assert_eq!(forgotten.notebook.ready(), 0);
                assert_eq!(forgotten.notebook.follow_up(q), None);
                assert!(
                    !forgotten
                        .self_report(Aspect::Curiosity, None)
                        .description
                        .contains("Maren Voss")
                );
                forgotten.notebook.validate().unwrap();
            }
            8 => {
                let t = out.turn.unwrap();
                assert_eq!(t.source, "research");
                let f = b.notebook.latest().unwrap();
                assert_eq!(f.verdict, Verdict::Supported);
                assert_eq!(f.question, q);
                assert_eq!(f.citations[0].answer.as_deref(), Some("Ghent"));
                assert_eq!(f.citations[1].answer.as_deref(), Some("Maren Voss"));
                assert_eq!(f.chain.as_ref().unwrap().name_citation, Some(1));
                assert!(f.citations[0].recheck.is_some());
                assert!(
                    f.summary().contains("Ghent [1]") && f.summary().contains("Maren Voss [2]")
                );
                assert!(f.public_topic.is_none() && b.notebook.gaps().is_empty());
                let estimate = b.assessment().unwrap();
                assert_eq!(estimate.basis, Basis::TwoPassages);
                assert!(!b.needs_check());
                assert!(
                    b.self_report(Aspect::Gaps, None)
                        .gaps
                        .iter()
                        .all(|v| !v.contains(q))
                );
                assert!(f.citations.iter().all(|c| estimate.score < c.exact));
                assert_eq!(
                    b.self_model
                        .latest
                        .as_ref()
                        .unwrap()
                        .assessment
                        .unwrap()
                        .level,
                    Level::Partial
                );
                assert_eq!(
                    b.monitor
                        .pending
                        .as_ref()
                        .unwrap()
                        .finding
                        .as_ref()
                        .unwrap()
                        .verdict,
                    Verdict::Related
                );
                let mut fake = f.clone();
                fake.chain.as_mut().unwrap().follow_up = Some("Where was Eva Voss born?".into());
                assert!(fake.validate().is_err());
                fake = f.clone();
                fake.chain.as_mut().unwrap().name_citation = Some(70);
                assert!(fake.validate().is_err());
            }
            _ => {}
        }
    }
    b.execute(Command::Grade { correct: true }, &Reflex)
        .unwrap();
    assert_eq!(
        b.self_model.recent[0].assessment.unwrap().level,
        Level::Partial
    );
}

#[test]
#[ignore = "run scripts/reader.sh first and test in release mode"]
fn the_reader_checks_both_relations_and_retains_disputes_at_either_step() {
    use brain::research::Verdict;
    let model = equipped();
    let q = "Where was the designer of the copper barometer born?";
    let first = "The copper barometer was designed by Maren Voss.";
    let bio = "Maren Voss was born in Ghent in 1954.";
    for (catalogue, person) in [
        ("The copper barometer was not designed by Maren Voss.", bio),
        (
            first,
            "Maren Voss is an engineer. Cora Voss was born in Ghent.",
        ),
        (first, "Maren Voss was not born in Ghent."),
        (first, "Maren Voss died in Ghent."),
        (first, "Cora Voss was born in Ghent."),
    ] {
        let mut b = brain::Brain::default();
        b.notebook.read("Catalogue", catalogue).unwrap();
        b.notebook.read("Biography", person).unwrap();
        let f = research(&mut b, &model, q);
        assert_ne!(f.verdict, Verdict::Supported, "{catalogue} {person}");
    }
    for (other, step) in [
        ("The copper barometer was designed by Cora Hann.", 1),
        ("Maren Voss was born in London in 1954.", 2),
    ] {
        let mut b = brain::Brain::default();
        b.notebook.read("Catalogue", first).unwrap();
        b.notebook.read("Biography", bio).unwrap();
        b.notebook.read("Other", other).unwrap();
        let f = research(&mut b, &model, q);
        assert_eq!(f.verdict, Verdict::Conflict);
        assert_eq!(f.chain.as_ref().unwrap().follow_up.is_some(), step == 2);
        assert_eq!(f.citations.len(), step + 1);
        assert_eq!(
            b.assessment().unwrap().level,
            brain::ConfidenceLevel::Conflicted
        );
    }
}

#[test]
#[ignore = "run scripts/reader.sh first and test in release mode"]
fn a_tentative_guess_leads_to_a_supported_recollection_after_compaction() {
    use brain::{
        Brain, Command, Evidence,
        confidence::Basis,
        cortex::{Context, Cortex, Proposal, Reflex},
        research::{Origin, Verdict},
    };
    struct Guess;
    impl Cortex for Guess {
        fn name(&self) -> &str {
            "guess"
        }
        fn propose(&self, c: &Context) -> anyhow::Result<Proposal> {
            Ok(Proposal {
                action: c.preferred,
                reply: "I think it was Rome.".into(),
            })
        }
    }
    let say = |s: &str| Command::Say { text: s.into() };
    let mut b = Brain::default();
    let fact = "The telescope was built in Marseille in 1924.";
    let question = "Where was the telescope built?";
    // Reverse the order. After a request for evidence, an ordinary
    // statement cues a separate check and stays the foreground turn.
    let model = equipped();
    let mut prompted = Brain::default();
    prompted.execute(say(question), &Guess).unwrap();
    assert_eq!(prompted.think(&model).unwrap().source, "curiosity");
    prompted.execute(say(fact), &Reflex).unwrap();
    assert_eq!(prompted.notebook.ready(), 1);
    prompted.advance(1500);
    let answer = prompted.think(&model).unwrap();
    assert_eq!(answer.source, "research");
    let f = prompted.notebook.latest().unwrap();
    assert_eq!(f.verdict, Verdict::Supported);
    assert_eq!(f.citations[0].answer.as_deref(), Some("Marseille"));
    assert_eq!(f.citations[0].origin, Origin::Gist);
    assert!(prompted.notebook.gaps().is_empty());
    assert_eq!(prompted.self_model.latest.as_ref().unwrap().question, fact);
    assert!(prompted.self_model.recent.is_empty());

    b.execute(say(fact), &Reflex).unwrap();
    b.execute(say(question), &Guess).unwrap();
    let initial = b.assessment().unwrap();
    assert_eq!(initial.score, Some(0.5));
    b.advance(1500);
    let mut b: Brain = serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
    let turn = b.think(&model).unwrap();
    assert_eq!(turn.source, "research");
    let f = b.notebook.latest().unwrap();
    assert_eq!(f.verdict, Verdict::Supported);
    assert_eq!(f.citations[0].origin, Origin::Gist);
    assert_eq!(f.citations[0].answer.as_deref(), Some("Marseille"));
    assert!(!turn.reply.contains("Rome"));
    let new = b.assessment().unwrap();
    assert_eq!(new.basis, Basis::Observation);
    // The independent reference margin is 13.336472 for this passage.
    // Pass it through the frozen span calibration, not answerability.
    let p = 1. / (1. + (1.2266359042005122_f64 - 0.19744601980010365 * 13.336472).exp());
    assert!((new.score.unwrap() - p).abs() < 0.0001);
    assert!((new.curiosity - 4. * p * (1. - p)).abs() < 0.0001);
    assert!(new.curiosity < initial.curiosity);
    assert!(b.notebook.gaps().is_empty());
    assert_eq!(
        b.monitor.pending.as_ref().unwrap().evidence,
        Evidence::Unchecked
    );
    b.execute(Command::Grade { correct: false }, &Reflex)
        .unwrap();
    assert!(!b.needs_check());
    assert!(b.notebook.gaps().is_empty());
    assert_eq!(b.self_model.recent[0].assessment, Some(initial));
    let report = b.self_report(brain::Aspect::Confidence, None);
    assert_eq!(report.assessment, Some(new));
    assert_eq!(report.attempt.unwrap().graded, Some(false));
    assert!(report.description.contains("original response wrong"));
    assert!(report.description.contains("original confidence was 50%"));
    assert!(report.description.contains("later source check"));
    assert!(!report.description.contains("revisit"));
    assert!(!report.description.contains("can grade"));
    assert_eq!(
        b.self_model.calibration.summary(None).total.brier(),
        Some(0.25)
    );
}
