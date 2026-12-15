use brain::{
    Brain, Command,
    cortex::Reflex,
    research::{Equipped, Finding, Provider, Verdict, reader::Extractor},
};
const Q: &str = "Who designed the copper barometer?";

fn read(model: &Equipped, facts: &[&str]) -> Finding {
    let mut b = Brain::default();
    for (i, line) in facts.iter().enumerate() {
        b.notebook.read(&format!("Source {i}"), line).unwrap();
    }
    b.execute(
        Command::Research {
            question: Q.into(),
            provider: Provider::Wikipedia,
            public_topic: None,
        },
        model,
    )
    .unwrap();
    b.notebook.validate().unwrap();
    b.notebook.latest().unwrap().clone()
}

#[test]
#[ignore = "requires the pinned MiniLM reader"]
fn a_rephrased_role_must_match_the_same_bytes_in_a_complete_statement() {
    let model = Equipped {
        inner: Box::new(Reflex),
        reader: Some(Extractor::load(std::path::Path::new(".local/reader")).unwrap()),
        web: None,
    };
    let text = "Lena Wren designed the copper barometer in 1892.";
    let f = read(&model, &[text]);
    assert_eq!(f.verdict, Verdict::Supported);
    let c = &f.citations[0];
    assert_eq!(c.answer.as_deref(), Some("Lena Wren"));
    assert_eq!(c.quote, text);
    let check = c.recheck.as_ref().unwrap();
    assert_eq!(
        check.question,
        "Who was the designer of the copper barometer?"
    );
    assert!((0.50..0.55).contains(&check.initial_estimate));
    assert!(c.exact.unwrap() >= 0.8);
    let mut forged = f.clone();
    forged.citations[0]
        .recheck
        .as_mut()
        .unwrap()
        .initial_estimate = 0.49;
    assert!(forged.validate().is_err());
    let mut forged = f.clone();
    forged.citations[0].quote = "Lena Wren allegedly designed the copper barometer.".into();
    assert!(forged.validate().is_err());
    for bad in [
        "Lena Wren designed the copper barometer replica.",
        "The copper barometer was not designed by Lena Wren.",
        "Lena Wren allegedly designed the copper barometer.",
    ] {
        assert_ne!(read(&model, &[bad]).verdict, Verdict::Supported);
    }
    assert_eq!(
        read(&model, &[text, "Maren Voss designed the copper barometer."]).verdict,
        Verdict::Conflict
    );
}

#[test]
#[ignore = "requires the pinned MiniLM reader"]
fn a_date_in_a_clue_can_trigger_a_second_read_but_never_a_grade() {
    let model = Equipped {
        inner: Box::new(Reflex),
        reader: Some(Extractor::load(std::path::Path::new(".local/reader")).unwrap()),
        web: None,
    };
    let mut b = Brain::default();
    let say = |text: &str| Command::Say { text: text.into() };
    b.execute(
        say("The copper barometer stood beside the library window."),
        &model,
    )
    .unwrap();
    b.execute(say(Q), &model).unwrap();
    assert!(b.familiarity().is_some());
    b.think(&model).unwrap();
    assert_eq!(b.think(&model).unwrap().audit.unwrap().route, "clue");
    b.execute(
        say("Lena Wren designed the copper barometer in 1892."),
        &model,
    )
    .unwrap();
    b.think(&model).unwrap();
    let f = b.notebook.latest().unwrap();
    assert_eq!(f.verdict, Verdict::Supported);
    assert_eq!(f.citations[0].answer.as_deref(), Some("Lena Wren"));
    assert!(f.citations[0].recheck.is_some());
    assert!(b.notebook.gaps().is_empty());
    b.notebook.validate().unwrap();
    assert_eq!(b.self_model.calibration.summary(None).total.graded, 0);
}
