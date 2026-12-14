use brain::{
    Action, Aspect, Brain, Command, Evidence, Stage, Stimulus,
    cortex::{Context, Reflex},
    live::Live,
    reason::{Effort, Router},
    repl::{Link, Signal},
    self_model::Domain,
};

fn say(text: &str) -> Command {
    Command::Say {
        text: text.to_string(),
    }
}
fn grade(b: &mut Brain, correct: bool) {
    b.execute(Command::Grade { correct }, &Reflex).unwrap();
}
fn state(b: &Brain) -> String {
    serde_json::to_string(b).unwrap()
}

#[test]
fn forecasts_are_before_the_label_and_preference_is_not_a_label() {
    let mut b = Brain::default();
    let text = "Why does a comet have a tail?";
    let before = state(&b);
    let p = b
        .execute(
            Command::Know {
                question: text.into(),
            },
            &Reflex,
        )
        .unwrap()
        .self_report
        .unwrap()
        .skill
        .unwrap();
    assert_eq!(before, state(&b));
    assert_eq!(p.examples, 0);
    b.execute(say(text), &Reflex).unwrap();
    b.execute(Command::Feedback { reward: 1. }, &Reflex)
        .unwrap();
    assert!(b.self_model.initial.is_empty());
    grade(&mut b, false);
    assert!(
        b.execute(Command::Grade { correct: true }, &Reflex)
            .is_err()
    );
    let p = b.self_model.forecast(text, false);
    assert_eq!((p.examples, p.correct, p.brier), (1, 0, Some(0.25)));
    let s = &b.self_model.recent[0];
    assert_eq!(s.forecast.probability, 0.5);
    assert!(s.post_answer.is_none());
    b.execute(say("Why do comets shine?"), &Reflex).unwrap();
    let a = b.self_model.latest.as_ref().unwrap();
    assert_eq!(a.forecast.probability, 1. / 3.);
    assert_eq!(a.post_answer, Some(1. / 3.));
    grade(&mut b, true);
    assert_eq!(b.self_model.recent[0].graded, Some(false));
    assert_eq!(b.self_model.recent[1].graded, Some(true));
    assert_eq!(b.self_model.forecast("2+2", false).examples, 0);
}

#[test]
fn bad_record_increases_effort_for_matching_domain_only() {
    let mut b = Brain::default();
    for line in ["Who invented glass?", "Who invented paper?"] {
        b.execute(say(line), &Reflex).unwrap();
        grade(&mut b, false);
    }
    // Isolate domain learning from the other, global error signals.
    let with_skill = Brain {
        self_model: b.self_model,
        ..Brain::default()
    };
    let control = Brain::default();
    let effort = |b: &Brain, s: &str| Effort::allocate(b, &Stimulus::parse(s), Action::Respond);
    assert!(
        effort(&with_skill, "Where is Lima?").passes > effort(&control, "Where is Lima?").passes
    );
    assert_eq!(
        effort(&with_skill, "What is 8 + 7?"),
        effort(&control, "What is 8 + 7?")
    );
    assert_eq!(
        effort(&with_skill, "Quick answer, where is Lima?").passes,
        1
    );
    let s = Stimulus::parse("Where is Lima?");
    let c = Context::new(
        &with_skill,
        &s,
        Action::Respond,
        vec![Action::Respond],
        3,
        0.1,
    );
    assert_eq!(c.signals["prior_skill"]["graded"], 2);
    assert!(!serde_json::to_string(&c).unwrap().contains("invented"));
}

#[test]
fn report_preserves_clock_grade_and_epistemic_boundaries() {
    let mut b = Brain::default();
    b.execute(say("What is the capital of Italy?"), &Reflex)
        .unwrap();
    let before = state(&b);
    for prompt in [
        "What do you know about yourself?",
        "How confident are you?",
        "Why did you do that?",
        "What have you learned?",
        "What are you unsure about?",
        "What do you want?",
    ] {
        assert!(say(prompt).read_only());
        assert!(
            b.execute(say(prompt), &Reflex)
                .unwrap()
                .self_report
                .unwrap()
                .available
        );
        assert_eq!(before, state(&b));
    }
    grade(&mut b, false);
    let gaps = b.self_report(Aspect::Gaps, None);
    assert!(gaps.description.contains("capital of Italy"));
    for stage in [Stage::Nrem, Stage::Rem, Stage::Awake] {
        b.body.stage = stage;
        b.wiring.access.report = stage != Stage::Awake;
        let r = b.self_report(Aspect::Overview, None);
        assert!(!r.available && r.attempt.is_none() && r.choice.is_none() && r.gaps.is_empty());
        assert!(!serde_json::to_string(&r).unwrap().contains("Italy"));
    }
}

#[test]
fn counterfactual_refers_to_the_recorded_decision() {
    let mut b = Brain::default();
    let baseline = b.clone().think(&Reflex).unwrap().action;
    b.circuit
        .link(Link {
            from: Signal::Internal,
            to: Action::Reflect,
            weight: 0.9,
            plastic: false,
        })
        .unwrap();
    b.think(&Reflex);
    b.circuit.unlink(Signal::Internal, Action::Reflect).unwrap();
    let c = b.self_report(Aspect::Choice, None).choice.unwrap();
    assert_eq!(c.without_links, baseline);
    assert_eq!((c.selected, c.link_bias), (Action::Reflect, 0.9));
    b.body.thirst = 0.99;
    b.think(&Reflex);
    let c = b.self_report(Aspect::Choice, None).choice.unwrap();
    assert_eq!(c.gate, "thirst");
    assert!(c.score.is_none() && c.alternative.is_none());
}

#[test]
fn corrections_do_not_rewrite_first_attempts_or_claim_delayed_credit() {
    let mut live = Live::default();
    let mut b = Brain::default();
    let (_, a) = live
        .step(&mut b, say("What is the tallest tree?"), true)
        .unwrap();
    let (_, job) = live.step(&mut b, say("Write a poem"), true).unwrap();
    assert!(!live.receive(&mut b, a.unwrap().speak(&Reflex).unwrap()));
    assert_eq!(
        b.self_model.latest.as_ref().unwrap().evidence,
        Evidence::Deferred
    );
    assert!(live.receive(&mut b, job.unwrap().speak(&Reflex).unwrap()));
    grade(&mut b, true);
    assert_eq!(b.self_model.recent[0].forecast.domain, Domain::Creative);
    let router = Router {
        fast: Box::new(Reflex),
        deep: None,
    };
    let mut b = Brain::default();
    b.execute(say("12+8"), &router).unwrap();
    grade(&mut b, false);
    b.execute(Command::Think, &router).unwrap();
    grade(&mut b, true);
    let first = b.self_model.forecast("12+8", false);
    let revision = b.self_model.forecast("12+8", true);
    assert_eq!((first.examples, first.correct), (1, 0));
    assert_eq!((revision.examples, revision.correct), (1, 1));
}

#[test]
fn old_files_load_and_grade_history_survives_sleep_with_a_cap() {
    let mut old = serde_json::to_value(Brain::default()).unwrap();
    old.as_object_mut().unwrap().remove("self_model");
    let mut b: Brain = serde_json::from_value(old).unwrap();
    for i in 0..16 {
        b.execute(say("Where do swallows migrate?"), &Reflex)
            .unwrap();
        grade(&mut b, i % 3 != 0);
    }
    b.advance(1440);
    let round: Brain = serde_json::from_str(&state(&b)).unwrap();
    round.self_model.validate().unwrap();
    assert_eq!(round.self_model.recent.len(), 12);
    assert_eq!(round.self_model.initial[&Domain::Knowledge].graded, 16);
}
