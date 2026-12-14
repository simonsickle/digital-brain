use brain::{
    Action, Aspect, Brain, Command, Stage,
    cortex::Reflex,
    live::Live,
    research::{Provider, Reason, Verdict},
};

const Q: &str = "Where was the telescope built?";
const DOC: &str = "The telescope was built in Marseille in 1924.";
fn say(s: &str) -> Command {
    Command::Say { text: s.into() }
}
fn read(title: &str, text: &str) -> Command {
    Command::Read {
        title: title.into(),
        text: text.into(),
    }
}
fn probe(b: &mut Brain, q: &str) {
    b.execute(
        Command::Research {
            question: q.into(),
            public_topic: None,
            provider: Provider::Wikipedia,
        },
        &Reflex,
    )
    .unwrap();
}
fn go(b: &mut Brain, mut tries: usize) {
    while tries > 0 && b.notebook.ready() > 0 {
        b.execute(Command::Think, &Reflex).unwrap();
        tries -= 1;
    }
}
#[test]
fn questions_survive_sleep_and_only_fresh_evidence_restarts_them() {
    let mut b = Brain::default();
    probe(&mut b, Q);
    assert_eq!(b.notebook.gaps().len(), 1);
    assert_eq!(b.notebook.gaps()[0].reason, Reason::NoAnswer);
    b.execute(say("I am making plans."), &Reflex).unwrap();
    b.advance(1500);
    assert!(b.memory.compactions > 0);
    assert_eq!(b.body.stage, Stage::Awake);
    b.execute(read("Garden", "The lake is frozen."), &Reflex)
        .unwrap();
    assert_eq!(b.notebook.ready(), 0);
    b.execute(read("Archive", DOC), &Reflex).unwrap();
    let mut b: Brain = serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
    b.notebook.validate().unwrap();
    assert_eq!(b.notebook.ready(), 1);
    assert!(
        b.self_report(Aspect::Curiosity, None)
            .description
            .contains("Archive")
    );
    go(&mut b, 8);
    assert_eq!(b.notebook.ready(), 0);
    assert_eq!(b.notebook.latest().unwrap().question, Q);
    assert_eq!(b.notebook.latest().unwrap().verdict, Verdict::Related);
    assert_eq!(b.notebook.gaps()[0].checks, 1);
    b.execute(read("Archive", DOC), &Reflex).unwrap();
    b.advance(5);
    assert_eq!(b.notebook.ready(), 0);
    b.execute(read("Archive", "The telescope was built in 1924."), &Reflex)
        .unwrap();
    assert_eq!(b.notebook.ready(), 1);
    b.execute(
        Command::ForgetReference {
            title: "Archive".into(),
        },
        &Reflex,
    )
    .unwrap();
    assert_eq!(b.notebook.ready(), 0);
}

#[test]
fn curiosity_is_grounded_and_a_report_does_not_explore_or_read_hidden_payoffs() {
    let mut b = Brain::default();
    let prompt = "Hello, what are you curious about today?";
    let describe = |b: &mut Brain| {
        b.execute(say(prompt), &Reflex)
            .unwrap()
            .self_report
            .unwrap()
            .description
    };
    let s = describe(&mut b);
    assert!(s.contains("garden"));
    assert_eq!(b.agency.cycles, 0);
    b.agency.payoffs = [-0.77, 0.93, 0.94];
    assert_eq!(s, describe(&mut b));
    let mut b = Brain::default();
    assert_eq!(b.think(&Reflex).unwrap().action, Action::Explore);
    assert!(describe(&mut b).contains("street"));
    assert_eq!(b.agency.cycles, 1);
    assert!(b.memory.working.is_empty());
}

#[test]
fn wrong_grade_is_an_intention_not_a_fact_and_a_positive_grade_can_close_it() {
    let mut b = Brain::default();
    b.execute(say(Q), &Reflex).unwrap();
    b.execute(Command::Grade { correct: false }, &Reflex)
        .unwrap();
    assert_eq!(b.notebook.gaps()[0].reason, Reason::Wrong);
    b.execute(read("Archive", DOC), &Reflex).unwrap();
    let review = b.think(&Reflex).unwrap();
    assert_eq!(review.source, "research");
    assert_eq!(b.notebook.gaps()[0].checks, 1);
    assert_eq!(b.notebook.ready(), 0);
    b.execute(Command::Grade { correct: true }, &Reflex)
        .unwrap();
    assert!(b.notebook.gaps().is_empty());
    assert!(
        b.self_report(Aspect::Gaps, None)
            .gaps
            .iter()
            .all(|v| !v.contains(Q))
    );
}

#[test]
fn queued_goals_take_priority_then_ready_questions_resume() {
    let mut b = Brain::default();
    let mut live = Live::default();
    probe(&mut b, Q);
    b.execute(say("Hello."), &Reflex).unwrap();
    b.execute(read("Archive", DOC), &Reflex).unwrap();
    b.execute(
        Command::Pursue {
            question: "Where is Neptune?".into(),
            public_topic: None,
            provider: Provider::Wikipedia,
        },
        &Reflex,
    )
    .unwrap();
    let (_, job) = live.step(&mut b, Command::Think, true).unwrap();
    assert!(b.notebook.pending());
    let job = job.unwrap();
    assert!(job.research());
    assert_eq!(b.notebook.ready(), 1);
    let (_, second) = live.step(&mut b, Command::Think, true).unwrap();
    assert!(second.is_none_or(|s| !s.research()));
    assert!(!live.receive(&mut b, job.speak(&Reflex).unwrap()));
    go(&mut b, 4);
    assert_eq!(b.notebook.latest().unwrap().question, Q);
    b.execute(Command::Dismiss { question: Q.into() }, &Reflex)
        .unwrap();
    b.execute(
        read("Archive", "The telescope was built in London."),
        &Reflex,
    )
    .unwrap();
    assert_eq!(b.notebook.ready(), 0);
}

#[test]
fn backlog_is_bounded_and_repeated_questions_share_a_single_intention() {
    let mut b = Brain::default();
    for i in 0..18 {
        probe(&mut b, &format!("Who built observatory{i}?"));
    }
    assert_eq!(b.notebook.gaps().len(), 12);
    assert_eq!(b.notebook.findings().len(), 8);
    probe(&mut b, "Who built observatory17?");
    assert_eq!(b.notebook.gaps().len(), 12);
    b.execute(Command::ClearResearch, &Reflex).unwrap();
    assert!(b.notebook.gaps().is_empty());
}

#[test]
fn matching_new_material_does_not_borrow_a_foreground_search_permission() {
    let mut b = Brain::default();
    probe(&mut b, Q);
    b.execute(say("Hello."), &Reflex).unwrap();
    b.notebook
        .allow_once(brain::research::Permission::new("telescope", Provider::Wikipedia).unwrap())
        .unwrap();
    b.execute(read("Archive", DOC), &Reflex).unwrap();
    go(&mut b, 4);
    assert_eq!(b.notebook.gaps()[0].checks, 1);
    assert!(b.notebook.latest().unwrap().public_topic.is_none());
    probe(&mut b, Q);
    assert_eq!(
        b.notebook.latest().unwrap().public_topic.as_deref(),
        Some("telescope")
    );
}
