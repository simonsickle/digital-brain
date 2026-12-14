use brain::{Aspect, Brain, Command, ConfidenceLevel, cortex::Reflex, repl::Signal};

const Q: &str = "Who designed the copper barometer?";
const CLUE: &str = "The copper barometer stood beside the library window.";

fn say(text: &str) -> Command {
    Command::Say { text: text.into() }
}
fn hear(b: &mut Brain, s: &str) {
    b.execute(say(s), &Reflex).unwrap();
}
fn recall(s: &str) -> Brain {
    let mut b = Brain::default();
    hear(&mut b, s);
    hear(&mut b, Q);
    b
}

#[test]
fn a_familiar_blank_draws_more_interest_and_can_prompt_one_request_for_a_clue() {
    let cold = recall("The brass clock stood beside the library window.");
    let mut warm = recall(CLUE);
    let first = warm.assessment().unwrap();
    assert_eq!(first.level, ConfidenceLevel::Unknown);
    assert_eq!(cold.assessment(), Some(first));
    assert!(cold.familiarity().is_none());
    let f = warm.familiarity().unwrap();
    assert_eq!((f.matched, f.cues), (2, 3));
    assert!(f.intensity() > 0.7, "{f:?}");
    assert!(warm.experience.information_gap > cold.experience.information_gap);
    assert!(warm.affect.interest > cold.affect.interest);
    let signals = Signal::read(&warm, true);
    assert_eq!(signals[&Signal::Familiarity], f.intensity());
    assert_eq!(signals[&Signal::Confidence], 0.);
    assert_eq!(signals[&Signal::Curiosity], f.intensity());
    let g = warm.notebook.focus().unwrap();
    assert!(g.wants_clue());
    assert!(
        warm.self_report(Aspect::Curiosity, None)
            .description
            .contains("another clue")
    );
    assert!(
        warm.self_report(Aspect::Confidence, None)
            .description
            .contains("feels familiar")
    );
    let t = warm.think(&Reflex).unwrap();
    assert_eq!(t.source, "research");
    let f = warm.notebook.latest().unwrap();
    assert_eq!(f.verdict, brain::research::Verdict::Related);
    assert_eq!(warm.assessment().unwrap().score, None);
    let after = warm.assessment().unwrap();
    let t = warm.think(&Reflex).unwrap();
    assert_eq!(t.source, "curiosity", "{t:?}");
    assert_eq!(t.audit.unwrap().route, "clue");
    assert!(t.reply.contains(Q));
    assert!(warm.notebook.focus().unwrap().asked);
    assert!(t.reply.contains("“copper” and “barometer”"));
    assert_eq!(warm.assessment(), Some(after));
    assert_eq!(
        warm.self_model.latest.as_ref().unwrap().assessment,
        Some(first)
    );
    assert!(!warm.notebook.focus().unwrap().wants_clue());
    assert_eq!(warm.notebook.findings().len(), 1);
    assert_eq!(warm.notebook.curiosity(), after.curiosity);
    warm.notebook.validate().unwrap();
}

#[test]
fn exact_repetitions_of_prompt_never_turn_into_an_answer() {
    for input in [
        Q,
        "The copper barometer.",
        "A copper trinket stood beside the window.",
        "Who likes the copper barometer?",
    ] {
        let b = recall(input);
        assert!(b.familiarity().is_none(), "{input}");
        assert_eq!(b.assessment().unwrap().level, ConfidenceLevel::Unknown);
    }
}

#[test]
fn another_speaker_imagined_content_and_generated_replies_are_not_recalled_cues() {
    let mut b = Brain::default();
    let mut other = brain::Stimulus::parse(CLUE);
    other.speaker = "Kai".into();
    b.perceive(other, &Reflex).unwrap();
    b.execute(
        Command::Imagine {
            text: CLUE.into(),
            vividness: 1.,
        },
        &Reflex,
    )
    .unwrap();
    hear(&mut b, "A bell rang.");
    b.memory.working.last_mut().unwrap().reply = CLUE.into();
    hear(&mut b, Q);
    assert!(b.familiarity().is_none());
    let mut b = Brain::default();
    hear(&mut b, CLUE);
    let mut other = brain::Stimulus::parse(Q);
    other.speaker = "Kai".into();
    b.perceive(other, &Reflex).unwrap();
    assert!(b.notebook.gaps().iter().all(|g| g.familiarity.is_none()));
}

#[test]
fn one_clue_repeated_cannot_substitute_for_distinct_associations() {
    let little = "The copper barometer glowed.";
    let mut b = Brain::default();
    for _ in 0..4 {
        hear(&mut b, little);
    }
    hear(&mut b, Q);
    let weak = b.familiarity().unwrap();
    assert!(weak.accessibility < 0.25);
    assert!(!b.notebook.focus().unwrap().wants_clue());
    let vivid = recall(CLUE).familiarity().unwrap();
    assert_eq!(weak.matched, vivid.matched);
    assert!(weak.intensity() < vivid.intensity());
    // An isolated word from each of two statements gives no single cue.
    let mut mixed = Brain::default();
    hear(&mut mixed, "The copper kettle glowed all night.");
    hear(&mut mixed, "A barometer stood in the hall.");
    hear(&mut mixed, Q);
    assert!(mixed.familiarity().is_none());
}

#[test]
fn an_older_trace_feels_less_accessible_and_clipped_memories_are_excluded() {
    let mut b = Brain::default();
    hear(&mut b, CLUE);
    b.memory.consolidate(b.body.minute);
    let mut later = b.clone();
    later.body.minute += 2880;
    hear(&mut later, Q);
    hear(&mut b, Q);
    assert!(later.familiarity().unwrap().accessibility < b.familiarity().unwrap().accessibility);
    let mut clipped = Brain::default();
    hear(&mut clipped, &format!("{} {}", CLUE, "bells ".repeat(42)));
    clipped.memory.consolidate(clipped.body.minute);
    assert!(clipped.memory.long_term.iter().any(|t| t.truncated));
    hear(&mut clipped, Q);
    assert!(clipped.familiarity().is_none());
}

#[test]
fn memory_state_is_validated_and_a_grade_retires_familiarity() {
    let mut b = recall(CLUE);
    let saved = serde_json::to_value(&b).unwrap();
    for (key, value) in [
        ("matched", 0_f64),
        ("cues", 4.),
        ("mask", 12.),
        ("accessibility", 1.3),
    ] {
        let mut altered = saved.clone();
        altered["notebook"]["gaps"][0]["familiarity"][key] = if value.fract() == 0. {
            serde_json::json!(value as u16)
        } else {
            serde_json::json!(value)
        };
        let restored: Brain = serde_json::from_value(altered).unwrap();
        assert!(restored.notebook.validate().is_err(), "{key}");
    }
    b.execute(Command::Grade { correct: false }, &Reflex)
        .unwrap();
    assert!(b.familiarity().is_none());
    assert!(b.notebook.gaps().iter().all(|g| g.familiarity.is_none()));
    b.notebook.validate().unwrap();
}

#[test]
fn fresh_live_delivery_attaches_familiarity_once_and_a_stale_response_cannot() {
    use brain::live::Live;
    let mut b = Brain::default();
    hear(&mut b, CLUE);
    let mut live = Live::default();
    let (_, job) = live.step(&mut b, say(Q), true).unwrap();
    assert!(b.familiarity().is_none());
    let speech = job.unwrap().speak(&Reflex).unwrap();
    let mut changed = b.clone();
    hear(&mut changed, "Where is the tea garden?");
    assert!(!live.receive(&mut changed, speech));
    assert!(changed.familiarity().is_none());
    let mut b = Brain::default();
    let mut live = Live::default();
    hear(&mut b, CLUE);
    let (_, job) = live.step(&mut b, say(Q), true).unwrap();
    assert!(live.receive(&mut b, job.unwrap().speak(&Reflex).unwrap()));
    assert_eq!(b.familiarity(), recall(CLUE).familiarity());
}

#[test]
#[ignore = "requires the pinned MiniLM reader"]
fn an_independent_reply_can_resolve_a_familiar_blank_after_one_reread() {
    use brain::research::{Equipped, Verdict, reader::Extractor};
    let model = Equipped {
        inner: Box::new(Reflex),
        reader: Some(Extractor::load(std::path::Path::new(".local/reader")).unwrap()),
        web: None,
    };
    let mut b = recall(CLUE);
    let original = b.assessment().unwrap();
    b.think(&model).unwrap();
    assert_eq!(b.notebook.latest().unwrap().verdict, Verdict::Related);
    assert_eq!(b.think(&model).unwrap().audit.unwrap().route, "clue");
    b.notebook.validate().unwrap();
    let at = b.body.minute;
    hear(&mut b, "Lena Wren designed the copper barometer.");
    assert_eq!(b.notebook.focus().unwrap().observation, Some(at));
    b.notebook.validate().unwrap();
    let mut b: Brain = serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
    b.think(&model).unwrap();
    let result = b.notebook.latest().unwrap();
    assert_eq!(result.verdict, Verdict::Supported);
    assert_eq!(result.citations[0].answer.as_deref(), Some("Lena Wren"));
    assert!(b.notebook.gaps().is_empty());
    assert_eq!(original.level, ConfidenceLevel::Unknown);
    assert!(b.familiarity().is_none());
    assert_eq!(b.self_model.calibration.summary(None).total.graded, 0);
}
