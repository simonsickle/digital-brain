use brain::research::{Permission, Provider};
use brain::{
    Aspect, Brain, Command, ConfidenceLevel,
    cortex::{Context, Cortex, Proposal, Reflex},
    live::Live,
    repl::Signal,
    research::intent::{self, Estimate, Method},
};

const QUESTION: &str = "When does the new episode of the harbor series come out?";
fn say(q: &str) -> Command {
    Command::Say {
        text: q.to_string(),
    }
}

/// Two identical speakers with different uncertainty about what was asked.
/// Both abstain. No correct answer or supporting observation is supplied.
struct Speaker(f64);
impl Cortex for Speaker {
    fn name(&self) -> &str {
        "fixture"
    }
    fn ambiguity(&self, _: &str) -> Option<Estimate> {
        Some(Estimate {
            method: Method::Reader,
            probability: self.0,
        })
    }
    fn propose(&self, c: &Context) -> anyhow::Result<Proposal> {
        Ok(Proposal {
            action: c.preferred,
            reply: "I don't know.".to_string(),
        })
    }
}
fn heard(risk: f64) -> Brain {
    let mut b = Brain::default();
    b.execute(say(QUESTION), &Speaker(risk)).unwrap();
    b
}
#[test]
fn uncertainty_about_the_question_can_drive_clarification_without_grading_an_answer() {
    let mut b = heard(0.93);
    let other = heard(0.15);
    let first = b.assessment().unwrap();
    assert_eq!(first.level, ConfidenceLevel::Unknown);
    assert_eq!(other.assessment(), Some(first));
    assert!(b.experience.information_gap > other.experience.information_gap);
    assert!(b.affect.interest > other.affect.interest);
    assert!(b.memory.working[0].salience > other.memory.working[0].salience);
    assert!(!other.notebook.focus().unwrap().needs_detail());
    assert!(b.notebook.focus().unwrap().needs_detail());
    assert_eq!(b.clarification_interest(), Some(0.93));
    assert_eq!(other.clarification_interest(), None);
    assert_eq!(Signal::read(&b, true)[&Signal::Curiosity], 0.93);
    let question = b.self_report(Aspect::Curiosity, None).description;
    assert!(question.contains("season or episode"), "{question}");
    let description = b.self_report(Aspect::Confidence, None).description;
    assert!(description.contains("93%") && description.contains("interpretations"));
    let copy = serde_json::to_string(&b).unwrap();
    b = serde_json::from_str(&copy).unwrap();
    b.self_model.validate().unwrap();
    b.notebook.validate().unwrap();
    let mut muted = b.clone();
    muted.wiring.limbic.curiosity_gain = 0.;
    assert_ne!(muted.think(&Reflex).unwrap().source, "curiosity");
    let turn = b.think(&Reflex).unwrap();
    assert_eq!(turn.source, "curiosity", "{turn:?}");
    assert_eq!(turn.audit.as_ref().unwrap().route, "clarification");
    assert_eq!(b.agency.last_outcome, "Asked what the speaker meant");
    assert!(turn.reply.contains(QUESTION) && turn.reply.contains("season or episode"));
    assert!(!turn.reply.contains("source or observation"));
    assert!(b.notebook.focus().unwrap().asked);
    assert_eq!(b.clarification_interest(), None);
    assert_eq!(b.assessment(), Some(first));
    assert_eq!(b.self_model.latest.as_ref().unwrap().graded, None);
    assert_eq!(b.memory.working.len(), 1);
    for _ in 0..4 {
        assert_ne!(b.think(&Reflex).unwrap().source, "curiosity");
    }
}

#[test]
fn pending_canceled_and_stale_answers_cannot_attach_an_estimate_to_the_next_question() {
    let mut b = Brain::default();
    let mut live = Live::default();
    let (_, job) = live.step(&mut b, say(QUESTION), true).unwrap();
    assert!(b.self_model.latest.as_ref().unwrap().ambiguity.is_none());
    let speech = job.unwrap().speak(&Speaker(0.93)).unwrap();
    assert!(b.notebook.gaps().is_empty());
    let (_, other) = live
        .step(&mut b, say("Where was the lighthouse built?"), true)
        .unwrap();
    assert!(!live.receive(&mut b, speech));
    assert!(live.receive(&mut b, other.unwrap().speak(&Speaker(0.93)).unwrap()));
    assert!(b.self_model.latest.as_ref().unwrap().ambiguity.is_none());
    assert!(b.notebook.gaps().iter().all(|g| g.ambiguity.is_none()));
    let (_, job) = live.step(&mut b, say(QUESTION), true).unwrap();
    assert!(live.receive(&mut b, job.unwrap().speak(&Speaker(0.93)).unwrap()));
    let estimate = b.self_model.latest.as_ref().unwrap().ambiguity.unwrap();
    assert_eq!(estimate.probability, 0.93);
    assert_eq!(b.notebook.focus().unwrap().ambiguity, Some(estimate));
}

#[test]
fn malformed_predictions_private_prompts_and_arithmetic_do_not_drive_clarifications() {
    for q in [
        "When did it happen?",
        "Who are you and what can you do here?",
        "Where does my best friend keep the new book?",
        "When was the show on last? Which channel?",
        "6+7",
    ] {
        assert!(intent::estimate(q, None).is_none(), "{q}");
    }
    for invalid in [f64::NAN, f64::INFINITY, -0.5, 1.1] {
        let b = heard(invalid);
        assert!(b.self_model.latest.as_ref().unwrap().ambiguity.is_none());
        assert!(b.notebook.focus().unwrap().ambiguity.is_none());
    }
    let mut state = serde_json::to_value(heard(0.9)).unwrap();
    state["notebook"]["gaps"][0]["ambiguity"]["probability"] = serde_json::json!(9.);
    state["self_model"]["latest"]["ambiguity"]["probability"] = serde_json::json!(9.);
    let b: Brain = serde_json::from_value(state).unwrap();
    assert!(b.self_model.validate().is_err());
    assert!(b.notebook.validate().is_err());
}

fn clarification() -> Brain {
    let mut b = heard(0.96);
    let turn = b.think(&Reflex).unwrap();
    assert_eq!(turn.source, "curiosity");
    assert!(b.notebook.gaps()[0].detail_requested.is_some());
    b
}

#[test]
fn the_next_detail_changes_the_question_and_preserves_the_raw_utterance() {
    let original = clarification();
    let next = "When does episode 3 of the harbor series come out?";
    let full = "When did the harbor series first air on television?";
    for (reply, q) in [
        ("Episode 3.", next),
        ("I mean episode 3", next),
        (
            "I meant, When did the harbor series first air on television?",
            full,
        ),
    ] {
        let mut b = original.clone();
        b.notebook
            .allow_once(Permission::new("harbor", Provider::Wikipedia).unwrap())
            .unwrap();
        let t = b.execute(say(reply), &Speaker(0.2)).unwrap().turn.unwrap();
        let a = b.self_model.latest.as_ref().unwrap();
        assert_eq!(a.question, q);
        assert_eq!(a.graded, None);
        assert!(
            t.audit
                .unwrap()
                .finding
                .is_none_or(|f| f.public_topic.is_none())
        );
        assert_eq!(b.memory.working.last().unwrap().text, reply);
        assert!(b.notebook.gaps().iter().all(|g| g.question != QUESTION));
        assert!(b.notebook.gaps().iter().any(|g| g.question == q));
        // The grant was untouched. A later, explicit matching question
        // can still consume it. Reflex has no web client.
        let later = b.execute(say(q), &Reflex).unwrap().turn.unwrap();
        let finding = later.audit.unwrap().finding.unwrap();
        assert_eq!(finding.public_topic.as_deref(), Some("harbor"));
        b.notebook.validate().unwrap();
        b.self_model.validate().unwrap();
    }
}

#[test]
fn only_the_speaker_and_immediate_unexpired_reply_can_clarify() {
    let b = clarification();
    let text = "Episode 3";
    let mut stale = b.clone();
    stale.advance(31);
    let mut intervening = b.clone();
    intervening.execute(say("Hello again."), &Reflex).unwrap();
    let mut removed = b.clone();
    removed.notebook.dismiss(QUESTION);
    for mut copy in [stale, intervening, removed, heard(0.96)] {
        copy.execute(say(text), &Reflex).unwrap();
        assert_eq!(copy.self_model.latest.as_ref().unwrap().question, text);
    }
    let mut other = b.clone();
    let mut s = brain::Stimulus::parse(text);
    s.speaker = "Rhea".into();
    other.perceive(s, &Reflex).unwrap();
    assert_eq!(other.self_model.latest.as_ref().unwrap().question, text);
    for unrelated in [
        "Season 2",
        "Episode 3 /wiki harbor",
        "I mean, what is the capital of France?",
    ] {
        let mut copy = b.clone();
        copy.execute(say(unrelated), &Reflex).unwrap();
        assert_eq!(copy.self_model.latest.as_ref().unwrap().question, unrelated);
    }
}

#[test]
fn live_speech_records_the_revised_question_even_when_no_sources_are_installed() {
    let mut b = clarification();
    let mut live = Live::default();
    let (_, job) = live.step(&mut b, say("Episode 3"), true).unwrap();
    let speech = job.unwrap().speak(&Speaker(0.21)).unwrap();
    assert!(live.receive(&mut b, speech));
    let g = b.notebook.focus().unwrap();
    assert_eq!(
        g.question,
        "When does episode 3 of the harbor series come out?"
    );
    assert_eq!(g.ambiguity.unwrap().probability, 0.21);
    assert_eq!(b.memory.working.last().unwrap().text, "Episode 3");
    assert_eq!(b.notebook.gaps().len(), 1);
    b.notebook.validate().unwrap();
}

#[test]
fn the_wording_model_can_flag_an_unspecified_release_without_an_llm() {
    let a = intent::estimate(QUESTION, None).unwrap();
    assert_eq!(a.method, Method::Wording);
    assert!(a.flagged(), "{a:?}");
    let mut b = Brain::default();
    b.execute(say(QUESTION), &Reflex).unwrap();
    assert_eq!(b.self_model.latest.as_ref().unwrap().ambiguity, Some(a));
    let report = b.self_report(Aspect::Confidence, None);
    assert!(report.description.contains("interpretations"));
}

#[test]
fn a_link_can_use_ambiguity_without_making_an_answer_more_credible() {
    use brain::{Action, repl::Link};
    let mut b = heard(0.92);
    let first = b.assessment();
    b.circuit
        .link(Link {
            from: Signal::Ambiguity,
            to: Action::Reflect,
            weight: 0.25,
            plastic: false,
        })
        .unwrap();
    let traced = b.wiring.limbic.autonomous(&b).links.unwrap();
    assert!((traced.bias(Action::Reflect) - 0.23).abs() < 1e-12);
    assert_eq!(traced.signals[&Signal::Confidence], 0.);
    assert_eq!(b.assessment(), first);
    b.notebook.dismiss(QUESTION);
    assert_eq!(Signal::read(&b, true)[&Signal::Ambiguity], 0.);
}

#[test]
#[ignore = "requires the pinned MiniLM reader"]
fn a_real_reader_enriches_a_deferred_answer_with_a_question_only_estimate() {
    use brain::research::{Equipped, reader::Extractor};
    let reader = Extractor::load(std::path::Path::new(".local/reader")).unwrap();
    let a = intent::estimate(QUESTION, Some(&reader)).unwrap();
    assert_eq!(a.method, Method::Reader);
    assert!(a.flagged(), "{a:?}");
    let model = Equipped {
        inner: Box::new(Reflex),
        reader: Some(reader),
        web: None,
    };
    let mut b = Brain::default();
    let mut live = Live::default();
    let (_, job) = live.step(&mut b, say(QUESTION), true).unwrap();
    assert!(b.self_model.latest.as_ref().unwrap().ambiguity.is_none());
    let speech = job.unwrap().speak(&model).unwrap();
    assert!(live.receive(&mut b, speech));
    let current = b.self_model.latest.as_ref().unwrap();
    assert_eq!(current.ambiguity, Some(a));
    assert_eq!(b.notebook.focus().unwrap().ambiguity, Some(a));
    assert_eq!(b.assessment().unwrap().score, None);
    eprintln!(
        "ambiguity on the same question: wording {:?}, reader {:?}",
        intent::estimate(QUESTION, None),
        a
    );
}
