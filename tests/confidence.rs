use brain::{
    Action, Aspect, Brain, Command, ConfidenceLevel as Level, Evidence, Stage, Stimulus,
    cortex::{Context, Cortex, Proposal, Reflex},
    live::Live,
    reason::{Effort, Router},
    repl::Signal,
    research::{Provider, Verdict},
};

const Q: &str = "Who designed the copper barometer?";
const OTHER: &str = "Who painted the silver pavilion?";
const GUESS: &str = "I’m not sure, but I think it was Lena Wren.";

struct Answer(&'static str);
impl Cortex for Answer {
    fn name(&self) -> &str {
        "suggestion"
    }
    fn propose(&self, c: &Context) -> anyhow::Result<Proposal> {
        Ok(Proposal {
            action: c.preferred,
            reply: self.0.into(),
        })
    }
}
fn say(q: &str) -> Command {
    Command::Say { text: q.into() }
}
fn ask(b: &mut Brain, q: &str, reply: &'static str) {
    b.execute(say(q), &Answer(reply)).unwrap();
}
fn read(b: &mut Brain, title: &str, text: &str) {
    b.execute(
        Command::Read {
            title: title.into(),
            text: text.into(),
        },
        &Reflex,
    )
    .unwrap();
}
fn grade(b: &mut Brain, correct: bool) {
    b.execute(Command::Grade { correct }, &Reflex).unwrap();
}

#[test]
fn plausible_guesses_drive_a_single_request_without_consuming_credit() {
    let mut b = Brain::default();
    ask(&mut b, Q, GUESS);
    let first = b.assessment().unwrap();
    assert_eq!(first.level, Level::Tentative);
    assert_eq!(first.score, Some(0.5));
    assert_eq!(b.notebook.gaps()[0].assessment, Some(first));
    assert_eq!(Signal::read(&b, true)[&Signal::Curiosity], first.curiosity);
    assert_eq!(Signal::read(&b, true)[&Signal::Confidence], 0.5);
    assert_eq!(b.monitor.pending.as_ref().unwrap().confidence, None);
    let state = serde_json::to_string(&b).unwrap();
    for q in ["How sure are you?", "What are you curious about?"] {
        let report = b.execute(say(q), &Reflex).unwrap().self_report.unwrap();
        assert_eq!(report.assessment, Some(first));
        assert!(report.description.contains("Tentative"));
        assert!(report.description.contains("50%"));
        assert!(!report.description.contains("Lena"));
    }
    assert_eq!(state, serde_json::to_string(&b).unwrap());
    let mut muted = b.clone();
    muted.wiring.limbic.curiosity_gain = 0.;
    assert_ne!(muted.think(&Reflex).unwrap().source, "curiosity");
    let mut thirsty = b.clone();
    thirsty.body.thirst = 0.99;
    assert_eq!(thirsty.think(&Reflex).unwrap().action, Action::Drink);
    assert!(!thirsty.notebook.gaps()[0].asked);
    let t = b.think(&Reflex).unwrap();
    assert_eq!(
        (t.source.as_str(), t.action),
        ("curiosity", Action::Reflect)
    );
    assert!(t.reply.contains(Q) && !t.reply.contains("Lena"));
    assert_eq!(b.agency.reward.novelty, 0.);
    assert_eq!(b.memory.working.len(), 1);
    assert!(b.notebook.gaps()[0].asked && b.notebook.ready() == 0);
    for _ in 0..4 {
        assert_ne!(b.think(&Reflex).unwrap().source, "curiosity");
    }
    assert_eq!(b.assessment(), Some(first));
    b.execute(Command::Feedback { reward: 1. }, &Reflex)
        .unwrap();
    assert_eq!(b.assessment(), Some(first));
    grade(&mut b, true);
    assert_eq!(b.assessment().unwrap().level, Level::Accepted);
    assert_eq!(b.assessment().unwrap().curiosity, 0.);
    assert!(b.notebook.gaps().is_empty());
    assert_eq!(b.self_model.recent[0].assessment, Some(first));
    assert_eq!(b.self_model.recent[0].question, Q);
}

#[test]
fn a_blank_is_different_from_a_lead_or_a_verified_answer() {
    let mut b = Brain::default();
    ask(&mut b, Q, "I don’t know.");
    let blank = b.assessment().unwrap();
    assert_eq!(blank.level, Level::Unknown);
    assert_eq!(blank.score, None);
    assert_ne!(b.think(&Reflex).unwrap().source, "curiosity");
    ask(&mut b, Q, "Lena Wren");
    let tentative = b.assessment().unwrap();
    assert!(tentative.curiosity > blank.curiosity);
    read(
        &mut b,
        "Museum",
        "The copper barometer is on display in the hall.",
    );
    b.execute(say(Q), &Reflex).unwrap();
    let partial = b.assessment().unwrap();
    assert_eq!(partial.level, Level::Partial);
    assert_eq!(partial.score, None);
    assert!(partial.curiosity > blank.curiosity);
    let f = b.notebook.latest().unwrap();
    assert_eq!(f.verdict, Verdict::Related);
    assert!(!serde_json::to_string(f).unwrap().contains("Lena"));
    let router = Router {
        fast: Box::new(Reflex),
        deep: None,
    };
    b.execute(say("13+29"), &router).unwrap();
    assert_eq!(b.assessment().unwrap().level, Level::Checked);
    assert_eq!(b.assessment().unwrap().curiosity, 0.);
    b.execute(say("Write a poem."), &Reflex).unwrap();
    assert!(b.assessment().is_none());
}

#[test]
fn uncertainty_increases_effort_only_for_the_relevant_question() {
    let mut b = Brain::default();
    ask(&mut b, Q, GUESS);
    let mut control = b.clone();
    control.notebook.dismiss(Q);
    let effort = |b: &Brain, q: &str| Effort::allocate(b, &Stimulus::parse(q), Action::Respond);
    assert!(effort(&b, Q).passes > effort(&control, Q).passes);
    assert_eq!(effort(&b, OTHER), effort(&control, OTHER));
    let context = |q| {
        Context::new(
            &b,
            &Stimulus::parse(q),
            Action::Reflect,
            vec![Action::Reflect],
            2,
            0.,
        )
    };
    assert_eq!(
        context(Q).signals["unresolved_question"]["level"],
        "tentative"
    );
    assert!(context(OTHER).signals.get("unresolved_question").is_none());
    assert!(!context(Q).signals.to_string().contains("Lena"));
}

#[test]
fn high_confidence_errors_raise_surprise_and_reopen_the_question() {
    let mut trained = Brain::default();
    for i in 0..24 {
        ask(&mut trained, &format!("Who runs station{i}?"), "Ravi");
        grade(&mut trained, true);
    }
    // Copy only the graded histories, holding arousal, environment and input fixed.
    let mut sure = Brain::default();
    sure.monitor.history = trained.monitor.history;
    sure.self_model.initial = trained.self_model.initial;
    let mut neutral = Brain::default();
    for b in [&mut sure, &mut neutral] {
        ask(b, Q, "Lena Wren");
    }
    let estimate = sure.assessment().unwrap();
    assert_eq!(estimate.level, Level::Strong);
    assert!(estimate.curiosity < neutral.assessment().unwrap().curiosity);
    assert_ne!(sure.clone().think(&Reflex).unwrap().source, "curiosity");
    for b in [&mut sure, &mut neutral] {
        grade(b, false);
    }
    assert!(sure.affect.surprise > neutral.affect.surprise);
    assert!(sure.affect.interest > neutral.affect.interest);
    let error = sure.assessment().unwrap();
    assert_eq!(error.level, Level::Rejected);
    assert!(error.curiosity > neutral.assessment().unwrap().curiosity);
    assert_eq!(sure.notebook.gaps()[0].assessment, Some(error));
    assert_eq!(sure.self_model.recent[0].assessment, Some(estimate));
    let check = sure.think(&Answer("Lena Wren")).unwrap();
    assert!(!check.context.unwrap().signals.to_string().contains("Lena"));
    assert_eq!(sure.notebook.gaps()[0].assessment, Some(error));
}

#[test]
fn curiosity_selects_which_piece_of_evidence_to_read_after_sleep() {
    let mut b = Brain::default();
    ask(&mut b, OTHER, "I have no idea.");
    ask(&mut b, Q, GUESS);
    b.advance(1500);
    assert_eq!(b.body.stage, Stage::Awake);
    read(
        &mut b,
        "Catalogue",
        "The silver pavilion was painted by Rowan. The copper barometer was designed by Leo.",
    );
    assert_eq!(b.notebook.ready(), 2);
    let mut b: Brain = serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
    b.self_model.validate().unwrap();
    b.notebook.validate().unwrap();
    assert_eq!(b.notebook.focus().unwrap().question, Q);
    assert!(
        b.self_report(Aspect::Curiosity, None)
            .description
            .contains(Q)
    );
    let t = b.think(&Reflex).unwrap();
    assert_eq!(t.source, "research");
    let f = b.notebook.latest().unwrap();
    assert_eq!(f.question, Q);
    assert_eq!(f.verdict, Verdict::Related);
    assert_eq!(b.assessment().unwrap().level, Level::Partial);
    assert!(f.public_topic.is_none());
    assert_eq!(b.notebook.focus().unwrap().question, OTHER);
    assert_eq!(b.notebook.ready(), 1);
    assert_eq!(
        b.monitor.pending.as_ref().unwrap().evidence,
        Evidence::Unchecked
    );
    grade(&mut b, true);
    assert_eq!(b.self_model.recent[0].question, Q);
    assert_eq!(b.self_model.recent[0].evidence, Evidence::Unchecked);
    assert_eq!(b.notebook.gaps().len(), 1);
}

#[test]
fn live_workers_cannot_transfer_confidence_to_a_newer_turn() {
    let mut b = Brain::default();
    let mut live = Live::default();
    let (_, old) = live.step(&mut b, say(OTHER), true).unwrap();
    let (_, next) = live.step(&mut b, say(Q), true).unwrap();
    assert!(b.assessment().is_none());
    assert!(!live.receive(
        &mut b,
        old.unwrap().speak(&Answer("I do not know")).unwrap()
    ));
    assert!(b.notebook.gaps().is_empty());
    assert!(live.receive(&mut b, next.unwrap().speak(&Answer(GUESS)).unwrap()));
    assert_eq!(b.assessment().unwrap().level, Level::Tentative);
    let (out, worker) = live.step(&mut b, Command::Think, true).unwrap();
    assert!(worker.is_none());
    assert_eq!(out.turn.unwrap().source, "curiosity");
    grade(&mut b, true);
    assert!(b.notebook.gaps().is_empty());
    b.wiring.access.report = false;
    let report = b.self_report(Aspect::Confidence, None);
    assert!(!report.available && report.assessment.is_none());
}

#[test]
fn old_files_unknown_scores_and_invalid_checkpoints() {
    let mut b = Brain::default();
    b.execute(
        Command::Research {
            question: Q.into(),
            public_topic: None,
            provider: Provider::Wikipedia,
        },
        &Reflex,
    )
    .unwrap();
    let mut v = serde_json::to_value(&b).unwrap();
    let mut broken = v.clone();
    broken["notebook"]["gaps"][0]["assessment"]["curiosity"] = 2.into();
    broken["self_model"]["latest"]["assessment"]["score"] = (-1).into();
    let broken: Brain = serde_json::from_value(broken).unwrap();
    assert!(broken.self_model.validate().is_err() && broken.notebook.validate().is_err());
    let gap = v["notebook"]["gaps"][0].as_object_mut().unwrap();
    gap.remove("assessment");
    gap.remove("asked");
    v["self_model"]["latest"]
        .as_object_mut()
        .unwrap()
        .remove("assessment");
    let old: Brain = serde_json::from_value(v).unwrap();
    old.self_model.validate().unwrap();
    old.notebook.validate().unwrap();
    assert_eq!(old.notebook.gaps().len(), 1);
    assert!(old.assessment().is_none());
}

#[test]
fn only_the_bundled_fast_single_pass_profile_requests_word_scores() {
    use brain::cortex::Chat;
    let profile = |endpoint: &str, model: &str, strict| {
        Chat::new(endpoint.into(), model.into(), strict).unwrap()
    };
    let local = "http://127.0.0.1:8099/v1/chat/completions";
    let fast = profile(local, "qwen", true);
    let b = Brain::default();
    let mut c = Context::new(
        &b,
        &Stimulus::parse("What is the capital of Italy?"),
        Action::Respond,
        vec![Action::Respond],
        2,
        0.,
    );
    assert_eq!(fast.request(&c)["logprobs"], true);
    for other in [
        profile("https://example.org/v1/chat/completions", "qwen", true),
        profile(local, "other", true),
        profile(local, "qwen", false),
    ] {
        assert!(other.request(&c).get("logprobs").is_none());
    }
    c.effort.passes = 2;
    assert!(fast.request(&c).get("logprobs").is_none());
    c.effort.passes = 1;
    c.autonomous = true;
    assert!(fast.request(&c).get("logprobs").is_none());
    c.autonomous = false;
    c.adapter = Some([0.2; 13]);
    assert!(fast.request(&c).get("logprobs").is_none());
    c.adapter = None;
    c.input = "Write a poem".into();
    assert!(fast.request(&c).get("logprobs").is_none());
}
