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

#[test]
fn calibration_scores_the_issued_answer_once_and_leaves_the_next_grade_alone() {
    use brain::self_model::Domain;
    let mut b = Brain::default();
    let summary = |b: &Brain| {
        b.self_report(Aspect::Calibration, None)
            .calibration
            .unwrap()
    };
    ask(&mut b, Q, GUESS);
    let original = b.assessment().unwrap().score.unwrap();
    b.execute(Command::Feedback { reward: 1. }, &Reflex)
        .unwrap();
    assert_eq!(summary(&b).total.graded, 0);
    grade(&mut b, false);
    assert!(
        b.execute(Command::Grade { correct: true }, &Reflex)
            .is_err()
    );
    let a = summary(&b);
    assert_eq!(a.total.graded, 1);
    assert_eq!(a.total.correct, 0);
    assert_eq!(a.total.mean(), Some(original));
    assert_eq!(a.total.brier(), Some(original.powi(2)));
    assert_eq!(a.levels[&Level::Tentative].graded, 1);
    assert!(a.describe().contains("too few grades"));
    assert!(!a.describe().contains("Lena"));
    assert!(
        b.self_report(Aspect::Confidence, None)
            .description
            .contains("original confidence was 50%")
    );
    ask(&mut b, OTHER, "I have no idea.");
    grade(&mut b, true);
    assert_eq!(summary(&b).total.graded, 1);
    let router = Router {
        fast: Box::new(Reflex),
        deep: None,
    };
    b.execute(say("17+25"), &router).unwrap();
    let initial = serde_json::to_string(&b).unwrap();
    for question in ["How well calibrated are you?", "Are you overconfident?"] {
        let r = b
            .execute(say(question), &Reflex)
            .unwrap()
            .self_report
            .unwrap();
        assert_eq!(r.calibration.unwrap().total.graded, 1);
        assert_eq!(initial, serde_json::to_string(&b).unwrap());
    }
    grade(&mut b, true);
    let state: Brain = serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
    state.self_model.validate().unwrap();
    let a = summary(&state);
    assert_eq!(a.total.graded, 2);
    assert_eq!(a.levels[&Level::Checked].accuracy(), Some(1.));
    assert_eq!(a.total.brier(), Some(original.powi(2) / 2.));
    assert_eq!(
        state
            .self_model
            .calibration
            .summary(Some(Domain::Knowledge))
            .total
            .graded,
        1
    );
    b.wiring.access.report = false;
    assert!(
        b.self_report(Aspect::Calibration, None)
            .calibration
            .is_none()
    );
}

#[test]
fn a_bias_in_past_confidence_is_visible_only_in_the_relevant_skill() {
    for (right, direction) in [(false, "overconfident"), (true, "underconfident")] {
        let mut b = Brain::default();
        let mut sum = 0.;
        let mut loss = 0.;
        let view = |b: &Brain, q| {
            Context::new(
                b,
                &Stimulus::parse(q),
                Action::Respond,
                vec![Action::Respond],
                2,
                0.,
            )
        };
        for i in 0..16 {
            ask(&mut b, &format!("Who owns gallery{i}?"), "Ana");
            let p = b.assessment().unwrap().score.unwrap();
            sum += p;
            loss += (p - f64::from(right)).powi(2);
            grade(&mut b, right);
            if i < 4 {
                assert!(view(&b, Q).signals.get("calibration").is_none());
            }
        }
        let a = b.self_report(Aspect::Calibration, None);
        assert!(a.description.contains(direction), "{}", a.description);
        let total = a.calibration.unwrap().total;
        assert_eq!(total.graded, 16);
        assert!((total.expected - sum).abs() < 1e-10);
        assert!((total.brier().unwrap() - loss / 16.).abs() < 1e-10);
        let past = view(&b, Q).signals["calibration"].clone();
        assert_eq!(past["scored"], 16);
        assert_eq!(past["accuracy_percent"], if right { 100 } else { 0 });
        assert!(!past.to_string().contains("Ana"));
        assert!(view(&b, "17+25").signals.get("calibration").is_none());
        assert_eq!(b.self_model.recent.len(), 12);
        b.self_model.validate().unwrap();
    }
}

#[test]
fn checkpoints_reject_broken_calibration_or_an_already_graded_prediction() {
    let mut b = Brain::default();
    ask(&mut b, Q, GUESS);
    grade(&mut b, false);
    let mut checkpoint = serde_json::to_value(&b).unwrap();
    let check = |v| {
        serde_json::from_value::<Brain>(v)
            .unwrap()
            .self_model
            .validate()
    };
    for (key, bad) in [
        ("graded", 0),
        ("correct", 2),
        ("expected", 1),
        ("squared_error", -1),
    ] {
        let mut v = checkpoint.clone();
        v["self_model"]["calibration"]["knowledge"]["tentative"][key] = bad.into();
        assert!(check(v).is_err(), "{key}");
    }
    let mut corrupted = checkpoint.clone();
    corrupted["self_model"]["latest"]["assessment"]["level"] = "accepted".into();
    corrupted["self_model"]["latest"]["assessment"]["score"] = 1.into();
    assert!(check(corrupted).is_err());
    checkpoint["self_model"]
        .as_object_mut()
        .unwrap()
        .remove("calibration");
    let old: Brain = serde_json::from_value(checkpoint).unwrap();
    old.self_model.validate().unwrap();
    assert_eq!(old.self_model.calibration.summary(None).total.graded, 0);
}

const CLUE: &str = "The copper barometer was designed by Leo Benn.";

fn waiting_for_an_observation() -> Brain {
    let mut b = Brain::default();
    ask(&mut b, Q, GUESS);
    assert_eq!(b.think(&Reflex).unwrap().source, "curiosity");
    assert!(b.notebook.gaps()[0].asked);
    assert_eq!(b.notebook.ready(), 0);
    b
}

#[test]
fn asking_again_before_reflection_uses_the_observation_once() {
    let mut b = waiting_for_an_observation();
    b.execute(say(CLUE), &Reflex).unwrap();
    let mut other = b.clone();
    let t = other
        .execute(
            Command::Sense {
                stimulus: Stimulus {
                    speaker: "Lin".into(),
                    ..Stimulus::parse(Q)
                },
            },
            &Reflex,
        )
        .unwrap()
        .turn
        .unwrap();
    assert_ne!(t.source, "research");
    let t = b.execute(say(Q), &Answer(GUESS)).unwrap().turn.unwrap();
    assert_eq!(t.source, "research");
    let f = b.notebook.latest().unwrap();
    assert_eq!(f.verdict, Verdict::Related);
    assert!(f.public_topic.is_none());
    assert_eq!(f.citations.len(), 1);
    assert_eq!(f.citations[0].quote, CLUE);
    assert!(!t.reply.contains("Lena"));
    assert_eq!(b.notebook.ready(), 0);
    assert_eq!(b.notebook.gaps()[0].checks, 1);
    assert_ne!(b.think(&Reflex).unwrap().source, "research");
}

#[test]
fn an_answer_to_a_request_for_help_cues_one_attributed_check() {
    use brain::research::{Origin, Permission};
    for sleep in [false, true] {
        let mut b = waiting_for_an_observation();
        let minute = b.body.minute;
        ask(
            &mut b,
            CLUE,
            "The copper barometer was designed by Lena Wren.",
        );
        assert_eq!(b.notebook.gaps()[0].observation, Some(minute));
        b.notebook
            .allow_once(Permission::new("barometer", Provider::Wikipedia).unwrap())
            .unwrap();
        if sleep {
            b.advance(1500);
            assert!(b.memory.compactions > 0);
        }
        assert_eq!(b.notebook.ready(), 1);
        assert!(
            b.self_report(Aspect::Curiosity, None)
                .description
                .contains(&format!("minute {minute}"))
        );
        let mut copy: Brain = serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
        copy.notebook.validate().unwrap();
        let target = copy.self_model.latest.as_ref().unwrap().question.clone();
        assert_eq!(target, CLUE);
        let t = copy.think(&Reflex).unwrap();
        assert_eq!(t.source, "research");
        let result = copy.notebook.latest().unwrap();
        assert!(result.public_topic.is_none());
        assert_eq!(result.question, Q);
        assert_eq!(result.citations.len(), 1);
        assert_eq!(result.citations[0].quote, CLUE);
        assert_eq!(
            result.citations[0].origin,
            if sleep {
                Origin::Gist
            } else {
                Origin::Observation
            }
        );
        assert!(!t.reply.contains("Lena"));
        assert_eq!(copy.self_model.latest.as_ref().unwrap().question, target);
        assert_eq!(copy.notebook.ready(), 0);
        assert_eq!(copy.notebook.gaps()[0].checks, 1);
        copy.execute(say(CLUE), &Reflex).unwrap();
        assert_eq!(copy.notebook.ready(), 0);
        assert_ne!(copy.think(&Reflex).unwrap().source, "research");
        // The original retains a foreground grant. Serialization drops it.
        assert_eq!(b.think(&Reflex).unwrap().source, "research");
        assert!(b.notebook.latest().unwrap().public_topic.is_none());
        b.execute(say(Q), &Reflex).unwrap();
        assert_eq!(
            b.notebook.latest().unwrap().public_topic.as_deref(),
            Some("barometer")
        );
    }
}

#[test]
fn a_reply_must_be_a_relevant_complete_observation_of_the_same_speaker() {
    let with = |text, speaker: &str| Command::Sense {
        stimulus: Stimulus {
            speaker: speaker.into(),
            ..Stimulus::parse(text)
        },
    };
    for (sender, who, text) in [
        ("", "", "The yellow barometer was found."),
        ("", "", "Tell me about the copper barometer."),
        ("", "", "My copper barometer was designed by Leo."),
        (
            "",
            "",
            "Reverse the text \"The copper barometer was made by Lin.\"",
        ),
        ("", "Lin", CLUE),
        ("Lin", "", CLUE),
        ("Lin", "Lin", CLUE),
    ] {
        let mut b = Brain::default();
        b.execute(with(Q, sender), &Answer(GUESS)).unwrap();
        assert_eq!(b.think(&Reflex).unwrap().source, "curiosity");
        b.execute(with(text, who), &Answer(CLUE)).unwrap();
        assert_eq!(b.notebook.ready(), 0, "{sender}/{who} {text}");
        assert_ne!(b.think(&Reflex).unwrap().source, "research");
    }
    let mut b = waiting_for_an_observation();
    b.execute(say(&format!("{CLUE} {}", "detail ".repeat(36))), &Reflex)
        .unwrap();
    assert_eq!(b.notebook.ready(), 1);
    b.advance(1500);
    assert_eq!(b.notebook.ready(), 0);
    assert_ne!(b.think(&Reflex).unwrap().source, "research");
}

#[test]
fn a_cue_cannot_restore_a_forgotten_question_or_a_dismissed_search() {
    let mut b = waiting_for_an_observation();
    b.execute(say(CLUE), &Reflex).unwrap();
    let mut lost = b.clone();
    lost.memory.working.retain(|e| e.text != Q);
    assert_ne!(lost.think(&Reflex).unwrap().source, "research");
    assert_eq!(lost.notebook.ready(), 0);
    let mut invalid = serde_json::to_value(&b).unwrap();
    invalid["notebook"]["gaps"][0]["asked"] = false.into();
    assert!(
        serde_json::from_value::<Brain>(invalid)
            .unwrap()
            .notebook
            .validate()
            .is_err()
    );
    let mut live = Live::default();
    let (_, job) = live.step(&mut b, Command::Think, true).unwrap();
    let job = job.unwrap();
    assert!(job.research());
    b.execute(Command::Dismiss { question: Q.into() }, &Reflex)
        .unwrap();
    assert!(!live.receive(&mut b, job.speak(&Reflex).unwrap()));
    assert!(b.notebook.gaps().is_empty() && b.notebook.latest().is_none());
}

#[test]
fn rejecting_an_answer_preserves_a_partial_lead_without_claiming_a_solution() {
    let mut b = Brain::default();
    b.execute(say(CLUE), &Reflex).unwrap();
    ask(&mut b, Q, GUESS);
    assert_eq!(b.think(&Reflex).unwrap().source, "research");
    assert_eq!(b.assessment().unwrap().level, Level::Partial);
    let before = b.self_report(Aspect::Confidence, None);
    assert!(before.description.contains("can grade"));
    grade(&mut b, false);
    assert!(b.needs_check());
    assert_eq!(b.assessment().unwrap().level, Level::Rejected);
    assert_eq!(b.notebook.latest().unwrap().verdict, Verdict::Related);
    let after = b.self_report(Aspect::Confidence, None);
    assert!(!after.description.contains("can grade"));
    assert!(after.description.contains("revisit"));
}

#[test]
fn a_review_can_read_a_reference_without_spending_a_conversation_grant() {
    let mut b = Brain::default();
    ask(&mut b, Q, GUESS);
    grade(&mut b, false);
    b.notebook
        .allow_once(brain::research::Permission::new("barometer", Provider::Wikipedia).unwrap())
        .unwrap();
    read(&mut b, "Instrument list", CLUE);
    let t = b.think(&Reflex).unwrap();
    assert_eq!(t.source, "research");
    assert!(b.notebook.latest().unwrap().public_topic.is_none());
    b.execute(say(Q), &Reflex).unwrap();
    assert_eq!(
        b.notebook.latest().unwrap().public_topic.as_deref(),
        Some("barometer")
    );
}

#[test]
fn curiosity_checks_what_was_observed_before_asking_for_more() {
    use brain::research::{Origin, Permission};
    for sleep in [false, true] {
        let mut b = Brain::default();
        b.execute(say(CLUE), &Reflex).unwrap();
        ask(&mut b, Q, GUESS);
        // A foreground grant cannot be spent by autonomous recall.
        b.notebook
            .allow_once(Permission::new("barometer", Provider::Wikipedia).unwrap())
            .unwrap();
        if sleep {
            b.advance(1500);
            assert_eq!(b.body.stage, Stage::Awake);
            assert!(b.memory.compactions > 0);
        }
        let mut muted = b.clone();
        muted.wiring.limbic.curiosity_gain = 0.;
        assert_ne!(muted.think(&Reflex).unwrap().source, "research");
        let mut urgent = b.clone();
        urgent.body.thirst = 0.98;
        assert_eq!(urgent.think(&Reflex).unwrap().action, Action::Drink);
        assert_eq!(urgent.notebook.gaps()[0].checks, 0);
        let target = b.self_model.latest.as_ref().unwrap().assessment;
        let result = b.think(&Reflex).unwrap();
        assert_eq!(result.source, "research");
        let f = b.notebook.latest().unwrap();
        assert_eq!(f.verdict, Verdict::Related);
        assert!(f.public_topic.is_none());
        assert_eq!(f.citations.len(), 1);
        assert_eq!(f.citations[0].quote, CLUE);
        assert_eq!(
            f.citations[0].origin,
            if sleep {
                Origin::Gist
            } else {
                Origin::Observation
            }
        );
        assert!(!result.reply.contains("Lena"));
        assert_eq!(b.assessment().unwrap().level, Level::Partial);
        assert_eq!(b.notebook.gaps()[0].checks, 1);
        assert_eq!(b.agency.reward.novelty, 0.);
        assert_eq!(
            b.monitor.pending.as_ref().unwrap().evidence,
            Evidence::Unchecked
        );
        b.notebook.validate().unwrap();
        for _ in 0..4 {
            assert_ne!(b.think(&Reflex).unwrap().source, "research");
        }
        grade(&mut b, true);
        assert_eq!(b.self_model.recent[0].assessment, target);
        assert_eq!(
            b.self_model.calibration.summary(None).total.mean(),
            target.unwrap().score
        );
        b.execute(say(Q), &Reflex).unwrap();
        assert_eq!(
            b.notebook.latest().unwrap().public_topic.as_deref(),
            Some("barometer")
        );
    }
}

#[test]
fn a_private_guess_cannot_corroborate_itself_or_borrow_another_speakers_memory() {
    for (other, who, raw) in [
        ("", "", "Tell me about the copper barometer."),
        (
            "",
            "",
            "Reverse the text \"The copper barometer was made by Lin.\"",
        ),
        ("", "", "My copper barometer is in the park."),
        ("", "", "The blue barometer is clean."),
        ("Mira", "", CLUE),
        ("", "Lin", CLUE),
        ("Mira", "Lin", CLUE),
    ] {
        let mut b = Brain::default();
        let with = |text, who: &str| Command::Sense {
            stimulus: Stimulus {
                speaker: who.to_owned(),
                ..Stimulus::parse(text)
            },
        };
        b.execute(with(raw, other), &Answer(CLUE)).unwrap();
        b.execute(with(Q, who), &Answer(GUESS)).unwrap();
        assert_eq!(b.think(&Reflex).unwrap().source, "curiosity", "{raw}");
        assert!(b.notebook.latest().is_none());
    }
}

#[test]
fn a_late_memory_check_cannot_revive_a_closed_question() {
    for accepted in [false, true] {
        let mut b = Brain::default();
        b.execute(say(CLUE), &Reflex).unwrap();
        ask(&mut b, Q, GUESS);
        let mut live = Live::default();
        let (_, job) = live.step(&mut b, Command::Think, true).unwrap();
        let job = job.unwrap();
        assert!(job.research() && b.notebook.pending());
        if accepted {
            grade(&mut b, true)
        } else {
            b.execute(Command::Dismiss { question: Q.into() }, &Reflex)
                .unwrap();
        }
        assert!(!b.notebook.pending());
        assert!(!live.receive(&mut b, job.speak(&Reflex).unwrap()));
        assert!(b.notebook.gaps().is_empty() && b.notebook.latest().is_none());
        assert_eq!(b.monitor.pending.is_none(), accepted);
    }
}

#[derive(Clone, Copy)]
struct Scored {
    route: &'static str,
    reply: &'static str,
    minimum: f64,
    evidence: Evidence,
}

impl Scored {
    fn new(minimum: f64) -> Self {
        Self {
            route: "fast",
            reply: "Lena Wren",
            minimum,
            evidence: Evidence::Unchecked,
        }
    }
}
impl Cortex for Scored {
    fn name(&self) -> &str {
        self.route
    }
    fn propose(&self, c: &Context) -> anyhow::Result<Proposal> {
        Answer(self.reply).propose(c)
    }
    fn infer(&self, c: &Context) -> anyhow::Result<brain::Answer> {
        let mut audit = brain::Audit::new(self.route, self.evidence, 1);
        audit.likelihood = Some(brain::confidence::ReplyLikelihood {
            tokens: 3,
            minimum: self.minimum,
            mean: self.minimum * 0.5,
        });
        Ok(brain::Answer {
            audit,
            proposal: self.propose(c)?,
        })
    }
}
#[test]
fn a_plausible_word_sequence_can_be_a_better_target_for_curiosity_than_a_very_unlikely_one() {
    use brain::confidence::Basis;
    let mut b = Brain::default();
    b.execute(say(OTHER), &Scored::new(-4.)).unwrap();
    let unlikely = b.assessment().unwrap();
    assert_eq!(unlikely.basis, Basis::TokenModel);
    assert_eq!(unlikely.level, Level::Doubtful);
    assert!(unlikely.score.unwrap() < 0.05);
    b.execute(say(Q), &Scored::new(-0.85)).unwrap();
    let plausible = b.assessment().unwrap();
    assert_eq!(plausible.level, Level::Tentative);
    assert!(plausible.curiosity > 0.9 && plausible.curiosity > unlikely.curiosity);
    assert_eq!(b.notebook.focus().unwrap().question, Q);
    assert_eq!(plausible.model.unwrap().prior_grades, 0);
    assert_eq!(
        plausible.model.unwrap().unadjusted,
        plausible.score.unwrap()
    );
    assert_eq!(b.think(&Reflex).unwrap().source, "curiosity");
    assert!(b.notebook.gaps().iter().any(|g| g.question == Q && g.asked));
    assert_eq!(b.self_model.models.fast.graded, 0);
    grade(&mut b, false);
    assert_eq!(b.self_model.models.fast.graded, 1);
    assert_eq!(b.self_model.recent[0].assessment, Some(plausible));
    assert_eq!(
        b.self_model.calibration.summary(None).total.brier(),
        plausible.score.map(|p| p.powi(2))
    );
}

#[test]
fn a_grade_updates_only_the_prompt_and_model_that_issued_the_prediction() {
    let fast = Scored::new(-0.78);
    let quiz = Scored {
        route: "quiz",
        ..fast
    };
    let mut b = Brain::default();
    // An older checkpoint has the fast adjustment only.
    let mut saved = serde_json::to_value(&b).unwrap();
    saved["self_model"]["models"]
        .as_object_mut()
        .unwrap()
        .remove("quiz");
    b = serde_json::from_value(saved).unwrap();
    b.execute(say(Q), &quiz).unwrap();
    let j = b.assessment().unwrap();
    assert_eq!(j.model.unwrap().prior_grades, 0);
    let issued = j.score.unwrap();
    assert_eq!(issued, j.model.unwrap().unadjusted);
    let s = serde_json::to_string(&b).unwrap();
    let mut b: Brain = serde_json::from_str(&s).unwrap();
    b.self_model.validate().unwrap();
    grade(&mut b, false);
    assert_eq!(b.self_model.models.quiz.graded, 1);
    assert_eq!(b.self_model.models.fast.graded, 0);
    b.execute(say(OTHER), &fast).unwrap();
    assert_eq!(b.assessment().unwrap().model.unwrap().prior_grades, 0);
    grade(&mut b, true);
    b.execute(say(Q), &quiz).unwrap();
    let later = b.assessment().unwrap();
    assert!(later.score.unwrap() < issued);
    assert_eq!(later.model.unwrap().prior_grades, 1);
    assert_eq!(b.self_model.models.fast.graded, 1);
    b.self_model.validate().unwrap();
    for other in [
        Scored {
            reply: "I don't know.",
            ..quiz
        },
        Scored {
            route: "direct",
            ..quiz
        },
        Scored {
            evidence: Evidence::Reviewed,
            ..quiz
        },
    ] {
        b.execute(say(OTHER), &other).unwrap();
        assert!(b.assessment().unwrap().model.is_none());
        grade(&mut b, true);
    }
    assert_eq!(b.self_model.models.quiz.graded, 1);
    assert_eq!(b.self_model.models.fast.graded, 1);
}

#[test]
fn quiz_estimate_is_finite_monotone_and_requires_a_consistent_measurement() {
    use brain::confidence::{Adjustment, ReplyLikelihood};
    let score = |minimum, mean| {
        ReplyLikelihood {
            tokens: 4,
            minimum,
            mean,
        }
        .quiz_score(Adjustment::default())
    };
    let mut prior = 0.;
    for p in [-1000., -10., -3., -2., -1., -0.2, -0.01, -1e-7, 0.] {
        let measured = score(p, p).unwrap();
        assert!(measured >= prior && measured < 1.);
        prior = measured;
    }
    assert!(score(-0.5, -0.2).unwrap() > score(-0.8, -0.2).unwrap());
    assert!(score(-0.5, -0.2).unwrap() > score(-0.5, -0.4).unwrap());
    assert!(score(0., -0.3).is_none());
    assert!(score(-1., f64::NAN).is_none());
    assert!(score(f64::NEG_INFINITY, -1.).is_none());
}

#[test]
fn only_a_grade_for_a_scored_first_pass_updates_the_model_correction() {
    let model = Scored::new(-0.85);
    let mut seed = Brain::default();
    seed.execute(say(Q), &model).unwrap();
    let initial = seed.assessment().unwrap().score.unwrap();
    let mut values = vec![];
    for right in [false, true] {
        let mut b = seed.clone();
        b.execute(
            Command::Feedback {
                reward: if right { -1. } else { 1. },
            },
            &Reflex,
        )
        .unwrap();
        assert_eq!(b.self_model.models.fast.graded, 0);
        grade(&mut b, right);
        let mut value = serde_json::to_value(&b).unwrap();
        let mut restored: Brain = serde_json::from_value(value.clone()).unwrap();
        restored.self_model.validate().unwrap();
        value["self_model"]["models"]["fast"]["offset"] = 100.into();
        assert!(
            serde_json::from_value::<Brain>(value)
                .unwrap()
                .self_model
                .validate()
                .is_err()
        );
        restored.execute(say(OTHER), &model).unwrap();
        let next = restored.assessment().unwrap();
        assert_eq!(next.model.unwrap().prior_grades, 1);
        assert_eq!(next.model.unwrap().unadjusted, initial);
        assert!(next.describe().contains("initial"));
        values.push(next.score.unwrap());
        for control in [
            Scored {
                reply: "I don't know.",
                ..model
            },
            Scored {
                route: "detailed",
                ..model
            },
            Scored {
                evidence: Evidence::Reviewed,
                ..model
            },
            Scored {
                evidence: Evidence::Exact,
                ..model
            },
        ] {
            restored.execute(say(OTHER), &control).unwrap();
            assert!(restored.assessment().unwrap().model.is_none());
            grade(&mut restored, !right);
            assert_eq!(restored.self_model.models.fast.graded, 1);
        }
    }
    assert!(values[0] < initial && values[1] > initial);
    let mut value = serde_json::to_value(seed).unwrap();
    value["self_model"]
        .as_object_mut()
        .unwrap()
        .remove("models");
    let restored: Brain = serde_json::from_value(value).unwrap();
    restored.self_model.validate().unwrap();
    assert_eq!(restored.self_model.models.fast.graded, 0);
}

#[test]
fn calibration_follows_the_delivered_worker_and_never_the_superseded_one() {
    let mut b = Brain::default();
    let mut live = Live::default();
    let (_, old) = live.step(&mut b, say(OTHER), true).unwrap();
    let (_, fresh) = live.step(&mut b, say(Q), true).unwrap();
    let before = b.memory.working.last().unwrap().salience;
    assert!(!live.receive(&mut b, old.unwrap().speak(&Scored::new(-4.)).unwrap()));
    assert!(b.assessment().is_none());
    assert_eq!(b.experience.information_gap, 0.);
    assert_eq!(b.memory.working.last().unwrap().salience, before);
    assert!(live.receive(&mut b, fresh.unwrap().speak(&Scored::new(-0.85)).unwrap()));
    assert!(b.experience.information_gap > 0.2);
    assert!(b.memory.working.last().unwrap().salience > before);
    let score = b.assessment().unwrap();
    assert_eq!(score.level, Level::Tentative);
    assert!(score.model.is_some());
    grade(&mut b, false);
    assert_eq!(b.self_model.models.fast.graded, 1);
    assert_eq!(b.self_model.recent[0].assessment, Some(score));
}

#[test]
fn the_same_question_feels_different_with_uncertainty_and_control() {
    let trial = |logp, gain, mastery| {
        let mut b = Brain::default();
        b.wiring.limbic.curiosity_gain = gain;
        // Each appraisal recomputes perceived agency from mastery,
        // control, self-worth and obstacles. Intervene on an input.
        b.experience.mastery = mastery;
        // Exploring consumes interest. Match the preceding action.
        b.wiring.limbic.bias.insert(Action::Respond, 1.);
        b.execute(say(Q), &Scored::new(logp)).unwrap();
        assert_eq!(b.last_action, Some(Action::Respond));
        b
    };
    let intensity = |b: &Brain| {
        b.experience
            .blend()
            .into_iter()
            .find(|(s, _)| *s == "curious")
            .unwrap()
            .1
    };
    let mut engaged = trial(-0.85, 1., 0.8);
    let weak = trial(-4., 1., 0.8);
    let muted = trial(-0.85, 0., 0.8);
    let low_control = trial(-0.85, 1., 0.12);
    for b in [&engaged, &weak, &muted, &low_control] {
        println!(
            "gain {} mastery {:.2} forecast {:.3} agency {:.3} interest {:.3} curious {:.3}",
            b.wiring.limbic.curiosity_gain,
            b.experience.mastery,
            b.assessment().unwrap().score.unwrap(),
            b.experience.agency,
            b.affect.interest,
            intensity(b)
        );
    }
    assert_eq!(engaged.assessment(), muted.assessment());
    assert_eq!(engaged.assessment(), low_control.assessment());
    assert!(engaged.experience.agency > low_control.experience.agency);
    assert_eq!(engaged.experience.tone(), "curious");
    assert!(intensity(&engaged) > intensity(&weak));
    assert!(intensity(&engaged) > intensity(&muted));
    assert!(intensity(&engaged) > intensity(&low_control));
    assert!(engaged.affect.interest > weak.affect.interest);
    assert!(engaged.affect.interest > muted.affect.interest);
    assert!(engaged.affect.interest > low_control.affect.interest);
    assert_eq!(muted.chemistry.dopamine, engaged.chemistry.dopamine);
    let salience = engaged.memory.working.last().unwrap().salience;
    assert!(salience > weak.memory.working.last().unwrap().salience);
    assert!(salience > muted.memory.working.last().unwrap().salience);
    assert!(salience > low_control.memory.working.last().unwrap().salience);
    let pulse = engaged.experience.information_gap;
    for _ in 0..5 {
        engaged.self_report(Aspect::Confidence, None);
        engaged.self_report(Aspect::Curiosity, None);
    }
    assert_eq!(pulse, engaged.experience.information_gap);
    assert_eq!(salience, engaged.memory.working.last().unwrap().salience);
    let next = Context::new(
        &engaged,
        &Stimulus::parse("Hello."),
        Action::Respond,
        vec![Action::Respond],
        2,
        0.,
    );
    assert!(next.signals["recent_uncertainty"].as_i64().unwrap() > 10);
    let mut state = serde_json::to_value(&engaged).unwrap();
    state["experience"]
        .as_object_mut()
        .unwrap()
        .remove("information_gap");
    let restored: Brain = serde_json::from_value(state).unwrap();
    assert_eq!(restored.experience.information_gap, 0.);
    engaged.advance(96);
    assert!(engaged.experience.information_gap < pulse / 1000.);
    assert_eq!(engaged.notebook.gaps().len(), 1);
    assert_eq!(engaged.self_model.calibration.summary(None).total.graded, 0);
}

// Measure retention across a fixed range of competition strengths.
// A single probe competes with 128 distinct later observations for 128 slots.
fn retention(probe: &brain::Episode) -> usize {
    let mut donor = Brain::default();
    let other = (0..128)
        .map(|i| {
            donor
                .execute(say(&format!("A garden record {i}.")), &Reflex)
                .unwrap();
            let mut e = donor.memory.working.last().unwrap().clone();
            e.minute = probe.minute + i + 1;
            e
        })
        .collect::<Vec<_>>();
    (0..=100)
        .filter(|strength| {
            let mut mem = brain::Memory::default();
            mem.encode(probe.clone(), 4);
            for mut e in other.iter().cloned() {
                e.salience = f64::from(*strength) / 100.;
                mem.encode(e, 4);
            }
            mem.consolidate(probe.minute + 130);
            assert_eq!(mem.long_term.len(), 128);
            assert!(mem.long_term.iter().all(|t| !t.gist.contains("Lena")));
            mem.long_term.iter().any(|t| t.gist == probe.text)
        })
        .count()
}

#[test]
fn curiosity_selectively_changes_what_survives_memory_pressure() {
    let mut arms = Vec::new();
    for gain in [0., 1.] {
        let mut b = Brain::default();
        b.wiring.limbic.curiosity_gain = gain;
        b.wiring.limbic.bias.insert(Action::Respond, 1.);
        ask(&mut b, Q, GUESS);
        assert_eq!(b.last_action, Some(Action::Respond));
        let q = b.memory.working.last().unwrap().clone();
        // Fix the opportunity for a response in both arms.
        b.wiring.limbic.curiosity_gain = 1.;
        assert_eq!(b.think(&Reflex).unwrap().source, "curiosity");
        b.wiring.limbic.curiosity_gain = gain;
        b.execute(say("The yellow barometer was cleaned yesterday."), &Reflex)
            .unwrap();
        let unrelated = b.memory.working.last().unwrap().clone();
        assert_eq!(b.notebook.ready(), 0);
        b.execute(say(CLUE), &Reflex).unwrap();
        assert_eq!(b.notebook.ready(), 1);
        let related = b.memory.working.last().unwrap().clone();
        arms.push([q, unrelated, related]);
    }
    for i in 0..3 {
        let control = retention(&arms[0][i]);
        let interested = retention(&arms[1][i]);
        println!(
            "{} · retained in {control} vs {interested} of 101 competitions",
            arms[0][i].text
        );
        if i == 1 {
            assert_eq!(control, interested);
        } else {
            assert!(interested > control);
        }
    }
}

#[test]
#[ignore = "requires scripts/model.sh deep"]
fn a_local_quiz_response_and_its_grade_have_a_separate_model_history() {
    use brain::{
        confidence::{Adjustment, Basis},
        cortex::{Chat, FactProfile},
    };
    let mut deep = Chat::new(
        "http://127.0.0.1:8101/v1/chat/completions".into(),
        "deep".into(),
        true,
    )
    .unwrap();
    deep.detailed = true;
    deep.study_facts(FactProfile::Quiz).unwrap();
    let mut b = Brain::default();
    let t = b
        .execute(say("What color is the sky on a clear day?"), &deep)
        .unwrap()
        .turn
        .unwrap();
    assert!(t.warning.is_none(), "{:?}", t.warning);
    let a = t.audit.unwrap();
    assert_eq!(a.calls, 1);
    assert_eq!(a.route, "quiz");
    let likelihood = a.likelihood.unwrap();
    let j = b.assessment().unwrap();
    assert_eq!(j.basis, Basis::TokenModel);
    assert_eq!(j.score, likelihood.quiz_score(Adjustment::default()));
    eprintln!("{} {} {:?}", t.reply, j.describe(), likelihood);
    grade(&mut b, t.reply.to_ascii_lowercase().contains("blue"));
    assert_eq!(b.self_model.models.fast.graded, 0);
    assert_eq!(b.self_model.models.quiz.graded, 1);
    b.self_model.validate().unwrap();
}

#[test]
#[ignore = "requires scripts/model.sh fast"]
fn a_local_model_receives_a_readout_in_one_request() {
    use brain::{
        confidence::{Adjustment, Basis},
        cortex::Chat,
    };
    let fast = Chat::new(
        "http://127.0.0.1:8099/v1/chat/completions".into(),
        "qwen".into(),
        true,
    )
    .unwrap();
    let mut b = Brain::default();
    let t = b
        .execute(say("What is the capital of Italy?"), &fast)
        .unwrap()
        .turn
        .unwrap();
    assert!(t.warning.is_none(), "{:?}", t.warning);
    let a = t.audit.unwrap();
    assert_eq!(a.calls, 1);
    let l = a.likelihood.unwrap();
    let j = b.assessment().unwrap();
    assert_eq!(j.basis, Basis::TokenModel);
    assert_eq!(j.score, l.fast_score(Adjustment::default()));
    eprintln!("{} {} {:?}", t.reply, j.describe(), l);
    assert_eq!(b.self_model.models.fast.graded, 0);
    grade(&mut b, t.reply.to_lowercase().contains("rome"));
    assert_eq!(b.self_model.models.fast.graded, 1);
}
