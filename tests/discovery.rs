use brain::{
    Action, Aspect, Brain, Command, Stimulus,
    cortex::{Context, Reflex},
    live::Live,
    research::{Equipped, SearchKind, Verdict, reader::Extractor},
};

const CUE: &str = "The copper barometer stood beside the library window.";
const QUESTION: &str = "Who designed the copper barometer?";
const CLUE: &str = "Lena Wren designed the copper barometer in 1892.";

fn reader() -> Equipped {
    Equipped {
        inner: Box::new(Reflex),
        reader: Some(Extractor::load(std::path::Path::new(".local/reader")).unwrap()),
        web: None,
    }
}
fn say(b: &mut Brain, s: &str) {
    b.execute(Command::Say { text: s.into() }, &Reflex).unwrap();
}
fn start() -> Brain {
    let mut b = Brain::default();
    say(&mut b, CUE);
    say(&mut b, QUESTION);
    b
}
fn focus(b: &Brain) -> Context {
    Context::new(
        b,
        &Stimulus::default(),
        Action::Reflect,
        vec![Action::Reflect],
        2,
        0.,
    )
}

#[test]
fn expose_the_feeling_separately_from_the_odds_and_do_not_reward_speech() {
    let mut b = start();
    let context = focus(&b);
    let signal = &context.signals["open_question"];
    assert!(signal["confidence"].is_null());
    assert_eq!(signal["curiosity"], 14);
    assert_eq!(signal["interest"], 82);
    assert_eq!(signal["familiarity"], 82);
    assert!(!signal.to_string().contains("barometer"));
    b.think(&Reflex).unwrap();
    assert_eq!(b.think(&Reflex).unwrap().audit.unwrap().route, "clue");
    say(&mut b, CLUE);
    b.think(&Reflex).unwrap();
    assert!(b.notebook.discovery().is_none());
    assert!(focus(&b).signals.get("recent_search").is_none());
    let old = serde_json::to_value(&b).unwrap();
    assert!(old["notebook"].get("information").is_none());
    let restored: Brain = serde_json::from_value(old).unwrap();
    restored.notebook.validate().unwrap();
    assert!(restored.notebook.discovery().is_none());
}

#[test]
fn impossible_history_is_rejected_and_a_valid_history_clears_with_research() {
    let base = serde_json::to_value(start()).unwrap();
    let counts =
        |supported, attempted| serde_json::json!({"supported":supported,"attempted":attempted});
    let history = serde_json::json!({
        "rates":[counts(0,0),counts(1,1),counts(0,0)],
        "last":{"kind":"reply","minute":422,"prior":counts(0,0),"interest":0.81,"found":true}
    });
    let load = |history: serde_json::Value| {
        let mut state = base.clone();
        state["notebook"]["information"] = history;
        serde_json::from_value::<Brain>(state).unwrap()
    };
    let mut good = load(history.clone());
    good.notebook.validate().unwrap();
    assert!(good.notebook.discovery().unwrap().dopamine_pulse() > 0.);
    good.notebook.clear();
    assert!(good.notebook.discovery().is_none());
    for (path, change) in [
        ("/last/prior", counts(1, 0)),
        ("/last/found", false.into()),
        ("/last/interest", 1.2.into()),
        ("/rates/2", counts(0, 513)),
        ("/last", serde_json::Value::Null),
    ] {
        let mut bad = history.clone();
        *bad.pointer_mut(path).unwrap() = change;
        assert!(load(bad).notebook.validate().is_err(), "{path}");
    }
}

fn with_clue(model: &Equipped) -> Brain {
    let mut b = start();
    let before = b.memory.working[0].salience;
    b.think(model).unwrap();
    let d = b.notebook.discovery().unwrap();
    assert_eq!(d.kind, SearchKind::Recall);
    assert!(!d.found);
    assert!(d.dopamine_pulse() < 0.);
    assert_eq!(before, b.memory.working[0].salience);
    assert_eq!(b.think(model).unwrap().audit.unwrap().route, "clue");
    assert_eq!(b.notebook.discovery(), Some(d));
    say(&mut b, CLUE);
    b
}

#[test]
#[ignore = "requires the pinned MiniLM reader"]
fn finding_support_is_rewarding_without_grading_the_guess_or_rewriting_its_source() {
    let model = reader();
    let mut b = with_clue(&model);
    let before = b.memory.working.clone();
    let mut control = b.clone();
    control.think(&Reflex).unwrap();
    b.think(&model).unwrap();
    let d = b.notebook.discovery().unwrap();
    assert_eq!(d.kind, SearchKind::Reply);
    assert_eq!(d.expected(), 1. / 6.);
    assert!(d.found && d.dopamine_pulse() > 0.05);
    assert!(b.chemistry.dopamine > control.chemistry.dopamine);
    assert_eq!(b.agency.reward.total, control.agency.reward.total);
    assert_eq!(b.agency.adapter.updates, control.agency.adapter.updates);
    assert_eq!(b.learning.habits, control.learning.habits);
    assert_eq!(b.notebook.latest().unwrap().verdict, Verdict::Supported);
    assert_eq!(b.memory.working.len(), before.len());
    for (x, y) in b.memory.working.iter().zip(before) {
        assert_eq!(x.text, y.text);
        assert_eq!(x.reply, y.reply);
        if x.text == CLUE {
            assert!(x.salience > y.salience);
        } else {
            assert_eq!(x.salience, y.salience);
        }
    }
    assert_eq!(b.self_model.calibration.summary(None).total.graded, 0);
    assert_eq!(focus(&b).signals["recent_search"]["found_support"], true);
    assert!(
        b.self_report(Aspect::Learning, None)
            .description
            .contains("checking a new clue")
    );
    let b: Brain = serde_json::from_value(serde_json::to_value(&b).unwrap()).unwrap();
    b.notebook.validate().unwrap();
    assert_eq!(b.notebook.discovery(), Some(d));
}

#[test]
#[ignore = "requires the pinned MiniLM reader"]
fn unexpected_support_makes_the_same_observation_more_memorable_after_sleep() {
    let model = reader();
    let state = serde_json::to_value(with_clue(&model)).unwrap();
    let mut results = vec![];
    // Intervene on one prior only. Same body, action, new evidence and
    // question in each arm. The most recent outcome concerned recall.
    for supported in [0, 4, 8] {
        let mut condition = state.clone();
        condition["notebook"]["information"]["rates"][1] =
            serde_json::json!({"supported":supported,"attempted":8});
        let mut b: Brain = serde_json::from_value(condition).unwrap();
        b.notebook.validate().unwrap();
        let initial = b.memory.working.last().unwrap().salience;
        b.think(&model).unwrap();
        let answer = b.notebook.latest().unwrap().citations[0].clone();
        assert_eq!(answer.answer.as_deref(), Some("Lena Wren"));
        let d = b.notebook.discovery().unwrap();
        assert!(d.found);
        assert_eq!(d.expected(), f64::from(1 + supported) / 14.);
        let salience = b.memory.working.last().unwrap().salience;
        let now = serde_json::to_value(&b).unwrap();
        let rates = &now["notebook"]["information"]["rates"][1];
        assert_eq!(rates["attempted"], 9);
        assert_eq!(rates["supported"], supported + 1);
        b.advance(1500);
        assert!(b.memory.compactions > 0);
        let strength = b
            .memory
            .long_term
            .iter()
            .find(|t| t.gist == CLUE)
            .unwrap()
            .strength;
        assert!(focus(&b).signals.get("recent_search").is_none());
        eprintln!(
            "history {supported}/8 expected {:.5}, interest {:.5}, exact {:.5}, pulse {:+.5}, salience {:.5} -> {:.5}, strength {:.5}",
            d.expected(),
            d.interest,
            answer.exact.unwrap(),
            d.dopamine_pulse(),
            initial,
            salience,
            strength
        );
        results.push((d.dopamine_pulse(), salience, strength, answer.exact));
    }
    for pair in results.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        assert!(a.0 > b.0 && a.1 > b.1 && a.2 > b.2);
        assert_eq!(a.3, b.3);
    }
}

#[test]
#[ignore = "requires the pinned MiniLM reader"]
fn late_results_require_a_current_ticket_and_never_teach_the_wrong_action() {
    let model = reader();
    let original = with_clue(&model);
    let different = "Maren Voss designed the copper barometer.";
    for mode in [
        "immediate",
        "late",
        "canceled",
        "unrelated",
        "document",
        "observation",
    ] {
        let mut b = original.clone();
        let mut live = Live::default();
        let (_, job) = live.step(&mut b, Command::Think, true).unwrap();
        let job = job.unwrap();
        assert!(job.research());
        let ticket = job.project();
        let speech = job.speak(&model).unwrap();
        match mode {
            "immediate" => {}
            "late" => {
                b.memory.working.clear();
                b.body.thirst = 0.98;
                assert_eq!(b.think(&Reflex).unwrap().action, Action::Drink);
            }
            "canceled" => b.notebook.cancel(ticket),
            "document" => b.notebook.read("Second catalogue", different).unwrap(),
            "observation" => say(&mut b, different),
            _ => b.notebook.read("Later", "New and unrelated.").unwrap(),
        }
        let before = b.clone();
        assert!(!live.receive(&mut b, speech));
        assert_eq!(b.agency.adapter.updates, before.agency.adapter.updates);
        assert_eq!(b.learning.habits, before.learning.habits);
        assert_eq!(
            b.agency.reward.dopamine_pulse,
            before.agency.reward.dopamine_pulse
        );
        assert_eq!(b.last_action, before.last_action);
        match mode {
            "immediate" | "unrelated" => {
                let mut sync = original.clone();
                sync.think(&model).unwrap();
                let d = b.notebook.discovery().unwrap();
                let other = sync.notebook.discovery().unwrap();
                assert!(d.found && other.found);
                assert_eq!(d.prior, other.prior);
                assert!((d.dopamine_pulse() - other.dopamine_pulse()).abs() < 0.005);
            }
            "late" => {
                assert!(b.notebook.discovery().unwrap().found);
                assert!(b.memory.working.is_empty());
                assert!(b.memory.long_term.is_empty());
            }
            _ => {
                assert_eq!(
                    b.notebook.discovery(),
                    before.notebook.discovery(),
                    "{mode}"
                );
                assert_eq!(b.chemistry.dopamine, before.chemistry.dopamine);
                if mode != "canceled" {
                    assert_eq!(b.notebook.ready(), 1, "{mode}");
                    b.notebook.validate().unwrap();
                    b.think(&model).unwrap();
                    assert_eq!(
                        b.notebook.latest().unwrap().verdict,
                        Verdict::Conflict,
                        "{mode}"
                    );
                    assert!(!b.notebook.discovery().unwrap().found);
                }
            }
        }
        b.notebook.validate().unwrap();
    }
}

#[test]
#[ignore = "requires the pinned MiniLM reader"]
fn support_found_in_a_stored_memory_slows_its_forgetting() {
    let model = reader();
    let mut b = with_clue(&model);
    b.memory.consolidate(b.body.minute);
    let clue = |b: &Brain| {
        let mut traces = b.memory.long_term.iter();
        traces.find(|t| t.gist == CLUE).unwrap().clone()
    };
    let before = clue(&b);
    b.think(&model).unwrap();
    let d = b.notebook.discovery().unwrap();
    assert!(d.found && d.dopamine_pulse() > 0.05);
    let after = clue(&b);
    assert_eq!(after.count, before.count);
    assert_eq!(after.exposures.len(), 1);
    let expected = before.exposures[0].decay * (1. - 0.15 * 1.5 * d.dopamine_pulse());
    assert!((after.exposures[0].decay - expected).abs() < 1e-12);
}
