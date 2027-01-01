//! Pathways the brain grows for itself, seen from outside: what it chooses,
//! what it connects and what survives a restart.
use brain::{
    Action, Brain, Command, Stage, Stimulus,
    cortex::Reflex,
    repl::{Circuit, Growth, Link, Signal},
};
use serde_json::{Value, json};

struct Random(u64);
impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }
}

fn learner() -> Brain {
    let mut b = Brain::default();
    b.circuit.set_learning(true);
    b
}

fn rest(b: &mut Brain, minutes: u32) {
    b.advance(minutes);
    while b.body.stage != Stage::Awake {
        b.advance(15);
    }
}

/// `taught` maps the cue to the rewarded action, or gives rewards by chance.
fn trials(b: &mut Brain, rng: &mut Random, n: usize, taught: Option<[Action; 2]>) -> f64 {
    let mut good = 0;
    for _ in 0..n {
        let cue = rng.next() < 0.5;
        let level = 0.5 + 0.4 * rng.next();
        let s = Stimulus {
            text: "A bowl is on the table".into(),
            disgust: if cue { level } else { 0. },
            obstacle: 0.3 * rng.next(),
            novelty: 0.4 * rng.next(),
            ..Default::default()
        };
        let action = b.perceive(s, &Reflex).unwrap().action;
        let right = taught.map_or(rng.next() < 0.5, |t| t[usize::from(cue)] == action);
        good += u32::from(right);
        if b.last_action.is_some() {
            let reward = if right { 0.8 } else { -0.8 };
            b.execute(Command::Feedback { reward }, &Reflex).unwrap();
        }
        rest(b, 50);
    }
    f64::from(good) / n as f64
}

const RULE: [Action; 2] = [Action::Respond, Action::Reflect];

#[test]
fn a_context_rule_is_learned_connected_to_its_cue_and_survives_idle_weeks() {
    let mut rng = Random(5);
    let mut b = learner();
    trials(&mut b, &mut rng, 200, Some(RULE));
    assert!(trials(&mut b, &mut rng, 40, Some(RULE)) > 0.9);
    let [spoken, _] = b.circuit.grown();
    assert!(!spoken.is_empty() && spoken.len() < 10);
    let size = |from: Option<Signal>| -> f64 {
        spoken
            .iter()
            .filter(|l| from.is_none_or(|f| f == l.from))
            .map(|l| l.weight.abs())
            .sum()
    };
    assert!(size(Some(Signal::Disgust)) > 0.6 * size(None));

    // The same trials with the original rule stay at chance.
    let mut old = learner();
    old.wiring.plasticity.growth = Growth::Loudest;
    trials(&mut old, &mut Random(5), 200, Some(RULE));
    assert!(trials(&mut old, &mut rng, 40, Some(RULE)) < 0.7);

    // Ten days of its own thoughts leave the conversation links alone.
    let before = spoken.to_vec();
    let end = b.body.minute + 10 * 1440;
    while b.body.minute < end {
        b.think(&Reflex);
        b.advance(15);
    }
    assert_eq!(b.circuit.grown()[0], before);
    let thought = &json!(b.circuit)["grown"]["thought"];
    assert!(thought["decisions"].as_u64().unwrap() > 300, "{thought}");
    rest(&mut b, 1);
    assert!(trials(&mut b, &mut rng, 40, Some(RULE)) > 0.9);

    // The rule can still be reversed.
    let swapped = Some([RULE[1], RULE[0]]);
    trials(&mut b, &mut rng, 160, swapped);
    assert!(trials(&mut b, &mut rng, 40, swapped) > 0.85);
}

#[test]
fn chance_rewards_grow_almost_nothing() {
    let mut b = learner();
    trials(&mut b, &mut Random(9), 600, None);
    assert!(b.circuit.updates() >= 500);
    assert!(b.circuit.grown().concat().len() <= 2);
    let mut old = learner();
    old.wiring.plasticity.growth = Growth::Loudest;
    trials(&mut old, &mut Random(9), 600, None);
    assert!(old.circuit.links().len() > 30);
}

#[test]
fn one_link_follows_the_published_arithmetic() {
    // One signal at a known place in its range, one action, no other links.
    let state = json!({
        "learning": true,
        "eligible": {
            "action": "reflect",
            "signals": {"disgust": 0.7, "external": 1.0},
            "grown": {"drive": {"disgust": 0.5}, "links": [], "resting": {}, "wonder": {}}
        },
        "grown": {"spoken": {
            "links": [{"from": "disgust", "to": "reflect", "weight": 0.2, "plastic": true}],
            "records": {"reflect": {"resting": 0.1, "chosen": 1, "evidence": {}}},
            "decisions": 1
        }}
    });
    let mut b = Brain {
        circuit: serde_json::from_value(state).unwrap(),
        last_action: Some(Action::Reflect),
        ..Brain::default()
    };
    b.execute(Command::Feedback { reward: 0.6 }, &Reflex)
        .unwrap();
    // expected 0.1 + 0.2·0.5 = 0.2, error 0.4, power 1 + 0.05 + 0.25 = 1.3
    let weight = 0.2 + 0.3 * 0.4 * 0.5 / 1.3;
    let resting = 0.1 + 0.1 * 0.4 / 1.3;
    let after = json!(b.circuit);
    let near = |v: &Value, x: f64| (v.as_f64().unwrap() - x).abs() < 1e-12;
    let spoken = &after["grown"]["spoken"];
    assert!(near(&spoken["links"][0]["weight"], weight), "{spoken}");
    assert!(near(&spoken["records"]["reflect"]["resting"], resting));
}

#[test]
fn a_neglected_action_regains_interest_in_thought_only() {
    let mut b = learner();
    for _ in 0..40 {
        b.think(&Reflex);
        rest(&mut b, 15);
    }
    let trace = b.wiring.limbic.autonomous(&b).links.unwrap();
    let wonder = trace.grown.unwrap().wonder;
    // Speech is impossible without a listener, so it was never chosen here:
    // 40 decisions without it give 0.8·40/1040.
    assert!((wonder[&Action::Respond] - 0.8 * 40. / 1040.).abs() < 1e-12);
    assert!(!wonder.contains_key(&Action::Orient));
    assert!(wonder.values().all(|x| *x <= 0.8 * 40. / 1040. + 1e-12));
    let reply = b.wiring.limbic.decide(&b, &Stimulus::parse("hello"));
    assert!(reply.links.unwrap().grown.unwrap().wonder.is_empty());
}

#[test]
fn a_circuit_that_cannot_learn_has_no_pull_towards_the_untried() {
    let mut b = learner();
    for _ in 0..40 {
        b.think(&Reflex);
        rest(&mut b, 15);
    }
    let pull = |b: &Brain| {
        let links = b.wiring.limbic.autonomous(b).links.unwrap();
        links.grown.unwrap().wonder.len()
    };
    assert!(pull(&b) > 5);
    // Nothing would reset the pull once the action is tried.
    let mut old = b.clone();
    old.wiring.plasticity.growth = Growth::Loudest;
    assert_eq!(pull(&old), 0);
    b.circuit.set_learning(false);
    assert_eq!(pull(&b), 0);
}

#[test]
fn a_reply_to_an_autonomous_message_trains_the_choice_to_reach_out() {
    let mut b = learner();
    b.circuit
        .link(Link {
            from: Signal::Internal,
            to: Action::Connect,
            weight: 1.,
            plastic: false,
        })
        .unwrap();
    assert_eq!(b.think(&Reflex).unwrap().action, Action::Connect);
    let payoff = |b: &Brain| {
        json!(b.circuit)["grown"]["thought"]["records"]["connect"]["resting"]
            .as_f64()
            .unwrap()
    };
    let before = payoff(&b);
    let reply = Stimulus {
        text: "Lovely to hear from you".into(),
        social: 0.9,
        ..Default::default()
    };
    b.perceive(reply, &Reflex).unwrap();
    assert!(payoff(&b) > before + 0.05);
}

#[test]
fn an_operator_can_reserve_or_remove_what_grew() {
    let mut rng = Random(5);
    let mut b = learner();
    trials(&mut b, &mut rng, 200, Some(RULE));
    let grown = b.circuit.grown()[0][0];
    b.circuit.unlink(grown.from, grown.to).unwrap();
    assert!(!b.circuit.grown()[0].contains(&grown));
    assert!(b.circuit.unlink(grown.from, grown.to).is_err());
    // A fixed zero weight keeps the pair from growing again.
    for to in [Action::Respond, Action::Reflect] {
        b.circuit
            .link(Link {
                from: Signal::Disgust,
                to,
                weight: 0.,
                plastic: false,
            })
            .unwrap();
    }
    trials(&mut b, &mut rng, 120, Some(RULE));
    assert!(
        b.circuit.grown()[0].iter().all(
            |l| l.from != Signal::Disgust || !matches!(l.to, Action::Respond | Action::Reflect)
        )
    );
    // Frozen circuits still act on what they know but stop changing.
    b.circuit.set_learning(false);
    let frozen = json!(b.circuit);
    trials(&mut b, &mut rng, 10, Some(RULE));
    assert_eq!(json!(b.circuit), frozen);
}

#[test]
fn state_is_bounded_restarts_exactly_and_is_checked_on_load() {
    let mut rng = Random(5);
    let mut b = learner();
    trials(&mut b, &mut rng, 120, Some(RULE));
    let bytes = serde_json::to_vec(&b.circuit).unwrap();
    assert!(bytes.len() < 64 * 1024, "{} bytes", bytes.len());
    let mut copy: Brain = serde_json::from_slice(&serde_json::to_vec(&b).unwrap()).unwrap();
    let (mut r1, mut r2) = (Random(3), Random(3));
    trials(&mut b, &mut r1, 20, Some(RULE));
    trials(&mut copy, &mut r2, 20, Some(RULE));
    assert_eq!(json!(b.circuit), json!(copy.circuit));

    // A circuit saved before pathways existed.
    let old = json!({"links":[{"from":"fear","to":"soothe","weight":0.4,"plastic":true}],
        "learning":true,"updates":3,"last":null,"eligible":null});
    let old: Circuit = serde_json::from_value(old).unwrap();
    assert!(old.learning() && old.links().len() == 1);
    assert!(old.grown().concat().is_empty());

    let good = json!(b.circuit);
    assert!(serde_json::from_value::<Circuit>(good.clone()).is_ok());
    let link = json!({"from":"fear","to":"soothe","weight":0.4,"plastic":true});
    for (pointer, bad) in [
        ("/grown/spoken/links", json!([link, link])),
        ("/grown/spoken/links/0/weight", json!(1.5)),
        ("/grown/spoken/links/0/plastic", json!(false)),
        ("/grown/spoken/links/0/to", json!("orient")),
        ("/grown/spoken/usual/joy/mean", json!(-0.1)),
        ("/grown/spoken/usual/joy/variance", json!(-1.)),
        ("/grown/spoken/records/respond/resting", json!(2.)),
        (
            "/grown/spoken/records/respond/evidence/joy/power",
            json!(-1.),
        ),
    ] {
        let mut state = good.clone();
        *state.pointer_mut(pointer).expect(pointer) = bad;
        assert!(
            serde_json::from_value::<Circuit>(state).is_err(),
            "{pointer}"
        );
    }
}

#[test]
fn new_brains_learn_in_daily_life_and_stay_fixed_in_experiments() {
    let dir = std::env::temp_dir().join(format!("pathways-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let start = |name: &str, args: &[&str]| -> bool {
        let state = dir.join(name);
        let status = std::process::Command::new(env!("CARGO_BIN_EXE_brain"))
            .arg("--state")
            .arg(&state)
            .args(args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .status()
            .unwrap();
        assert!(status.success());
        let saved: Brain = serde_json::from_slice(&std::fs::read(&state).unwrap()).unwrap();
        saved.circuit.learning()
    };
    let live = ["live", "--steps", "1"];
    assert!(start("daily", &live));
    assert!(!start("off", &["--learn", "off", "live", "--steps", "1"]));
    // A saved brain keeps its setting until told otherwise.
    assert!(!start("off", &live));
    assert!(start("off", &["--learn", "on", "live", "--steps", "1"]));
    assert!(start("off", &live));
    assert!(!start("study", &["demo"]));
    std::fs::remove_dir_all(&dir).unwrap();
}
