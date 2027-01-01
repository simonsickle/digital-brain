use brain::{
    Action, Brain, Command, Stimulus,
    cortex::Reflex,
    repl::{Circuit, Growth, Link, MAX_LINKS, Signal},
};
use serde_json::{Value, json};

fn fixed(from: Signal, to: Action, weight: f64) -> Link {
    Link {
        from,
        to,
        weight,
        plastic: false,
    }
}

#[test]
fn a_bias_is_the_bounded_sum_of_its_own_contributions() {
    let mut brain = Brain::default();
    let signals = [
        Signal::Energy,
        Signal::Control,
        Signal::Agency,
        Signal::Internal,
        Signal::External,
    ];
    for (i, from) in signals.into_iter().enumerate() {
        for (j, to) in brain::PLASTIC_ACTIONS.into_iter().enumerate() {
            if to != Action::Orient && (i + j) % 3 != 0 {
                let weight = ((i * 5 + j * 7) % 19) as f64 / 9. - 1.;
                brain.circuit.link(fixed(from, to, weight)).unwrap();
            }
        }
    }
    let trace = brain.wiring.limbic.autonomous(&brain).links.unwrap();
    for to in brain::PLASTIC_ACTIONS {
        let sum = trace
            .links
            .iter()
            .filter(|l| l.to == to)
            .fold(0., |x, l| x + trace.contribution(l));
        assert_eq!(trace.bias(to), sum.clamp(-1., 1.), "{to:?}");
    }
    assert_eq!(trace.bias(Action::Orient), 0.);
}

#[test]
fn a_signed_link_changes_real_choices_and_reports_the_original_inputs() {
    let mut brain = Brain::default();
    let unedited = brain.wiring.limbic.autonomous(&brain);
    assert!(unedited.links.is_none());
    assert_eq!(unedited.preferred, Action::Explore);
    let base = unedited
        .scores
        .iter()
        .find(|s| s.0 == Action::Reflect)
        .unwrap()
        .1;
    brain
        .circuit
        .link(fixed(Signal::Internal, Action::Reflect, 0.9))
        .unwrap();
    brain
        .circuit
        .link(fixed(Signal::Energy, Action::Reflect, 0.8))
        .unwrap();
    let energy = brain.body.energy;
    let turn = brain.think(&Reflex).unwrap();
    let decision = turn.decision.unwrap();
    assert_eq!(turn.action, Action::Reflect);
    assert_eq!(decision.preferred, Action::Reflect);
    let trace = decision.links.unwrap();
    assert_eq!(trace.signals[&Signal::Energy], energy);
    assert_eq!(trace.bias(Action::Reflect), 1.);
    assert_eq!(trace.bias(Action::Respond), 0.);
    assert_eq!(decision.scores[0].1, base + 1.);
    brain
        .circuit
        .unlink(Signal::Energy, Action::Reflect)
        .unwrap();
    brain
        .circuit
        .link(fixed(Signal::Internal, Action::Reflect, -0.9))
        .unwrap();
    assert_eq!(brain.circuit.links().len(), 1);
    assert_eq!(trace.bias(Action::Reflect), 1.);
    assert_ne!(
        brain.wiring.limbic.autonomous(&brain).preferred,
        Action::Reflect
    );
    assert_eq!(brain.circuit.updates(), 0);
}

#[test]
fn hard_gates_run_before_links_and_are_not_training_examples() {
    let mut b = Brain::default();
    b.circuit
        .link(fixed(Signal::External, Action::Soothe, 1.))
        .unwrap();
    b.circuit.set_learning(true);
    let preferred = b.wiring.limbic.decide(&b, &Stimulus::default()).preferred;
    assert_eq!(preferred, Action::Soothe);
    for (need, action) in [
        ("fatigue", Action::Rest),
        ("hunger", Action::Eat),
        ("thirst", Action::Drink),
    ] {
        let mut body = b.clone();
        match need {
            "fatigue" => body.body.energy = 0.,
            "hunger" => body.body.hunger = 1.,
            _ => body.body.thirst = 1.,
        }
        let choice = body.wiring.limbic.decide(&body, &Stimulus::default());
        assert_eq!(choice.gate, need);
        assert_eq!(choice.allowed, [action]);
        assert!(choice.links.is_none());
    }
    let alarm = b
        .perceive(
            Stimulus {
                text: "Hot!".into(),
                pain: 0.9,
                ..Default::default()
            },
            &Reflex,
        )
        .unwrap();
    assert!(alarm.reflex.interrupts);
    assert_eq!(alarm.action, Action::Orient);
    assert!(alarm.decision.unwrap().links.is_none());
    b.execute(Command::Feedback { reward: 1. }, &Reflex)
        .unwrap();
    assert_eq!(b.circuit.updates(), 0);
}

#[test]
fn creation_uses_pre_action_activations_and_signed_measured_rewards() {
    let mut b = Brain::default();
    b.wiring.plasticity.growth = Growth::Loudest;
    b.circuit.set_learning(true);
    let before = b.body.energy;
    let t = b.think(&Reflex).unwrap();
    assert_eq!(t.action, Action::Explore);
    assert!(t.decision.unwrap().links.unwrap().links.is_empty());
    assert!(b.body.energy < before);
    let first = b.circuit.links()[0];
    assert_eq!(first.from, Signal::Energy);
    assert!(first.plastic);
    let pulse = b.agency.reward.dopamine_pulse;
    assert!(pulse > 0.05);
    assert!((first.weight - 0.2 * pulse * before).abs() < 1e-12);
    assert_eq!(b.circuit.last_update().unwrap().changes[0].before, None);
    let mut roundtrip: Brain = serde_json::from_slice(&serde_json::to_vec(&b).unwrap()).unwrap();
    roundtrip
        .execute(Command::Feedback { reward: -1. }, &Reflex)
        .unwrap();
    assert_eq!(roundtrip.circuit.updates(), 2);
    assert!(roundtrip.circuit.links()[0].weight < first.weight);
    assert!(
        roundtrip
            .execute(Command::Feedback { reward: -1. }, &Reflex)
            .is_err()
    );
    let changed = roundtrip.circuit.last_update().unwrap();
    let total: f64 = changed
        .changes
        .iter()
        .map(|c| (c.after - c.before.unwrap_or_default()).abs())
        .sum();
    assert!(total <= 0.08 + 1e-12);
    assert!(
        changed
            .changes
            .iter()
            .filter(|c| c.before.is_none())
            .count()
            <= 1
    );
    assert_eq!(roundtrip.agency.adapter.updates, 0);
}

#[test]
fn only_eligible_plastic_links_receive_credit() {
    let mut b = Brain::default();
    let fixed_edge = fixed(Signal::Energy, Action::Respond, 0.3);
    let trainable = Link {
        plastic: true,
        ..fixed(Signal::External, Action::Respond, 0.2)
    };
    let other = Link {
        plastic: true,
        ..fixed(Signal::External, Action::Reflect, 0.1)
    };
    for link in [fixed_edge, trainable, other] {
        b.circuit.link(link).unwrap();
    }
    b.circuit.set_learning(true);
    let turn = b.perceive(Stimulus::parse("hello"), &Reflex).unwrap();
    assert_eq!(turn.action, Action::Respond);
    assert_eq!(b.circuit.updates(), 0);
    b.execute(Command::Feedback { reward: 1. }, &Reflex)
        .unwrap();
    assert_eq!(b.circuit.links()[0], fixed_edge);
    assert!(b.circuit.links()[1].weight > trainable.weight);
    assert_eq!(b.circuit.links()[2], other);
    b.perceive(Stimulus::parse("hello"), &Reflex).unwrap();
    b.circuit.unlink(other.from, other.to).unwrap();
    b.execute(Command::Feedback { reward: -1. }, &Reflex)
        .unwrap();
    assert_eq!(
        b.circuit.updates(),
        1,
        "an edit invalidates prior eligibility"
    );
    b.circuit.set_learning(false);
    b.think(&Reflex).unwrap();
    assert_eq!(b.circuit.updates(), 1);
}

#[test]
fn old_files_load_and_invalid_topologies_are_rejected_before_use() {
    let mut old = json!(Brain::default());
    old.as_object_mut().unwrap().remove("circuit");
    let legacy: Brain = serde_json::from_value(old).unwrap();
    assert!(legacy.circuit.links().is_empty() && !legacy.circuit.learning());
    let mut c = Circuit::default();
    assert!(
        c.link(fixed(Signal::Internal, Action::Orient, 0.1))
            .is_err()
    );
    for w in [f64::NAN, f64::INFINITY, 1.001, -1.001] {
        assert!(c.link(fixed(Signal::Internal, Action::Eat, w)).is_err());
    }
    assert!(c.links().is_empty());
    let edge = fixed(Signal::Fear, Action::Reflect, 0.5);
    for invalid in [
        json!({"links":[edge,edge]}),
        json!({"links":[{"from":"fear","to":"orient","weight":1.0}]}),
        json!({"links":[{"from":"fear","to":"reflect","weight":1.01}]}),
        json!({"links":[{"from":"text","to":"rest","weight":1.0}]}),
        json!({"learning":true,"eligible":{"action":"rest","signals":{"fear":1.2}}}),
        json!({"links":[],"code":"anything"}),
    ] {
        assert!(serde_json::from_value::<Circuit>(invalid).is_err());
    }
    let brain = Brain::default();
    let mut valid = Signal::read(&brain, false).into_keys().flat_map(|s| {
        brain::PLASTIC_ACTIONS
            .into_iter()
            .filter(|a| *a != Action::Orient)
            .map(move |a| fixed(s, a, 0.35))
    });
    for link in valid.by_ref().take(MAX_LINKS) {
        c.link(link).unwrap();
    }
    assert!(c.link(valid.next().unwrap()).is_err());
    let replacement = Link {
        weight: -1.,
        ..c.links()[0]
    };
    c.link(replacement).unwrap();
    assert_eq!(c.links()[0], replacement);
    assert_eq!(c.links().len(), MAX_LINKS);
    let mut full: Value = json!(c);
    full["links"]
        .as_array_mut()
        .unwrap()
        .push(json!(valid.next().unwrap()));
    assert!(serde_json::from_value::<Circuit>(full).is_err());
}
