use brain::{
    cortex::{Context, Cortex, Proposal, Reflex},
    *,
};
use serde_json::to_string;

fn item(text: &str, channel: Channel, mask: f64) -> Stimulus {
    Stimulus {
        text: text.into(),
        channel: Some(channel),
        mask,
        ..Stimulus::default()
    }
}

struct Never;
impl Cortex for Never {
    fn name(&self) -> &str {
        "panic"
    }
    fn propose(&self, _: &Context) -> anyhow::Result<Proposal> {
        panic!("no access")
    }
}
#[test]
fn masked_alarm_interrupts_without_transferring_identity() {
    let mut b = Brain::default();
    b.advance(1110);
    assert_ne!(b.body.stage, Stage::Awake);
    let mut s = item("Hiddenword", Channel::Sound, 1.);
    s.cue = "Hiddenword".into();
    s.speaker = "Hiddenword".into();
    s.senses.sound = 1.;
    let t = b.perceive(s, &Never).unwrap();
    assert!(t.reflex.interrupts);
    assert_eq!(b.body.stage, Stage::Awake);
    assert_eq!(t.action, Action::Orient);
    assert!(t.context.is_none() && t.reply.is_empty());
    assert!(b.introspect().focus.is_empty());
    assert!(!to_string(&b).unwrap().to_lowercase().contains("hiddenword"));
    assert!(!b.introspect().uncertainty.is_empty());
}
#[test]
fn a_losing_signal_can_raise_alarm_but_cannot_enter_memory() {
    let mut b = Brain::default();
    let mut hidden = item("nope123", Channel::Touch, 0.95);
    hidden.pain = 0.99;
    hidden.speaker = "nope123".to_owned();
    let t = b
        .perceive_scene(
            vec![item("new signal", Channel::Sight, 0.), hidden],
            &Reflex,
        )
        .unwrap();
    assert!(t.reflex.interrupts);
    assert_eq!(t.action, Action::Orient);
    assert_eq!(b.memory.working[0].text, "new signal");
    assert!(!to_string(&t).unwrap().contains("nope123"));
    assert!(!to_string(&b).unwrap().contains("nope123"));
}
#[test]
fn recurrence_can_promote_a_faint_signal() {
    let mut recurrent = Brain::default();
    let mut feed = recurrent.clone();
    feed.wiring.access.recurrence = false;
    let faint = item("a distant sound", Channel::Sound, 0.45);
    let t = recurrent.perceive(faint.clone(), &Reflex).unwrap();
    assert!(t.context.is_some());
    assert_eq!(recurrent.workspace.competition[0].activation.len(), 4);
    assert!(recurrent.workspace.competition[0].activation[0] < recurrent.wiring.access.threshold);
    assert!(!recurrent.introspect().uncertainty.is_empty());
    let t = feed.perceive(faint, &Never).unwrap();
    assert!(t.context.is_none());
    assert_eq!(feed.workspace.competition[0].activation.len(), 1);
    let mut isolated = Brain::default();
    isolated.wiring.access.broadcast = false;
    isolated
        .perceive(item("no trace", Channel::Sound, 0.), &Never)
        .unwrap();
    assert!(isolated.workspace.contents.is_empty() && isolated.memory.working.is_empty());
}
#[test]
fn attention_predicts_and_corrects_without_verbal_output() {
    let mut b = Brain::default();
    b.attend(Some(Channel::Sound));
    let mut lesioned = b.clone();
    lesioned.wiring.access.schema = false;
    let mut silent = b.clone();
    silent.wiring.access.report = false;
    let mut responses = [vec![], vec![], vec![]];
    for (i, agent) in [&mut b, &mut lesioned, &mut silent].into_iter().enumerate() {
        for _ in 0..12 {
            let scene = vec![
                item("lure", Channel::Sight, 0.),
                item("target", Channel::Sound, 0.18),
            ];
            let t = agent.perceive_scene(scene, &Reflex).unwrap();
            responses[i].push(t.context.unwrap().input);
        }
    }
    assert_eq!(responses[0][0], "lure");
    assert!(
        responses[0]
            .iter()
            .filter(|s| s.as_str() == "target")
            .count()
            >= 8
    );
    assert!(responses[1].iter().all(|s| s == "lure"));
    assert_eq!(responses[0], responses[2]);
    assert!(silent.introspect().focus.is_empty());
    assert!(b.workspace.schema.trials >= 10);
    assert!(b.workspace.schema.errors < b.workspace.schema.trials);
    assert!(b.workspace.history.len() <= 24);
    let original = to_string(&b).unwrap();
    for _ in 0..3 {
        b.execute(Command::Report, &Never).unwrap();
    }
    assert_eq!(to_string(&b).unwrap(), original);
    silent.wiring.access.report = true;
    assert_eq!(to_string(&silent).unwrap(), original);
}
#[test]
fn imagination_does_not_become_an_observation() {
    let mut b = Brain::default();
    b.execute(
        Command::Imagine {
            text: "saffron railway".into(),
            vividness: 1.,
        },
        &Never,
    )
    .unwrap();
    let r = b.introspect();
    assert_eq!(r.focus[0].origin, Origin::Imagination);
    assert!(r.description.contains("imagined"));
    assert!(b.memory.working.is_empty() && b.learning.active_features.is_empty());
    let t = b.think(&Reflex).unwrap();
    assert!(
        t.context.unwrap().signals["access"]
            .to_string()
            .contains("imagination")
    );
    b.advance(1440);
    assert!(b.memory.recall("saffron railway", 0., 3).is_empty());
    assert!(b.introspect().focus.is_empty());
}
#[test]
fn rem_and_retrieval_have_distinct_sources_and_gates() {
    let mut b = Brain::default();
    b.perceive(item("Lime square", Channel::Sight, 0.), &Reflex)
        .unwrap();
    assert_eq!(b.introspect().focus[0].origin, Origin::External);
    for _ in 0..1440 {
        b.advance(1);
        if b.body.stage == Stage::Nrem {
            break;
        }
    }
    assert_eq!(b.body.stage, Stage::Nrem);
    assert!(b.introspect().focus.is_empty());
    b.advance(70);
    assert_eq!(b.body.stage, Stage::Rem);
    assert_eq!(b.introspect().focus[0].origin, Origin::Replay);
    let count = b.memory.long_term[0].count;
    let t = b
        .perceive(item("no entry", Channel::Language, 0.), &Never)
        .unwrap();
    assert_eq!(t.source, "sleep gate");
    assert_eq!(b.memory.long_term[0].count, count);
    b.advance(470);
    assert_eq!(b.body.stage, Stage::Awake);
    let t = b
        .perceive(item("Remember Lime square", Channel::Language, 0.), &Reflex)
        .unwrap();
    assert!(b.workspace.has(Origin::Recall));
    assert!(
        t.context.unwrap().signals["access"]
            .to_string()
            .contains("recall")
    );
}
#[test]
fn forecast_is_made_before_action_and_improves_with_experience() {
    let mut b = Brain::default();
    let mut losses = vec![];
    for i in 0..20 {
        b.body.thirst = 0.48 + 0.05 * (i % 8) as f64;
        let predicted = b.embodiment.predict(Action::Drink, Embodiment::needs(&b));
        b.execute(
            Command::Care {
                action: Action::Drink,
            },
            &Reflex,
        )
        .unwrap();
        let p = b.embodiment.last.as_ref().unwrap();
        assert_eq!(p.expected, predicted);
        assert!((p.observed[0] - p.before[0] * 0.12).abs() < 1e-8);
        losses.push(p.maximum);
    }
    assert!(losses[0] > 0.4 && losses[19] < 0.01);
    assert!(b.learning.habits.is_empty());
    b.body.thirst = 0.71;
    let mut lesioned = b.clone();
    lesioned.wiring.access.forward_model = false;
    let action = |x: &Brain| x.wiring.limbic.decide(x, &Stimulus::default()).preferred;
    assert_eq!(action(&b), Action::Drink);
    assert_ne!(action(&lesioned), Action::Drink);
}
#[test]
fn input_bounds_and_roundtrip() {
    let mut b = Brain::default();
    b.attend(Some(Channel::Sight));
    for i in 0..50 {
        b.perceive(
            item(&format!("observation{i}"), Channel::Sight, 0.2),
            &Reflex,
        )
        .unwrap();
    }
    let state = to_string(&b).unwrap();
    let copy: Brain = serde_json::from_str(&state).unwrap();
    assert_eq!(to_string(&copy).unwrap(), state);
    for invalid in [
        vec![],
        vec![item("x", Channel::Touch, 0.); 9],
        vec![item("x", Channel::Touch, -0.1)],
    ] {
        assert!(b.perceive_scene(invalid, &Reflex).is_err());
        assert_eq!(to_string(&b).unwrap(), state);
    }
}
#[test]
fn counterfactual_probes_are_isolated_and_match_gain() {
    let mut b = Brain::default();
    b.attend(Some(Channel::Sight));
    let original = to_string(&b).unwrap();
    let probes = b.probe(0.2, 41).unwrap();
    assert_eq!(probes.len(), 6);
    assert_eq!(to_string(&b).unwrap(), original);
    let a = &probes[0];
    assert!((a.mean_gain - probes[1].mean_gain).abs() < 1e-9);
    assert_eq!(a.hits, probes[4].hits);
    assert!(a.hits > 0 && a.reports > 0);
    assert_eq!(probes[4].reports, 0);
    assert_eq!(probes[5].hits, 0);
}

#[test]
fn a_need_does_not_hide_the_answer_to_a_direct_question() {
    let mut b = Brain::default();
    b.execute(
        Command::Say {
            text: "The baker sells walnut bread on Tuesdays".into(),
        },
        &Reflex,
    )
    .unwrap();
    b.advance(2 * 1440);
    while b.body.stage != Stage::Awake {
        b.advance(15);
    }
    for loneliness in [0.1, 0.6, 1.] {
        let mut asked = b.clone();
        asked.body.loneliness = loneliness;
        (asked.body.thirst, asked.body.hunger) = (0.1, 0.1);
        let recalled = |text: &str| {
            let mut asked = asked.clone();
            asked.perceive(Stimulus::parse(text), &Reflex).unwrap();
            asked.workspace.has(Origin::Recall)
        };
        assert!(
            recalled("What does the baker sell on Tuesdays?"),
            "at loneliness {loneliness}"
        );
        // A passing remark still competes with the body.
        if loneliness == 1. {
            assert!(!recalled("The baker waved on Tuesdays"));
        }
    }
}
