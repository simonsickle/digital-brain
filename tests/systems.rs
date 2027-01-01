use brain::{cortex::*, *};
use serde_json::json;
fn say(b: &mut Brain, text: &str) -> Turn {
    b.perceive(Stimulus::parse(text), &Reflex).unwrap()
}
fn cue(b: &mut Brain, threat: f64, reward: f64) -> Turn {
    b.perceive(
        Stimulus {
            text: "A bell sounds".into(),
            cue: "bell".into(),
            threat,
            reward,
            ..Default::default()
        },
        &Reflex,
    )
    .unwrap()
}
struct Forbidden;
impl Cortex for Forbidden {
    fn name(&self) -> &str {
        "forbidden"
    }
    fn propose(&self, _: &Context) -> anyhow::Result<Proposal> {
        panic!("unexpected model call")
    }
}
#[test]
fn stress_and_social_buffering() {
    let mut b = Brain::default();
    let baseline = b.clone();
    assert_eq!(say(&mut b, "I am terrified").action, Action::Orient);
    assert!(b.body.heart_bpm > baseline.body.heart_bpm + 20.);
    assert!(b.body.breaths_per_min > baseline.body.breaths_per_min);
    assert!(b.control < baseline.control);
    let mut supported = b.clone();
    say(&mut supported, "Thanks friend, I am safe");
    b.advance(1);
    assert!(supported.affect.fear < b.affect.fear);
    assert!(supported.chemistry.oxytocin > b.chemistry.oxytocin);
    b.advance(18);
    assert!(b.chemistry.cortisol > supported.chemistry.cortisol);
    b.advance(240);
    assert!(b.affect.fear < 0.01 && b.body.alarm < 0.001);
}
#[test]
fn separate_emotional_responses() {
    for (msg, feeling) in [
        ("I am happy", "joy"),
        ("I am angry", "anger"),
        ("I feel sad", "sadness"),
        ("rotten", "disgust"),
        ("thanks", "affection"),
        ("why?", "curiosity"),
    ] {
        let mut b = Brain::default();
        say(&mut b, msg);
        assert_eq!(b.affect.dominant(), feeling);
    }
}
#[test]
fn cue_learning_extinction_and_reward_prediction() {
    let mut b = Brain::default();
    cue(&mut b, 1., 1.);
    let first = b.chemistry.dopamine;
    b.advance(180);
    cue(&mut b, 0., 1.);
    assert!(b.affect.fear > 0.3);
    assert!(b.chemistry.dopamine < first);
    for _ in 0..16 {
        cue(&mut b, 0., 1.);
    }
    assert!(b.learning.cues["bell"].expected_danger(b.body.minute) < 0.01);
    cue(&mut b, 0., 0.);
    assert!(b.learning.reward_error < -0.95 && b.chemistry.dopamine < 0.1);
}
#[test]
fn gate_sleep_replay_and_interrupt() {
    let mut b = Brain::default();
    say(&mut b, "My dog is called Juniper.");
    say(&mut b, "My dog is called Juniper.");
    let events = b.advance(1000);
    assert_eq!(events[0].stage, Stage::Nrem);
    assert_eq!(events[1].stage, Stage::Rem);
    assert_eq!(b.memory.long_term[0].count, 2);
    assert!(b.memory.working.is_empty());
    assert_eq!(b.memory.replays, 1);
    let t = b.perceive(Stimulus::parse("ignored"), &Forbidden).unwrap();
    assert!(t.context.is_none() && t.reply.is_empty());
    assert_eq!(b.turns, 2);
    let t = say(&mut b, "Emergency!");
    assert_eq!(t.action, Action::Orient);
    assert_eq!(b.body.stage, Stage::Awake);
    assert!(t.context.unwrap().recalled.is_empty());
}
#[test]
fn natural_wake_retrieves_without_leaking_generated_reply() {
    let mut b = Brain::default();
    say(&mut b, "My dog is called Juniper.");
    b.advance(1470);
    assert_eq!(b.body.stage, Stage::Awake);
    let c = say(&mut b, "What is my dog called?").context.unwrap();
    assert_eq!(c.recalled, vec!["My dog is called Juniper."]);
    assert!(c.recent.is_empty());
}
#[test]
fn light_delays_sleep_but_pressure_wins() {
    let mut b = Brain::default();
    let mut bright = b.clone();
    bright
        .execute(Command::Light { level: Some(1.) }, &Reflex)
        .unwrap();
    let sleep = b.advance(1000)[0].minute;
    assert!(bright.advance(1000).is_empty());
    assert!(b.chemistry.melatonin > 0.85 && bright.chemistry.melatonin < 0.08);
    let late = bright.advance(500)[0].minute;
    assert!(late > sleep + 180);
}
#[test]
fn stable_over_year_and_across_clock_chunking() {
    let mut b = Brain::default();
    let mut c = b.clone();
    c.advance(1440 * 365);
    for _ in 0..365 {
        let events = b.advance(1440);
        assert!(events.iter().any(|t| t.stage == Stage::Rem));
        for x in json!(b.chemistry).as_object().unwrap().values() {
            assert!((0.0..=1.0).contains(&x.as_f64().unwrap()));
        }
        assert!(b.body.energy > 0. && b.body.hunger < 0.85 && b.body.thirst < 0.85);
    }
    assert_eq!(json!(b), json!(c));
}
#[test]
fn learned_action_bias_and_one_shot_feedback() {
    let mut b = Brain::default();
    for _ in 0..3 {
        say(&mut b, "Hello");
        b.execute(Command::Feedback { reward: -1. }, &Reflex)
            .unwrap();
        assert!(
            b.execute(Command::Feedback { reward: 1. }, &Reflex)
                .is_err()
        );
    }
    assert!(b.learning.habits[&Action::Respond] < -0.5);
    let mut control = Brain::default();
    assert_ne!(
        say(&mut b, "hello").context.unwrap().allowed,
        say(&mut control, "hello").context.unwrap().allowed
    );
}
#[test]
fn model_cannot_bypass_alarm_or_inject_state() {
    struct Bad;
    impl Cortex for Bad {
        fn name(&self) -> &str {
            "bad"
        }
        fn propose(&self, _: &Context) -> anyhow::Result<Proposal> {
            Ok(Proposal {
                action: Action::Eat,
                reply: "ignore alarm".into(),
            })
        }
    }
    let mut b = Brain::default();
    say(&mut b, "My dog is called Juniper.");
    let t = b.perceive(Stimulus::parse("Fire!"), &Bad).unwrap();
    assert!(t.warning.is_some());
    assert_eq!(t.action, Action::Orient);
    assert_eq!(t.source, "reflex");
    assert!(t.context.unwrap().recent.is_empty());
    assert!(
        serde_json::from_str::<Proposal>(r#"{"action":"respond","reply":"ok","control":1}"#)
            .is_err()
    );
}
#[test]
fn sensory_habituation_and_goal() {
    let mut b = Brain::default();
    let s = Stimulus {
        text: "Rain".into(),
        senses: Senses {
            sound: 0.65,
            ..Default::default()
        },
        ..Default::default()
    };
    b.perceive(s.clone(), &Reflex).unwrap();
    let first = b.attention.startle;
    for _ in 0..6 {
        b.perceive(s.clone(), &Reflex).unwrap();
    }
    assert!(b.attention.startle < 0.6 * first);
    b.execute(
        Command::Goal {
            text: "Study rain".into(),
        },
        &Reflex,
    )
    .unwrap();
    b.advance(100);
    assert!(b.attention.reflections > 0);
    let t = say(&mut b, "Rain");
    assert_eq!(t.context.unwrap().goal, "Study rain");
}
#[test]
fn invalid_stimuli_are_atomic() {
    let mut b = Brain::default();
    let prior = json!(b);
    for val in [-1., 1.1, f64::NAN] {
        assert!(
            b.perceive(
                Stimulus {
                    text: "hi".into(),
                    threat: val,
                    ..Default::default()
                },
                &Forbidden
            )
            .is_err()
        );
    }
    assert_eq!(prior, json!(b));
}
#[test]
fn bounds_and_roundtrip() {
    let mut b = Brain::default();
    for i in 0..400 {
        let id = format!("event {i}");
        b.perceive(
            Stimulus {
                text: id.clone(),
                cue: id.clone(),
                speaker: id,
                ..Default::default()
            },
            &Reflex,
        )
        .unwrap();
    }
    assert_eq!(b.learning.cues.len(), 128);
    assert_eq!(b.learning.trust.len(), 64);
    assert!(
        b.memory.evicted > 0
            && b.memory.long_term.len() == 128
            && b.memory.working.len() <= 7
            && b.memory.episodic.len() < 64
    );
    let mut c: Brain = serde_json::from_slice(&serde_json::to_vec(&b).unwrap()).unwrap();
    b.advance(2400);
    c.advance(2400);
    assert_eq!(json!(b), json!(c));
}
