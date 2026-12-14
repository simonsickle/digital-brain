use brain::{cortex::*, reason::*, *};
use serde_json::json;

fn event(text: &str) -> Stimulus {
    Stimulus {
        text: text.into(),
        ..Default::default()
    }
}
#[test]
fn same_event_different_lived_histories() {
    let mut safe = Brain::default();
    let mut wary = Brain::default();
    let cue = Stimulus {
        cue: "chime".into(),
        ..event("A familiar chime")
    };
    for _ in 0..5 {
        safe.perceive(
            Stimulus {
                reward: 0.9,
                ..cue.clone()
            },
            &Reflex,
        )
        .unwrap();
        wary.perceive(
            Stimulus {
                threat: 0.94,
                ..cue.clone()
            },
            &Reflex,
        )
        .unwrap();
        safe.advance(60);
        wary.advance(60);
    }
    let a = safe.perceive(cue.clone(), &Reflex).unwrap();
    let b = wary.perceive(cue, &Reflex).unwrap();
    assert!(safe.experience.prediction > 0.65 && wary.experience.prediction < -0.7);
    assert_ne!(safe.experience.tone(), wary.experience.tone());
    assert!(safe.experience.valence > wary.experience.valence);
    assert!(safe.body.heart_bpm < wary.body.heart_bpm);
    assert_ne!(a.action, b.action);
}
#[test]
fn social_evaluation_hurts_and_repairs() {
    let mut b = Brain::default();
    b.perceive(event("hello"), &Reflex).unwrap();
    let mut control = b.clone();
    let t = b
        .perceive(
            Stimulus {
                embarrassment: 0.9,
                social: -0.5,
                ..event("Nobody laughed")
            },
            &Reflex,
        )
        .unwrap();
    control.perceive(event("Nobody laughed"), &Reflex).unwrap();
    assert_eq!(t.action, Action::Repair);
    assert!(b.experience.social_pain > 0.8 && b.experience.shame > 0.5);
    assert!(b.body.heart_bpm > control.body.heart_bpm && b.control < control.control);
    let p = b.experience.social_pain;
    b.perceive(
        Stimulus {
            social: 1.,
            ..event("It is okay")
        },
        &Reflex,
    )
    .unwrap();
    assert!(b.experience.social_pain < p);
}
#[test]
fn grief_persists_and_a_reminder_can_reactivate_it() {
    let mut b = Brain::default();
    let t = b
        .perceive(
            Stimulus {
                loss: 1.,
                cue: "Ash".into(),
                ..event("Ash died")
            },
            &Reflex,
        )
        .unwrap();
    assert_eq!(t.action, Action::Mourn);
    assert_eq!(b.experience.rituals, 1);
    b.advance(650);
    let before = b.experience.yearning;
    assert!(b.experience.grief > 0.4);
    let mut other = b.clone();
    b.perceive(event("Ash"), &Reflex).unwrap();
    other.perceive(event("ordinary"), &Reflex).unwrap();
    assert!(b.experience.yearning > before + 0.15 && b.affect.sadness > other.affect.sadness);
}
#[test]
fn time_and_effort_change_with_body_and_task() {
    let mut b = Brain::default();
    let s =
        Stimulus::parse("Think carefully. If I double an amount, then add 7, what is the result?");
    let high = Effort::allocate(&b, &s, Action::Respond);
    assert_eq!(high.passes, 2);
    assert!(Effort::allocate(&b, &event("hello"), Action::Respond).tokens < high.tokens);
    assert_eq!(Effort::allocate(&b, &s, Action::Orient).passes, 1);
    b.advance(895);
    assert_eq!(b.body.stage, Stage::Awake);
    let low = Effort::allocate(&b, &s, Action::Respond);
    assert!(low.tokens < high.tokens);
}
#[test]
fn priority_conflict_and_rewiring() {
    let mut b = Brain::default();
    let s = Stimulus {
        senses: Senses {
            sight: 1.,
            sound: 1.,
            imbalance: 1.,
            ..Default::default()
        },
        pain: 0.88,
        ..event("collision")
    };
    assert_eq!(b.wiring.reflex.decide(&s).kind, ReflexKind::Withdraw);
    b.wiring = serde_json::from_value(
        json!({"reflex":{"withdraw":0.9},"limbic":{"bias":{"explore":0.85}}}),
    )
    .unwrap();
    b.wiring.validate().unwrap();
    assert_eq!(b.wiring.reflex.decide(&s).kind, ReflexKind::Brace);
    assert_eq!(
        b.perceive(event("hello"), &Reflex).unwrap().action,
        Action::Explore
    );
    assert_eq!(b.perceive(s, &Reflex).unwrap().action, Action::Orient);
    b.wiring.reflex.blink = -1.;
    assert!(b.wiring.validate().is_err());
    assert!(serde_json::from_str::<Wiring>(r#"{"reflex":{"typo":0.1}}"#).is_err());
}
#[test]
fn autonomous_life_creates_teaches_and_respects_sleep() {
    let mut b = Brain::default();
    b.agency.plastic = true;
    let mut asleep = 0;
    for _ in 0..300 {
        let sleeping = b.body.stage != Stage::Awake;
        let t = b.execute(Command::Think, &Reflex).unwrap().turn;
        if sleeping {
            assert!(t.is_none());
            asleep += 1;
        }
        b.advance(14);
    }
    assert!(asleep > 50);
    assert_eq!(b.turns, 0);
    assert!(b.memory.long_term.is_empty());
    assert!(b.agency.adapter.updates > 0);
    let x = &b.experience;
    assert!(!x.works.is_empty() && !x.descendants.is_empty());
    let child = &x.descendants[0];
    assert!(child.visits.iter().sum::<u64>() > 7);
    assert!(x.descendants.len() <= 4);
    assert!(b.agency.visits[0] > b.agency.visits[1]);
    assert!(x.works.contains(&child.inheritance));
}
#[test]
fn different_worlds_learn_different_preferences() {
    let mut a = Brain::default();
    a.wiring.limbic.bias.insert(Action::Explore, 0.9);
    let mut b = a.clone();
    b.agency.payoffs = [-0.45, 0.55, 0.15];
    for brain in [&mut a, &mut b] {
        for _ in 0..90 {
            brain.execute(Command::Think, &Reflex).unwrap();
        }
    }
    assert!(a.agency.visits[0] > a.agency.visits[1] * 3);
    assert!(b.agency.visits[1] > b.agency.visits[0] * 3);
}
#[test]
fn plasticity_is_bounded_reversible_and_optional() {
    let mut b = Brain::default();
    let mut c = b.clone();
    b.agency.plastic = true;
    for brain in [&mut b, &mut c] {
        brain.perceive(event("hello"), &Reflex).unwrap();
        brain
            .execute(Command::Feedback { reward: 1. }, &Reflex)
            .unwrap();
    }
    assert_eq!(c.agency.adapter.updates, 0);
    assert!(b.agency.adapter.coefficients[0] > 0.);
    let t = b.perceive(event("hi"), &Reflex).unwrap();
    let model = Chat::new(
        "http://127.0.0.1:8099/v1/chat/completions".into(),
        "qwen".into(),
        true,
    )
    .unwrap();
    let req = model.request(&t.context.unwrap());
    assert_eq!(req["lora"][0]["scale"], b.agency.adapter.coefficients[0]);
    b.execute(Command::Rollback, &Reflex).unwrap();
    assert_eq!(b.agency.adapter.coefficients, [0.; 13]);
    for _ in 0..200 {
        b.execute(Command::Think, &Reflex).unwrap();
    }
    assert!(b.agency.adapter.coefficients.iter().all(|x| x.abs() <= 3.));
}
#[test]
fn image_and_audio_transduction() {
    let s = sensors::decode(b"P6\n1 1\n255\n\xff\0\0").unwrap();
    assert!(s.text.contains("red"));
    assert!((s.senses.sight - 0.2126).abs() < 0.001);
    let mut wav = std::io::Cursor::new(Vec::new());
    let mut w = hound::WavWriter::new(
        &mut wav,
        hound::WavSpec {
            channels: 1,
            sample_rate: 8000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )
    .unwrap();
    w.write_sample(32767_i16).unwrap();
    w.finalize().unwrap();
    let s = sensors::decode(wav.get_ref()).unwrap();
    assert_eq!(ReflexModel::default().decide(&s).kind, ReflexKind::Startle);
    assert!(sensors::decode(b"RIFFgarbage").is_err());
}
#[test]
fn arithmetic_verifies_only_its_domain() {
    assert_eq!(calculate("What is (743 * 89) + 400 / 5?"), Some(66207));
    assert_eq!(calculate("2 - -3 * 4"), Some(14));
    for bad in [
        "1/0",
        "3/2",
        "hello",
        "2 2+2",
        "2+3 kg",
        "9+9999999999999999999999999999999999999999999999999",
    ] {
        assert!(calculate(bad).is_none());
    }
}

#[test]
fn ordinary_language_picks_up_personal_meaning() {
    let mut a = Brain::default();
    let mut b = a.clone();
    for (brain, sign) in [(&mut a, 1.), (&mut b, -1.)] {
        for _ in 0..7 {
            brain
                .perceive(event("An afternoon at Marigold"), &Reflex)
                .unwrap();
            brain
                .execute(Command::Feedback { reward: sign }, &Reflex)
                .unwrap();
            brain.advance(90);
        }
        brain.advance(900);
        brain.perceive(event("Marigold"), &Reflex).unwrap();
    }
    assert!(a.experience.prediction > 0.65 && b.experience.prediction < -0.65);
    assert!(a.experience.valence > 0. && b.experience.valence < 0.);
    assert_ne!(a.experience.tone(), b.experience.tone());
    assert_ne!(a.last_action, b.last_action);
}

#[test]
fn association_alone_changes_experience_on_identical_body() {
    let mut good = Brain::default();
    let mut bad = Brain::default();
    for (teacher, reward) in [(&mut good, 1.), (&mut bad, -1.)] {
        for _ in 0..6 {
            teacher.perceive(event("Marigold"), &Reflex).unwrap();
            teacher
                .execute(Command::Feedback { reward }, &Reflex)
                .unwrap();
        }
    }
    let mut a = Brain::default();
    let mut b = a.clone();
    a.learning.associations = good.learning.associations;
    b.learning.associations = bad.learning.associations;
    let probe = event("Marigold");
    a.perceive(probe.clone(), &Reflex).unwrap();
    b.perceive(probe, &Reflex).unwrap();
    assert!(a.experience.prediction > 0.6 && b.experience.prediction < -0.6);
    let strength = |b: &Brain, name: &str| {
        b.experience
            .blend()
            .into_iter()
            .find(|p| p.0 == name)
            .unwrap()
            .1
    };
    assert_eq!(a.experience.tone(), "curious");
    assert_eq!(b.experience.tone(), "curious");
    assert!(strength(&a, "content") > strength(&b, "content"));
    assert!(strength(&b, "apprehensive") > strength(&a, "apprehensive"));
    println!(
        "reward {:?} / penalty {:?}",
        a.experience.blend(),
        b.experience.blend()
    );
    assert!(a.experience.valence > b.experience.valence && a.body.heart_bpm < b.body.heart_bpm);
}
