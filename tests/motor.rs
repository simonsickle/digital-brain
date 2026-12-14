use brain::{
    Brain, Command, Stage, Stimulus,
    cortex::Reflex,
    motor::{Contact, Fusion, Movement, Rig},
};
use serde_json::json;

fn reach(b: &mut Brain, x: f64, rig: Rig) -> Movement {
    b.execute(
        Command::Reach {
            target: x,
            rig: Some(rig),
        },
        &Reflex,
    )
    .unwrap()
    .movement
    .unwrap()
}
fn same<T: serde::Serialize>(b: &T) -> serde_json::Value {
    serde_json::to_value(b).unwrap()
}

#[test]
fn commitment_is_ex_ante_and_an_observation_is_consumed_once() {
    let mut b = Brain::default();
    let r = b.reach(0.55).unwrap();
    assert_eq!(r.prediction, 0.55);
    assert_eq!(b.motor.pending.unwrap(), r);
    assert!(b.motor.last.is_none());
    let mut b: Brain = serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
    let v = Rig {
        gain: 0.6,
        ..Default::default()
    }
    .measure(r)
    .unwrap();
    let initial = same(&b);
    assert!(b.reach(0.2).is_err());
    for invalid in [
        Contact { id: r.id + 1, ..v },
        Contact {
            felt: f64::NAN,
            ..v
        },
        Contact { felt_sd: 0., ..v },
        Contact { seen: 1.05, ..v },
        Contact {
            asynchrony_ms: -2400.,
            ..v
        },
        Contact { delay_ms: -1., ..v },
    ] {
        assert!(b.contact(invalid).is_err());
        assert_eq!(same(&b), initial);
    }
    let m = b.contact(v).unwrap();
    assert_eq!(m.reach, r);
    assert!((m.prediction_error + 0.22).abs() < 1e-9);
    assert!(b.motor.gain < 1.);
    let after = same(&b);
    assert!(b.contact(v).is_err());
    assert_eq!(same(&b), after);
    assert_eq!(b.motor.observed, 1);
    assert!(b.last_action.is_none());
}

#[test]
fn coincident_signals_pull_perceived_position_toward_vision() {
    let mut b = Brain::default();
    let r = b.reach(0.15).unwrap();
    let observation = Rig {
        visual_shift: 0.11,
        ..Default::default()
    }
    .measure(r)
    .unwrap();
    let run = |v| b.clone().contact(v).unwrap();
    let sync = run(observation);
    let async_view = run(Contact {
        asynchrony_ms: 480.,
        ..observation
    });
    let noise = run(Contact {
        seen_sd: 0.38,
        ..observation
    });
    let other = run(Contact {
        seen: -0.91,
        ..observation
    });
    assert!(sync.common_cause > 0.8 && sync.drift > 0.06);
    assert!(async_view.common_cause < 0.03 && async_view.drift < 0.01);
    assert!(sync.drift > noise.drift);
    assert!(other.common_cause < 0.01 && other.drift.abs() < 1e-5);
    assert!(
        other.control > 0.8,
        "matching motion despite unrelated vision"
    );
    let mut mandatory = b.clone();
    mandatory.wiring.motor.fusion = Fusion::Always;
    let always = mandatory
        .contact(Contact {
            seen: -0.91,
            ..observation
        })
        .unwrap();
    assert!(always.drift.abs() > 0.55);
    assert_eq!(always.common_cause, other.common_cause);
    b.wiring.motor.fusion = Fusion::Proprioception;
    assert_eq!(b.contact(observation).unwrap().drift, 0.);
}

#[test]
fn achieving_a_goal_and_causing_a_movement_can_come_apart() {
    let mut timely = Brain::default();
    let mut late = timely.clone();
    let good = reach(&mut timely, 0.72, Rig::default());
    let unlikely = reach(
        &mut late,
        0.72,
        Rig {
            delay_ms: 820.,
            ..Default::default()
        },
    );
    assert_eq!(good.goal_match, unlikely.goal_match);
    assert_eq!(good.common_cause, unlikely.common_cause);
    assert_eq!(good.estimate, unlikely.estimate);
    assert!(good.control > 0.8 && unlikely.control < 0.01);
    assert!(timely.experience.agency > late.experience.agency);
    assert_eq!(
        timely.motor.last.unwrap().reward_error,
        late.motor.last.unwrap().reward_error
    );
    assert!(
        late.introspect()
            .uncertainty
            .iter()
            .any(|q| q.contains("control disagree"))
    );
    let t = late
        .perceive(Stimulus::parse("How was the movement?"), &Reflex)
        .unwrap();
    assert!(t.context.unwrap().signals.get("movement").is_some());
    late.advance(7);
    let t = late.perceive(Stimulus::parse("Hello"), &Reflex).unwrap();
    assert!(t.context.unwrap().signals.get("movement").is_none());
}

#[test]
fn feedback_cannot_outlive_an_interrupt_deadline_or_sleep() {
    let mut b = Brain::default();
    let r = b.reach(-0.5).unwrap();
    let frame = Rig::default().measure(r).unwrap();
    let mut late = b.clone();
    late.advance(3);
    assert!(late.contact(frame).is_err());
    assert_ne!(late.reach(0.).unwrap().id, r.id);
    let t = b
        .perceive(
            Stimulus {
                text: "sudden".into(),
                pain: 0.95,
                mask: 1.,
                ..Default::default()
            },
            &Reflex,
        )
        .unwrap();
    assert!(t.reflex.interrupts);
    assert!(b.contact(frame).is_err() && b.reach(0.).is_err());
    let mut sleeping = Brain::default();
    for _ in 0..1440 {
        if sleeping.body.stage != Stage::Awake {
            break;
        }
        sleeping.advance(1);
    }
    assert_ne!(sleeping.body.stage, Stage::Awake);
    assert!(sleeping.reach(0.2).is_err());
}

#[test]
fn adaptive_inverse_reduces_target_error_and_state_is_bounded() {
    let mut b = Brain::default();
    let mut frozen = b.clone();
    frozen.wiring.motor.adaptive = false;
    let rig = Rig {
        gain: 0.75,
        bias: 0.11,
        ..Default::default()
    };
    let mut adapted = 0.;
    let mut fixed = 0.;
    for j in 0..64 {
        let x = if j % 2 == 0 { 0.45 } else { -0.35 };
        let a = reach(&mut b, x, rig);
        let c = reach(&mut frozen, x, rig);
        if j >= 48 {
            adapted += (x - a.feedback.felt).abs();
            fixed += (x - c.feedback.felt).abs();
        }
    }
    assert!(adapted < 0.10 * fixed, "{adapted} vs {fixed}");
    assert_eq!(frozen.motor.gain, 1.);
    assert!((b.motor.gain - 0.75).abs() < 0.025);
    assert!((b.motor.bias - 0.11).abs() < 0.025);
    let [a, c, d] = b.motor.covariance;
    assert!(a * d > c * c && a > 0. && d > 0.);
    assert!(serde_json::to_string(&b.motor).unwrap().len() < 4000);
}

#[test]
fn rig_parameters_and_labels_do_not_enter_the_estimator() {
    let mut b = Brain::default();
    let before = same(&b);
    for rig in [
        Rig {
            gain: -1.,
            ..Default::default()
        },
        Rig {
            visual_shift: f64::NAN,
            ..Default::default()
        },
    ] {
        assert!(
            b.execute(
                Command::Reach {
                    target: 0.,
                    rig: Some(rig)
                },
                &Reflex
            )
            .is_err()
        );
        assert_eq!(same(&b), before);
    }
    assert!(
        serde_json::from_value::<Command>(
            json!({"op":"contact","observation":{"id":1,"felt":0.,"seen":0.,"real":true}})
        )
        .is_err()
    );
    let mut copy = b.clone();
    let a = reach(
        &mut b,
        0.5,
        Rig {
            gain: 0.5,
            ..Default::default()
        },
    );
    let c = reach(
        &mut copy,
        0.5,
        Rig {
            bias: -0.25,
            ..Default::default()
        },
    );
    assert_eq!(a, c);
    assert_eq!(same(&b), same(&copy));
}

fn practiced() -> Brain {
    let mut b = Brain::default();
    let rig = Rig {
        gain: 0.66,
        bias: 0.08,
        ..Default::default()
    };
    for i in 0..36 {
        reach(&mut b, if i % 2 == 0 { 0.5 } else { -0.46 }, rig);
    }
    b
}

#[test]
fn multiple_mappings_explain_a_sustained_change() {
    let mut b = practiced();
    let mut single = b.clone();
    single.wiring.motor.change_rate = 0.;
    let rig = Rig {
        gain: 1.33,
        bias: -0.08,
        ..Default::default()
    };
    let mut losses = [0.; 2];
    let mut peak: f64 = 0.;
    for i in 0..16 {
        let target = if i % 2 == 0 { 0.5 } else { -0.46 };
        for (k, agent) in [&mut b, &mut single].into_iter().enumerate() {
            let m = reach(agent, target, rig);
            if i >= 8 {
                losses[k] += (m.feedback.felt - target).abs();
            }
        }
        peak = peak.max(b.motor.recent_change);
    }
    assert!(
        peak > 0.8 && b.motor.recent_change < 0.2,
        "peak {peak}, end {}",
        b.motor.recent_change
    );
    assert!(losses[0] < 0.25 * losses[1], "{losses:?}");
    assert!(single.motor.candidates.is_empty());
    assert!(b.motor.gain > 1.25);
}

#[test]
fn interference_does_not_erase_a_learned_mapping() {
    let b = practiced();
    for delay_ms in [90., 720.] {
        let mut test = b.clone();
        let r = test.reach(0.45).unwrap();
        let v = Rig {
            delay_ms,
            ..Default::default()
        }
        .measure(r)
        .unwrap();
        let m = test
            .contact(Contact {
                felt: -0.95,
                seen: -0.97,
                ..v
            })
            .unwrap();
        assert!(m.control < 0.01);
        assert!((test.motor.gain - b.motor.gain).abs() < 0.03);
        assert!(test.motor.recent_change < 0.12);
        let next = test.reach(-0.44).unwrap();
        assert!((next.command * 0.66 + 0.08 - next.target).abs() < 0.02);
    }
}

#[test]
fn posterior_is_bounded_and_survives_reloading() {
    let mut b = practiced();
    for i in 0..1024 {
        let rig = Rig {
            gain: if i % 73 < 40 { 0.65 } else { 1.5 },
            bias: 0.12 * (i as f64).cos(),
            ..Default::default()
        };
        // Exercise the estimator independently of circadian transitions.
        let r = b.reach(0.5 * (i as f64).sin()).unwrap();
        b.contact(rig.measure(r).unwrap()).unwrap();
        let m = &b.motor;
        assert!(m.candidates.len() <= 6);
        assert!((m.candidates.iter().map(|x| x.mass).sum::<f64>() - 1.).abs() < 1e-10);
        let [p, q, r] = m.covariance;
        assert!(p * r > q * q);
        assert!((0.0..=1.).contains(&m.recent_change));
    }
    let mut copy: Brain = serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
    let left = b.reach(0.3).unwrap();
    let right = copy.reach(0.3).unwrap();
    assert!((left.command - right.command).abs() < 1e-10);
    let mut old = same(&b);
    old.as_object_mut().unwrap().remove("motor");
    old["wiring"].as_object_mut().unwrap().remove("motor");
    let migrated: Brain = serde_json::from_value(old).unwrap();
    assert_eq!(migrated.motor.issued, 0);
    assert!(migrated.wiring.motor.change_rate > 0.);
}
