use brain::{
    Action, Aspect, Brain, Command, Factor, FeelingReport, Feelings, Stage, Stimulus,
    cortex::Reflex, live::Live,
};
use serde_json::{from_value, to_string, to_value};

fn report(b: &Brain) -> FeelingReport {
    b.self_report(Aspect::Feelings, None).explanation.unwrap()
}

fn event() -> Stimulus {
    Stimulus {
        text: "private message".into(),
        speaker: "private speaker".into(),
        cue: "private cue".into(),
        ..Stimulus::default()
    }
}

fn effect(r: &FeelingReport, f: Factor) -> &brain::appraisal::Effect {
    r.factors.iter().find(|v| v.factor == f).unwrap()
}

#[test]
fn contributions_reconstruct_every_dimension_under_interactions() {
    // Saturated, partial and conflicting combinations. No session reuse.
    for i in 0..128u32 {
        let at = |k| f64::from(i & (1u32 << k) != 0u32);
        let mut b = Brain::default();
        b.body.hunger = 0.8;
        b.experience.yearning = 0.28;
        b.experience.valence = -0.32;
        b.experience.shame = 0.35;
        b.experience.social_pain = 0.12;
        b.learning.trust.insert(event().speaker, 0.75);
        b.affect.affection = 0.62;
        b.affect.mood = -0.6;
        b.last_action = Some(Action::Create);
        let s = Stimulus {
            social: 0.4 - 1.3 * at(0),
            embarrassment: 0.34 * at(0),
            novelty: at(1),
            threat: 0.91 * at(2),
            obstacle: 0.4 * at(3),
            loss: at(4),
            pain: 0.45 * at(5),
            reward: at(6) - 0.45,
            ..event()
        };
        let before = Feelings::from(&b.experience);
        b.perceive(s, &Reflex).unwrap();
        b.appraisal.unwrap().validate(b.body.minute).unwrap();
        let r = report(&b);
        assert_eq!(r.before, before);
        assert_eq!(r.current, Feelings::from(&b.experience));
        for (j, base) in r.neutral.values().into_iter().enumerate() {
            let sum = r
                .factors
                .iter()
                .map(|f| f.contribution.values()[j])
                .sum::<f64>();
            assert!(
                (base + sum - r.experienced.values()[j]).abs() < 1e-12,
                "condition {i} axis {j}"
            );
        }
    }
}

#[test]
fn removing_one_factor_agrees_with_a_real_alternate_event() {
    let mut base = Brain::default();
    base.learning.trust.insert(event().speaker, 0.7);
    base.affect.mood = -0.3;
    let mut real = base.clone();
    let mut s = Stimulus {
        social: -0.56,
        embarrassment: 0.12,
        obstacle: 0.36,
        reward: 0.28,
        ..event()
    };
    real.perceive(s.clone(), &Reflex).unwrap();
    s.social = 0.;
    s.embarrassment = 0.;
    base.perceive(s, &Reflex).unwrap();
    let r = report(&real);
    let social = effect(&r, Factor::Social);
    assert_eq!(social.without, report(&base).experienced);
    assert!(social.contribution.social_pain > 0.1);
    assert!(social.contribution.valence < 0.);
    assert_eq!(effect(&r, Factor::Loss).contribution, Feelings::default());
    // Trust changes the impact of social news, so the shared attribution
    // and the conditional difference need not be the same.
    let conditional = r.experienced.social_pain - social.without.social_pain;
    assert!((conditional - social.contribution.social_pain).abs() > 0.01);
}

#[test]
fn the_same_present_input_can_recall_an_opposite_past() {
    let train = |reward| {
        let mut b = Brain::default();
        for _ in 0..5 {
            b.perceive(Stimulus { reward, ..event() }, &Reflex).unwrap();
        }
        b.perceive(event(), &Reflex).unwrap();
        report(&b)
    };
    let good = train(0.8);
    let bad = train(-0.8);
    assert!(effect(&good, Factor::History).contribution.valence > 0.1);
    assert!(effect(&bad, Factor::History).contribution.valence < -0.1);
    assert_eq!(
        effect(&bad, Factor::Reward).contribution,
        Feelings::default()
    );
}

#[test]
fn an_old_loss_can_be_recalled_without_reporting_a_new_one() {
    let mut b = Brain::default();
    b.perceive(
        Stimulus {
            loss: 0.95,
            ..event()
        },
        &Reflex,
    )
    .unwrap();
    b.advance(150);
    b.perceive(event(), &Reflex).unwrap();
    let r = report(&b);
    assert!(r.neutral.grief > 0.25);
    assert_eq!(effect(&r, Factor::Loss).contribution.grief, 0.);
    assert!(effect(&r, Factor::Loss).contribution.yearning > 0.);
    b.advance(35);
    let later = report(&b);
    assert_eq!(later.elapsed, r.elapsed + 35);
    assert_eq!(later.experienced, r.experienced);
    assert!(later.current.yearning < later.experienced.yearning);
}

#[test]
fn introspection_is_read_only_and_preserves_speech_and_credit() {
    let mut b = Brain::default();
    let mut live = Live::default();
    assert!(b.self_report(Aspect::Feelings, None).explanation.is_none());
    let (_, job) = live
        .step(
            &mut b,
            Command::Say {
                text: "Was that awkward?".into(),
            },
            true,
        )
        .unwrap();
    let state = to_string(&b).unwrap();
    let (out, pending) = live
        .step(
            &mut b,
            Command::Say {
                text: "Why did you feel that way?".into(),
            },
            true,
        )
        .unwrap();
    assert!(pending.is_none() && out.turn.is_none());
    assert!(out.self_report.unwrap().description.contains("social pain"));
    assert_eq!(state, to_string(&b).unwrap());
    assert!(live.receive(&mut b, job.unwrap().speak(&Reflex).unwrap()));
    b.execute(Command::Grade { correct: true }, &Reflex)
        .unwrap();
    assert_eq!(b.self_model.recent.len(), 1);
}

#[test]
fn hidden_inputs_and_sleep_do_not_create_reports() {
    let mut b = Brain::default();
    b.perceive(
        Stimulus {
            mask: 1.,
            pain: 1.,
            ..event()
        },
        &Reflex,
    )
    .unwrap();
    assert!(b.appraisal.is_none());
    b.perceive(event(), &Reflex).unwrap();
    let trace = to_string(&b.appraisal).unwrap();
    assert!(!trace.contains("private"));
    b.perceive(
        Stimulus {
            mask: 1.,
            loss: 1.,
            ..event()
        },
        &Reflex,
    )
    .unwrap();
    assert_eq!(to_string(&b.appraisal).unwrap(), trace);
    for stage in [Stage::Rem, Stage::Nrem, Stage::Awake] {
        b.body.stage = stage;
        b.wiring.access.report = stage != Stage::Awake;
        let r = b.self_report(Aspect::Feelings, None);
        assert!(!r.available && r.explanation.is_none())
    }
}

#[test]
fn snapshots_are_optional_bounded_and_validated() {
    let mut b = Brain::default();
    b.perceive(event(), &Reflex).unwrap();
    let mut saved = to_value(&b).unwrap();
    assert!(to_string(&saved["appraisal"]).unwrap().len() < 1536);
    let restored: Brain = from_value(saved.clone()).unwrap();
    assert_eq!(report(&restored).experienced, report(&b).experienced);
    let mut invalid = saved.clone();
    invalid["appraisal"]["signals"]["loss"] = 2.into();
    let invalid: Brain = from_value(invalid).unwrap();
    assert!(invalid.appraisal.unwrap().validate(b.body.minute).is_err());
    assert!(b.appraisal.unwrap().validate(0).is_err());
    saved.as_object_mut().unwrap().remove("appraisal");
    let previous: Brain = from_value(saved).unwrap();
    assert!(
        previous
            .self_report(Aspect::Feelings, None)
            .explanation
            .is_none()
    );
}
