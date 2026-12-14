use brain::{
    Action, Aspect, Brain, Command, Expression, Factor, Situation, Stimulus, Subject,
    cortex::Reflex, repl::Signal,
};
use serde_json::{from_value, to_value};

fn hear(b: &mut Brain, text: &str) -> brain::Turn {
    b.execute(
        Command::Say {
            text: text.to_owned(),
        },
        &Reflex,
    )
    .unwrap()
    .turn
    .unwrap()
}

#[test]
fn common_losses_do_not_create_personal_bereavements() {
    for text in [
        "I lost my keys.",
        "My phone died.",
        "I lost to my friend.",
        "My laptop is dead.",
        "I lost a race.",
        "We lost in the playoffs.",
        "My brother and I lost the game.",
        "I lost my wallet.",
        "I lost my sister in a crowd.",
        "My sister lost her phone.",
        "I lost contact with my uncle.",
        "Our cat died in the game.",
    ] {
        let mut b = Brain::default();
        let t = hear(&mut b, text);
        assert_ne!(t.action, Action::Mourn, "{text}");
        assert!(!t.reply.contains("your loss"), "{text}");
        assert_eq!(b.experience.grief, 0., "{text}");
        assert_eq!(b.experience.yearning, 0.);
        assert!(b.experience.reminder.is_empty());
    }
}
#[test]
fn a_disclosure_is_separate_from_an_event_in_the_agents_own_life() {
    let mut b = Brain::default();
    let t = hear(&mut b, "I lost my sister.");
    let c = t.context.unwrap();
    assert_eq!(c.signals["other"]["situation"], "bereavement");
    assert_eq!(c.signals["other"]["subject"], "speaker");
    assert_eq!(t.action, Action::Connect);
    assert!(t.reply.contains("your loss"));
    let x = &b.experience;
    assert!(x.concern > 0.3 && x.valence < 0.);
    assert_eq!(x.grief, 0.);
    assert_eq!(x.shame, 0.);
    assert_eq!(x.social_pain, 0.);
    assert_eq!(b.body.pain, 0.);
    assert_eq!(b.learning.reward_error, 0.);
    assert_eq!(
        b.experience.belonging,
        Brain::default().experience.belonging
    );
    let r = b.self_report(Aspect::Feelings, None).explanation.unwrap();
    let social = r
        .factors
        .iter()
        .find(|e| e.factor == Factor::Social)
        .unwrap();
    assert!(social.contribution.concern > 0.3);
    assert_eq!(social.without.concern, 0.);
    let previous = x.concern;
    b.advance(60);
    assert!(b.experience.concern < previous && b.experience.concern > 0.);
    for text in [
        "Our cat died.",
        "Your father passed away.",
        "We lost our friend.",
    ] {
        let mut direct = Brain::default();
        let t = hear(&mut direct, text);
        assert_eq!(t.action, Action::Mourn, "{text}");
        assert!(direct.experience.grief > 0.4);
        assert_eq!(direct.experience.concern, 0.);
        assert!(!t.reply.contains("your loss"));
    }
}
#[test]
fn hypothetical_questions_and_local_negation_do_not_assert_loss_or_shame() {
    for text in [
        "If our cat died, what would happen?",
        "My mother hasn't died.",
        "Your brother is not dead.",
        "I am not embarrassed.",
        "My father was never humiliated.",
        "Your joke wasn't awkward.",
        "Who died?",
        "In the story, our dog died.",
        "I imagine what it would be like if my mother died.",
        "Imagine we lost our mother.",
    ] {
        let s = Stimulus::parse(text);
        assert!(s.expression.is_none(), "{text}");
        assert_eq!(s.loss, 0., "{text}");
        assert_eq!(s.embarrassment, 0., "{text}");
    }
}

#[test]
fn embarrassment_and_repair_depend_on_who_was_evaluated() {
    for text in [
        "I felt embarrassed at work.",
        "My joke was awkward.",
        "She was humiliated.",
        "My sister was embarrassed.",
    ] {
        let mut b = Brain::default();
        let t = hear(&mut b, text);
        assert!(b.experience.concern > 0.12, "{text}");
        assert_eq!(b.experience.shame, 0.);
        assert_ne!(t.action, Action::Repair);
        assert!(!t.reply.contains("try again"));
    }
    for text in [
        "Your joke was awkward.",
        "That was cringe.",
        "My friend said your joke was embarrassing.",
    ] {
        let mut b = Brain::default();
        let t = hear(&mut b, text);
        assert!(
            b.experience.social_pain > 0.5 && b.experience.shame > 0.2,
            "{text}"
        );
        assert_eq!(t.action, Action::Repair);
        assert_eq!(b.experience.concern, 0.);
    }
}

#[test]
fn closeness_can_change_resonance_without_spending_trust() {
    let receive = |trust, gain| {
        let mut b = Brain::default();
        b.learning.trust.insert("friend".into(), trust);
        b.wiring.limbic.empathy_gain = gain;
        let s = Stimulus {
            speaker: "friend".into(),
            ..Stimulus::parse("I miss my dad.")
        };
        assert_eq!(s.social, 0.);
        b.perceive(s, &Reflex).unwrap();
        assert_eq!(b.learning.trust["friend"], trust);
        assert_eq!(b.experience.social_pain, 0.);
        let r = b.self_report(Aspect::Feelings, None).explanation.unwrap();
        let sum = r
            .factors
            .iter()
            .map(|e| e.contribution.concern)
            .sum::<f64>();
        assert!((sum + r.neutral.concern - r.experienced.concern).abs() < 1e-13);
        assert_eq!(
            Signal::read(&b, false)[&Signal::Concern],
            b.experience.concern
        );
        b.experience.concern
    };
    let trusted = receive(0.95, 1.);
    let distant = receive(0., 1.);
    assert!(trusted > distant + 0.1 && distant > 0.);
    assert_eq!(receive(0.95, 0.), 0.);
}
#[test]
fn another_persons_good_news_does_not_pay_the_agent() {
    let mut b = Brain::default();
    let t = hear(&mut b, "I won a prize.");
    assert_eq!(
        t.context.unwrap().signals["other"]["situation"],
        "celebration"
    );
    assert!(b.experience.resonance > 0. && b.experience.valence > 0.);
    assert_eq!(b.affect.dominant(), "joy");
    assert_eq!(b.learning.reward_error, 0.);
    assert_eq!(b.experience.concern, 0.);
}
#[test]
fn structured_readings_override_text_and_alarm_always_wins() {
    let mut b = Brain::default();
    let direct = Stimulus {
        text: "I lost my keys.".into(),
        loss: 1.,
        ..Default::default()
    };
    b.perceive(direct, &Reflex).unwrap();
    assert!(b.experience.grief > 0.);
    let mut s = Stimulus {
        text: "The visitor looks upset".into(),
        pain: 0.9,
        expression: Some(Expression {
            subject: Subject::Other,
            situation: Situation::Distress,
            intensity: 0.8,
        }),
        ..Default::default()
    };
    let mut urgent = Brain::default();
    let t = urgent.perceive(s.clone(), &Reflex).unwrap();
    assert_eq!(t.action, Action::Orient);
    assert!(t.reflex.interrupts);
    assert!(t.context.unwrap().signals.get("other").is_none());
    s.expression.as_mut().unwrap().intensity = 1.1;
    assert!(s.validate().is_err());
    s.expression.as_mut().unwrap().intensity = f64::NAN;
    assert!(s.validate().is_err());
    b.wiring.limbic.empathy_gain = -0.1;
    assert!(b.wiring.validate().is_err());
}

#[test]
fn old_snapshots_load_with_neutral_social_state() {
    let mut b = Brain::default();
    hear(&mut b, "A quiet afternoon.");
    let mut v = to_value(&b).unwrap();
    for (path, field) in [
        ("/experience", "concern"),
        ("/experience", "resonance"),
        ("/appraisal/before", "concern"),
        ("/appraisal/signals", "other"),
        ("/appraisal", "disclosure"),
        ("/wiring/limbic", "empathy_gain"),
    ] {
        v.pointer_mut(path)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .remove(field)
            .unwrap();
    }
    let restored: Brain = from_value(v).unwrap();
    assert_eq!(restored.experience.concern, 0.);
    assert_eq!(restored.wiring.limbic.empathy_gain, 1.);
    restored
        .appraisal
        .unwrap()
        .validate(restored.body.minute)
        .unwrap();
}

#[test]
fn a_person_can_connect_concern_to_a_policy_without_overriding_reflexes() {
    let mut b = Brain::default();
    b.circuit
        .link(brain::repl::Link {
            from: Signal::Concern,
            to: Action::Connect,
            weight: 1.,
            plastic: true,
        })
        .unwrap();
    let t = hear(&mut b, "I miss my friend.");
    let d = t.decision.unwrap();
    let trace = d.links.unwrap();
    assert!(trace.signals[&Signal::Concern] > 0.2);
    assert_eq!(trace.signals[&Signal::SocialPain], 0.);
    assert_eq!(trace.bias(Action::Connect), trace.signals[&Signal::Concern]);
    let alarm = b
        .perceive(
            Stimulus {
                text: "a loud sound".into(),
                threat: 1.,
                ..Default::default()
            },
            &Reflex,
        )
        .unwrap();
    let d = alarm.decision.unwrap();
    assert_eq!(d.preferred, Action::Orient);
    assert!(d.links.is_none());
}

#[test]
fn masked_social_cues_cannot_enter_the_self_model() {
    let mut b = Brain::default();
    let s = Stimulus {
        mask: 1.,
        ..Stimulus::parse("I lost my best friend.")
    };
    let t = b.perceive(s, &Reflex).unwrap();
    assert!(t.context.is_none());
    assert_eq!(b.experience.concern, 0.);
    assert_eq!(b.experience.resonance, 0.);
    assert!(b.appraisal.is_none());
}
