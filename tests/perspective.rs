use brain::{cortex::Reflex, *};

fn imagine(b: &mut Brain, text: &str) {
    b.execute(
        Command::Imagine {
            text: text.into(),
            vividness: 1.,
        },
        &Reflex,
    )
    .unwrap();
}
fn see(b: &mut Brain, text: &str, mask: f64) -> Turn {
    b.perceive(
        Stimulus {
            text: text.into(),
            channel: Some(Channel::Sight),
            mask,
            ..Default::default()
        },
        &Reflex,
    )
    .unwrap()
}

#[test]
fn identical_cues_have_identical_posterior_without_text_or_labels() {
    let model = SourceModel::default();
    let x = EvidenceSample {
        signal: 0.9,
        intention: 0.1,
    };
    let y = EvidenceSample {
        signal: 0.9,
        intention: 0.95,
    };
    assert!(model.estimate(x) > 0.68 && model.estimate(y) < 0.32);
    let mut b = Brain::default();
    see(&mut b, "Indigo", 0.);
    let p = b.attribute("indigo").unwrap();
    assert_eq!(p.judgment, Judgment::Perceived);
    for name in ["Copper", "I imagined a blue hat.", "I am entirely made up."] {
        let mut other = Brain::default();
        see(&mut other, name, 0.);
        assert_eq!(other.attribute(name).unwrap().p_external, p.p_external);
    }
}

#[test]
fn wrong_self_report_cannot_corrupt_the_observation_log() {
    let mut b = Brain::default();
    b.wiring.access.intention_cue = false;
    imagine(&mut b, "A bright violet lake");
    let mistaken = b.attribute("A bright violet lake").unwrap();
    assert_eq!(mistaken.judgment, Judgment::Perceived);
    assert!(b.introspect().description.contains("perceived"));
    assert_eq!(b.introspect().focus[0].origin, Origin::Imagination);
    assert!(b.memory.working.is_empty());
    b.advance(1500);
    assert!(b.memory.long_term.is_empty());
    assert!(b.memory.recall("violet lake", 0., 3).is_empty());
    assert_eq!(b.perspective.model.graded, 1);
    assert!(b.perspective.model.brier().unwrap() > 0.5);
}
#[test]
fn imagined_then_seen_is_more_ambiguous_than_seeing_alone() {
    let mut b = Brain::default();
    let mut clean = b.clone();
    imagine(&mut b, "Jade");
    assert_eq!(b.attribute("Jade").unwrap().judgment, Judgment::Imagined);
    clean.advance(1);
    let t = see(&mut b, "Jade", 0.);
    let pure = see(&mut clean, "Jade", 0.);
    let v = b.perspective.impressions.last().unwrap();
    let w = clean.perspective.impressions.last().unwrap();
    assert!(v.p_external < w.p_external);
    assert_eq!(b.memory.working.len(), 1);
    assert!(v.cues.signal >= w.cues.signal);
    assert!(v.cues.intention > w.cues.intention);
    assert!(t.context.unwrap().effort.difficulty >= pure.context.unwrap().effort.difficulty);
    b.advance(15);
    see(&mut b, "Jade", 0.);
    let report = b.attribute("Jade").unwrap();
    assert_eq!(report.matches, 3);
    assert_eq!(report.judgment, Judgment::Conflicting);
    assert_eq!(report.p_external, None);
    assert_eq!(
        b.attribute("quartz").unwrap().judgment,
        Judgment::Unavailable
    );
}
#[test]
fn uncertainty_changes_effort_without_changing_reflex() {
    let mut b = Brain::default();
    let mut lesion = b.clone();
    lesion.wiring.access.source_monitor = false;
    let t = see(&mut b, "a pale silhouette", 0.5);
    let u = see(&mut lesion, "a pale silhouette", 0.5);
    assert_eq!(u.reflex, t.reflex);
    let c = t.context.unwrap();
    assert!(c.signals["source_uncertain"].is_object());
    assert!(c.effort.difficulty > u.context.unwrap().effort.difficulty);
    assert_eq!(
        b.attribute("a pale silhouette").unwrap().judgment,
        Judgment::Uncertain
    );
    assert!(lesion.attribute("a pale silhouette").is_err());
}
#[test]
fn labels_are_delayed_and_history_is_bounded() {
    let mut b = Brain::default();
    let base = b.perspective.model.weights;
    for i in 0..65 {
        imagine(&mut b, &format!("Image {i}"));
        see(&mut b, &format!("Seen {i}"), 0.1);
    }
    assert_eq!(b.perspective.impressions.len(), 48);
    assert_eq!(b.perspective.model.graded, 0);
    assert_eq!(b.perspective.model.weights, base);
    let saved = serde_json::to_vec(&b).unwrap();
    let mut copy: Brain = serde_json::from_slice(&saved).unwrap();
    b.advance(1440);
    copy.advance(1440);
    assert_eq!(
        serde_json::to_vec(&b).unwrap(),
        serde_json::to_vec(&copy).unwrap()
    );
    assert_eq!(b.perspective.model.graded, 128);
    assert_ne!(b.perspective.model.weights, base);
    assert!(b.perspective.model.brier().unwrap().is_finite());
    let before = serde_json::to_string(&b).unwrap();
    assert_eq!(
        b.execute(
            Command::Source {
                text: "Seen 64".into()
            },
            &Reflex
        )
        .unwrap()
        .attribution
        .unwrap()
        .matches,
        1
    );
    assert_eq!(serde_json::to_string(&b).unwrap(), before);
}

#[test]
fn uncertain_agent_requests_one_new_observation_and_respects_alarms() {
    let mut b = Brain::default();
    see(&mut b, "A patch of blue", 0.5);
    assert!(b.perspective.inquiry.is_some());
    b.body.alarm = 1.;
    let urgent = b.think(&Reflex).unwrap();
    assert_eq!(urgent.action, Action::Orient);
    b.body.alarm = 0.;
    let t = b.think(&Reflex).unwrap();
    assert_eq!(t.action, Action::Reflect);
    assert_eq!(t.audit.unwrap().route, "inquiry");
    assert!(t.reply.contains("A patch of blue"));
    assert_eq!(b.memory.working.len(), 1);
    assert_eq!(b.perspective.impressions.len(), 1);
    let t = b.think(&Reflex).unwrap();
    assert_ne!(t.audit.unwrap().route, "inquiry");
    see(&mut b, "A patch of blue", 0.);
    assert!(b.perspective.inquiry.is_none());
    assert_eq!(b.memory.working.len(), 2);
}
#[test]
fn self_check_preserves_a_valid_proof_despite_negative_feedback() {
    let mut b = Brain::default();
    let cortex = reason::Router {
        fast: Box::new(Reflex),
        deep: None,
    };
    let first = b.perceive(Stimulus::parse("3 * 4"), &cortex).unwrap();
    assert_eq!(first.reply, "12");
    b.execute(Command::Grade { correct: false }, &cortex)
        .unwrap();
    let checked = b.execute(Command::Think, &cortex).unwrap().turn.unwrap();
    assert_eq!(checked.reply, "12");
    assert!(checked.context.unwrap().reconsidering());
    assert_eq!(checked.audit.unwrap().evidence, Evidence::Exact);
    assert!(!b.monitor.review.as_ref().unwrap().changed);
    assert_eq!(b.memory.working.len(), 1);
    let next = b.think(&cortex).unwrap();
    assert!(!next.context.unwrap().reconsidering());
}

struct Check;
impl cortex::Cortex for Check {
    fn name(&self) -> &str {
        "test"
    }
    fn propose(&self, c: &cortex::Context) -> anyhow::Result<cortex::Proposal> {
        let reply = if c.reconsidering() {
            assert!(!serde_json::to_string(c).unwrap().contains("first_attempt"));
            assert!(c.recent.is_empty() && c.recalled.is_empty());
            "second_attempt"
        } else {
            "first_attempt"
        };
        Ok(cortex::Proposal {
            action: c.preferred,
            reply: reply.into(),
        })
    }
    fn infer(&self, c: &cortex::Context) -> anyhow::Result<Answer> {
        Ok(Answer {
            proposal: self.propose(c)?,
            audit: Audit::new("test", Evidence::Unchecked, 1),
        })
    }
}
#[test]
fn revisiting_is_blind_bounded_and_updates_dialogue_only_after_a_grade() {
    let mut b = Brain::default();
    let question = "Compute a careful answer to a long question.";
    b.perceive(Stimulus::parse(question), &Check).unwrap();
    b.execute(Command::Grade { correct: false }, &Check)
        .unwrap();
    let t = b.execute(Command::Think, &Check).unwrap().turn.unwrap();
    assert_eq!(t.reply, "second_attempt");
    assert_eq!(b.memory.working[0].reply, "first_attempt");
    assert!(b.monitor.unresolved);
    let before = b.monitor.review.clone().unwrap();
    assert!(before.changed);
    assert!(!b.think(&Check).unwrap().context.unwrap().reconsidering());
    assert_eq!(b.monitor.review.as_ref().unwrap().minute, before.minute);
    b.execute(Command::Grade { correct: true }, &Check).unwrap();
    assert_eq!(b.memory.working[0].reply, "second_attempt");
    assert_eq!(b.memory.working[0].text, question);
    assert_eq!(b.memory.working.len(), 1);
    assert!(!b.monitor.unresolved);
}

#[test]
fn first_person_questions_retrieve_estimates_without_new_input() {
    let mut b = Brain::default();
    imagine(&mut b, "A soft melody.");
    let original = serde_json::to_string(&b).unwrap();
    for question in [
        "Did you imagine a soft melody?",
        "What did you feel about “a soft melody”?",
    ] {
        let result = b
            .execute(
                Command::Say {
                    text: question.into(),
                },
                &Reflex,
            )
            .unwrap();
        assert!(result.turn.is_none());
        assert_eq!(result.attribution.unwrap().judgment, Judgment::Imagined);
    }
    assert_eq!(serde_json::to_string(&b).unwrap(), original);
}
