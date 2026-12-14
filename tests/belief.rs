use brain::{
    Action, Brain, Command, Evidence, Stimulus,
    belief::{Basis, PerspectiveMode::*, Story, question, solve_text},
    cortex::Reflex,
    reason::Router,
};
const SETUP: &str = "Mara entered the studio. Leon entered the studio. The key is in the bowl.";
const MOVE: &str = "Leon moved the key to the desk.";
fn query(s: &Story, q: &str) -> Option<String> {
    s.answer(&question(q).unwrap(), Witnesses)
        .map(|v| v.at.clone())
}

#[test]
fn absent_observers_do_not_automatically_update() {
    for (prefix, view) in [("", "desk"), ("Mara left the studio.", "bowl")] {
        let mut s = Story::default();
        s.extend(&format!("{SETUP} {prefix} {MOVE}"), Witnesses)
            .unwrap();
        for (q, key) in [
            ("Where is the key?", "desk"),
            ("Where was the key at first?", "bowl"),
            ("Where will Leon look for the key?", "desk"),
            ("Where does Mara think the key is?", view),
            (
                "Where does Leon think that Mara searches for the key?",
                view,
            ),
            ("Where does Mara believe Leon will look for the key?", view),
        ] {
            assert_eq!(query(&s, q).as_deref(), Some(key), "{q}");
        }
        assert!(query(&s, "Where would Nic look for the key?").is_none());
    }
}

#[test]
fn reentry_can_diverge_from_an_absent_observers_second_order_view() {
    let story = format!(
        "{SETUP} Mara exited the studio. {MOVE} Leon left the studio. Mara entered the studio."
    );
    let mut s = Story::default();
    s.extend(&story, Witnesses).unwrap();
    assert_eq!(
        query(&s, "Where will Mara look for the key?").unwrap(),
        "desk"
    );
    assert_eq!(
        query(&s, "Where does Leon think Mara will look for the key?").unwrap(),
        "bowl"
    );
    assert_eq!(
        query(&s, "Where does Mara think Leon would look for the key?").unwrap(),
        "bowl"
    );
    let rotated = story
        .replace("Mara", "Rachel")
        .replace("Leon", "Mara")
        .replace("Rachel", "Leon");
    assert_eq!(
        solve_text(
            &format!("{rotated} Where does Mara believe Leon will search for the key?"),
            Witnesses
        )
        .unwrap()
        .reply,
        "bowl"
    );
    s.extend("Leon entered the studio.", Witnesses).unwrap();
    assert_eq!(
        query(&s, "Where does Leon think Mara will look for the key?").unwrap(),
        "desk"
    );
}

#[test]
fn private_messages_change_beliefs_not_objects_or_bystanders() {
    let mut s = Story::default();
    s.extend(&format!("{SETUP} Pen entered the studio. Mara privately told Leon that the key is in the drawer."),Witnesses).unwrap();
    assert_eq!(query(&s, "Where is the key now?").unwrap(), "bowl");
    let q = question("Where would Leon look for the key?").unwrap();
    let v = s.answer(&q, Witnesses).unwrap();
    assert_eq!(v.at, "drawer");
    assert_eq!(v.basis, Basis::Told);
    assert_eq!(
        query(&s, "Where does Mara believe Leon would search for the key?").unwrap(),
        "drawer"
    );
    assert_eq!(
        query(&s, "Where does Pen think Leon would look for the key?").unwrap(),
        "bowl"
    );
    assert_eq!(
        query(&s, "Where does Mara think the key is?").unwrap(),
        "bowl"
    );
}
#[test]
fn unknown_or_contradictory_events_are_atomic() {
    let mut s = Story::default();
    s.extend(SETUP, Witnesses).unwrap();
    let before = s.clone();
    for bad in [
        "Mara left the studio. Mara moved the key to the rug.",
        "Mara exited the cellar.",
        "Leon moved the key to the sofa. Except on Tuesdays.",
        "Mara claimed the key was in the desk.",
        "Lee entered the loft. Pat entered the loft. The coin is in the box.",
    ] {
        assert!(s.extend(bad, Witnesses).is_err(), "{bad}");
        assert_eq!(s, before);
    }
    s.extend(
        "Lee entered the loft. Pat entered the loft. The coin is in the box in the loft.",
        Witnesses,
    )
    .unwrap();
    assert!(query(&s, "Where does Mara think the coin is?").is_none());
    assert_eq!(
        query(&s, "Where would Lee look for the coin?").unwrap(),
        "box"
    );
}

#[test]
fn ongoing_scenario_obeys_attention_and_can_prompt_one_private_reflection() {
    let mut b = Brain::default();
    let r = Router {
        fast: Box::new(Reflex),
        deep: None,
    };
    let say = |b: &mut Brain, text: &str| b.perceive(Stimulus::parse(text), &r).unwrap();
    let t = say(&mut b, &format!("Story: {SETUP} Mara left the studio."));
    assert_eq!(t.source, "story");
    let before = b.story.clone();
    b.perceive(
        Stimulus {
            text: format!("Continue story: {MOVE}"),
            mask: 1.,
            ..Default::default()
        },
        &r,
    )
    .unwrap();
    b.execute(
        Command::Imagine {
            text: format!("Continue story: {MOVE}"),
            vividness: 1.,
        },
        &r,
    )
    .unwrap();
    assert_eq!(b.story, before);
    say(&mut b, &format!("Continue story: {MOVE}"));
    let t = say(&mut b, "In the story, where will Mara look for the key?");
    assert_eq!(t.reply, "bowl");
    assert_eq!(t.audit.unwrap().evidence, Evidence::Exact);
    assert_eq!(say(&mut b, "In the story, where is the key?").reply, "desk");
    let mut persisted: Brain = serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
    let old = persisted.story.clone();
    // Seeing a sentence immediately after imagining it is a conflicting
    // source cue. The model first asks for another observation. This
    // question does not tell any participant what happened in the story.
    let inquiry = persisted.think(&r).unwrap();
    assert_eq!(inquiry.source, "source monitor");
    assert!(inquiry.reply.contains("unsure"));
    assert_eq!(persisted.story, old);
    let t = persisted.think(&r).unwrap();
    assert_eq!(t.action, Action::Reflect);
    assert!(
        t.reply.contains("Mara") && t.reply.contains("bowl") && t.reply.contains("desk"),
        "{}",
        t.reply
    );
    assert_eq!(persisted.story.people, old.people);
    assert_ne!(persisted.think(&r).unwrap().source, "perspective");
    let mut emergency = b;
    emergency.body.alarm = 1.;
    assert_eq!(emergency.think(&r).unwrap().action, Action::Orient);
}

#[test]
fn inline_query_with_tracked_input_is_transactional() {
    let mut b = Brain::default();
    let t = b
        .perceive(
            Stimulus::parse(&format!(
                "Story: {SETUP} Where would Mara look for the key?"
            )),
            &Reflex,
        )
        .unwrap();
    assert_eq!(t.reply, "bowl");
    let before = b.story.clone();
    let t = b
        .perceive(
            Stimulus::parse(
                "Continue story: Leon moved the key to the room. Leon left the observatory.",
            ),
            &Reflex,
        )
        .unwrap();
    assert_eq!(t.audit.unwrap().evidence, Evidence::Insufficient);
    assert_eq!(b.story, before);
}

#[test]
fn location_statements_preserve_roles_and_irrelevant_witnesses_do_not_transfer_knowledge() {
    for person in [
        "",
        "Dev entered the hall. ",
        "Dev entered the studio. ",
        "Dev entered the studio. Dev left the studio. ",
    ] {
        let story = format!(
            "Mara is in the studio. Leon entered the studio. The key is in the bowl. Mara left the studio. {person}{MOVE}"
        );
        let mut s = Story::default();
        s.extend(&story, Witnesses).unwrap();
        assert_eq!(
            query(&s, "Where does Leon think Mara will look for the key?").unwrap(),
            "bowl"
        );
        assert_eq!(
            query(&s, "Where does Mara think Leon will look for the key?").unwrap(),
            "bowl"
        );
        assert_eq!(query(&s, "Where is the key?").unwrap(), "desk");
        assert_eq!(s.objects.len(), 1);
    }
}
