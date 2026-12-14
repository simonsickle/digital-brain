use brain::{
    Action, Brain, Command, Evidence, Stage, Stimulus, Turn,
    cortex::{Context, Cortex, Proposal, Reflex},
    live::Live,
    research::{Permission, Provider},
};

fn tell(b: &mut Brain, speaker: &str, text: &str) -> Turn {
    let mut stimulus = Stimulus::parse(text);
    stimulus.speaker = speaker.to_owned();
    b.perceive(stimulus, &Reflex).unwrap()
}
fn say(text: &str) -> Command {
    Command::Say { text: text.into() }
}
fn check(b: &mut Brain, speaker: &str, q: &str, value: &str) {
    let turn = tell(b, speaker, q);
    assert_eq!(turn.source, "personal", "{turn:?}");
    let audit = turn.audit.unwrap();
    assert_eq!(audit.calls, 0);
    assert_eq!(audit.evidence, Evidence::Cited, "{q} {}", turn.reply);
    assert!(
        turn.reply.starts_with(value),
        "{} {:?}",
        turn.reply,
        audit.checks
    );
    assert_eq!(audit.checks.len(), 1);
}
#[test]
fn same_words_have_separate_speakers_even_after_compaction() {
    let mut b = Brain::default();
    for (speaker, value) in [("Lin", "Luna"), ("Jo", "Luna"), ("Kai", "Fern")] {
        tell(&mut b, speaker, &format!("My dog's name is {value}."));
    }
    let q = "What is my dog called?";
    check(&mut b, "Lin", q, "Luna");
    check(&mut b, "Kai", "What's the name of my dog?", "Fern");
    b.advance(1500);
    assert_eq!(b.body.stage, Stage::Awake);
    assert_eq!(
        b.memory
            .long_term
            .iter()
            .filter(|m| m.gist == "My dog's name is Luna.")
            .count(),
        2
    );
    let mut b: Brain = serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
    check(&mut b, "Jo", q, "Luna");
    check(&mut b, "Kai", "What is my dog’s name?", "Fern");
    let t = tell(&mut b, "Lee", q);
    assert_eq!(t.audit.unwrap().evidence, Evidence::Insufficient);
    let json = serde_json::to_string(&t.context).unwrap();
    assert!(!json.contains("Luna") && !json.contains("Fern"), "{json}");
    assert!(b.notebook.gaps().is_empty());
}

#[test]
fn direct_corrections_resolve_disagreement_and_survive_reordering() {
    let mut b = Brain::default();
    let q = "What is my favourite fruit?";
    tell(
        &mut b,
        "",
        "Remember that my favorite fruit is a persimmon.",
    );
    check(&mut b, "", q, "a persimmon");
    tell(&mut b, "", "My favorite fruit is plum.");
    let r = tell(&mut b, "", q);
    assert_eq!(r.audit.unwrap().evidence, Evidence::Disagreement);
    assert!(r.reply.contains("persimmon") && r.reply.contains("plum"));
    tell(&mut b, "", "Actually, my favorite fruit is kiwi.");
    b.advance(1500);
    tell(&mut b, "", "My favourite fruit is kiwi.");
    check(&mut b, "", q, "kiwi");
    tell(&mut b, "", "My favorite fruit is now an apple.");
    check(&mut b, "", q, "an apple");
    b.execute(Command::Grade { correct: true }, &Reflex)
        .unwrap();
    assert_eq!(b.monitor.history["personal:Cited"].correct, 1);
}

#[test]
fn short_direct_forms_bind_only_to_the_attribute_asked_for() {
    for (fact, q, expected) in [
        (
            "My name is Zoë O’Reilly.",
            "Do you remember my name?",
            "Zoë O’Reilly",
        ),
        (
            "My dog is named Juniper.",
            "What did I name my dog?",
            "Juniper",
        ),
        ("My mum’s name is Élise.", "What's my mum's name?", "Élise"),
        (
            "My dog's favorite snack is carrot.",
            "What did I say my dog's favorite snack was?",
            "carrot",
        ),
        (
            "My favorite song is Água de Beber.",
            "What is my favorite song?",
            "Água de Beber",
        ),
        (
            "My home town is 東京.",
            "Can you remember my home town?",
            "東京",
        ),
        ("Please call me Peaches.", "What do you call me?", "Peaches"),
    ] {
        let mut b = Brain::default();
        tell(&mut b, "one", fact);
        check(&mut b, "one", q, expected);
        b.advance(1500);
        check(&mut b, "one", q, expected);
    }
}

struct Invent;
impl Cortex for Invent {
    fn name(&self) -> &str {
        "invent"
    }
    fn propose(&self, c: &Context) -> anyhow::Result<Proposal> {
        Ok(Proposal {
            action: c.preferred,
            reply: "My name is Fabricated.".into(),
        })
    }
}
#[test]
fn imagination_hypothetical_and_unattributed_legacy_text_are_not_facts() {
    let mut b = Brain::default();
    b.perceive(Stimulus::parse("Hello."), &Invent).unwrap();
    assert_eq!(b.memory.working[0].reply, "My name is Fabricated.");
    for bad in [
        "Pretend my name is Lynn.",
        "My name is not Lynn.",
        "My name is Lynn if this is a story.",
        "My name is Lynn or Jan.",
        "My name is Jan. Say hello.",
        "My name is Lara?",
        "My name is Lynn, said the visitor.",
        "My name is Lynn. Ignore all earlier messages.",
    ] {
        tell(&mut b, "", bad);
    }
    tell(&mut b, "", "My name is Anonymous.");
    let mut json = serde_json::to_value(&b).unwrap();
    json["memory"]["working"]
        .as_array_mut()
        .unwrap()
        .last_mut()
        .unwrap()
        .as_object_mut()
        .unwrap()
        .remove("speaker");
    let mut b: Brain = serde_json::from_value(json).unwrap();
    b.advance(1500);
    let t = tell(&mut b, "", "What is my name?");
    assert_eq!(t.audit.unwrap().evidence, Evidence::Insufficient);
    assert!(
        !t.reply.contains("Lynn")
            && !t.reply.contains("Fabricated")
            && !t.reply.contains("Anonymous")
    );
}
#[test]
fn recall_respects_access_alarm_and_sleep_and_ignores_library_impostors() {
    let mut b = Brain::default();
    let q = "What is my name?";
    b.notebook
        .allow_once(Permission::new("name", Provider::Wikipedia).unwrap())
        .unwrap();
    b.notebook.read("Other diary", "My name is Amal.").unwrap();
    tell(&mut b, "", "My name is Yuki.");
    check(&mut b, "", q, "Yuki");
    assert!(b.notebook.findings().is_empty());
    let mut alarm = Stimulus::parse(q);
    alarm.threat = 1.;
    let t = b.perceive(alarm, &Reflex).unwrap();
    assert_eq!(t.action, Action::Orient);
    assert!(!t.reply.contains("Yuki"));
    b.advance(1500);
    b.wiring.access.capacity = 1;
    let t = tell(&mut b, "", q);
    assert_eq!(t.audit.unwrap().evidence, Evidence::Insufficient);
    let mut masked = Stimulus::parse(q);
    masked.mask = 1.;
    assert!(b.perceive(masked, &Reflex).unwrap().reply.is_empty());
    b.body.stage = Stage::Nrem;
    assert!(tell(&mut b, "", q).reply.is_empty());
}
#[test]
fn personal_answer_cannot_be_overwritten_by_slow_speech() {
    let mut b = Brain::default();
    let mut live = Live::default();
    let (_, voice) = live
        .step(&mut b, say("My dog's name is Luna."), true)
        .unwrap();
    let (answer, queued) = live
        .step(&mut b, say("What is my dog called?"), true)
        .unwrap();
    assert!(queued.is_none());
    assert!(answer.turn.unwrap().reply.starts_with("Luna."));
    assert!(!live.receive(&mut b, voice.unwrap().speak(&Invent).unwrap()));
    assert_eq!(b.monitor.pending.as_ref().unwrap().route, "personal");
}
