use brain::{
    Action, Answer, Audit, Brain, Command, Evidence, Stimulus,
    cortex::{Context, Cortex, Proposal},
    live::{Live, Request},
};

/// The "second_attempt" string must never appear in recalled facts.
struct Voice;
impl Cortex for Voice {
    fn name(&self) -> &str {
        "test"
    }
    fn propose(&self, ctx: &Context) -> anyhow::Result<Proposal> {
        assert_eq!(ctx.allowed, [ctx.preferred]);
        let reply = if ctx.reconsidering() {
            assert!(ctx.recent.is_empty() && ctx.recalled.is_empty());
            assert!(!serde_json::to_string(ctx)?.contains("first_attempt"));
            "second_attempt"
        } else if ctx.autonomous {
            "private_intention"
        } else {
            "first_attempt"
        };
        Ok(Proposal {
            action: ctx.preferred,
            reply: reply.into(),
        })
    }
    fn infer(&self, ctx: &Context) -> anyhow::Result<Answer> {
        Ok(Answer {
            proposal: self.propose(ctx)?,
            audit: Audit::new("voice", Evidence::Unchecked, 1),
        })
    }
}
fn say(text: &str) -> Command {
    Command::Say { text: text.into() }
}
fn send(live: &mut Live, b: &mut Brain, text: &str) -> Request {
    let (out, job) = live.step(b, say(text), true).unwrap();
    let t = out.turn.unwrap();
    assert!(t.reply.is_empty() && t.audit.is_none());
    assert_eq!(t.source, "pending");
    assert!(b.monitor.pending.is_none());
    assert!(b.memory.working.last().unwrap().reply.is_empty());
    job.unwrap()
}
#[test]
fn delayed_forecasts_are_bound_to_the_request_and_respect_the_report_gate() {
    for visible in [false, true] {
        let mut brain = Brain::default();
        brain.wiring.access.report = visible;
        let mut live = Live::default();
        let overdue = send(&mut live, &mut brain, "Where is Paris?");
        let latest = send(&mut live, &mut brain, "Who wrote Persuasion?");
        let late = overdue.speak(&Voice).unwrap();
        assert_eq!(late.assessment().is_some(), visible);
        assert!(!live.receive(&mut brain, late));
        assert!(brain.assessment().is_none());
        let speech = latest.speak(&Voice).unwrap();
        let forecast = speech.assessment();
        assert!(live.receive(&mut brain, speech));
        if visible {
            assert!(forecast.is_some());
            assert_eq!(forecast, brain.assessment());
        } else {
            assert!(forecast.is_none());
        }
    }
}

#[test]
fn grade_and_blind_retry_update_only_the_corresponding_reply() {
    let (mut live, mut b) = (Live::default(), Brain::default());
    let original = "What is the difference between a river and a stream?";
    let request = send(&mut live, &mut b, original);
    let grade = |correct| Command::Grade { correct };
    assert!(live.step(&mut b, grade(false), true).is_err());
    let speech = request.speak(&Voice).unwrap();
    assert!(live.receive(&mut b, speech));
    assert_eq!(b.memory.working[0].reply, "first_attempt");
    live.step(&mut b, grade(false), true).unwrap();
    let (out, job) = live.step(&mut b, Command::Think, true).unwrap();
    assert!(out.turn.unwrap().context.unwrap().reconsidering());
    assert!(b.monitor.pending.is_none());
    assert!(b.monitor.review.as_ref().unwrap().answer.is_empty());
    let retry = job.unwrap();
    let (next, _) = live.step(&mut b, Command::Think, true).unwrap();
    assert!(!next.turn.unwrap().context.unwrap().reconsidering());
    let checked = retry.speak(&Voice).unwrap();
    let msg = serde_json::to_string(&checked).unwrap();
    assert!(!msg.contains("first_attempt") && !msg.contains(original));
    assert!(live.receive(&mut b, checked));
    let r = b.monitor.review.as_ref().unwrap();
    assert!(r.changed);
    assert_eq!(r.answer, "second_attempt");
    assert_eq!(b.memory.working[0].reply, "first_attempt");
    assert_eq!(
        b.monitor.pending.as_ref().unwrap().confidence,
        Some(1. / 3.)
    );
    live.step(&mut b, grade(true), true).unwrap();
    assert_eq!(b.memory.working.len(), 1);
    assert_eq!(b.memory.working[0].text, original);
    assert_eq!(b.memory.working[0].reply, "second_attempt");
    assert!(live.step(&mut b, grade(true), true).is_err());
    b.advance(1440);
    assert!(
        !b.memory
            .long_term
            .iter()
            .any(|m| m.gist.contains("attempt"))
    );
}

#[test]
fn an_interrupt_does_not_wait_for_an_outstanding_question() {
    let (mut live, mut b) = (Live::default(), Brain::default());
    let old = send(&mut live, &mut b, "Tell me about clouds");
    let cmd = Command::Sense {
        stimulus: Stimulus {
            text: "hot surface".into(),
            pain: 0.95,
            ..Default::default()
        },
    };
    let (out, job) = live.step(&mut b, cmd, true).unwrap();
    let t = out.turn.unwrap();
    assert!(t.reflex.interrupts);
    assert_eq!(t.action, Action::Orient);
    assert!(!live.receive(&mut b, old.speak(&Voice).unwrap()));
    assert!(b.monitor.pending.is_none());
    assert!(b.memory.working.iter().all(|e| e.reply.is_empty()));
    assert!(live.receive(&mut b, job.unwrap().speak(&Voice).unwrap()));
    assert_eq!(b.memory.working.last().unwrap().reply, "first_attempt");
}

#[test]
fn exact_answers_and_unrelated_thoughts_keep_their_own_grades() {
    let (mut live, mut b) = (Live::default(), Brain::default());
    let old = send(&mut live, &mut b, "A delayed input");
    let (o, j) = live.step(&mut b, say("2 * 19"), true).unwrap();
    assert!(j.is_none());
    assert_eq!(o.turn.unwrap().reply, "38");
    assert!(!live.receive(&mut b, old.speak(&Voice).unwrap()));
    let (_, thought) = live.step(&mut b, Command::Think, true).unwrap();
    assert!(!live.receive(&mut b, thought.unwrap().speak(&Voice).unwrap()));
    assert_eq!(
        b.monitor.pending.as_ref().unwrap().evidence,
        Evidence::Exact
    );
    assert_eq!(b.memory.working.last().unwrap().reply, "38");
    assert_eq!(b.memory.working.len(), 2);
    live.step(&mut b, Command::Grade { correct: false }, true)
        .unwrap();
    let (out, j) = live.step(&mut b, Command::Think, true).unwrap();
    assert!(j.is_none());
    assert_eq!(out.turn.unwrap().reply, "38");
}

#[test]
fn cross_session_and_compacted_results_are_discarded() {
    let (mut live, mut b) = (Live::default(), Brain::default());
    let (mut other, mut c) = (Live::default(), Brain::default());
    let first = send(&mut live, &mut b, "What is rain?");
    let second = send(&mut other, &mut c, "What is the sun?");
    assert_eq!(first.id(), second.id());
    assert!(!live.receive(&mut b, second.speak(&Voice).unwrap()));
    b.advance(1440);
    assert!(b.memory.working.is_empty());
    assert!(!live.receive(&mut b, first.speak(&Voice).unwrap()));
    assert!(b.monitor.pending.is_none());
    assert!(b.memory.working.is_empty());
}

#[test]
fn skipped_speech_never_invents_a_work_or_a_grade() {
    let (mut live, mut b) = (Live::default(), Brain::default());
    b.wiring.limbic.bias.insert(Action::Create, 1.);
    b.experience.creativity = 1.;
    let (out, job) = live.step(&mut b, Command::Think, true).unwrap();
    assert_eq!(out.turn.unwrap().action, Action::Create);
    assert!(b.experience.works.is_empty());
    assert!(!live.receive(&mut b, job.unwrap().speak(&Voice).unwrap()));
    assert_eq!(b.experience.works, vec!["private_intention"]);
    drop(send(&mut live, &mut b, "Compose a poem about the sea"));
    assert_eq!(b.experience.works.len(), 1);
    assert!(
        live.step(&mut b, Command::Grade { correct: true }, true)
            .is_err()
    );
}
