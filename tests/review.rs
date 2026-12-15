use brain::{
    Action, Answer, Audit, Brain, Command, Evidence,
    confidence::{
        Adjustment, Basis, ReplyLikelihood,
        review::{Decision, Review},
    },
    cortex::{Chat, Context, Cortex, FactProfile, Proposal, Reflex},
    live::Live,
    reason::Router,
};
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Write},
    process::{Child, ChildStdin, Command as Process, Stdio},
    time::Instant,
};

fn fast() -> Chat {
    Chat::new(
        "http://127.0.0.1:8099/v1/chat/completions".into(),
        "qwen".into(),
        true,
    )
    .unwrap()
}
fn deep() -> Chat {
    let mut c = Chat::new(
        "http://127.0.0.1:8101/v1/chat/completions".into(),
        "deep".into(),
        true,
    )
    .unwrap();
    c.detailed = true;
    c.study_facts(FactProfile::Quiz).unwrap();
    c
}
const QUESTION: &str = "Who is the author of Persuasion?";
fn question() -> Command {
    Command::Say {
        text: QUESTION.into(),
    }
}

#[test]
fn factual_screening_is_local_and_requires_an_explicit_opt_in() {
    let mut c = fast();
    let ctx = Brain::default()
        .execute(question(), &Reflex)
        .unwrap()
        .turn
        .unwrap()
        .context
        .unwrap();
    assert!(c.screen_fact(&ctx).is_none());
    let mut custom = fast();
    custom.endpoint = "http://127.0.0.1:8098/v1/chat/completions".into();
    assert!(custom.enable_fact_screen().is_err());
    custom = fast();
    custom.model = "other".into();
    assert!(custom.enable_fact_screen().is_err());
    custom = fast();
    custom.strict = false;
    assert!(custom.enable_fact_screen().is_err());
    assert!(deep().enable_fact_screen().is_err());
    c.enable_fact_screen().unwrap();
    let mut other = ctx.clone();
    other.adapter = Some([1.; 13]);
    assert!(c.screen_fact(&other).is_none());
    other = ctx.clone();
    other.effort.passes = 2;
    assert!(c.screen_fact(&other).is_none());
    other = ctx.clone();
    other.autonomous = true;
    assert!(c.screen_fact(&other).is_none());
    other = ctx;
    other.preferred = Action::Orient;
    assert!(c.screen_fact(&other).is_none());
}

// Exercise grade delivery without consulting either server. The private
// router tests establish that it can produce both forms of receipt.
struct Scored(bool);
impl Cortex for Scored {
    fn name(&self) -> &str {
        "comparison"
    }
    fn propose(&self, c: &Context) -> anyhow::Result<Proposal> {
        Ok(Proposal {
            action: c.preferred,
            reply: "A candidate".into(),
        })
    }
    fn infer(&self, c: &Context) -> anyhow::Result<Answer> {
        let l = |m| ReplyLikelihood {
            tokens: 2,
            minimum: m,
            mean: m,
        };
        let fast = l(-1.);
        let quiz = l(if self.0 { -0.001 } else { -2. });
        let mut audit = Audit::new(if self.0 { "quiz" } else { "fast" }, Evidence::Unchecked, 2);
        audit.likelihood = Some(if self.0 { quiz } else { fast });
        audit.fact_review = Some(Review {
            fast: fast.fast_score(Adjustment::default()),
            quiz: quiz.quiz_score(Adjustment::default()),
            decision: if self.0 {
                Decision::Switched
            } else {
                Decision::Kept
            },
        });
        Ok(Answer {
            proposal: self.propose(c)?,
            audit,
        })
    }
}
#[test]
fn only_the_delivered_estimate_gets_a_grade_after_restarting() {
    for switched in [true, false] {
        let mut agent = Brain::default();
        let mut live = Live::default();
        let (_, old) = live.step(&mut agent, question(), true).unwrap();
        let (_, new) = live.step(&mut agent, question(), true).unwrap();
        let obsolete = old.unwrap().speak(&Scored(!switched)).unwrap();
        assert!(!live.receive(&mut agent, obsolete));
        assert!(agent.assessment().is_none());
        let fresh = new.unwrap().speak(&Scored(switched)).unwrap();
        let assessment = fresh.assessment().unwrap();
        assert_eq!(assessment.basis, Basis::TokenModel);
        assert!(live.receive(&mut agent, fresh));
        assert_eq!(agent.assessment(), Some(assessment));
        let mut agent: Brain =
            serde_json::from_str(&serde_json::to_string(&agent).unwrap()).unwrap();
        agent.self_model.validate().unwrap();
        let a = agent.monitor.pending.as_ref().unwrap();
        let review = a.fact_review.unwrap();
        assert!(review.valid(a));
        assert_eq!(review.switched(), switched);
        let expected = if switched {
            "I chose the second"
        } else {
            "I chose the first"
        };
        let report = agent
            .self_report(brain::Aspect::Confidence, None)
            .description;
        assert!(report.contains(expected), "{report}");
        let mut inconsistent = agent.clone();
        let attempt = inconsistent.self_model.latest.as_mut().unwrap();
        attempt.fact_review.as_mut().unwrap().quiz = Some(if switched { 0.99 } else { 0.95 });
        assert!(inconsistent.self_model.validate().is_err());
        assert_eq!(
            assessment.score,
            if switched { review.quiz } else { review.fast }
        );
        agent
            .execute(Command::Grade { correct: true }, &Reflex)
            .unwrap();
        let history = agent.self_model.models;
        assert_eq!(history.fast.graded, u64::from(!switched));
        assert_eq!(history.quiz.graded, u64::from(switched));
        assert!(
            agent
                .self_report(brain::Aspect::Confidence, None)
                .description
                .contains(expected)
        );
        assert!(
            agent
                .execute(Command::Grade { correct: false }, &Reflex)
                .is_err()
        );
        agent.self_model.validate().unwrap();
    }
}

#[test]
#[ignore = "requires both bundled model servers"]
fn the_local_models_can_compare_guesses_before_speaking() {
    let mut quick = fast();
    quick.enable_fact_screen().unwrap();
    let router = Router {
        fast: Box::new(quick),
        deep: Some(deep()),
    };
    let mut b = Brain::default();
    let t = b.execute(question(), &router).unwrap().turn.unwrap();
    assert!(t.warning.is_none(), "{:?}", t.warning);
    let audit = t.audit.unwrap();
    let r = audit.fact_review.unwrap();
    eprintln!("{} {:?}", t.reply, r);
    assert!(r.valid(&audit));
    assert_eq!(audit.calls, 2);
    assert_eq!(audit.route, "quiz");
    assert_eq!(t.source, "deep");
    assert!(r.switched());
    assert_eq!(b.assessment().unwrap().score, r.quiz);
    assert_eq!(audit.evidence, Evidence::Unchecked);
    assert!(t.reply.to_lowercase().contains("austen"));
    assert_eq!(b.memory.working.last().unwrap().reply, t.reply);
    b.execute(Command::Grade { correct: true }, &router)
        .unwrap();
    assert_eq!(b.self_model.models.fast.graded, 0);
    assert_eq!(b.self_model.models.quiz.graded, 1);
}

fn start_review() -> (Child, ChildStdin, impl Iterator<Item = Value>, Instant) {
    let mut process = Process::new(env!("CARGO_BIN_EXE_brain"))
        .env_remove("BRAIN_MODEL")
        .env_remove("BRAIN_ENDPOINT")
        .env_remove("BRAIN_API_KEY")
        .args(["--review-facts", "stream"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = process.stdin.take().unwrap();
    let mut events = BufReader::new(process.stdout.take().unwrap())
        .lines()
        .map(|line| serde_json::from_str::<Value>(&line.unwrap()).unwrap());
    let start = Instant::now();
    writeln!(input, "{}", json!({"op":"say","text":QUESTION})).unwrap();
    assert_eq!(events.next().unwrap()["phase"], "reflex");
    let first = events.next().unwrap();
    assert_eq!(first["phase"], "limbic");
    assert!(first.get("assessment").is_none());
    (process, input, events, start)
}

#[test]
#[ignore = "requires both bundled model servers"]
fn reflexes_do_not_queue_behind_a_two_model_review() {
    let (mut process, mut input, mut events, start) = start_review();
    let mut next = || events.next().unwrap();
    // Send a second stimulus before the generation worker has finished.
    // Observe event order, without requiring a particular CPU speed.
    let interrupt = Instant::now();
    writeln!(
        input,
        "{}",
        json!({"op":"sense","stimulus":{"text":"hot","pain":1}})
    )
    .unwrap();
    drop(input);
    let event = next();
    let latency = interrupt.elapsed();
    assert_eq!(event["id"], 2, "{event}");
    assert_eq!(event["phase"], "reflex");
    assert_eq!(event["decision"]["kind"], "withdraw");
    assert_eq!(next()["action"], "orient");
    let speech = next();
    eprintln!(
        "Interrupt {latency:?}, reviewed speech {:?}",
        start.elapsed()
    );
    assert_eq!(speech["id"], 1);
    assert_eq!(speech["phase"], "speech");
    assert_eq!(speech["audit"]["calls"], 2, "{speech}");
    assert_eq!(speech["audit"]["fact_review"]["decision"], "switched");
    assert_eq!(speech["assessment"]["basis"], "token_model");
    assert_eq!(
        speech["assessment"]["score"],
        speech["audit"]["fact_review"]["quiz"]
    );
    assert_eq!(next()["id"], 2);
    assert!(process.wait().unwrap().success());
}

#[test]
#[ignore = "release timing measurement with both bundled model servers"]
fn speech_backpressure_preserves_each_withdrawal() {
    let (mut process, mut input, mut events, start) = start_review();
    let heat = b"{\"op\":\"sense\",\"stimulus\":{\"text\":\"hot\",\"pain\":1}}\n";
    let mut timings = Vec::new();
    let mut speech = Vec::new();
    for id in 2..=1001 {
        // Only one stimulus in flight. Speech can interleave with either
        // local event, including a notification that the queue was full.
        let sent = Instant::now();
        input.write_all(heat).unwrap();
        for phase in ["reflex", "limbic"] {
            loop {
                let event = events.next().unwrap();
                let received = Instant::now();
                if event["phase"] == "speech" {
                    speech.push((received, event));
                    continue;
                }
                assert_eq!(event["id"], id, "{event}");
                assert_eq!(event["phase"], phase, "{event}");
                if phase == "reflex" {
                    assert_eq!(event["decision"]["kind"], "withdraw");
                    timings.push((received, (received - sent).as_nanos()));
                }
                break;
            }
        }
    }
    drop(input);
    speech.extend(events.map(|event| (Instant::now(), event)));
    assert!(process.wait().unwrap().success());
    let mut ids = std::collections::BTreeSet::new();
    let mut skipped = 0;
    for (_, event) in &speech {
        assert_eq!(event["phase"], "speech");
        let id = event["id"].as_u64().unwrap();
        assert!((1..=1001).contains(&id) && ids.insert(id));
        if let Some(reason) = event.get("skipped") {
            assert_eq!(reason, "model backlog");
            skipped += 1;
        } else {
            assert!(event["reply"].is_string(), "{event}");
        }
    }
    let (answered, reply) = speech.iter().find(|(_, e)| e["id"] == 1).unwrap();
    assert_eq!(reply["audit"]["calls"], 2);
    // Measure only the reflexes seen before the original answer arrived.
    let mut ns: Vec<_> = timings
        .into_iter()
        .filter_map(|(t, n)| (t < *answered).then_some(n))
        .collect();
    assert!(!ns.is_empty(), "no reflex arrived before the answer");
    ns.sort_unstable();
    let p = |pct: usize| ns[(pct * ns.len()).div_ceil(100) - 1];
    eprintln!(
        "1000 withdrawals, {} before reply in {:?}, {} speech requests skipped. Reflex roundtrip ns p50={} p95={} p99={} max={} over_1ms={}",
        ns.len(),
        *answered - start,
        skipped,
        p(50),
        p(95),
        p(99),
        ns[ns.len() - 1],
        ns.iter().filter(|&&n| n > 1_000_000).count()
    );
}
