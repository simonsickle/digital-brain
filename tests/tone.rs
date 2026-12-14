use brain::{
    Action, Brain, Command, Stage, Stimulus,
    cortex::Reflex,
    live::Live,
    social::{
        Listener, Situation,
        tone::{Estimate, Polarity, eligible},
        train::{Example, evaluate, load_tsv},
    },
};
use std::{
    fs,
    sync::{Arc, OnceLock},
};

fn samples() -> Vec<Example> {
    let mut rows = Vec::new();
    for _ in 0..24 {
        for (text, label) in [
            ("I feel glimmering", Polarity::Positive),
            ("I feel bedraggled", Polarity::Negative),
            ("I feel ordinary", Polarity::Unclear),
        ] {
            rows.push(Example {
                text: text.into(),
                label,
            });
        }
    }
    rows
}
fn fitted() -> Arc<Listener> {
    static MODEL: OnceLock<Arc<Listener>> = OnceLock::new();
    MODEL
        .get_or_init(|| Arc::new(Listener::fit(&samples(), &samples()).unwrap()))
        .clone()
}
fn listener() -> Brain {
    Brain {
        listener: Some(fitted()),
        ..Brain::default()
    }
}

#[test]
fn learns_each_sign_and_keeps_ambiguous_inputs_neutral() {
    let model = fitted();
    for sample in samples().iter().take(3) {
        let estimate = model.read(&sample.text);
        assert_eq!(estimate.strongest(), sample.label);
        assert!((estimate.positive + estimate.negative + estimate.unclear - 1.).abs() < 1e-6);
    }
    let stats = evaluate(&model, &samples());
    assert_eq!(stats["model"]["correct"], 72);
    assert_eq!(stats["combined"]["correct"], 72);
    assert_eq!(stats["eligible"]["signed"], 48);
    assert!(
        Estimate {
            positive: 0.49,
            negative: 0.5,
            unclear: 0.01
        }
        .expression()
        .is_none()
    );
    for invalid in [f32::NAN, f32::INFINITY, -0.5, 0.95] {
        assert!(
            Estimate {
                positive: 0.95,
                negative: invalid,
                unclear: 0.05
            }
            .expression()
            .is_none()
        );
    }
    let a = Estimate {
        positive: 0.75,
        negative: 0.1,
        unclear: 0.15,
    }
    .expression()
    .unwrap();
    let b = Estimate {
        positive: 1.,
        negative: 0.,
        unclear: 0.,
    }
    .expression()
    .unwrap();
    assert_eq!(a, b);
    assert_eq!(a.situation, Situation::Pleasant);
}

#[test]
fn an_estimate_can_influence_concern_but_never_assign_loss_or_reward() {
    let mut b = listener();
    let t = b
        .execute(
            Command::Say {
                text: "I feel bedraggled".into(),
            },
            &Reflex,
        )
        .unwrap()
        .turn
        .unwrap();
    let c = t.context.unwrap();
    assert_eq!(c.signals["other"]["situation"], "unpleasant");
    assert!(c.signals["tone_estimate"]["negative"].as_f64().unwrap() > 0.75);
    assert!(b.experience.concern > 0.15);
    assert_eq!(b.experience.grief, 0.);
    assert_eq!(b.experience.social_pain, 0.);
    assert_eq!(b.learning.reward_error, 0.);
    assert_eq!(b.body.pain, 0.);
    let mut off = Brain::default();
    let mut explicit = listener();
    let s = Stimulus {
        text: "I feel bedraggled".into(),
        ..Default::default()
    };
    explicit.perceive(s.clone(), &Reflex).unwrap();
    off.perceive(s, &Reflex).unwrap();
    assert_eq!(
        serde_json::to_string(&off).unwrap(),
        serde_json::to_string(&explicit).unwrap()
    );
}

#[test]
fn speaker_estimates_yield_to_questions_known_cues_and_explicit_measurements() {
    for text in [
        "I feel bedraggled?",
        "You feel bedraggled.",
        "She feels bedraggled.",
        "My name is Blue.",
        "I lost my sister.",
        "I feel happy.",
        "I said \"I feel bedraggled\".",
        "I need you to translate this",
        "I read 'I feel bedraggled' in a book.",
        "I heard ‘I feel bedraggled’",
        "My coworker says this is awful.",
        "I typed `I feel bedraggled`.",
        "I worry that if I lose I will feel bedraggled.",
    ] {
        assert!(!eligible(&Stimulus::parse(text)), "{text}");
    }
    for text in [
        "I feel bedraggled",
        "I'm elated.",
        "Our journey felt endless.",
        "We were struggling.",
    ] {
        assert!(eligible(&Stimulus::parse(text)), "{text}");
    }
    let malformed = serde_json::json!({"text":"I feel bedraggled","infer_expression":true});
    assert!(serde_json::from_value::<Stimulus>(malformed).is_err());
    let mut b = listener();
    let s = Stimulus {
        mask: 1.,
        ..Stimulus::parse("I feel bedraggled")
    };
    assert!(b.perceive(s, &Reflex).unwrap().context.is_none());
    assert_eq!(b.experience.concern, 0.);
    let s = Stimulus {
        pain: 1.,
        ..Stimulus::parse("I feel bedraggled")
    };
    let t = b.perceive(s, &Reflex).unwrap();
    assert_eq!(t.action, Action::Orient);
    assert!(t.context.unwrap().signals.get("tone_estimate").is_none());
    assert_eq!(b.experience.concern, 0.);
}

#[test]
fn preview_preserves_a_live_job_and_its_grade() {
    let mut b = listener();
    let mut live = Live::default();
    let (_, job) = live
        .step(
            &mut b,
            Command::Say {
                text: "How do tides work?".into(),
            },
            true,
        )
        .unwrap();
    let query = Command::Tone {
        text: "I feel bedraggled".into(),
    };
    assert!(query.read_only());
    let before = serde_json::to_value(&b).unwrap();
    assert!(before.get("listener").is_none());
    let (preview, nothing) = live.step(&mut b, query.clone(), true).unwrap();
    assert!(preview.turn.is_none() && nothing.is_none());
    assert_eq!(
        preview.tone_report.unwrap().inferred.unwrap().situation,
        Situation::Unpleasant
    );
    assert_eq!(before, serde_json::to_value(&b).unwrap());
    assert!(live.receive(&mut b, job.unwrap().speak(&Reflex).unwrap()));
    b.execute(query.clone(), &Reflex).unwrap();
    b.execute(Command::Grade { correct: true }, &Reflex)
        .unwrap();
    assert_eq!(b.self_model.recent.len(), 1);
    b.body.stage = Stage::Nrem;
    assert!(b.execute(query.clone(), &Reflex).is_err());
    b.body.stage = Stage::Awake;
    b.wiring.access.report = false;
    assert!(b.execute(query.clone(), &Reflex).is_err());
    assert!(Brain::default().execute(query, &Reflex).is_err());
    let restored: Brain = serde_json::from_value(before).unwrap();
    assert!(restored.listener.is_none());
    assert!(Arc::ptr_eq(b.listener.as_ref().unwrap(), &fitted()));
}

#[test]
fn data_and_weight_inputs_are_bounded_and_checked() {
    let path = std::env::temp_dir().join(format!("tone-fit-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let data = path.join("examples.tsv");
    fs::write(&data, "One example\t17\t1\nAnother\t0,25\t2\n").unwrap();
    let r = load_tsv(&data).unwrap();
    assert_eq!(r.len(), 2);
    assert_eq!(r[1].label, Polarity::Unclear);
    for invalid in ["", "bad\t28\t1", "bad\t-1\t1", "bad\t1", "bad\t17\t1\tevil"] {
        fs::write(&data, invalid).unwrap();
        assert!(load_tsv(&data).is_err());
    }
    let file = path.join("listener.bin");
    fitted().save_new(&file).unwrap();
    assert!(fitted().save_new(&file).is_err());
    let restored = Listener::load(&file).unwrap();
    assert_eq!(
        restored.read("I feel glimmering").positive,
        fitted().read("I feel glimmering").positive
    );
    let mut bytes = fs::read(&file).unwrap();
    for offset in [8, 12, bytes.len() - 4] {
        let old = bytes[offset..offset + 4].to_vec();
        bytes[offset..offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        fs::write(&file, &bytes).unwrap();
        assert!(Listener::load(&file).is_err());
        bytes[offset..offset + 4].copy_from_slice(&old);
    }
    bytes[0] ^= 1;
    fs::write(&file, &bytes).unwrap();
    assert!(Listener::load(&file).is_err());
    fs::write(&file, &bytes[..32]).unwrap();
    assert!(Listener::load(&file).is_err());
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn a_native_state_edit_keeps_the_parent_sessions_local_weights() {
    use std::{
        io::Write,
        process::{Command as Process, Stdio},
    };
    let root = std::env::temp_dir().join(format!("tone-repl-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let model = root.join("trained.bin");
    fitted().save_new(&model).unwrap();
    let mut child = Process::new(env!("CARGO_BIN_EXE_brain"))
        .arg("--tone-model")
        .arg(&model)
        .args(["repl", "--trust-rust", "--script", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(
            b":rust brain.goal = String::from(\"observe\")\n/tone I feel bedraggled\n:show goal\n",
        )
        .unwrap();
    let result = child.wait_with_output().unwrap();
    let text = String::from_utf8(result.stdout).unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(text.contains("unpleasant") && text.contains("\"observe\""));
    fs::remove_dir_all(root).unwrap();
}
