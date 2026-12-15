use brain::{
    Brain, Command as Op, Stimulus,
    cortex::{Chat, Reflex},
};
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Write},
    process::{Command, Stdio},
    time::Instant,
};

fn run(input: &str, args: &[&str]) -> Vec<Value> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_brain"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect()
}
#[test]
fn stream_only_attaches_a_judgment_to_the_event_with_the_answer() {
    let r = run(
        "{\"op\":\"say\",\"text\":\"14+28\"}\n{\"op\":\"say\",\"text\":\"Hello\"}\n",
        &["stream"],
    );
    assert_eq!(r[1]["phase"], "limbic");
    assert_eq!(r[1]["reply"], "42");
    assert_eq!(r[1]["assessment"]["level"], "checked");
    assert_eq!(r[1]["assessment"]["score"], 1.0);
    assert!(r[0].get("assessment").is_none() && r[2].get("assessment").is_none());
    assert!(r[3].get("assessment").is_none());
}
#[test]
fn stream_order_and_malformed_input() {
    let r = run(
        "oops\n{\"op\":\"sense\",\"stimulus\":{\"text\":\"hot\",\"pain\":0.8}}\n",
        &["stream"],
    );
    assert!(r[0]["error"].is_string());
    assert_eq!(r[1]["phase"], "reflex");
    assert_eq!(r[1]["decision"]["kind"], "withdraw");
    assert_eq!(r[2]["phase"], "limbic");
    assert_eq!(r[2]["action"], "orient");
}
#[test]
fn bundled_scenarios_survive_reloading_between_commands() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use std::{fs, path::Path};

    let cortex = brain::research::Equipped {
        inner: Box::new(brain::reason::Router {
            fast: Box::new(Reflex),
            deep: None,
        }),
        reader: None,
        web: None,
    };
    let mut count = 0;
    for entry in fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts"))? {
        let path = entry?.path();
        if path.extension().is_none_or(|ext| ext != "jsonl") {
            continue;
        }
        let mut original = Brain::default();
        let mut resumed = Brain::default();
        let input = fs::read_to_string(&path)?;
        for (index, line) in input.lines().enumerate() {
            let at = || format!("{} line {}", path.display(), index + 1);
            let command: Op = serde_json::from_str(line).with_context(at)?;
            let expected = original
                .execute(command.clone(), &cortex)
                .with_context(at)?;
            let actual = resumed.execute(command, &cortex).with_context(at)?;
            ensure!(
                serde_json::to_value(&actual)? == serde_json::to_value(&expected)?,
                "different response after reload at {}",
                at()
            );
            resumed = serde_json::from_slice(&serde_json::to_vec(&resumed)?).with_context(at)?;
            resumed.self_model.validate().with_context(at)?;
            ensure!(
                serde_json::to_value(&resumed)? == serde_json::to_value(&original)?,
                "different state after reload at {}",
                at()
            );
            count += 1;
        }
    }
    ensure!(count > 0, "missing bundled scenarios");
    Ok(())
}

#[test]
fn snapshot_reload_preserves_memories_and_rollback() {
    let tmp = std::env::temp_dir().join(format!("test-brain-{}.brain", std::process::id()));
    let args = ["run", "--state", tmp.to_str().unwrap(), "--plastic"];
    let events = run(
        "{\"op\":\"say\",\"text\":\"I am Mira\"}\n{\"op\":\"feedback\",\"reward\":1}\n",
        &args,
    );
    let reloaded = run("{\"op\":\"status\"}\n{\"op\":\"rollback\"}\n", &args);
    assert_eq!(events[1]["brain"], reloaded[0]["brain"]);
    assert_eq!(
        reloaded[1]["brain"]["agency"]["adapter"]["coefficients"][0],
        0.
    );
    std::fs::remove_file(tmp).unwrap();
}
#[test]
#[ignore = "release timing measurement"]
fn pipe_roundtrip() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_brain"))
        .arg("stream")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut sink = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    let mut times = Vec::new();
    let mut actions = Vec::new();
    for i in 0..10100 {
        let input = if i % 2 == 0 {
            b"{\"op\":\"sense\",\"stimulus\":{\"text\":\"pulse\",\"pain\":0.9}}\n".as_slice()
        } else {
            b"{\"op\":\"say\",\"text\":\"hello\"}\n"
        };
        line.clear();
        let start = Instant::now();
        sink.write_all(input).unwrap();
        sink.flush().unwrap();
        reader.read_line(&mut line).unwrap();
        let ns = start.elapsed().as_nanos();
        assert!(line.contains("\"phase\":\"reflex\""));
        line.clear();
        reader.read_line(&mut line).unwrap();
        let end = start.elapsed().as_nanos();
        assert!(line.contains("\"phase\":\"limbic\""));
        if i >= 100 {
            times.push(ns);
            actions.push(end);
        }
    }
    drop(sink);
    assert!(child.wait().unwrap().success());
    for (label, mut v) in [("reflex", times), ("limbic", actions)] {
        v.sort_unstable();
        println!(
            "{label} roundtrip ns p50={} p95={} p99={} max={} over_1ms={}",
            v[4999],
            v[9499],
            v[9899],
            v[9999],
            v.iter().filter(|&&x| x > 1_000_000).count()
        );
    }
}
#[test]
#[ignore = "requires scripts/model.sh fast"]
fn stream_estimate_arrives_with_the_generated_answer() {
    let r = run(
        "{\"op\":\"say\",\"text\":\"What is the capital of Italy?\"}\n",
        &["--llm", "stream"],
    );
    assert_eq!(r.len(), 3);
    assert!(r.iter().all(|v| v["id"] == 1));
    assert!(r[..2].iter().all(|v| v.get("assessment").is_none()));
    let msg = &r[2];
    assert_eq!(msg["phase"], "speech");
    assert_eq!(msg["audit"]["calls"], 1);
    assert_eq!(msg["assessment"]["basis"], "token_model");
    let p = msg["assessment"]["score"].as_f64().unwrap();
    let interest = msg["assessment"]["curiosity"].as_f64().unwrap();
    assert!((0.0..1.0).contains(&p));
    assert!((interest - 4. * p * (1. - p)).abs() < 1e-10);
}
#[test]
#[ignore = "requires scripts/model.sh"]
fn live_nonblocking() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_brain"))
        .args(["--llm", "--plastic", "stream"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut sink = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut next = || {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        serde_json::from_str::<Value>(&line).unwrap()
    };
    writeln!(sink, "{}", json!({"op":"say","text":"Hello there"})).unwrap();
    assert_eq!(next()["phase"], "reflex");
    assert_eq!(next()["phase"], "limbic");
    std::thread::sleep(std::time::Duration::from_millis(60));
    let start = Instant::now();
    writeln!(
        sink,
        "{}",
        json!({"op":"sense","stimulus":{"text":"hot","pain":1}})
    )
    .unwrap();
    let event = next();
    println!("interrupt while generating speech {:?}", start.elapsed());
    assert_eq!(event["decision"]["kind"], "withdraw");
    assert_eq!(next()["action"], "orient");
    drop(sink);
    for i in [1, 2] {
        let msg = next();
        assert_eq!(msg["id"], i);
        assert!(msg["reply"].is_string(), "{msg}");
    }
    assert!(child.wait().unwrap().success());
}
#[test]
#[ignore = "requires scripts/model.sh"]
fn live_adapter() {
    let chat = Chat::new(
        "http://127.0.0.1:8099/v1/chat/completions".into(),
        "qwen".into(),
        true,
    )
    .unwrap();
    Chat::check_adapters(&chat.endpoint).unwrap();
    let agent: ureq::Agent = ureq::Agent::config_builder().proxy(None).build().into();
    let prompt: Value = serde_json::from_str(include_str!("../calibration/probe.json")).unwrap();
    let probe = |b: &Brain| {
        let t = b
            .clone()
            .perceive(Stimulus::parse("hello"), &Reflex)
            .unwrap();
        let ctx = t.context.unwrap();
        let weights = chat.request(&ctx)["lora"].clone();
        let req = json!({"prompt":prompt["content"],"temperature":0.0,"n_predict":1,"cache_prompt":false,"n_probs":100,"lora":weights});
        let data: Value = agent
            .post("http://127.0.0.1:8099/completion")
            .send_json(req)
            .unwrap()
            .body_mut()
            .read_json()
            .unwrap();
        let probs = data["completion_probabilities"][0]["top_logprobs"]
            .as_array()
            .unwrap();
        probs.iter().find(|p| p["id"] == 6818).unwrap()["logprob"]
            .as_f64()
            .unwrap()
            .exp()
    };
    let mut b = Brain::default();
    b.agency.plastic = true;
    let base = probe(&b);
    b.perceive(Stimulus::parse("hello"), &Reflex).unwrap();
    b.execute(Op::Feedback { reward: 1. }, &Reflex).unwrap();
    let trained = probe(&b);
    b.execute(Op::Rollback, &Reflex).unwrap();
    let restored = probe(&b);
    println!("P(respond) {base:.8} -> {trained:.8} -> {restored:.8}");
    assert!(trained > base * 1.2);
    assert!((base - restored).abs() < 0.00001);
}

#[test]
fn idle_stream_accepts_interrupts() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_brain"))
        .args(["stream", "--idle-ms", "75"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut sink = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    assert!(line.contains("\"autonomous\":true"));
    writeln!(sink, "{}", json!({"op":"say","text":"emergency"})).unwrap();
    drop(sink);
    let mut found = false;
    for l in reader.lines() {
        if l.unwrap().contains("\"phase\":\"reflex\"") {
            found = true;
        }
    }
    assert!(found && child.wait().unwrap().success());
}

#[test]
fn run_stops_without_panicking_when_its_reader_closes() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_brain"))
        .arg("run")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // Close the only read handle before the program receives its input.
    drop(child.stdout.take());
    writeln!(child.stdin.take().unwrap(), "{}", json!({"op":"status"})).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.stderr.is_empty());
}
