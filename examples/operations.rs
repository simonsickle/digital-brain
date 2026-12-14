//! Compare two offline brain executables on literal tasks from BIG-Bench Hard.
//! Each process gets one unmodified question and a fresh state. The scorer
//! passes neither the task name nor the reference answer to the agent.
use anyhow::{Result, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    before: PathBuf,
    #[arg(long)]
    after: PathBuf,
    #[arg(long)]
    data: PathBuf,
    /// Use only the first five development items from each task.
    #[arg(long)]
    development: bool,
}

const TASKS: [&str; 5] = [
    "boolean_expressions",
    "dyck_languages",
    "multistep_arithmetic_two",
    "navigate",
    "word_sorting",
];

#[derive(Deserialize)]
struct Data {
    examples: Vec<Item>,
}
#[derive(Deserialize)]
struct Item {
    input: String,
    target: String,
}

fn run(exe: &Path, input: &str) -> Result<Value> {
    let mut child = Command::new(exe)
        .arg("run")
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let sent = writeln!(
        child.stdin.take().unwrap(),
        "{}",
        json!({"op":"say","text":input})
    );
    let out = child.wait_with_output()?;
    sent?;
    ensure!(out.status.success(), "executable failed");
    let mut doc: Value = serde_json::from_slice(&out.stdout)?;
    Ok(doc["outcome"]["turn"].take())
}

#[derive(Default, Serialize)]
struct Arm {
    correct: usize,
    exact_route: usize,
    wrong_exact: usize,
    errors: usize,
    calls: u64,
    sources: BTreeMap<String, usize>,
}
impl Arm {
    fn add(&mut self, turn: Result<Value>, target: &str) -> bool {
        let Ok(turn) = turn else {
            self.errors += 1;
            return false;
        };
        let (Some(reply), Some(source)) = (turn["reply"].as_str(), turn["source"].as_str()) else {
            self.errors += 1;
            return false;
        };
        let ok = reply.trim() == target.trim();
        let exact = turn["audit"]["evidence"] == "exact";
        *self.sources.entry(source.to_string()).or_default() += 1;
        self.correct += usize::from(ok);
        self.exact_route += usize::from(exact);
        self.wrong_exact += usize::from(exact && !ok);
        self.calls += turn["audit"]["calls"].as_u64().unwrap_or(0);
        ok
    }
}

#[derive(Default, Serialize)]
struct Stats {
    n: usize,
    before: Arm,
    after: Arm,
    gains: usize,
    losses: usize,
    first_misses_after: Vec<usize>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let before = fs::canonicalize(args.before)?;
    let after = fs::canonicalize(args.after)?;
    let mut parts = BTreeMap::new();
    let range = if args.development { 0..5 } else { 5..250 };
    for task in TASKS {
        let data: Data =
            serde_json::from_slice(&fs::read(args.data.join(format!("{task}.json")))?)?;
        ensure!(data.examples.len() == 250, "expected 250 {task} examples");
        let mut stats = Stats::default();
        for i in range.clone() {
            let q = &data.examples[i];
            let a = stats.before.add(run(&before, &q.input), &q.target);
            let b = stats.after.add(run(&after, &q.input), &q.target);
            stats.n += 1;
            stats.gains += usize::from(!a && b);
            stats.losses += usize::from(a && !b);
            if !b && stats.first_misses_after.len() < 10 {
                stats.first_misses_after.push(i);
            }
        }
        parts.insert(task, stats);
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"rows":range,"tasks":parts}))?
    );
    Ok(())
}

#[test]
fn a_correct_label_is_distinct_from_a_verified_route() {
    let mut arm = Arm::default();
    assert!(arm.add(Ok(json!({"source":"reflex","reply":"Yes "})), "Yes"));
    assert!(!arm.add(
        Ok(json!({"source":"text","reply":"yes","audit":{"evidence":"exact","calls":0}})),
        "Yes"
    ));
    assert!(!arm.add(Ok(Value::Null), "Yes"));
    assert!(!arm.add(Err(anyhow::anyhow!("failed")), "Yes"));
    assert_eq!(
        (arm.correct, arm.exact_route, arm.wrong_exact, arm.errors),
        (1, 1, 1, 2)
    );
}
