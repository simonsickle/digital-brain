//! Paired comparison on AI2 ARC. The executables see only the prompt.
//! Reference labels never enter their state or an inference request.
use anyhow::{Result, ensure};
use clap::Parser;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    data: PathBuf,
    #[arg(long, required_unless_present = "compare_policies")]
    before: Option<PathBuf>,
    /// Compare fast, deep and cascade on the same executable (--after).
    #[arg(long, conflicts_with = "before")]
    compare_policies: bool,
    #[arg(long)]
    after: PathBuf,
    #[arg(long, default_value_t = 100)]
    count: usize,
}
#[derive(Deserialize)]
struct Data {
    rows: Vec<Row>,
}
#[derive(Deserialize)]
struct Row {
    row_idx: usize,
    row: Question,
}
#[derive(Deserialize)]
struct Question {
    id: String,
    question: String,
    choices: Choices,
    #[serde(rename = "answerKey")]
    key: String,
}
#[derive(Deserialize)]
struct Choices {
    text: Vec<String>,
    label: Vec<String>,
}
impl Question {
    fn prompt(&self) -> Result<String> {
        ensure!(self.choices.text.len() == self.choices.label.len());
        ensure!(self.choices.label.contains(&self.key));
        let mut s = self.question.trim().to_owned();
        for (id, text) in self.choices.label.iter().zip(&self.choices.text) {
            s.push_str(&format!("\n{id}. {}", text.trim()));
        }
        s.push_str("\nReply with only the correct option label.");
        Ok(s)
    }
}
// A liberal secondary metric credits a label followed by an explanation.
// Avoid matching a label merely because a word begins with the same letter.
fn leading(s: &str, labels: &[String]) -> Option<String> {
    labels
        .iter()
        .find(|label| {
            s.trim().strip_prefix(label.as_str()).is_some_and(|tail| {
                tail.is_empty()
                    || tail.starts_with(|c: char| c.is_whitespace() || ".):-".contains(c))
            })
        })
        .cloned()
}
fn run(exe: &Path, prompt: &str, mode: &str) -> Result<(u128, Value)> {
    let now = Instant::now();
    let mut child = Command::new(exe)
        .args([mode, "--plastic", "run"])
        .env_remove("BRAIN_API_KEY")
        .env_remove("BRAIN_MODEL")
        .env_remove("BRAIN_ENDPOINT")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    writeln!(
        child.stdin.take().unwrap(),
        "{}",
        json!({"op":"say","text":prompt})
    )?;
    let out = child.wait_with_output()?;
    let ms = now.elapsed().as_millis();
    ensure!(out.status.success(), "executable failed");
    Ok((ms, serde_json::from_slice(&out.stdout)?))
}
fn score(q: &Question, (ms, out): (u128, Value)) -> Value {
    let turn = &out["outcome"]["turn"];
    let reply = turn["reply"].as_str().unwrap_or_default().trim();
    let audit = &turn["audit"];
    let selection = &audit["selection"];
    let first = selection["votes"][0].as_str().unwrap_or(reply);
    let relaxed = leading(reply, &q.choices.label);
    json!({
        "ms":ms,"route":audit["route"],"calls":audit["calls"],"evidence":audit["evidence"],
        "well_formed":q.choices.label.iter().any(|label|label==reply),
        "leading":relaxed,"leading_correct":relaxed.as_ref()==Some(&q.key),"exact":reply==q.key,
        "first_correct":first==q.key,"selection":selection,"source":turn["source"],
        "screen_correct":selection["screen"]["label"].as_str().map(|v|v==q.key),
        "error":turn["warning"].as_str().or(out["error"].as_str()),
    })
}
fn main() -> Result<()> {
    let a = Args::parse();
    let data: Data = serde_json::from_reader(fs::File::open(&a.data)?)?;
    ensure!(a.count > 0 && data.rows.len() >= a.count);
    for (i, row) in data.rows.into_iter().take(a.count).enumerate() {
        let q = row.row;
        let prompt = q.prompt()?;
        if a.compare_policies {
            // Rotate which arm starts each comparison. Disable the model
            // servers' prompt caches as described in docs/research/protocol.
            let mut modes = [
                ("fast", "--llm"),
                ("deep", "--deep"),
                ("cascade", "--cascade"),
            ];
            modes.rotate_left(i % 3);
            let mut result =
                json!({"idx":row.row_idx,"id":q.id,"key":q.key,"order":modes.map(|m|m.0)});
            for (field, flag) in modes {
                result[field] = score(&q, run(&a.after, &prompt, flag)?);
            }
            println!("{result}");
            io::stdout().flush()?;
            continue;
        }
        let old = a.before.as_ref().expect("required for paired comparisons");
        let (before, after) = if i.is_multiple_of(2) {
            (
                run(old, &prompt, "--llm")?,
                run(&a.after, &prompt, "--llm")?,
            )
        } else {
            let after = run(&a.after, &prompt, "--llm")?;
            (run(old, &prompt, "--llm")?, after)
        };
        println!(
            "{}",
            json!({"idx":row.row_idx,"id":q.id,"key":q.key,"before":score(&q,before),"after":score(&q,after)})
        );
        io::stdout().flush()?;
    }
    Ok(())
}

#[test]
fn exact_format_and_identifiable_labels_are_separate() {
    let q = Question {
        id: "one".into(),
        question: "Which?".into(),
        key: "A".into(),
        choices: Choices {
            text: vec!["tea".into(), "milk".into()],
            label: vec!["A".into(), "B".into()],
        },
    };
    assert_eq!(
        q.prompt().unwrap(),
        "Which?\nA. tea\nB. milk\nReply with only the correct option label."
    );
    let run = |s: &str| score(&q, (1, json!({"outcome":{"turn":{"reply":s}}})));
    assert_eq!(run("A. tea")["leading_correct"], true);
    assert_eq!(run("A. tea")["exact"], false);
    assert_eq!(run("Answer A")["leading_correct"], false);
    assert_eq!(run(" a ")["well_formed"], false);
    assert_eq!(run(" A ")["exact"], true);
    assert_eq!(run("")["first_correct"], false);
}
