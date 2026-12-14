//! Read public BBH logical deduction examples from files supplied at runtime.
//! No test contents are included. Only numeric row IDs and outcomes are logged.
use anyhow::{Context as _, Result, ensure};
use clap::Parser;
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, Write},
    path::PathBuf,
    process::{Command, Stdio},
    time::Instant,
};
#[derive(Parser)]
struct Args {
    #[arg(long)]
    data: PathBuf,
    #[arg(long)]
    binary: Option<PathBuf>,
    #[arg(long)]
    all: bool,
    #[arg(long, default_value_t = 0)]
    start: usize,
}
fn letter(s: &str) -> Option<char> {
    let t = s
        .trim()
        .trim_matches(|c: char| c.is_whitespace() || "()[]*.`'\"".contains(c));
    if t.len() != 1 {
        return None;
    }
    let c = t.chars().next()?.to_ascii_uppercase();
    ('A'..='G').contains(&c).then_some(c)
}
fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.binary.is_some() || args.all,
        "choose --binary PATH or --all"
    );
    let mut index = 0;
    for size in [3, 5, 7] {
        let data: Value =
            serde_json::from_slice(&fs::read(args.data.join(format!("bbh{size}.json")))?)?;
        let rows = data["examples"].as_array().context("missing examples")?;
        ensure!(rows.len() == 250, "unexpected row count");
        let indices: Vec<usize> = if args.all {
            (8..250).collect()
        } else {
            (0..12).map(|i| 8 + (49 + 101 * i) % 242).collect()
        };
        for id in indices {
            index += 1;
            if index <= args.start {
                continue;
            }
            let input = rows[id]["input"].as_str().context("missing question")?;
            let text = format!("{input}\nReply with only the letter of the correct option.");
            let now = Instant::now();
            let (actual, source, warning) = if let Some(binary) = &args.binary {
                let mut child = Command::new(binary)
                    .args(["--deep", "run"])
                    .env_remove("BRAIN_API_KEY")
                    .env_remove("BRAIN_ENDPOINT")
                    .env_remove("BRAIN_MODEL")
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .spawn()?;
                writeln!(
                    child.stdin.take().unwrap(),
                    "{}",
                    json!({"op":"say","text":text})
                )?;
                let out = child.wait_with_output()?;
                ensure!(out.status.success(), "process failure");
                let result: Value = serde_json::from_slice(&out.stdout)?;
                let t = &result["outcome"]["turn"];
                (
                    letter(t["reply"].as_str().unwrap_or_default()),
                    t["source"].clone(),
                    t["warning"]
                        .as_str()
                        .or(result["error"].as_str())
                        .map(str::to_owned),
                )
            } else {
                let router = brain::reason::Router {
                    fast: Box::new(brain::cortex::Reflex),
                    deep: None,
                };
                let t = brain::Brain::default().perceive(brain::Stimulus::parse(&text), &router)?;
                (letter(&t.reply), json!(t.source), t.warning)
            };
            let micros = now.elapsed().as_micros() as u64;
            let expected = letter(rows[id]["target"].as_str().context("missing target")?)
                .context("invalid target")?;
            println!(
                "{}",
                json!({"objects":size,"row":id,"us":micros,"correct":actual==Some(expected),"answered":actual.is_some(),"route":source,"warning":warning})
            );
            io::stdout().flush()?;
        }
    }
    Ok(())
}
