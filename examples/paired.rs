//! Compare frozen executables in fresh processes. Reference answers are read only by this scorer.
use anyhow::{Context, Result, ensure};
use clap::Parser;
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
    binary: PathBuf,
    /// Optional second executable. Alternate which model goes first on each pair.
    #[arg(long)]
    against: Option<PathBuf>,
    #[arg(long)]
    data: PathBuf,
    #[arg(long, default_value_t = 48)]
    count: usize,
    #[arg(long, default_value_t = 0)]
    start: usize,
    #[arg(long)]
    train: bool,
}
fn canonical(s: &str) -> Option<i128> {
    let t = s
        .trim()
        .trim_matches(['*', '`'])
        .trim()
        .trim_end_matches('.')
        .trim_start_matches('$')
        .replace(',', "");
    let t = t
        .strip_suffix(".00")
        .or_else(|| t.strip_suffix(".0"))
        .unwrap_or(&t);
    t.parse().ok()
}
fn main() -> Result<()> {
    let args = Args::parse();
    let data = fs::read_to_string(args.data)?;
    let rows: Vec<&str> = data.lines().collect();
    ensure!(
        rows.len() == if args.train { 7473 } else { 1319 },
        "unexpected dataset"
    );
    ensure!(args.start < rows.len() && (1..=rows.len() - args.start).contains(&args.count));
    for i in args.start..args.start + args.count {
        let id = (i * 811 + 173) % rows.len();
        let row: Value = serde_json::from_str(rows[id])?;
        let question = row["question"].as_str().context("missing question")?;
        let cmd =
            json!({"op":"say","text":format!("{question}\nReply with only the final number.")});
        let expected = canonical(
            row["answer"]
                .as_str()
                .context("missing key")?
                .rsplit("####")
                .next()
                .unwrap(),
        )
        .context("expected integer")?;
        let run = |binary: &Path| -> Result<Value> {
            let now = Instant::now();
            let mut child = Command::new(binary)
                .args(["--deep", "run"])
                .env_remove("BRAIN_API_KEY")
                .env_remove("BRAIN_MODEL")
                .env_remove("BRAIN_ENDPOINT")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()?;
            writeln!(child.stdin.take().unwrap(), "{cmd}")?;
            let out = child.wait_with_output()?;
            let ms = now.elapsed().as_millis() as u64;
            ensure!(out.status.success(), "process failed");
            let result: Value = serde_json::from_slice(&out.stdout)?;
            let turn = &result["outcome"]["turn"];
            let answer = turn["reply"].as_str().unwrap_or("");
            let actual = canonical(answer);
            let audit = &turn["audit"];
            Ok(
                json!({"i":i,"id":id,"ms":ms,"actual":actual,"expected":expected,"correct":actual==Some(expected),"source":turn["source"],"warning":turn["warning"].as_str().or(result["error"].as_str()),"route":audit["route"],"evidence":audit["evidence"],"confidence":audit["confidence"],"checks":audit["checks"],"calls":audit["calls"]}),
            )
        };
        let record = if let Some(against) = &args.against {
            let (baseline, revised) = if i % 2 == 0 {
                (run(&args.binary)?, run(against)?)
            } else {
                let revised = run(against)?;
                (run(&args.binary)?, revised)
            };
            json!({"baseline":baseline,"revised":revised})
        } else {
            run(&args.binary)?
        };
        println!("{record}");
        io::stdout().flush()?;
    }
    Ok(())
}
