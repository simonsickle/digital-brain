//! Evaluate only natural language fields in a local ProofWriter OWA split.
//! The scorer deserializes no machine-readable logical forms or reference proofs.
use anyhow::{Context, Result, ensure};
use brain::proof::{Report, Theory, Verdict, parse_claim};
use clap::Parser;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{BufRead, BufReader},
    path::PathBuf,
};

#[derive(Parser)]
struct Args {
    /// meta-SPLIT.jsonl
    data: PathBuf,
    /// meta-abduct-SPLIT.jsonl
    abductions: PathBuf,
    /// Only use during parser development.
    #[arg(long)]
    diagnostics: bool,
    #[arg(long)]
    theories: Option<usize>,
}
#[derive(Deserialize)]
struct Question {
    question: String,
    answer: Value,
    #[serde(rename = "QDep")]
    depth: usize,
}
#[derive(Deserialize)]
struct Row {
    theory: String,
    questions: BTreeMap<String, Question>,
}
#[derive(Deserialize)]
struct Sentence {
    text: String,
}
#[derive(Deserialize)]
struct Missing {
    question: String,
    answers: Vec<Sentence>,
}
#[derive(Deserialize)]
struct Abduction {
    triples: BTreeMap<String, Sentence>,
    rules: BTreeMap<String, Sentence>,
    abductions: BTreeMap<String, Missing>,
}

#[derive(Default, Serialize)]
struct Score {
    n: usize,
    correct: usize,
    facts_only: usize,
    one_step: usize,
}
#[derive(Default, Serialize)]
struct Proofs {
    proofs: usize,
    steps: usize,
    invalid: usize,
    max_depth: usize,
}
impl Proofs {
    fn check(&mut self, t: &Theory, r: &Report) -> bool {
        let mut valid = true;
        let mut verify = |p: &brain::proof::Proof,
                          goal: &brain::proof::Literal,
                          x: Option<&brain::proof::Literal>| {
            self.proofs += 1;
            self.steps += p.steps.len();
            self.max_depth = self.max_depth.max(p.depth);
            if p.verify(t, goal, x).is_err() {
                self.invalid += 1;
                valid = false;
            }
        };
        if let Some(p) = &r.supporting {
            verify(p, &r.query, None);
        }
        if let Some(p) = &r.opposing {
            verify(p, &r.query.opposite(), None);
        }
        for e in r.alternatives.iter().flatten() {
            verify(&e.proof, &r.query, Some(&e.added));
        }
        valid
    }
}
fn at_depth(report: &Report, limit: usize) -> Verdict {
    let test = |p: &Option<brain::proof::Proof>| p.as_ref().is_some_and(|p| p.depth <= limit);
    match (test(&report.supporting), test(&report.opposing)) {
        (true, true) => Verdict::Both,
        (true, false) => Verdict::Supported,
        (false, true) => Verdict::Refuted,
        _ => Verdict::Unknown,
    }
}
fn rows(
    file: &PathBuf,
    limit: Option<usize>,
) -> Result<impl Iterator<Item = std::io::Result<String>>> {
    Ok(BufReader::new(File::open(file)?)
        .lines()
        .take(limit.unwrap_or(usize::MAX)))
}
fn deduction(args: &Args) -> Result<Value> {
    let mut total = Score::default();
    let mut theory_count = 0;
    let mut all_correct = 0;
    let mut rejected = 0;
    let mut proof = Proofs::default();
    let mut depths = BTreeMap::<usize, Score>::new();
    let mut groups = BTreeMap::<String, Score>::new();
    for line in rows(&args.data, args.theories)? {
        let row: Row = serde_json::from_str(&line?)?;
        let mut ok = true;
        theory_count += 1;
        let theory = Theory::parse(&row.theory);
        for q in row.questions.values() {
            let result = theory
                .as_ref()
                .map_err(|e| anyhow::anyhow!("{e:#}"))
                .and_then(|t| t.solve(&parse_claim(&q.question)?, false));
            let expected = match q.answer {
                Value::Bool(true) => Verdict::Supported,
                Value::Bool(false) => Verdict::Refuted,
                Value::String(ref v) if v == "Unknown" => Verdict::Unknown,
                _ => anyhow::bail!("unsupported answer label"),
            };
            let mut hit = [false; 3];
            match result {
                Ok(r) => {
                    if proof.check(theory.as_ref().unwrap(), &r) {
                        hit = [
                            r.verdict == expected,
                            at_depth(&r, 0) == expected,
                            at_depth(&r, 1) == expected,
                        ];
                    }
                    if !hit[0] && args.diagnostics && total.n - total.correct < 4 {
                        eprintln!(
                            "{} {} got {:?}, key {:?}",
                            row.theory, q.question, r.verdict, expected
                        );
                    }
                }
                Err(e) => {
                    if args.diagnostics && rejected < 3 {
                        eprintln!("{} {} {e:#}", row.theory, q.question);
                    }
                    rejected += 1;
                }
            }
            ok &= hit[0];
            for s in [
                &mut total,
                depths.entry(q.depth).or_default(),
                groups.entry(format!("{expected:?}")).or_default(),
            ] {
                s.n += 1;
                s.correct += usize::from(hit[0]);
                s.facts_only += usize::from(hit[1]);
                s.one_step += usize::from(hit[2]);
            }
        }
        all_correct += usize::from(ok);
    }
    ensure!(total.n > 0, "no questions");
    Ok(
        json!({"overall":total,"by_depth":depths,"by_key":groups,"theories":theory_count,"perfect_theories":all_correct,"rejected":rejected,"certificates":proof}),
    )
}
fn abduction(args: &Args) -> Result<Value> {
    let (mut n, mut exact, mut nonempty, mut solved, mut rejected) = (0usize, 0, 0, 0, 0);
    let (mut predicted, mut gold, mut shared, mut trials) = (0, 0, 0, 0);
    let mut proof = Proofs::default();
    for line in rows(&args.abductions, args.theories)? {
        let row: Abduction = serde_json::from_str(&line?)?;
        let t = row
            .triples
            .values()
            .chain(row.rules.values())
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let theory = Theory::parse(&t);
        for q in row.abductions.values() {
            let result = theory
                .as_ref()
                .map_err(|e| anyhow::anyhow!("{e:#}"))
                .and_then(|t| t.solve(&parse_claim(&q.question)?, true));
            n += 1;
            let key = q
                .answers
                .iter()
                .map(|x| x.text.trim_end_matches('.').to_ascii_lowercase())
                .collect::<BTreeSet<_>>();
            nonempty += usize::from(!key.is_empty());
            gold += key.len();
            match result {
                Ok(r) => {
                    trials += r.trials;
                    let valid = proof.check(theory.as_ref().unwrap(), &r);
                    let answer = r
                        .alternatives
                        .context("missing hypotheses")?
                        .into_iter()
                        .map(|x| x.added.to_string())
                        .collect::<BTreeSet<_>>();
                    if valid && key == answer {
                        exact += 1;
                        solved += usize::from(!key.is_empty());
                    } else if args.diagnostics && n - exact <= 3 {
                        eprintln!(
                            "{} {} got {:?}, key {:?}",
                            t.replace('\n', " "),
                            q.question,
                            answer,
                            key
                        );
                    }
                    predicted += answer.len();
                    if valid {
                        shared += answer.intersection(&key).count();
                    }
                }
                Err(e) => {
                    if args.diagnostics && rejected < 2 {
                        eprintln!("abduction {e:#}");
                    }
                    rejected += 1;
                }
            }
        }
    }
    ensure!(n > 0, "no questions");
    let ratio = |x: usize, y: usize| (y > 0).then(|| x as f64 / y as f64);
    Ok(
        json!({"n":n,"exact":exact,"always_empty":n-nonempty,"nonempty":nonempty,"nonempty_exact":solved,"rejected":rejected,
        "gold_facts":gold,"proposed":predicted,"intersection":shared,"precision":ratio(shared,predicted),"recall":ratio(shared,gold),"trials":trials,"certificates":proof}),
    )
}

fn main() -> Result<()> {
    let args = Args::parse();
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"deduction":deduction(&args)?,"abduction":abduction(&args)?})
        )?
    );
    Ok(())
}
