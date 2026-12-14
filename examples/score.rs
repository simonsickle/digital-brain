//! Paired, exact-match scoring of two JSONL outputs. Neither file goes to a model.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::PathBuf,
};
#[derive(Parser)]
struct Args {
    baseline: PathBuf,
    revised: PathBuf,
}
fn load(path: PathBuf) -> Result<Vec<Value>> {
    let lines = fs::read_to_string(path)?;
    Ok(lines
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?)
}
fn stats(rows: &[&Value]) -> Result<Value> {
    let mut ms = rows
        .iter()
        .map(|r| r["ms"].as_u64().context("missing latency"))
        .collect::<Result<Vec<_>>>()?;
    ms.sort();
    let n = ms.len();
    if n == 0 {
        return Ok(Value::Null);
    }
    let good = rows.iter().filter(|r| r["correct"] == true).count();
    let p = good as f64 / n as f64;
    let z = 1.959963984540054;
    let denom = 1. + z * z / n as f64;
    let center = (p + z * z / (2. * n as f64)) / denom;
    let width = z / denom * ((p * (1. - p) + z * z / (4. * n as f64)) / n as f64).sqrt();
    let latency = json!({"median":(ms[(n-1)/2]+ms[n/2]) as f64/2.,"p95":ms[(n*95).div_ceil(100)-1],"mean":ms.iter().sum::<u64>() as f64/n as f64,"max":ms[n-1]});
    Ok(
        json!({"n":n,"correct":good,"accuracy":p,"wilson95":[(center-width).max(0.),(center+width).min(1.)],
        "ms":latency,"warnings":rows.iter().filter(|r|!r["warning"].is_null()).count(),
        "non_numeric":rows.iter().filter(|r|r["actual"].is_null()).count()}),
    )
}
// Conditional exact McNemar test. The sample is fixed and may be dependent,
// so treat this as descriptive evidence for these paired prompts.
fn exact(won: usize, lost: usize) -> f64 {
    let n = won + lost;
    let mut p = 0.5_f64.powi(n as i32);
    let mut sum = p;
    for i in 1..=won.min(lost) {
        p *= ((n + 1 - i) as f64) / i as f64;
        sum += p;
    }
    (2. * sum).min(1.)
}
fn paired(pairs: &[(&Value, &Value)]) -> Result<Value> {
    let mut improved = 0;
    let mut regressed = 0;
    let mut both = 0;
    let mut neither = 0;
    for (left, right) in pairs {
        match (left["correct"] == true, right["correct"] == true) {
            (false, true) => improved += 1,
            (true, false) => regressed += 1,
            (true, true) => both += 1,
            _ => neither += 1,
        }
    }
    let (a, b): (Vec<_>, Vec<_>) = pairs.iter().copied().unzip();
    Ok(json!({"baseline":stats(&a)?,"revised":stats(&b)?,
    "both_right":both,"both_wrong":neither,"improved":improved,"regressed":regressed,
    "exact_mcnemar_two_sided":exact(improved,regressed)}))
}
fn main() -> Result<()> {
    let args = Args::parse();
    let a = load(args.baseline)?;
    let b = load(args.revised)?;
    ensure!(
        !a.is_empty() && a.len() == b.len() && a.len() <= 512,
        "expected equal sized samples of 1–512"
    );
    let mut ids = BTreeSet::new();
    let mut by_evidence: BTreeMap<&str, Vec<&Value>> = BTreeMap::new();
    for (left, right) in a.iter().zip(&b) {
        ensure!(
            left["id"] == right["id"]
                && left["expected"] == right["expected"]
                && left["i"] == right["i"],
            "mismatched pairs"
        );
        ensure!(
            ids.insert(left["id"].as_u64().context("missing row number")?),
            "duplicate row"
        );
        for row in [left, right] {
            ensure!(
                row["expected"].is_number() && row["correct"] == (row["actual"] == row["expected"]),
                "inconsistent grading"
            );
        }
        let evidence = right["evidence"].as_str().unwrap_or("missing");
        by_evidence.entry(evidence).or_default().push(right);
    }
    let all = a.iter().zip(&b).collect::<Vec<_>>();
    let clean = all
        .iter()
        .copied()
        .filter(|(a, b)| a["warning"].is_null() && b["warning"].is_null())
        .collect::<Vec<_>>();
    let mut evidence = json!({});
    for (key, rows) in by_evidence {
        evidence[key] = stats(&rows)?;
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"all":paired(&all)?,"without_explicit_warnings":paired(&clean)?,"revised_evidence":evidence})
        )?
    );
    Ok(())
}
#[test]
fn exact_test_cases() {
    assert_eq!(exact(0, 0), 1.);
    assert_eq!(exact(4, 4), 1.);
    assert_eq!(exact(0, 5), 0.0625);
    assert_eq!(exact(3, 1), 0.625);
}
