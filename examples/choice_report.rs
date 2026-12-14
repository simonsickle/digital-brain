//! Aggregate the three-policy JSONL emitted by examples/choices.rs.
//! Correctness is paired within questions. The larger arm's votes never
//! enter screening decisions. This program reads completed evaluations.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeSet, env, fs};

#[derive(Deserialize)]
struct Row {
    id: String,
    fast: Sample,
    deep: Sample,
    cascade: Sample,
}

#[derive(Deserialize)]
struct Sample {
    ms: u64,
    exact: bool,
    leading_correct: bool,
    well_formed: bool,
    source: Option<String>,
    error: Option<String>,
    calls: Option<u64>,
    selection: Option<brain::choice::Selection>,
}

impl Sample {
    fn screen(&self) -> Option<brain::choice::Screen> {
        self.selection.as_ref()?.screen
    }
    fn larger_calls(&self) -> u64 {
        use brain::choice::Resolution::*;
        match self.screen().map(|s| s.resolution) {
            Some(Accepted) => 0,
            Some(DeepUnavailable) => 1,
            Some(Escalated | FastUnavailable) => self.calls.unwrap_or_default().saturating_sub(1),
            None if self.source.as_deref() == Some("deep") => self.calls.unwrap_or_default(),
            None => 0,
        }
    }
}

fn distribution(mut ms: Vec<u64>) -> Value {
    ms.sort_unstable();
    let len = ms.len();
    assert!(len > 0);
    let median = (ms[len / 2] as f64 + ms[(len - 1) / 2] as f64) * 0.5;
    let sum = ms.iter().map(|x| *x as u128).sum::<u128>();
    json!({"total":sum,"mean":sum as f64/len as f64,"median":median,"p95":ms[(95*len).div_ceil(100)-1]})
}
fn stats(samples: Vec<&Sample>) -> Value {
    let count = |p: fn(&Sample) -> bool| samples.iter().filter(|r| p(r)).count();
    json!({
        "n":samples.len(),"correct":count(|r|r.exact),"leading":count(|r|r.leading_correct),
        "invalid":count(|r|!r.well_formed),"errors":count(|r|r.error.is_some()),
        "incomplete_reviews":count(|r|r.selection.as_ref().is_some_and(|s|s.interrupted)),
        "without_call_count":count(|r|r.calls.is_none()),
        "model_calls":samples.iter().filter_map(|v|v.calls).sum::<u64>(),
        "larger_calls":samples.iter().map(|v|v.larger_calls()).sum::<u64>(),
        "larger_questions":count(|r|r.larger_calls()>0),
        "ms":distribution(samples.iter().map(|r|r.ms).collect())
    })
}

/// Two tails of Binomial(up + down, 1/2). Start at the largest included
/// term to keep small tail probabilities representable for bigger files.
fn paired(outcomes: impl Iterator<Item = (bool, bool)>) -> Value {
    let (mut up, mut down) = (0usize, 0usize);
    for (a, b) in outcomes {
        up += usize::from(!a && b);
        down += usize::from(a && !b);
    }
    let n = up + down;
    let m = up.min(down);
    let mut term = -(n as f64) * std::f64::consts::LN_2;
    for k in 1..=m {
        term += ((n + 1 - k) as f64 / k as f64).ln();
    }
    let mut term = term.exp();
    let mut sum = term;
    for k in (1..=m).rev() {
        term *= k as f64 / (n + 1 - k) as f64;
        sum += term;
    }
    json!({"gains":up,"losses":down,"p_two_sided":(2.*sum).min(1.)})
}
fn aggregate(rows: &[Row]) -> Value {
    use brain::choice::Resolution::*;
    let mut changed_first = 0;
    let mut changed_large = 0;
    let mut missing = 0;
    let mut changed_gap = 0;
    for row in rows {
        let Some(screen) = row.cascade.screen() else {
            continue;
        };
        if let Some(fast) = &row.fast.selection {
            changed_first += usize::from(fast.votes.first().copied() != screen.label);
            changed_gap += usize::from(match (fast.first_gap, screen.gap) {
                (Some(x), Some(y)) => (x - y).abs() > 1e-4,
                (None, None) => false,
                _ => true,
            });
        } else {
            missing += 1;
        }
        if screen.resolution == Escalated {
            match (&row.deep.selection, &row.cascade.selection) {
                (Some(a), Some(b)) => changed_large += usize::from(a.selected != b.selected),
                _ => missing += 1,
            }
        }
    }
    let subset = |method| {
        let selected: Vec<_> = rows
            .iter()
            .filter(|r| r.cascade.screen().map(|v| v.resolution) == method)
            .collect();
        json!({
            "n":selected.len(),
            "correct":selected.iter().filter(|r|r.cascade.exact).count(),
            "fast_correct":selected.iter().filter(|r|r.fast.exact).count(),
            "deep_correct":selected.iter().filter(|r|r.deep.exact).count(),
        })
    };
    json!({
        "questions":rows.len(),"unique_ids":rows.iter().map(|r|&r.id).collect::<BTreeSet<_>>().len(),
        "fast":stats(rows.iter().map(|r|&r.fast).collect()),
        "deep":stats(rows.iter().map(|r|&r.deep).collect()),
        "cascade":stats(rows.iter().map(|r|&r.cascade).collect()),
        "accepted":subset(Some(Accepted)), "escalated":subset(Some(Escalated)),
        "fast_unavailable":subset(Some(FastUnavailable)), "deep_unavailable":subset(Some(DeepUnavailable)),
        "bypassed":subset(None),
        "cascade_vs_fast":paired(rows.iter().map(|r|(r.fast.exact,r.cascade.exact))),
        "cascade_vs_deep":paired(rows.iter().map(|r|(r.deep.exact,r.cascade.exact))),
        "replication":{"switched_first":changed_first,"gap_changed_over_1e_4":changed_gap,
            "switched_after_escalation":changed_large,"missing":missing}
    })
}
fn main() -> Result<()> {
    let mut rows = Vec::<Row>::new();
    let mut parts = Vec::new();
    for file in env::args_os().skip(1) {
        let start = rows.len();
        for (i, line) in fs::read_to_string(&file)?.lines().enumerate() {
            rows.push(
                serde_json::from_str(line)
                    .with_context(|| format!("invalid row {} in {file:?}", i + 1))?,
            );
        }
        ensure!(rows.len() > start, "empty results file");
        parts.push(aggregate(&rows[start..]));
    }
    ensure!(
        !rows.is_empty(),
        "pass one or more JSONL files from choices --compare-policies"
    );
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"parts":parts,"overall":aggregate(&rows)}))?
    );
    Ok(())
}

#[test]
fn paired_counts_tails_and_percentiles() {
    let p = paired([(true, true), (false, false)].into_iter());
    assert_eq!(p["p_two_sided"], 1.);
    let p = paired(std::iter::repeat_n((false, true), 6).chain([(true, false)]));
    assert_eq!(p["gains"], 6);
    assert_eq!(p["losses"], 1);
    assert!((p["p_two_sided"].as_f64().unwrap() - 0.125).abs() < 1e-12);
    let t = distribution((1..=20).rev().collect());
    assert_eq!(t["median"], 10.5);
    assert_eq!(t["p95"], 19);
    assert_eq!(distribution(vec![9, 8, 7])["median"], 8.);
}
