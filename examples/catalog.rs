//! Compare two rankings on the same BEIR queries with short, fixed cutoffs.
use anyhow::{Context, Result, ensure};
use brain::research::{index::Scoring, library::Library};
use clap::Parser;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::PathBuf,
    time::Instant,
};

#[derive(Parser)]
struct Args {
    index: PathBuf,
    /// BEIR queries.jsonl
    queries: PathBuf,
    /// One BEIR split of tab-separated relevance labels
    judgments: PathBuf,
}
#[derive(Deserialize)]
struct Query {
    #[serde(rename = "_id")]
    id: String,
    text: String,
}
type Grades = BTreeMap<String, u32>;
fn judgments(tsv: &str) -> Result<BTreeMap<String, Grades>> {
    let mut lines = tsv.lines();
    ensure!(
        lines.next() == Some("query-id\tcorpus-id\tscore"),
        "expected BEIR judgments"
    );
    let mut queries: BTreeMap<String, Grades> = BTreeMap::new();
    for line in lines {
        let fields: Vec<_> = line.split('\t').collect();
        ensure!(
            fields.len() == 3 && !fields[0].is_empty() && !fields[1].is_empty(),
            "malformed judgment"
        );
        let prev = queries
            .entry(fields[0].into())
            .or_default()
            .insert(fields[1].into(), fields[2].parse()?);
        ensure!(prev.is_none(), "repeated judgment");
    }
    ensure!(!queries.is_empty(), "no labels");
    Ok(queries)
}

#[derive(Default, Clone, Copy)]
struct Observation {
    hit1: f64,
    hit10: f64,
    recall: f64,
    reciprocal: f64,
    ndcg: f64,
    micros: u64,
}
fn dcg(list: &[u32]) -> f64 {
    list.iter()
        .take(10)
        .enumerate()
        .map(|(i, &grade)| f64::from(grade) / ((i + 2) as f64).log2())
        .sum()
}
fn score<'a>(ids: impl Iterator<Item = &'a str>, correct: &Grades) -> Result<Observation> {
    let mut seen = BTreeSet::new();
    let mut ranks = vec![];
    for id in ids.take(10) {
        ensure!(seen.insert(id), "repeated article in results");
        ranks.push(correct.get(id).copied().unwrap_or_default());
    }
    let mut ideal = correct.values().copied().collect::<Vec<_>>();
    ideal.sort_unstable_by(|a, b| b.cmp(a));
    let n = ideal.iter().filter(|v| **v > 0).count();
    ensure!(n > 0, "question without positive judgments");
    let first = ranks.iter().position(|&grade| grade > 0);
    Ok(Observation {
        hit1: f64::from(first == Some(0)),
        hit10: f64::from(first.is_some()),
        recall: ranks.iter().filter(|v| **v > 0).count() as f64 / n as f64,
        reciprocal: first.map_or(0., |i| 1. / (i + 1) as f64),
        ndcg: dcg(&ranks) / dcg(&ideal),
        micros: 0,
    })
}

fn report(rows: &[Observation]) -> Value {
    let avg =
        |field: fn(&Observation) -> f64| rows.iter().map(field).sum::<f64>() / rows.len() as f64;
    let mut times: Vec<_> = rows.iter().map(|r| r.micros).collect();
    times.sort_unstable();
    let percentile = |n: usize| times[(n * times.len()).div_ceil(100) - 1];
    json!({
        "hit_at_1":avg(|v|v.hit1), "hit_at_10":avg(|v|v.hit10),
        "recall_at_10":avg(|v|v.recall), "mrr_at_10":avg(|v|v.reciprocal),
        "ndcg_at_10":avg(|v|v.ndcg),
        "microseconds":{"p50":percentile(50),"p95":percentile(95),"max":times.last()}
    })
}

/// Paired resampling keeps a difficult query in both arms of a draw.
fn differences(first: &[Observation], second: &[Observation]) -> Value {
    let delta: Vec<_> = first
        .iter()
        .zip(second)
        .map(|(a, b)| b.ndcg - a.ndcg)
        .collect();
    let mut state = 42u64;
    let mut draws = Vec::with_capacity(5000);
    let n = delta.len();
    for _ in 0..5000 {
        let mut sum = 0.;
        for _ in 0..n {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            sum += delta[(state % n as u64) as usize];
        }
        draws.push(sum / n as f64);
    }
    draws.sort_unstable_by(f64::total_cmp);
    json!({"mean":delta.iter().sum::<f64>()/n as f64,"paired_bootstrap_95":[draws[124],draws[4874]]})
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut queries = BTreeMap::new();
    for line in fs::read_to_string(args.queries)?.lines() {
        let q: Query = serde_json::from_str(line)?;
        ensure!(queries.insert(q.id, q.text).is_none(), "duplicate query");
    }
    let labels = judgments(&fs::read_to_string(args.judgments)?)?;
    let start = Instant::now();
    let library = Library::open(&args.index)?;
    let open_us = start.elapsed().as_micros();
    let mut rows = [vec![], vec![]];
    // Alternate which method runs first to distribute cold disk reads.
    for (i, (id, grades)) in labels.iter().enumerate() {
        let question = queries.get(id).context("missing query")?;
        for j in [i % 2, 1 - i % 2] {
            let method = [Scoring::Overlap, Scoring::Bm25][j];
            let now = Instant::now();
            let hits = library.rank(question, 10, method)?;
            let micros = now.elapsed().as_micros() as u64;
            let mut row = score(hits.iter().map(|v| v.article.id.as_str()), grades)?;
            row.micros = micros;
            rows[j].push(row);
        }
    }
    let v = json!({"index":library.stats(),"open_microseconds":open_us,"queries":labels.len(),
        "overlap":report(&rows[0]),"bm25":report(&rows[1]),"gain_ndcg_at_10":differences(&rows[0],&rows[1])});
    println!("{}", serde_json::to_string_pretty(&v)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grades_use_linear_gain_and_count_unjudged_documents_as_misses() {
        let labels =
            judgments("query-id\tcorpus-id\tscore\r\nQ\tA\t2\r\nQ\tB\t1\r\nQ\tC\t0\r\n").unwrap();
        let a = score(["unknown", "B", "C"].into_iter(), &labels["Q"]).unwrap();
        assert_eq!(
            (a.hit1, a.hit10, a.recall, a.reciprocal),
            (0., 1., 0.5, 0.5)
        );
        assert!((a.ndcg - 1. / (2. * 3f64.log2() + 1.)).abs() < 1e-12);
        assert!(score(["A", "A"].into_iter(), &labels["Q"]).is_err());
        let b = score(["A", "B"].into_iter(), &labels["Q"]).unwrap();
        assert_eq!(b.ndcg, 1.);
        assert_eq!(differences(&[a, a], &[b, b])["mean"], 1. - a.ndcg);
    }
    #[test]
    fn the_cutoff_is_ten_even_if_more_results_are_available() {
        let grades = BTreeMap::from([("A".into(), 1)]);
        let hits = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "A"];
        let row = score(hits.into_iter(), &grades).unwrap();
        assert_eq!((row.ndcg, row.hit10, row.reciprocal), (0., 0., 0.));
        assert!(judgments("query-id\tcorpus-id\tscore\nq\tx\t1\nq\tx\t2").is_err());
    }
}
