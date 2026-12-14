//! Estimate how often reading the first few documents could yield a listed
//! answer. An incidental mention is a positive label for this task only.
use super::{logistic, population::Case};
use anyhow::{Result, ensure};
use brain::research::library::{FEATURES, Library, WEIGHTS};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs::File,
    io::{self, BufRead, Write},
    path::Path,
};

#[derive(Debug, Serialize, Deserialize)]
struct Measurement {
    name: usize,
    word: usize,
    features: [f64; FEATURES],
    mentioned: bool,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct Question {
    index: usize,
    subject: u64,
    echo: bool,
    rows: Vec<Measurement>,
}
pub fn collect(path: &Path, cases: &[Case], start: usize, count: usize) -> Result<()> {
    let library = Library::open(path)?;
    ensure!(
        library.calibrated_ranking(),
        "expected the pinned DBpedia collection"
    );
    let mut out = io::stdout().lock();
    for (index, case) in cases.iter().enumerate().skip(start).take(count) {
        let candidates = library.pool(&case.question)?;
        let rows = candidates
            .into_iter()
            .map(|doc| Measurement {
                name: doc.name_rank,
                word: doc.word_rank,
                features: doc.features,
                mentioned: case.mentions_answer(&doc.article.text),
            })
            .collect();
        let sample = Question {
            index,
            subject: case.id,
            echo: case.mentions_answer(&case.question),
            rows,
        };
        writeln!(out, "{}", serde_json::to_string(&sample)?)?;
    }
    Ok(())
}
pub fn load(path: &Path) -> Result<Vec<Question>> {
    io::BufReader::new(File::open(path)?)
        .lines()
        .map(|line| Ok(serde_json::from_str(&line?)?))
        .collect()
}
fn validate(data: &[Question], subjects: &mut BTreeSet<u64>) -> Result<()> {
    ensure!(
        !data.is_empty() && data.iter().any(|q| !q.echo),
        "no questions after exclusions"
    );
    for (i, q) in data.iter().enumerate() {
        ensure!(
            q.index.checked_sub(data[0].index) == Some(i)
                && subjects.insert(q.subject)
                && q.rows.len() <= 22,
            "nonconsecutive questions, duplicate subject or too many passages"
        );
        let mut seen = [BTreeSet::new(), BTreeSet::new()];
        for row in &q.rows {
            ensure!(
                row.name <= 12
                    && row.word <= 10
                    && row.name + row.word != 0
                    && (row.name == 0 || seen[0].insert(row.name))
                    && (row.word == 0 || seen[1].insert(row.word)),
                "invalid rank"
            );
            ensure!(
                row.features[0] == 1.
                    && row
                        .features
                        .iter()
                        .all(|x| x.is_finite() && (0.0..=3.).contains(x)),
                "invalid predictors"
            );
        }
    }
    Ok(())
}
pub fn fit(data: &[Question]) -> Result<[f64; FEATURES]> {
    validate(data, &mut BTreeSet::new())?;
    let observations = data
        .iter()
        .filter(|q| !q.echo)
        .flat_map(|q| &q.rows)
        .map(|row| (row.features, row.mentioned))
        .collect::<Vec<_>>();
    logistic::fit(&observations)
}
fn hits(ranks: &[usize]) -> Value {
    let count = |k| ranks.iter().filter(|&&r| r > 0 && r <= k).count();
    json!({"first":count(1),"three":count(3),"ten":count(10),"any":count(22)})
}
fn compare(a: &[usize], b: &[usize], k: usize) -> Value {
    let mut gained = 0;
    let mut lost = 0;
    for (&x, &y) in a.iter().zip(b) {
        let hit = |r| r > 0 && r <= k;
        gained += usize::from(!hit(x) && hit(y));
        lost += usize::from(hit(x) && !hit(y));
    }
    let n = a.len() as f64;
    let mean = (gained as f64 - lost as f64) / n;
    let se = if n > 1. {
        (((gained + lost) as f64 / n - mean.powi(2)).max(0.) / (n - 1.)).sqrt()
    } else {
        0.
    };
    json!({"gained":gained,"lost":lost,"difference":mean,"paired_normal_95":[mean-1.96*se,mean+1.96*se]})
}
pub fn evaluate(train: &[Question], data: &[Question]) -> Result<Value> {
    let mut subjects = BTreeSet::new();
    validate(train, &mut subjects)?;
    validate(data, &mut subjects)?;
    ensure!(
        train.last().unwrap().index < data[0].index,
        "development must precede evaluation"
    );
    let weights = fit(train)?;
    let mut names = vec![];
    let mut words = vec![];
    let mut fused = vec![];
    for q in data.iter().filter(|q| !q.echo) {
        let original = |f: fn(&Measurement) -> usize| {
            q.rows
                .iter()
                .filter(|v| v.mentioned)
                .map(f)
                .filter(|&r| r > 0)
                .min()
                .unwrap_or_default()
        };
        names.push(original(|v| v.name));
        words.push(original(|v| v.word));
        let mut ranked: Vec<_> = q
            .rows
            .iter()
            .map(|v| (logistic::predict(v.features, weights), v.mentioned))
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        fused.push(ranked.iter().position(|v| v.1).map_or(0, |i| i + 1));
    }
    Ok(json!({
        "development":train.len(),"evaluation":data.len(),"start":data[0].index,
        "matches_packaged_fit":weights.iter().zip(WEIGHTS.iter()).all(|(v,w)|(v-w).abs()<1e-8),
        "echoes":data.len()-words.len(),"n":words.len(),
        "name":hits(&names),"bm25":hits(&words),"combined":hits(&fused),
        "gain_over_bm25_at_3":compare(&words,&fused,3),
        "gain_over_name_at_3":compare(&names,&fused,3)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn first_hit_is_evaluated_per_question_with_absent_candidates_counted() {
        assert_eq!(
            hits(&[0, 1, 4, 3, 18]),
            json!({"first":1,"three":2,"ten":3,"any":4})
        );
        let pair = compare(&[1, 2, 4, 0, 0], &[4, 1, 2, 3, 10], 3);
        assert_eq!(pair["lost"], 1);
        assert_eq!(pair["gained"], 2);
        assert_eq!(pair["difference"], 0.2);
    }
    #[test]
    fn reject_overlapping_subjects_mixed_batches_or_repeat_ranks() {
        let sample = |index, subject| Question {
            index,
            subject,
            echo: false,
            rows: vec![
                Measurement {
                    name: 1,
                    word: 1,
                    features: [1.; FEATURES],
                    mentioned: true,
                },
                Measurement {
                    name: 2,
                    word: 0,
                    features: [1.; FEATURES],
                    mentioned: false,
                },
            ],
        };
        let train = [sample(0, 1), sample(1, 2)];
        assert!(evaluate(&train, &[sample(2, 2)]).is_err());
        assert!(evaluate(&train, &[sample(0, 3)]).is_err());
        let mut data = [sample(2, 3), sample(3, 4)];
        assert_eq!(evaluate(&train, &data).unwrap()["n"], 2);
        data[1].rows[1].word = 1;
        assert!(evaluate(&train, &data).is_err());
    }
}
