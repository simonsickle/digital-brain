//! Reproducible local document ranking and passage answerability tests.
//! The inference functions see only document text, title and question.
use anyhow::{Context, Result, ensure};
use brain::research::{
    index::{Index, Scoring, words},
    support::{Coefficients, Features, N, evaluate},
};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    task: Task,
}
#[derive(Subcommand)]
enum Task {
    Rank {
        corpus: PathBuf,
        queries: PathBuf,
        judgments: PathBuf,
    },
    /// Train on one JSON article per line. No data from reserved articles.
    Fit { articles: PathBuf, output: PathBuf },
    /// Evaluate a saved model on one JSON article per line.
    Read { articles: PathBuf, model: PathBuf },
}
#[derive(Deserialize)]
struct Raw {
    #[serde(rename = "_id")]
    id: String,
    #[serde(default)]
    title: String,
    text: String,
}
#[derive(Default, Serialize)]
struct Ranking {
    queries: usize,
    recall_1: f64,
    recall_5: f64,
    recall_10: f64,
    ndcg_10: f64,
    mrr_10: f64,
}
impl Ranking {
    fn add(&mut self, answer: &[&str], gold: &BTreeSet<String>) {
        self.queries += 1;
        let relevant = answer.iter().map(|v| gold.contains(*v)).collect::<Vec<_>>();
        let recall = |k| relevant.iter().take(k).filter(|&&b| b).count() as f64 / gold.len() as f64;
        let discount = |i: usize| 1. / ((2 + i) as f64).log2();
        let dcg = relevant
            .iter()
            .enumerate()
            .filter(|(_, b)| **b)
            .map(|(i, _)| discount(i))
            .sum::<f64>();
        let idcg = (0..gold.len().min(10)).map(discount).sum::<f64>();
        self.recall_1 += recall(1);
        self.recall_5 += recall(5);
        self.recall_10 += recall(10);
        self.ndcg_10 += dcg / idcg;
        self.mrr_10 += relevant
            .iter()
            .position(|&x| x)
            .map_or(0., |p| 1. / (p + 1) as f64);
    }
    fn finish(mut self) -> Self {
        for v in [
            &mut self.recall_1,
            &mut self.recall_5,
            &mut self.recall_10,
            &mut self.ndcg_10,
            &mut self.mrr_10,
        ] {
            *v /= self.queries as f64;
        }
        self
    }
}
fn rank(corpus: &Path, queries: &Path, judgments: &Path) -> Result<Value> {
    let mut ids = vec![];
    let mut index = Index::default();
    for line in fs::read_to_string(corpus)?.lines() {
        let v: Raw = serde_json::from_str(line)?;
        index.add(&v.title, &v.text);
        ids.push(v.id);
    }
    let mut gold = BTreeMap::<String, BTreeSet<String>>::new();
    for line in fs::read_to_string(judgments)?.lines().skip(1) {
        let vals = line.split('\t').collect::<Vec<_>>();
        ensure!(
            vals.len() == 3 && vals[2] == "1",
            "expected binary positive judgments"
        );
        gold.entry(vals[0].into())
            .or_default()
            .insert(vals[1].into());
    }
    let (mut overlap, mut bm25) = (Ranking::default(), Ranking::default());
    for line in fs::read_to_string(queries)?.lines() {
        let q: Raw = serde_json::from_str(line)?;
        let Some(g) = gold.remove(&q.id) else {
            continue;
        };
        for (method, metric) in [(Scoring::Overlap, &mut overlap), (Scoring::Bm25, &mut bm25)] {
            let v = index
                .search(&q.text, method, 10)
                .into_iter()
                .map(|h| ids[h.index].as_str())
                .collect::<Vec<_>>();
            metric.add(&v, &g);
        }
    }
    ensure!(
        gold.is_empty() && overlap.queries > 0,
        "incomplete query set"
    );
    Ok(json!({"corpus":ids.len(),"overlap":overlap.finish(),"bm25":bm25.finish()}))
}

#[derive(Deserialize)]
struct Article {
    paragraphs: Vec<Paragraph>,
}
#[derive(Deserialize)]
struct Paragraph {
    context: String,
    qas: Vec<Question>,
}
#[derive(Deserialize)]
struct Question {
    question: String,
    is_impossible: bool,
    answers: Vec<Text>,
}
#[derive(Deserialize)]
struct Text {
    text: String,
}
struct Sample {
    features: Features,
    possible: bool,
    hit: bool,
}
fn questions(path: &Path) -> Result<Vec<Sample>> {
    let mut rows = vec![];
    for line in fs::read_to_string(path)?.lines() {
        let article: Article = serde_json::from_str(line)?;
        for p in article.paragraphs {
            for q in p.qas {
                let result = evaluate(&q.question, &p.context);
                let answer = words(result.excerpt).collect::<Vec<_>>();
                let hit = q.answers.iter().any(|a| {
                    let gold = words(&a.text).collect::<Vec<_>>();
                    !gold.is_empty() && answer.windows(gold.len()).any(|s| s == gold)
                });
                rows.push(Sample {
                    features: result.vector,
                    possible: !q.is_impossible,
                    hit,
                });
            }
        }
    }
    ensure!(!rows.is_empty(), "no questions");
    Ok(rows)
}
#[derive(Serialize, Deserialize)]
struct Fit {
    base: f64,
    model: Coefficients,
}
fn fit(data: &[Sample]) -> Fit {
    let base = data.iter().filter(|r| r.possible).count() as f64 / data.len() as f64;
    let mut model = Coefficients {
        bias: 0.,
        weights: [0.; N],
    };
    let (mut m, mut v) = ([0.; N + 1], [0.; N + 1]);
    for i in 1..=240 {
        let mut g = [0.; N + 1];
        for row in data {
            let error = model.estimate(&row.features) - f64::from(row.possible);
            for (b, x) in g.iter_mut().zip(row.features) {
                *b += error * x;
            }
            g[N] += error;
        }
        for (j, w) in model
            .weights
            .iter_mut()
            .chain([&mut model.bias])
            .enumerate()
        {
            let grad = g[j] / data.len() as f64 + if j < N { 0.0005 * *w } else { 0. };
            m[j] = 0.9 * m[j] + 0.1 * grad;
            v[j] = 0.999 * v[j] + 0.001 * grad * grad;
            *w -= 0.05 * (m[j] / (1. - 0.9f64.powi(i)))
                / ((v[j] / (1. - 0.999f64.powi(i))).sqrt() + 1e-8);
        }
    }
    Fit { base, model }
}
fn score(rows: &[Sample], pred: impl Fn(&Sample) -> f64) -> Result<Value> {
    let n = rows.len();
    let mut scores = rows.iter().map(|r| (pred(r), r)).collect::<Vec<_>>();
    scores.sort_by(|a, b| a.0.total_cmp(&b.0));
    let positives = rows.iter().filter(|r| r.possible).count();
    let negatives = n - positives;
    ensure!(positives > 0 && negatives > 0, "need both classes");
    let mut better = 0.;
    let mut below = 0;
    for group in scores.chunk_by(|a, b| a.0 == b.0) {
        let yes = group.iter().filter(|r| r.1.possible).count();
        let no = group.len() - yes;
        better += yes as f64 * (below as f64 + no as f64 * 0.5);
        below += no;
    }
    let auc = better / (positives * negatives) as f64;
    let brier = scores
        .iter()
        .map(|(p, r)| (p - f64::from(r.possible)).powi(2))
        .sum::<f64>()
        / n as f64;
    let at = |threshold: f64| {
        let selected = scores
            .iter()
            .filter(|(p, _)| *p >= threshold)
            .map(|r| r.1)
            .collect::<Vec<_>>();
        let tp = selected.iter().filter(|s| s.possible).count();
        let hits = selected.iter().filter(|s| s.hit).count();
        let fp = selected.len() - tp;
        let precision = (!selected.is_empty()).then(|| tp as f64 / selected.len() as f64);
        let balanced = 0.5 * (tp as f64 / positives as f64 + 1. - fp as f64 / negatives as f64);
        json!({"threshold":threshold,"selected":selected.len(),"precision":precision,"coverage":selected.len()as f64/n as f64,"balanced_accuracy":balanced,"answerable":tp,"quote_contains_answer":hits})
    };
    Ok(json!({"auc":auc,"brier":brier,"at_50":at(0.5),"at_80":at(0.8)}))
}
fn main() -> Result<()> {
    let summarize = |rows: &[Sample], model: Fit| -> Result<Value> {
        Ok(
            json!({"total":rows.len(),"answerable":rows.iter().filter(|r|r.possible).count(),"quoted":rows.iter().filter(|r|r.hit).count(),"base_rate":model.base,"constant":score(rows,|_|model.base)?,"trained":score(rows,|r|model.model.estimate(&r.features))?}),
        )
    };
    let v = match Args::parse().task {
        Task::Rank {
            corpus,
            queries,
            judgments,
        } => rank(&corpus, &queries, &judgments)?,
        Task::Fit { articles, output } => {
            let rows = questions(&articles)?;
            let model = fit(&rows);
            fs::write(output, serde_json::to_string_pretty(&model)? + "\n")?;
            summarize(&rows, model)?
        }
        Task::Read { articles, model } => summarize(
            &questions(&articles)?,
            serde_json::from_str(&fs::read_to_string(model)?).context("missing model")?,
        )?,
    };
    println!("{}", serde_json::to_string_pretty(&v)?);
    Ok(())
}
