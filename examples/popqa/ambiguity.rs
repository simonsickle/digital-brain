//! Test estimated ambiguity independently of the model's proposed answer.
//! Each question receives one unit of weight, split over its annotators.
use super::{intent, logistic, population, ridge, stats};
use anyhow::{Context, Result, ensure};
use brain::research::reader::Extractor;
use serde_json::{Value, json};
use std::collections::BTreeSet;

type Cues = [f64; intent::FEATURES];
struct Row {
    question: String,
    cues: Cues,
    fraction: f64,
    votes: usize,
    eligible: bool,
}
pub struct Sample {
    ids: BTreeSet<u64>,
    questions: BTreeSet<String>,
    rows: Vec<Row>,
}

impl Sample {
    pub fn load(s: &str) -> Result<Self> {
        let (cases, labels) = population::natural(s)?;
        let mut rows = vec![];
        let mut ids = BTreeSet::new();
        let mut questions = BTreeSet::new();
        for (case, label) in cases.into_iter().zip(labels) {
            let question = &case.question;
            let normalized = brain::research::index::words(question)
                .collect::<Vec<_>>()
                .join(" ");
            ensure!(
                ids.insert(case.id) && questions.insert(normalized),
                "duplicate identity or question"
            );
            rows.push(Row {
                cues: intent::cues(question),
                fraction: label.multiple as f64 / label.total as f64,
                votes: label.total,
                eligible: intent::eligible(question),
                question: case.question,
            });
        }
        Ok(Self {
            ids,
            questions,
            rows,
        })
    }
    pub fn fit(&self) -> Result<Cues> {
        let rows = self
            .rows
            .iter()
            .map(|r| (r.cues, r.fraction))
            .collect::<Vec<_>>();
        logistic::optimize(&rows, intent::PENALTY, |v| v)
    }
    pub fn fit_encoded(&self, reader: &Extractor) -> Result<Vec<f64>> {
        let mut x = Vec::with_capacity(self.rows.len());
        let mut y = Vec::with_capacity(self.rows.len());
        for (i, r) in self.rows.iter().enumerate() {
            x.push(
                intent::encoded(&r.question, reader)
                    .with_context(|| format!("cannot encode training row {i}"))?,
            );
            y.push(r.fraction);
        }
        ridge::fit(x, &y, intent::CONTEXT_PENALTY)
    }
    pub fn compare(&self, test: &Self, reader: Option<&Extractor>) -> Result<Value> {
        ensure!(
            self.ids.is_disjoint(&test.ids) && self.questions.is_disjoint(&test.questions),
            "training and evaluation must be disjoint"
        );
        let w = self.fit()?;
        let base = self.rows.iter().map(|r| r.fraction).sum::<f64>() / self.rows.len() as f64;
        let all = test
            .rows
            .iter()
            .map(|r| Rated {
                p: logistic::predict(r.cues, w),
                target: r.fraction,
                eligible: r.eligible,
            })
            .collect::<Vec<_>>();
        let eligible = all
            .iter()
            .copied()
            .filter(|r| r.eligible)
            .collect::<Vec<_>>();
        let votes = |data: &Sample| data.rows.iter().map(|r| r.votes).sum::<usize>();
        let mut result = json!({
            "development":self.rows.len(),"development_votes":votes(self),"base_rate":base,
            "evaluation":test.rows.len(),"evaluation_votes":votes(test),"threshold":intent::THRESHOLD,
            "all":metrics(&all,base),"eligible":metrics(&eligible,base)
        });
        if let Some(reader) = reader {
            let parameters = self.fit_encoded(reader)?;
            let mut neural = Vec::with_capacity(all.len());
            for (i, (r, rating)) in test.rows.iter().zip(&all).enumerate() {
                let p = intent::encoded(&r.question, reader)
                    .and_then(|x| intent::predict(&x, &parameters))
                    .with_context(|| format!("cannot predict evaluation row {i}"))?;
                neural.push(Rated { p, ..*rating });
            }
            let eligible_neural = neural
                .iter()
                .copied()
                .filter(|r| r.eligible)
                .collect::<Vec<_>>();
            result["reader"] = json!({
                "all":metrics(&neural,base),"eligible":metrics(&eligible_neural,base),
                "eligible_vs_wording":paired(&eligible,&eligible_neural)
            });
        }
        Ok(result)
    }
}
#[derive(Clone, Copy)]
struct Rated {
    p: f64,
    target: f64,
    eligible: bool,
}
impl Rated {
    /// Expected squared error on a uniformly sampled annotation.
    fn error(self, p: f64) -> f64 {
        self.target * (1. - p).powi(2) + (1. - self.target) * p.powi(2)
    }
}
fn group(rows: &[Rated]) -> Value {
    let n = rows.len();
    let avg = |f: fn(&Rated) -> f64| (n > 0).then(|| rows.iter().map(f).sum::<f64>() / n as f64);
    json!({"questions":n,"mean_prediction":avg(|r|r.p),"observed":avg(|r|r.target)})
}

fn paired(first: &[Rated], second: &[Rated]) -> Value {
    if first.is_empty() {
        return Value::Null;
    }
    let gain: Vec<_> = first
        .iter()
        .zip(second)
        .map(|(a, b)| a.error(a.p) - b.error(b.p))
        .collect();
    let mean = gain.iter().sum::<f64>() / gain.len() as f64;
    let interval = stats::variance_of_mean(&gain).map(|v| {
        let d = 1.96 * v.sqrt();
        [mean - d, mean + d]
    });
    json!({"brier_improvement":mean,"improvement_95":interval})
}

fn metrics(rows: &[Rated], base: f64) -> Value {
    if rows.is_empty() {
        return Value::Null;
    }
    let positives = rows
        .iter()
        .copied()
        .filter(|r| r.p >= intent::THRESHOLD)
        .collect::<Vec<_>>();
    let mut majority = rows
        .iter()
        .filter(|r| r.target != 0.5)
        .map(|r| (r.p, r.target > 0.5))
        .collect::<Vec<_>>();
    majority.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = rows.len() as f64;
    let improvement: Vec<_> = rows.iter().map(|r| r.error(base) - r.error(r.p)).collect();
    let gain = improvement.iter().sum::<f64>() / n;
    let brier = rows.iter().map(|r| r.error(r.p)).sum::<f64>() / n;
    let interval = stats::variance_of_mean(&improvement).map(|v| {
        let bound = 1.96 * v.sqrt();
        [gain - bound, gain + bound]
    });
    let bands = (0..5)
        .map(|i| {
            group(
                &rows
                    .iter()
                    .copied()
                    .filter(|r| ((5. * r.p) as usize).min(4) == i)
                    .collect::<Vec<_>>(),
            )
        })
        .collect::<Vec<_>>();
    json!({
        "sample":group(rows),"flagged":group(&positives),"fifths":bands,
        "majority_ties":rows.len()-majority.len(),"majority_auc":stats::auc(&majority),"majority_auc_95":stats::auc_interval(&majority),
        "brier":brier,"constant_brier":brier+gain,"improvement":gain,"improvement_95":interval,
    })
}

#[test]
fn tied_annotations_still_contribute_to_the_probability_score() {
    let ratings = [(0.1, 0.), (0.8, 1.), (0.6, 0.5)].map(|(p, target)| Rated {
        p,
        target,
        eligible: true,
    });
    let result = metrics(&ratings, 0.5);
    assert_eq!(result["majority_ties"], 1);
    assert_eq!(result["majority_auc"], 1.0);
    assert!((result["brier"].as_f64().unwrap() - (0.01 + 0.04 + 0.26) / 3.).abs() < 1e-12);
    assert_eq!(result["flagged"]["questions"], 1);
}
#[test]
fn a_changed_label_or_id_cannot_make_a_training_question_into_a_test() {
    let s = r#"[{"id":"1","question":"Who sang this song?","annotations":[{"type":"singleAnswer","answer":["A"]}]}]"#;
    let training = Sample::load(s).unwrap();
    for t in [
        s.replace("1", "2").replace("Who", "WHO"),
        s.replace("song", "ballad"),
    ] {
        let test = Sample::load(&t).unwrap();
        assert!(
            training
                .compare(&test, None)
                .unwrap_err()
                .to_string()
                .contains("disjoint")
        );
    }
}
