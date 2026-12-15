//! Measure word-search confidence independently of ambiguity. One accepted
//! interpretation is sufficient for this label, even if another is possible.
use super::{Record, Span, features, report, select, validate};
use crate::{logistic, population, stats};
use anyhow::{Result, ensure};
use brain::research::{
    index::words,
    intent,
    library::{
        answers::{FIT, THRESHOLD},
        natural::{self, Question, Weights},
    },
};
use serde_json::{Value, json};
use std::{collections::BTreeSet, fs, path::Path};

pub struct Sample {
    ids: BTreeSet<u64>,
    questions: BTreeSet<String>,
    available: usize,
    echoes: usize,
    eligible: usize,
    observed: Vec<(Question, Record)>,
}

fn original(s: &Span) -> f64 {
    logistic::predict(features(s), *FIT)
}

/// Re-score PopQA without refitting either model. Keep name matches,
/// ineligible questions and retrieval failures in the denominator.
pub fn transfer(cases: &[population::Case], data: &[Record]) -> Result<Value> {
    validate(data, &mut BTreeSet::new())?;
    let (mut before, mut after) = (vec![], vec![]);
    let (mut eligible, mut word_only) = (0, 0);
    for r in data {
        let Some(case) = cases.get(r.index) else {
            anyhow::bail!("unknown question index")
        };
        let q = &case.question;
        ensure!(
            case.id == r.subject && r.echo == case.mentions_answer(q),
            "reading does not match PopQA question {}",
            r.index
        );
        if r.echo {
            continue;
        }
        eligible += 1;
        if let Some(best) = select(r, original) {
            before.push(best);
            if let Some(kind) = Question::new(
                q,
                r.rows
                    .iter()
                    .map(|s| s.features.as_slice().try_into().unwrap()),
            ) {
                word_only += 1;
                after.push(select(r, |s| kind.probability(&features(s))).unwrap());
            } else {
                after.push(best);
            }
        }
    }
    Ok(
        json!({"start":data[0].index,"total":data.len(),"non_echo":eligible,
        "word_only":word_only,"original":report(&before,eligible),"with_word_search":report(&after,eligible)}),
    )
}

fn summary(changes: &[f64]) -> Value {
    let mean = changes.iter().sum::<f64>() / changes.len() as f64;
    let interval = stats::variance_of_mean(changes).map(|v| {
        let half = 1.96 * v.sqrt();
        [mean - half, mean + half]
    });
    json!({"mean":mean,"interval_95":interval})
}

impl Sample {
    pub fn load(json: &Path, readings: &Path) -> Result<Self> {
        let (cases, _) = population::natural(&fs::read_to_string(json)?)?;
        Self::pair(cases, super::load(readings)?)
    }
    fn pair(cases: Vec<population::Case>, data: Vec<Record>) -> Result<Self> {
        let mut ids = BTreeSet::new();
        validate(&data, &mut ids)?;
        ensure!(
            cases.len() == data.len(),
            "incomplete set of original questions"
        );
        let mut questions = BTreeSet::new();
        let mut observed = vec![];
        let (mut available, mut echoes, mut eligible) = (0, 0, 0);
        for (i, (case, r)) in cases.into_iter().zip(data).enumerate() {
            let q = &case.question;
            ensure!(
                case.id == r.subject && i == r.index && r.echo == case.mentions_answer(q),
                "wrong reading at question {i}"
            );
            ensure!(
                questions.insert(words(q).collect::<Vec<_>>().join(" ")),
                "repeated question"
            );
            for s in &r.rows {
                ensure!(
                    matches!(s.features[4], 0. | 1.)
                        && (s.features[4] > 0. || s.features[5] == 1.)
                        && (s.features[4] > 0. || s.namesake.is_none())
                        && (s.features[1] - (f64::from(s.margin) / 12.).clamp(-2., 2.)).abs()
                            < 1e-7,
                    "inconsistent span"
                );
            }
            if r.echo {
                echoes += 1;
                continue;
            }
            if !intent::eligible(q) {
                continue;
            }
            eligible += 1;
            available += usize::from(!r.rows.is_empty());
            // The feature shape was validated before any lookup.
            if let Some(kind) = Question::new(
                q,
                r.rows
                    .iter()
                    .map(|s| s.features.as_slice().try_into().unwrap()),
            ) {
                observed.push((kind, r));
            }
        }
        ensure!(!observed.is_empty(), "no eligible word-search readings");
        Ok(Self {
            ids,
            questions,
            available,
            echoes,
            eligible,
            observed,
        })
    }
    pub fn fit(&self) -> Result<Weights> {
        let rows = self
            .observed
            .iter()
            .flat_map(|(q, r)| r.rows.iter().map(|s| (q.features(&features(s)), s.correct)))
            .collect::<Vec<_>>();
        logistic::fit(&rows)
    }
    fn describe(&self) -> Value {
        json!({"total":self.questions.len(),"echoes":self.echoes,"eligible_non_echo":self.eligible,
            "no_span":self.eligible-self.available,"name_present":self.available-self.observed.len(),
            "word_only":self.observed.len(),"spans":self.observed.iter().map(|(_,r)|r.rows.len()).sum::<usize>()})
    }
    pub fn compare(&self, test: &Self) -> Result<Value> {
        ensure!(
            self.ids.is_disjoint(&test.ids) && self.questions.is_disjoint(&test.questions),
            "overlap between training and evaluation"
        );
        let weights = self.fit()?;
        let (mut before, mut after) = (vec![], vec![]);
        let (mut losses, mut accuracy) = (vec![], vec![]);
        let (mut gained, mut lost) = (0, 0);
        for (q, r) in &test.observed {
            let forecast = |s: &Span| logistic::predict(q.features(&features(s)), weights);
            // Compare all the same labels and cluster by question. The
            // top choice itself can change, so it is reported separately.
            let difference = r
                .rows
                .iter()
                .map(|s| {
                    let y = f64::from(s.correct);
                    (original(s) - y).powi(2) - (forecast(s) - y).powi(2)
                })
                .sum::<f64>()
                / r.rows.len() as f64;
            losses.push(difference);
            let a = select(r, original).unwrap();
            let b = select(r, forecast).unwrap();
            gained += i32::from(b.exact && !a.exact);
            lost += i32::from(a.exact && !b.exact);
            accuracy.push(f64::from(b.exact) - f64::from(a.exact));
            before.push(a);
            after.push(b);
        }
        Ok(json!({
            "development":self.describe(),"evaluation":test.describe(),"threshold":THRESHOLD,
            "matches_packaged_fit":weights.iter().zip(natural::FIT.iter()).all(|(a,b)|(a-b).abs()<1e-8),
            "original":report(&before,before.len()),"word_search":report(&after,after.len()),
            "per_question_span_brier_decrease":summary(&losses),
            "selected_accuracy_increase":summary(&accuracy),"gained":gained,"lost":lost
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::answers::SIGNALS;
    fn sample(i: u64, text: &str, r: Record) -> Result<Sample> {
        let (cases, _) = population::natural(
            &json!([{"id":i.to_string(),"question":text,
            "annotations":[{"type":"singleAnswer","answer":["1980"]}]}])
            .to_string(),
        )?;
        Sample::pair(cases, vec![r])
    }
    fn record(subject: u64) -> Record {
        let rows = [false, true]
            .into_iter()
            .enumerate()
            .map(|(i, correct)| {
                let mut features = vec![0.; SIGNALS];
                features[0] = 1.;
                features[1] = 0.5;
                features[5] = 1.;
                features[16] = f64::from(correct);
                Span {
                    i,
                    margin: 6.,
                    correct,
                    included: correct,
                    namesake: None,
                    features,
                }
            })
            .collect();
        Record {
            index: 0,
            subject,
            echo: false,
            rows,
        }
    }
    #[test]
    fn transfer_validates_the_subject_and_counts_missing_candidates() {
        let (cases,_)=population::natural(&json!([
            {"id":"8","question":"When did the first ferry leave the port?","annotations":[{"type":"singleAnswer","answer":["1980"]}]},
            {"id":"9","question":"When did the last ferry leave the port?","annotations":[{"type":"singleAnswer","answer":["1981"]}]}
        ]).to_string()).unwrap();
        let missing = Record {
            index: 1,
            subject: 9,
            echo: false,
            rows: vec![],
        };
        let report = transfer(&cases, &[record(8), missing]).unwrap();
        assert_eq!(report["word_only"], 1);
        for key in ["original", "with_word_search"] {
            assert_eq!(report[key]["selected"]["coverage"], 0.5);
        }
        assert!(transfer(&cases, &[record(9)]).is_err());
        assert!(transfer(&cases, &[]).is_err());
    }
    #[test]
    fn compare_each_question_once_and_exclude_evaluation_answers_from_training() {
        let first = "When did the first ferry leave the port?";
        let last = "When did the last ferry leave the port?";
        let train = sample(11, first, record(11)).unwrap();
        let test = sample(12, last, record(12)).unwrap();
        assert!(train.compare(&train).is_err());
        assert!(
            train
                .compare(&sample(12, first, record(12)).unwrap())
                .is_err()
        );
        assert!(
            train
                .compare(&sample(11, last, record(11)).unwrap())
                .is_err()
        );
        let results = train.compare(&test).unwrap();
        assert_eq!(results["word_search"]["selected"]["n"], 1);
        assert_eq!(results["word_search"]["selected"]["exact"], 1);
        assert!(results["per_question_span_brier_decrease"]["interval_95"].is_null());
    }
    #[test]
    fn reject_missing_or_unrelated_records_and_inconsistent_scores() {
        let q = "When will the first ferry leave the port?";
        assert!(sample(9, q, record(10)).is_err());
        assert!(sample(9, "When did the 1980 ferry leave the port?", record(9)).is_err());
        for column in [1, 4, 5] {
            let mut invalid = record(9);
            invalid.rows[1].features[column] = 0.7;
            assert!(sample(9, q, invalid).is_err());
        }
        let mut invalid = record(9);
        invalid.rows[0].features[4] = 1.;
        assert!(sample(9, q, invalid).is_err());
    }
}
