//! Test complete answer phrases, using the same reader and answer selection
//! as an installed library. Keep every question, including empty retrievals.
use super::{logistic, population::Case};
#[path = "natural.rs"]
pub(super) mod natural;
use anyhow::{Context, Result, ensure};
use brain::research::{
    library::{
        Library,
        answers::{FIT, SIGNALS, THRESHOLD, estimates},
    },
    reader::Extractor,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs::File,
    io::{self, BufRead, Write},
    path::Path,
};

#[derive(Serialize, Deserialize)]
struct Span {
    i: usize,
    margin: f32,
    correct: bool,
    included: bool,
    namesake: Option<usize>,
    features: Vec<f64>,
}
#[derive(Serialize, Deserialize)]
pub struct Record {
    pub(super) index: usize,
    pub(super) subject: u64,
    pub(super) echo: bool,
    rows: Vec<Span>,
}
pub fn collect(
    path: &Path,
    reader: &Path,
    cases: &[Case],
    start: usize,
    count: usize,
) -> Result<()> {
    let library = Library::open(path)?;
    let extractor = Extractor::load(reader)?;
    let mut out = io::stdout().lock();
    for (index, case) in cases.iter().enumerate().skip(start).take(count) {
        let readings = library.readings(&case.question, &extractor)?;
        let mut rows = vec![];
        for score in estimates(&case.question, &readings) {
            let r = &readings[score.index];
            let text = r.candidate().context("ineligible answer span")?;
            rows.push(Span {
                i: score.index,
                margin: r.span.as_ref().unwrap().margin,
                namesake: score.namesake,
                correct: case.exact_alias(text),
                included: case.mentions_answer(text),
                features: score.features.to_vec(),
            });
        }
        // Never use the packaged coefficients to set the training or tie order.
        rows.sort_by_key(|r| r.i);
        let record = Record {
            index,
            subject: case.id,
            echo: case.mentions_answer(&case.question),
            rows,
        };
        writeln!(out, "{}", serde_json::to_string(&record)?)?;
    }
    Ok(())
}
pub fn load(path: &Path) -> Result<Vec<Record>> {
    io::BufReader::new(File::open(path)?)
        .lines()
        .map(|v| Ok(serde_json::from_str(&v?)?))
        .collect()
}
pub(super) fn validate(data: &[Record], seen: &mut BTreeSet<u64>) -> Result<()> {
    ensure!(
        data.iter().any(|r| !r.echo),
        "no questions after exclusions"
    );
    for (index, r) in data.iter().enumerate() {
        ensure!(
            r.index.checked_sub(data[0].index) == Some(index) && seen.insert(r.subject),
            "record out of order or subject repeated"
        );
        ensure!(
            r.rows.len() <= 3 && r.rows.windows(2).all(|pair| pair[0].i < pair[1].i),
            "invalid passage order"
        );
        for s in &r.rows {
            ensure!(
                s.i < 3
                    && s.margin.is_finite()
                    && (!s.correct || s.included)
                    && s.namesake
                        .is_none_or(|k| k != s.i && r.rows.iter().any(|v| v.i == k)),
                "invalid reading"
            );
            ensure!(
                s.features.len() == SIGNALS
                    && s.features[0] == 1.
                    && s.features[11] == f64::from(s.namesake.is_some())
                    && s.features.iter().all(|v| v.is_finite() && v.abs() <= 3.),
                "invalid predictors"
            );
        }
    }
    Ok(())
}
fn features(row: &Span) -> [f64; SIGNALS] {
    row.features
        .as_slice()
        .try_into()
        .expect("validated dimensions")
}
pub fn fit(data: &[Record]) -> Result<[f64; SIGNALS]> {
    validate(data, &mut BTreeSet::new())?;
    let rows = data
        .iter()
        .filter(|r| !r.echo)
        .flat_map(|r| &r.rows)
        .map(|r| (features(r), r.correct))
        .collect::<Vec<_>>();
    logistic::fit(&rows)
}
#[derive(Clone, Copy)]
pub(super) struct Selection {
    pub(super) exact: bool,
    pub(super) included: bool,
    pub(super) probability: f64,
    pub(super) ambiguous: bool,
}
impl Record {
    pub(super) fn reading(&self) -> Option<Selection> {
        select(self, |s| logistic::predict(features(s), *FIT))
    }
}
fn select(record: &Record, predict: impl Fn(&Span) -> f64) -> Option<Selection> {
    record
        .rows
        .iter()
        .map(|s| Selection {
            probability: predict(s),
            exact: s.correct,
            included: s.included,
            ambiguous: s.namesake.is_some(),
        })
        .reduce(|a, b| if a.probability < b.probability { b } else { a })
}
pub(super) fn metrics(sample: &[Selection], total: usize) -> Value {
    let exact = sample.iter().filter(|s| s.exact).count();
    let n = sample.len();
    let avg =
        |f: fn(&Selection) -> f64| (n > 0).then(|| sample.iter().map(f).sum::<f64>() / n as f64);
    let wilson = (n > 0).then(|| {
        let n = n as f64;
        let p = exact as f64 / n;
        let z: f64 = 1.96;
        let a = p + z * z / (2. * n);
        let b = z * ((p * (1. - p) + z * z / (4. * n)) / n).sqrt();
        let c = 1. + z * z / n;
        [((a - b) / c).max(0.), ((a + b) / c).min(1.)]
    });
    json!({
        "n":n,"coverage":n as f64/total as f64,"exact":exact,"contains":sample.iter().filter(|s|s.included).count(),
        "accuracy":avg(|s|f64::from(s.exact)),"wilson_95":wilson,
        "mean_forecast":avg(|s|s.probability),
        "brier":avg(|s|(s.probability-f64::from(s.exact)).powi(2)),
    })
}
fn report(selected: &[Selection], total: usize) -> Value {
    let answered = selected
        .iter()
        .copied()
        .filter(|s| !s.ambiguous && s.probability >= THRESHOLD)
        .collect::<Vec<_>>();
    let bins = (0..5)
        .map(|b| {
            let values = selected
                .iter()
                .copied()
                .filter(|s| ((s.probability * 5.) as usize).min(4) == b)
                .collect::<Vec<_>>();
            metrics(&values, total)
        })
        .collect::<Vec<_>>();
    json!({"selected":metrics(selected,total),"answered":metrics(&answered,total),
        "ambiguous":selected.iter().filter(|s|s.ambiguous).count(),"confidence_fifths":bins})
}
pub fn evaluate(training: &[Record], data: &[Record]) -> Result<Value> {
    let mut seen = BTreeSet::new();
    validate(training, &mut seen)?;
    validate(data, &mut seen)?;
    ensure!(
        training.last().unwrap().index < data[0].index,
        "development must precede evaluation"
    );
    let fit = fit(training)?;
    // Comparison with the original single-passage SQuAD curve. Both systems
    // see the same three passages and apply the same ambiguity check.
    let curve: Value = serde_json::from_str(include_str!("../../calibration/reader.json"))?;
    let slope = curve["exact"]["slope"].as_f64().context("slope")?;
    let offset = curve["exact"]["offset"].as_f64().context("offset")?;
    let sample = data.iter().filter(|r| !r.echo);
    let n = sample.clone().count();
    let margin = sample
        .clone()
        .filter_map(|r| {
            select(r, |s| {
                1. / (1. + (-offset - slope * f64::from(s.margin)).exp())
            })
        })
        .collect::<Vec<_>>();
    let adapted = sample
        .filter_map(|r| select(r, |s| logistic::predict(features(s), fit)))
        .collect::<Vec<_>>();
    Ok(json!({
        "development":training.len(),"evaluation":data.len(),"start":data[0].index,
        "echoes":data.len()-n,"n":n,"without_candidate":n-adapted.len(),
        "threshold":THRESHOLD,
        "matches_packaged_fit":fit.iter().zip(FIT.iter()).all(|(a,b)|(a-b).abs()<1e-8),
        "margin":report(&margin,n),"adapted":report(&adapted,n),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn span(i: usize, correct: bool) -> Span {
        let mut features = vec![0.; SIGNALS];
        features[0] = 1.;
        Span {
            i,
            correct,
            included: correct,
            margin: 2.,
            features,
            namesake: None,
        }
    }
    #[test]
    fn missing_ambiguous_and_below_threshold_cases_reduce_coverage() {
        let mut data = Record {
            index: 0,
            subject: 1,
            echo: false,
            rows: vec![span(0, true), span(2, false)],
        };
        let first = select(&data, |_| THRESHOLD).unwrap();
        assert!(first.exact);
        let wrong = select(&data, |s| if s.i == 2 { 0.94 } else { 0.93 }).unwrap();
        let uncertain = select(&data, |_| THRESHOLD - 0.01).unwrap();
        data.rows[0].namesake = Some(2);
        let ambiguous = select(&data, |_| 0.97).unwrap();
        data.rows.clear();
        assert!(select(&data, |_| 1.).is_none());
        let m = report(&[first, wrong, ambiguous, uncertain], 5);
        assert_eq!(m["selected"]["n"], 4);
        assert_eq!(m["answered"]["coverage"], 0.4);
        assert_eq!(m["answered"]["accuracy"], 0.5);
        assert!(metrics(&[], 5)["brier"].is_null());
    }
    #[test]
    fn disallow_overlap_false_ambiguity_and_invalid_feature_shapes() {
        let sample = |subject| Record {
            index: subject as usize,
            subject,
            echo: false,
            rows: vec![span(0, true), span(1, false)],
        };
        let a = [sample(1)];
        let mut b = [sample(2)];
        assert!(evaluate(&a, &a).is_err());
        assert_eq!(evaluate(&a, &b).unwrap()["n"], 1);
        b[0].rows[0].namesake = Some(2);
        assert!(evaluate(&a, &b).is_err());
        b[0].rows[0].namesake = None;
        b[0].rows[0].features.pop();
        assert!(evaluate(&a, &b).is_err());
    }
}
