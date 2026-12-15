//! Fit on development labels only. Brier score includes every rated
//! prediction. AUROC counts ties as half a win.
use super::{
    logistic,
    population::{Dataset, Profile, Trial},
};
use anyhow::{Result, ensure};
use brain::confidence::ReplyLikelihood;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Curve {
    pub intercept: f64,
    pub slope: f64,
}
impl Curve {
    fn predict(&self, x: f64) -> f64 {
        1. / (1. + (-self.intercept - self.slope * x).exp())
    }

    // Newton's method for a logistic intercept and one standardized
    // predictor, with unit L2 regularization on the standardized slope.
    fn fit(labels: &[(ReplyLikelihood, bool)], signal: fn(ReplyLikelihood) -> f64) -> Result<Self> {
        let n = labels.len() as f64;
        let hits = labels.iter().filter(|(_, ok)| *ok).count() as f64;
        ensure!(hits > 0. && hits < n, "need positive and negative labels");
        let center = labels.iter().map(|&(x, _)| signal(x)).sum::<f64>() / n;
        let sd = (labels
            .iter()
            .map(|&(x, _)| (signal(x) - center).powi(2))
            .sum::<f64>()
            / n)
            .sqrt();
        ensure!(sd > 1e-9, "need variability in the input");
        let mut c = Self {
            intercept: (hits / (n - hits)).ln(),
            slope: 0.,
        };
        for _ in 0..50 {
            let (mut g0, mut g1) = (0., -c.slope);
            let (mut a, mut b, mut d) = (0., 0., 1.);
            for &(v, hit) in labels {
                let x = (signal(v) - center) / sd;
                let p = c.predict(x);
                let w = p * (1. - p);
                let residual = f64::from(hit) - p;
                g0 += residual;
                g1 += residual * x;
                a += w;
                b += w * x;
                d += w * x * x;
            }
            let det = a * d - b * b;
            ensure!(det > 1e-12, "singular fit");
            let step0 = (g0 * d - g1 * b) / det;
            let step1 = (g1 * a - g0 * b) / det;
            c.intercept += step0;
            c.slope += step1;
            if step0.abs().max(step1.abs()) < 1e-10 {
                let slope = c.slope / sd;
                return Ok(Self {
                    slope,
                    intercept: c.intercept - center * slope,
                });
            }
        }
        anyhow::bail!("fit did not converge")
    }
}

fn labels(rows: &[Trial]) -> Vec<(ReplyLikelihood, bool)> {
    rows.iter()
        .filter(|t| !t.echo && !t.abstained)
        .filter_map(|t| Some((t.likelihood?, t.matched)))
        .collect()
}

pub fn validate(rows: &[Trial], subjects: &mut BTreeSet<u64>) -> Result<()> {
    ensure!(!rows.is_empty(), "empty run");
    for (i, r) in rows.iter().enumerate() {
        ensure!(
            r.dataset == rows[0].dataset
                && r.profile == rows[0].profile
                && r.index.checked_sub(rows[0].index) == Some(i)
                && subjects.insert(r.subject),
            "mixed profiles, nonconsecutive rows or repeated subject"
        );
        ensure!(
            r.likelihood.is_none_or(ReplyLikelihood::valid),
            "invalid token statistics"
        );
    }
    Ok(())
}

fn counts(rows: &[Trial]) -> Value {
    let usable = labels(rows);
    json!({
        "dataset":rows[0].dataset,
        "profile":rows[0].profile,
        "start":rows[0].index,"trials":rows.len(),
        "matches_before_exclusions":rows.iter().filter(|t|t.matched).count(),
        "question_contains_alias":rows.iter().filter(|t|t.echo).count(),
        "no_usable_likelihood":rows.iter().filter(|t|!t.echo && t.likelihood.is_none()).count(),
        "recognized_abstentions":rows.iter().filter(|t|!t.echo && t.likelihood.is_some() && t.abstained).count(),
        "rated":usable.len(),"matches":usable.iter().filter(|v|v.1).count()
    })
}

#[derive(Serialize)]
pub struct Fit {
    pub development: Value,
    pub baseline: f64,
    pub minimum: Curve,
    pub mean: Curve,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quiz: Option<[f64; 4]>,
}
pub fn fit(rows: &[Trial]) -> Result<Fit> {
    validate(rows, &mut BTreeSet::new())?;
    ensure!(
        rows[0].dataset == Dataset::Popqa,
        "fit only on the development set"
    );
    let data = labels(rows);
    let minimum = Curve::fit(&data, |v| v.minimum)?;
    let mean = Curve::fit(&data, |v| v.mean)?;
    let baseline = (1. + data.iter().filter(|x| x.1).count() as f64) / (2. + data.len() as f64);
    let quiz = if rows[0].profile == Profile::Quiz {
        let predictors = data
            .iter()
            .map(|(s, y)| (s.quiz_features().expect("validated log probabilities"), *y))
            .collect::<Vec<_>>();
        let weights = logistic::fit(&predictors)?;
        ensure!(
            weights[1..].iter().all(|&w| w >= 0.),
            "quiz fit must be monotone in each token probability"
        );
        Some(weights)
    } else {
        None
    };
    Ok(Fit {
        quiz,
        development: counts(rows),
        minimum,
        mean,
        baseline,
    })
}

pub(super) fn auc(ranked: &[(f64, bool)]) -> Option<f64> {
    let mut negatives = 0;
    let mut positives = 0;
    let mut wins = 0.;
    let mut i = 0;
    while i < ranked.len() {
        let tie = ranked[i..].partition_point(|r| r.0 == ranked[i].0);
        let good = ranked[i..i + tie].iter().filter(|r| r.1).count();
        let bad = tie - good;
        wins += good as f64 * (negatives as f64 + 0.5 * bad as f64);
        negatives += bad;
        positives += good;
        i += tie;
    }
    (positives > 0 && negatives > 0).then(|| wins / (negatives as f64 * positives as f64))
}
// Approximate 95% intervals conditional on the fitted curve.
// DeLong placements use half weight for ties.
pub(super) fn variance_of_mean(v: &[f64]) -> Option<f64> {
    if v.len() < 2 {
        return None;
    }
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    Some(v.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / (n * (n - 1.)))
}
pub(super) fn auc_interval(data: &[(f64, bool)]) -> Option<[f64; 2]> {
    let area = auc(data)?;
    let pos: Vec<_> = data.iter().filter(|t| t.1).map(|t| t.0).collect();
    let neg: Vec<_> = data.iter().filter(|t| !t.1).map(|t| t.0).collect();
    let below = |x: f64, group: &[f64]| {
        let a = group.partition_point(|&v| v < x);
        let b = group.partition_point(|&v| v <= x);
        (a + b) as f64 / (2. * group.len() as f64)
    };
    let p: Vec<_> = pos.iter().map(|&x| below(x, &neg)).collect();
    let n: Vec<_> = neg.iter().map(|&x| 1. - below(x, &pos)).collect();
    let delta = 1.96 * (variance_of_mean(&p)? + variance_of_mean(&n)?).sqrt();
    Some([(area - delta).max(0.), (area + delta).min(1.)])
}
fn paired_improvement(
    data: &[(ReplyLikelihood, bool)],
    label: &str,
    baseline: impl Fn(ReplyLikelihood) -> f64,
    candidate: impl Fn(ReplyLikelihood) -> f64,
) -> Value {
    let changes: Vec<_> = data
        .iter()
        .map(|(x, y)| {
            let y = f64::from(*y);
            (baseline(*x) - y).powi(2) - (candidate(*x) - y).powi(2)
        })
        .collect();
    let gain = changes.iter().sum::<f64>() / changes.len() as f64;
    let interval =
        variance_of_mean(&changes).map(|v| [gain - 1.96 * v.sqrt(), gain + 1.96 * v.sqrt()]);
    json!({(label):gain, "interval_95":interval})
}
// A log probability never exceeds zero. A finite intercept therefore
// caps the fitted confidence even if the token was nearly certain. Test
// the same estimator on the log odds of the least likely token.
fn minimum_log_odds(x: ReplyLikelihood) -> f64 {
    x.minimum - (-x.minimum.exp_m1()).max(1e-6).ln()
}
fn summary(data: &[(f64, bool)]) -> Value {
    let n = data.len();
    if n == 0 {
        return json!({"n":0});
    }
    let hits = data.iter().filter(|r| r.1).count();
    let brier = data
        .iter()
        .map(|(p, hit)| (p - f64::from(*hit)).powi(2))
        .sum::<f64>()
        / n as f64;
    let expected = data.iter().map(|v| v.0).sum::<f64>() / n as f64;
    json!({"n":n,"matches":hits,"observed":hits as f64/n as f64,"average":expected,"brier":brier})
}
fn metrics(
    data: &[(ReplyLikelihood, bool)],
    predict: impl Fn(ReplyLikelihood) -> f64,
    detailed: bool,
) -> Value {
    let mut scored = data
        .iter()
        .map(|&(x, y)| (predict(x), y))
        .collect::<Vec<_>>();
    let mut out = summary(&scored);
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));
    out["auroc"] = json!(auc(&scored));
    out["auroc_interval_95"] = json!(auc_interval(&scored));
    if detailed {
        let mut start = 0;
        for (name, end) in [
            ("doubtful", 0.30),
            ("tentative", 0.65),
            ("likely", 0.85),
            ("strong", 1.01),
        ] {
            let stop = scored.partition_point(|r| r.0 < end);
            out[name] = summary(&scored[start..stop]);
            start = stop;
        }
        let n = scored.len() / 5;
        out["highest_fifth"] = summary(&scored[scored.len() - n..]);
        out["lowest_fifth"] = summary(&scored[..n]);
        scored.sort_by(|a, b| (a.0 - 0.5).abs().total_cmp(&(b.0 - 0.5).abs()));
        out["most_curious_fifth"] = summary(&scored[..n]);
    }
    out
}
/// A separate, chronological replay. First score each forecast and only
/// then expose its outcome to the intercept. No response is regenerated.
fn after_feedback(
    predict: impl Fn(ReplyLikelihood) -> f64,
    data: &[(ReplyLikelihood, bool)],
) -> Value {
    let mut adjustment = brain::confidence::Adjustment::default();
    let mut scored = Vec::with_capacity(data.len());
    for &(x, y) in data {
        let raw = predict(x);
        let p = adjustment.predict(raw).expect("bounded prediction");
        scored.push((p, y));
        assert!(adjustment.observe(raw, y));
    }
    json!({"all":summary(&scored),"first_20":summary(&scored[..20.min(scored.len())]),"after_20":summary(&scored[20.min(scored.len())..]),"final":adjustment})
}
pub fn evaluate(dev: &[Trial], test: &[Trial]) -> Result<Value> {
    let mut seen = BTreeSet::new();
    validate(dev, &mut seen)?;
    validate(test, &mut seen)?;
    ensure!(
        dev[0].profile == test[0].profile
            && (test[0].dataset == Dataset::Capitals || dev.last().unwrap().index < test[0].index),
        "evaluation must follow calibration on the same profile"
    );
    let model = fit(dev)?;
    let odds = Curve::fit(&labels(dev), minimum_log_odds)?;
    let primary = |x: ReplyLikelihood| model.minimum.predict(x.minimum);
    let secondary = |x| odds.predict(minimum_log_odds(x));
    let data = labels(test);
    ensure!(!data.is_empty(), "no scorable test cases");
    let mut result = json!({"fit":model,"evaluation":counts(test),
        "brier_gain":paired_improvement(&data,"base_minus_minimum",|_|model.baseline,primary),
        "graded_replay":after_feedback(primary,&data),
        "neutral":metrics(&data,|_|0.5,false),
        "base_rate":metrics(&data,|_|model.baseline,false),
        "mean":metrics(&data,|x|model.mean.predict(x.mean),false),
        "minimum":metrics(&data,primary,true),
        "secondary":{
            "fit":odds,
            "minimum_log_odds":metrics(&data,secondary,true),
            "brier_gain":paired_improvement(&data,"minimum_minus_log_odds",primary,secondary),
            "graded_replay":after_feedback(secondary,&data)
        }
    });
    if let Some(w) = model.quiz {
        let forecast = |x: ReplyLikelihood| logistic::predict(x.quiz_features().unwrap(), w);
        result["quiz"] = json!({
            "estimate": metrics(&data,forecast,true),
            "brier_gain":paired_improvement(&data,"base_minus_quiz",|_|model.baseline,forecast),
            "versus_minimum":paired_improvement(&data,"minimum_minus_quiz",primary,forecast),
            "graded_replay":after_feedback(forecast,&data)
        });
    }
    Ok(result)
}

#[test]
fn log_odds_handle_certainty_and_tiny_probabilities() {
    let signal = |p: f64| {
        minimum_log_odds(ReplyLikelihood {
            minimum: p,
            mean: p,
            tokens: 1,
        })
    };
    assert!(signal(0.).is_finite());
    assert!((signal(0.5_f64.ln())).abs() < 1e-15);
    assert!((signal(0.8_f64.ln()) - 4.0_f64.ln()).abs() < 1e-12);
    assert_eq!(signal(-1000.), -1000.);
    assert!(signal(-1e-9) < signal(0.));
}

#[test]
fn rank_scores_include_ties_and_the_fit_respects_evidence() {
    assert_eq!(auc(&[(0.4, false), (0.4, true), (0.6, true)]), Some(0.75));
    assert_eq!(auc(&[(0.2, false)]), None);
    assert_eq!(auc_interval(&[(0.2, false), (0.8, true)]), None);
    assert_eq!(
        auc_interval(&[(0.2, false), (0.4, false), (0.8, true), (0.9, true)]),
        Some([1., 1.])
    );
    assert_eq!(
        auc_interval(&[(0.5, false), (0.5, true), (0.5, true), (0.5, false)]),
        Some([0.5, 0.5])
    );
    assert_eq!(variance_of_mean(&[0., 1.]), Some(0.25));
    let result = Curve::fit(
        &[(-2.0, false), (-1.5, false), (-0.3, true), (-0.7, true)].map(|(logp, hit)| {
            (
                ReplyLikelihood {
                    tokens: 1,
                    minimum: logp,
                    mean: logp,
                },
                hit,
            )
        }),
        |x| x.minimum,
    )
    .unwrap();
    assert!(result.predict(-0.5) > result.predict(-1.));
}

#[test]
fn test_labels_cannot_change_the_fit_or_reuse_training_subjects() {
    let run = |index: usize, subject: u64, correct: bool| Trial {
        dataset: Dataset::Popqa,
        profile: super::population::Profile::Fast,
        reply_words: None,
        exact_alias: false,
        index,
        subject,
        matched: correct,
        echo: false,
        abstained: false,
        likelihood: Some(ReplyLikelihood {
            tokens: 2,
            minimum: if correct { -0.2 } else { -1.3 },
            mean: if correct { -0.1 } else { -0.8 },
        }),
    };
    let dev = [run(0, 10, false), run(1, 11, true)];
    let mut test = [run(2, 12, false), run(3, 13, true)];
    let original = evaluate(&dev, &test).unwrap();
    test[0].matched = true;
    let changed = evaluate(&dev, &test).unwrap();
    assert_eq!(original["fit"], changed["fit"]);
    assert_eq!(original["secondary"]["fit"], changed["secondary"]["fit"]);
    assert_eq!(
        original["secondary"]["minimum_log_odds"]["auroc"],
        original["minimum"]["auroc"]
    );
    assert!(original["secondary"]["brier_gain"]["minimum_minus_log_odds"].is_number());
    assert_ne!(original["minimum"]["brier"], changed["minimum"]["brier"]);
    test[0].subject = 10;
    assert!(evaluate(&dev, &test).is_err());
}
