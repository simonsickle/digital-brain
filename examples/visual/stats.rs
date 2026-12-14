use super::Trial;
use anyhow::{Result, ensure};
use serde_json::{Value, json};

const P: usize = 7;

fn solve(mut matrix: [[f64; P]; P], mut vector: [f64; P]) -> Result<[f64; P]> {
    // Positive definite Hessian with ridge regularization.
    for i in 0..P {
        let d = matrix[i][i];
        ensure!(d > 1e-10, "singular calibration");
        for v in &mut matrix[i] {
            *v /= d;
        }
        vector[i] /= d;
        for j in 0..P {
            if i == j {
                continue;
            }
            let v = matrix[j][i];
            for k in 0..P {
                matrix[j][k] -= v * matrix[i][k];
            }
            vector[j] -= v * vector[i];
        }
    }
    Ok(vector)
}

fn predict(x: [f64; P], w: [f64; P]) -> f64 {
    let z: f64 = x.iter().zip(w).map(|(a, b)| a * b).sum();
    1. / (1. + (-z).exp())
}

pub(super) fn fit(rows: &mut [Trial]) -> Result<Value> {
    let mut w = [0.; P];
    for _ in 0..40 {
        let mut h = [[0.; P]; P];
        let mut g = [0.; P];
        for i in 1..P {
            h[i][i] = 1.;
            g[i] = -w[i];
        }
        for row in rows.iter() {
            let x = row.predictors;
            let p = predict(x, w);
            for i in 0..P {
                g[i] += x[i] * (f64::from(row.correct) - p);
                for j in 0..P {
                    h[i][j] += x[i] * x[j] * p * (1. - p);
                }
            }
        }
        let step = solve(h, g)?;
        for i in 0..P {
            w[i] += step[i];
        }
        if step.iter().all(|x| x.abs() < 1e-10) {
            for row in rows.iter_mut() {
                let ceiling = if row.categories > 1 && row.predictors[2] <= 5e-6 {
                    0.5
                } else {
                    0.99
                };
                row.score = predict(row.predictors, w).clamp(0.01, ceiling);
            }
            return Ok(json!({"weights":w,"development":evaluate(rows)}));
        }
    }
    anyhow::bail!("fit did not converge")
}

fn counts(rows: &[Trial], keep: impl Fn(&Trial) -> bool) -> Value {
    let rows: Vec<_> = rows.iter().filter(|r| keep(r)).collect();
    let n = rows.len();
    let correct = rows.iter().filter(|r| r.correct).count();
    let offered = rows.iter().filter(|r| r.score >= 0.85).count();
    let mean =
        |f: fn(&Trial) -> f64| (n != 0).then(|| rows.iter().map(|r| f(r)).sum::<f64>() / n as f64);
    json!({
        "n":n,"correct":correct,
        "coarse_correct":rows.iter().filter(|r|r.baseline).count(),
        "mean_prediction":mean(|r|r.score),
        "brier":mean(|r|(f64::from(r.correct)-r.score).powi(2)),
        "strong":offered,
        "strong_correct":rows.iter().filter(|r|r.score>=0.85 && r.correct).count()
    })
}

pub(super) fn evaluate(rows: &[Trial]) -> Value {
    json!({
        "all":counts(rows,|_|true),
        "familiar":counts(rows,|r|r.known),
        "unfamiliar":counts(rows,|r|!r.known),
        "familiar_by_shots":([1,2,5,10].map(|n|json!({"shots":n,"stats":counts(rows,|r|r.known&&r.shots==n)}))),
        "familiar_by_categories":([1,2,4,8].map(|n|json!({"categories":n,"stats":counts(rows,|r|r.known&&r.categories==n)}))),
        "confidence":([(0.,0.3),(0.3,0.65),(0.65,0.85),(0.85,1.)].map(|(a,b)|json!({"min":a,"stats":counts(rows,|r|r.score>=a&&r.score<b)})))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn an_uninformative_feature_set_recovers_the_observed_frequency() {
        let mut rows: Vec<_> = (0..40)
            .map(|i| Trial {
                categories: 1,
                shots: 2,
                known: i < 20,
                correct: i < 10,
                baseline: false,
                score: 0.5,
                predictors: [1.; P],
            })
            .collect();
        let result = fit(&mut rows).unwrap();
        assert!(
            (result["development"]["all"]["mean_prediction"]
                .as_f64()
                .unwrap()
                - 0.25)
                .abs()
                < 1e-9
        );
    }
}
