//! Newton fit with an unpenalized intercept and ridge penalty on other coefficients.
use anyhow::{Result, ensure};
fn solve<const P: usize>(mut matrix: [[f64; P]; P], mut vector: [f64; P]) -> Result<[f64; P]> {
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

pub fn predict<const P: usize>(x: [f64; P], w: [f64; P]) -> f64 {
    let z: f64 = x.iter().zip(w).map(|(a, b)| a * b).sum();
    1. / (1. + (-z).exp())
}

pub fn fit<const P: usize>(rows: &[([f64; P], bool)]) -> Result<[f64; P]> {
    optimize(rows, 1., f64::from)
}

/// Fractional targets let questions contribute equal weight when several
/// people disagree. Binary labels still use the unit penalty by default.
pub fn optimize<const P: usize, T: Copy>(
    rows: &[([f64; P], T)],
    penalty: f64,
    label: impl Fn(T) -> f64,
) -> Result<[f64; P]> {
    ensure!(penalty.is_finite() && penalty > 0., "invalid ridge penalty");
    ensure!(
        rows.iter()
            .all(|r| (0.0..=1.0).contains(&label(r.1)) && r.0.iter().all(|x| x.is_finite())),
        "invalid data for logistic fit"
    );
    ensure!(
        P > 0 && rows.iter().any(|r| label(r.1) > 0.) && rows.iter().any(|r| label(r.1) < 1.),
        "need positive and negative labels"
    );
    let mut w = [0.; P];
    for _ in 0..40 {
        let mut h = [[0.; P]; P];
        let mut g = [0.; P];
        for i in 1..P {
            h[i][i] = penalty;
            g[i] = -w[i] * penalty;
        }
        for &(x, correct) in rows {
            let p = predict(x, w);
            let residual = label(correct) - p;
            for i in 0..P {
                if x[i] == 0. {
                    continue;
                }
                g[i] += x[i] * residual;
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
            return Ok(w);
        }
    }
    anyhow::bail!("fit did not converge")
}

#[test]
fn uncertain_labels_count_once_and_an_intercept_is_never_penalized() {
    let sample = [([1., 0.], 0.5), ([1., 0.], 0.)];
    for penalty in [1., 1000.] {
        let w = optimize(&sample, penalty, |x| x).unwrap();
        assert!((predict([1., 0.], w) - 0.25).abs() < 1e-10);
        assert_eq!(w[1], 0.);
    }
    for invalid in [-0.1, 1.1, f64::NAN] {
        assert!(optimize(&[([1.], invalid), ([1.], 0.5)], 1., |x| x).is_err());
    }
}
