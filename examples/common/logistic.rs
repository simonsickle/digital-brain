//! Newton fit with an unpenalized intercept and unit L2 penalty on other coefficients.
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
    ensure!(
        P > 0 && rows.iter().any(|r| r.1) && rows.iter().any(|r| !r.1),
        "need positive and negative labels"
    );
    let mut w = [0.; P];
    for _ in 0..40 {
        let mut h = [[0.; P]; P];
        let mut g = [0.; P];
        for i in 1..P {
            h[i][i] = 1.;
            g[i] = -w[i];
        }
        for &(x, correct) in rows {
            let p = predict(x, w);
            for i in 0..P {
                g[i] += x[i] * (f64::from(correct) - p);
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
