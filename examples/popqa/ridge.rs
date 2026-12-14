//! Fit a logistic readout on frozen transformer features. Newton steps
//! use conjugate gradients, avoiding a dense feature-by-feature Hessian.
use anyhow::{Result, bail, ensure};

fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn add(target: &mut [f64], v: &[f64], a: f64) {
    for (x, y) in target.iter_mut().zip(v) {
        *x += a * y;
    }
}
fn penalty(w: &[f64], ridge: f64) -> Vec<f64> {
    let mut out = w.iter().map(|v| v * ridge).collect::<Vec<_>>();
    out[0] = 0.;
    out
}
fn step(rows: &[Vec<f64>], y: &[f64], w: &[f64], ridge: f64) -> Result<Vec<f64>> {
    let mut residual = penalty(w, -ridge);
    let mut curvature = Vec::with_capacity(rows.len());
    for (x, &t) in rows.iter().zip(y) {
        let p = 1. / (1. + (-dot(x, w)).exp());
        add(&mut residual, x, t - p);
        curvature.push(p * (1. - p));
    }
    let mut norm = dot(&residual, &residual);
    let mut delta = vec![0.; w.len()];
    let mut direction = residual.clone();
    let tolerance = (norm * 1e-14).max(1e-18);
    for _ in 0..160 {
        if norm <= tolerance {
            return Ok(delta);
        }
        // H d = X' diag(p (1-p)) X d + ridge d, except for the intercept.
        let mut product = penalty(&direction, ridge);
        for (x, k) in rows.iter().zip(&curvature) {
            add(&mut product, x, k * dot(x, &direction));
        }
        let scale = dot(&direction, &product);
        ensure!(scale > 0. && scale.is_finite(), "invalid Hessian");
        let alpha = norm / scale;
        add(&mut delta, &direction, alpha);
        add(&mut residual, &product, -alpha);
        let next = dot(&residual, &residual);
        let beta = next / norm;
        for (d, r) in direction.iter_mut().zip(&residual) {
            *d = r + beta * *d;
        }
        norm = next;
    }
    bail!("curvature solve did not converge")
}

/// Standardize on the training questions only. Fold means and scales
/// into the coefficients so the runtime never needs a training example.
pub fn fit(mut x: Vec<Vec<f64>>, y: &[f64], ridge: f64) -> Result<Vec<f64>> {
    ensure!(
        ridge.is_finite() && ridge > 0. && x.len() == y.len() && !x.is_empty(),
        "missing rows or invalid penalty"
    );
    let d = x[0].len();
    ensure!(
        d >= 1
            && x.iter()
                .all(|a| a.len() == d && a[0] == 1. && a.iter().all(|v| v.is_finite())),
        "invalid predictors"
    );
    ensure!(
        y.iter().all(|v| (0.0..=1.0).contains(v))
            && y.iter().any(|v| *v > 0.)
            && y.iter().any(|v| *v < 1.),
        "need positive and negative labels"
    );
    let mut mean = vec![0.; d];
    let mut scale = vec![0.; d];
    let n = x.len() as f64;
    for a in &x {
        add(&mut mean, a, 1. / n);
    }
    mean[0] = 0.;
    for a in &mut x {
        add(a, &mean, -1.);
        for (s, v) in scale.iter_mut().zip(a) {
            *s += *v * *v / n;
        }
    }
    for s in &mut scale {
        *s = if *s < 1e-16 { 1. } else { s.sqrt() };
    }
    scale[0] = 1.;
    for a in &mut x {
        for (v, s) in a.iter_mut().zip(&scale) {
            *v /= s;
        }
    }
    let mut w = vec![0.; d];
    for _ in 0..30 {
        let delta = step(&x, y, &w, ridge)?;
        add(&mut w, &delta, 1.);
        if dot(&delta, &delta) < 1e-18 {
            for (v, s) in w.iter_mut().zip(scale) {
                *v /= s;
            }
            w[0] -= dot(&w, &mean);
            ensure!(w.iter().all(|v| v.is_finite()), "nonfinite coefficients");
            return Ok(w);
        }
    }
    bail!("contextual readout did not converge")
}
#[test]
fn rescaled_and_constant_features_agree_with_dense_newton() {
    let rows = [
        ([1., -1.], false),
        ([1., -1.], true),
        ([1., 1.], true),
        ([1., 1.], true),
    ];
    let w = super::logistic::fit(&rows).unwrap();
    let x = rows
        .iter()
        .map(|(r, _)| vec![1., r[1] * 13. + 58., 5.])
        .collect::<Vec<_>>();
    let y = rows.map(|(_, t)| f64::from(t));
    let v = fit(x.clone(), &y, 1.).unwrap();
    for (i, a) in x.iter().enumerate() {
        assert!((dot(a, &v) - dot(&rows[i].0, &w)).abs() < 1e-8);
    }
}
#[test]
fn reject_missing_or_nonfinite_features_and_unsupported_labels() {
    for bad in [vec![1., f64::NAN], vec![2., 1.], vec![1.]] {
        assert!(fit(vec![vec![1., 2.], bad], &[0., 1.], 1.).is_err());
    }
    assert!(fit(vec![vec![1.]], &[1.], 1.).is_err());
}
