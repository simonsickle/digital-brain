//! Offline replay of route-specific forecasts. Each answer's label becomes
//! visible only after its prediction. No language model or questions needed.
use anyhow::{Context, Result, ensure};
use brain::{Audit, Evidence, Monitor};
use clap::Parser;
use serde_json::{Value, json};
use std::{fs, path::PathBuf};
#[derive(Parser)]
struct Args {
    rows: PathBuf,
}
#[derive(Default)]
struct Run {
    monitor: Monitor,
    loss: f64,
    predictions: Vec<(f64, bool)>,
}
impl Run {
    fn add(&mut self, route: &str, signal: Evidence, label: bool) -> Result<()> {
        let p = self
            .monitor
            .record(Audit::new(route, signal, 0))
            .confidence
            .unwrap_or(0.5);
        self.loss += (p - f64::from(label)).powi(2);
        self.predictions.push((p, label));
        self.monitor.grade(label)
    }
    fn summary(&self) -> Value {
        let n = self.predictions.len();
        let mut rank = 0.;
        let mut pairs = 0usize;
        for &(p, good) in &self.predictions {
            if !good {
                continue;
            }
            for &(q, target) in &self.predictions {
                if target {
                    continue;
                }
                rank += if p == q { 0.5 } else { f64::from(p > q) };
                pairs += 1;
            }
        }
        let auc = (pairs > 0).then(|| rank / pairs as f64);
        json!({"n":n,"brier":self.loss/n as f64,"roc_auc":auc,"history":self.monitor.history})
    }
}
fn main() -> Result<()> {
    let args = Args::parse();
    let rows = fs::read_to_string(args.rows)?;
    let mut pooled = Run::default();
    let mut specific = Run::default();
    let mut previous = None;
    for line in rows.lines() {
        let r: Value = serde_json::from_str(line)?;
        let i = r["i"].as_u64().context("missing index")?;
        ensure!(
            previous.is_none_or(|p| p < i),
            "expected increasing sample order"
        );
        previous = Some(i);
        let correct = r["correct"].as_bool().context("missing grade")?;
        ensure!(
            r["expected"].is_number() && correct == (r["expected"] == r["actual"]),
            "inconsistent grade"
        );
        let signal: Evidence = serde_json::from_value(r["evidence"].clone())?;
        // A model fallback is an operational miss but cannot be graded in
        // the interactive harness. Do not silently omit it in this analysis.
        ensure!(signal != Evidence::Fallback, "ungradable fallback at {i}");
        specific.add(
            r["route"].as_str().context("missing route")?,
            signal,
            correct,
        )?;
        pooled.add("all", Evidence::Unchecked, correct)?;
    }
    ensure!(previous.is_some(), "empty input");
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"by_method":specific.summary(),"pooled":pooled.summary()})
        )?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn label_cannot_affect_its_own_forecast() {
        let mut run = Run::default();
        for y in [true, false, false] {
            run.add("calc", Evidence::Reviewed, y).unwrap();
        }
        run.add("calc", Evidence::Exact, true).unwrap();
        assert_eq!(
            run.predictions,
            [(0.5, true), (2. / 3., false), (0.5, false), (0.5, true)]
        );
        assert!((run.loss - (0.75 + 4. / 9.)).abs() < 1e-9);
    }
}
