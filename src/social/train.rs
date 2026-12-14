//! Reproducible fitting and evaluation for the optional social listener.
//! Training is an explicit offline operation, separate from conversations.
use super::tone::{CLASSES, Estimate, Listener, Polarity, THRESHOLD, WIDTH, eligible, features};
use crate::Stimulus;
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{fs::File, io::Read, path::Path};

pub struct Example {
    pub text: String,
    pub label: Polarity,
}

// Original GoEmotions label IDs and the authors' sentiment_mapping.json.
// Neutral, ambiguous and mixed-sign annotations share the uncertain class.
fn target(ids: &str) -> Result<Polarity> {
    let (mut positive, mut negative) = (false, false);
    for token in ids.split(',') {
        match token.parse::<u8>().context("invalid emotion id")? {
            0 | 1 | 4 | 5 | 8 | 13 | 15 | 17 | 18 | 20 | 21 | 23 => positive = true,
            2 | 3 | 9 | 10 | 11 | 12 | 14 | 16 | 19 | 24 | 25 => negative = true,
            6 | 7 | 22 | 26 | 27 => {}
            _ => anyhow::bail!("emotion id outside 0–27"),
        }
    }
    Ok(match (positive, negative) {
        (true, false) => Polarity::Positive,
        (false, true) => Polarity::Negative,
        _ => Polarity::Unclear,
    })
}

pub fn load_tsv(path: &Path) -> Result<Vec<Example>> {
    let mut text = String::new();
    const MAX_BYTES: u64 = 16 * 1024 * 1024;
    File::open(path)?
        .take(MAX_BYTES + 1)
        .read_to_string(&mut text)?;
    ensure!(text.len() as u64 <= MAX_BYTES, "tone data exceeds 16 MiB");
    let mut rows = Vec::new();
    for (line, row) in text.lines().enumerate() {
        let mut fields = row.split('\t');
        let input = fields.next().unwrap_or_default();
        let labels = fields.next().context("missing labels")?;
        ensure!(
            fields.next().is_some_and(|id| !id.is_empty())
                && fields.next().is_none()
                && !input.trim().is_empty()
                && input.chars().count() <= 1200,
            "invalid tone data at line {}",
            line + 1
        );
        ensure!(rows.len() < 100_000, "too many tone examples");
        rows.push(Example {
            text: input.to_owned(),
            label: target(labels)?,
        });
    }
    ensure!(!rows.is_empty(), "empty tone data");
    Ok(rows)
}

impl Listener {
    /// Sparse three-way softmax, trained with a fixed AdaGrad schedule.
    /// Fit the output temperature on development logits only.
    pub fn fit(train: &[Example], development: &[Example]) -> Result<Self> {
        ensure!(
            !train.is_empty() && !development.is_empty(),
            "training and calibration data required"
        );
        let mut bag_count = 0;
        let mut rows = Vec::with_capacity(train.len().min(100_000));
        ensure!(
            train.len() <= 100_000 && development.len() <= 100_000,
            "too many examples"
        );
        for ex in train {
            let bag = features(&ex.text);
            bag_count += bag.len();
            ensure!(bag_count <= 12_000_000, "too many tone features");
            rows.push((bag, ex.label as usize));
        }
        let mut model = Self {
            weights: vec![[0.; CLASSES]; WIDTH].into_boxed_slice(),
            bias: [0.; CLASSES],
            temperature: 1.,
        };
        let mut sumsq = vec![[0.4; CLASSES]; WIDTH];
        let mut bias_sumsq = [1.; CLASSES];
        let mut seed = 42729_u64;
        for _ in 0..6 {
            for i in (1..rows.len()).rev() {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                rows.swap(i, (seed % (i as u64 + 1)) as usize);
            }
            for (bag, label) in &rows {
                let z = model.logits(bag);
                let mut gradient = Estimate::from_logits(z, 1.).probabilities();
                gradient[*label] -= 1.;
                for (i, g) in gradient.iter().enumerate() {
                    bias_sumsq[i] += g * g;
                    model.bias[i] -= 0.16 * g / bias_sumsq[i].sqrt();
                }
                for &(index, x) in bag {
                    for (j, g) in gradient.iter().enumerate() {
                        let grad = g * x;
                        sumsq[index][j] += grad * grad;
                        model.weights[index][j] -= 0.65 * grad / sumsq[index][j].sqrt();
                    }
                }
            }
            for weight in model.weights.iter_mut().flatten() {
                *weight *= 0.98;
            }
        }
        let held: Vec<_> = development
            .iter()
            .map(|e| (model.logits(&features(&e.text)), e.label as usize))
            .collect();
        let mut best = f64::INFINITY;
        for k in 10..=50 {
            let temperature = k as f32 / 20.;
            let loss = held
                .iter()
                .map(|&(z, i)| {
                    let p = Estimate::from_logits(z, temperature).probabilities()[i];
                    -f64::from(p.max(1e-12)).ln()
                })
                .sum::<f64>();
            if loss < best {
                model.temperature = temperature;
                best = loss;
            }
        }
        Ok(model)
    }
}

#[derive(Default, Clone, Copy, Serialize)]
pub struct Counts {
    /// Rows are actual labels. Columns are predicted labels.
    /// Positive, negative, unclear, in that order.
    pub confusion: [[u64; CLASSES]; CLASSES],
}
impl Counts {
    fn record(&mut self, label: Polarity, prediction: Polarity) {
        self.confusion[label as usize][prediction as usize] += 1;
    }
    pub fn scores(&self) -> serde_json::Value {
        let m = &self.confusion;
        let n = m.iter().flatten().sum::<u64>();
        let correct = m[0][0] + m[1][1] + m[2][2];
        let signed = m.iter().map(|r| r[0] + r[1]).sum::<u64>();
        let macro_f1 = (0..CLASSES)
            .map(|i| {
                let total = m[i].iter().sum::<u64>() + m.iter().map(|row| row[i]).sum::<u64>();
                2. * m[i][i] as f64 / total.max(1) as f64
            })
            .sum::<f64>()
            / CLASSES as f64;
        serde_json::json!({
            "n":n, "confusion":m,"correct":correct,
            "accuracy":(n>0).then(||correct as f64/n as f64),
            "macro_f1":(n>0).then_some(macro_f1),
            "signed":signed,
            "signed_precision":(signed>0).then(||(m[0][0]+m[1][1])as f64/signed as f64)
        })
    }
}

fn lexical(s: &Stimulus) -> Polarity {
    let valence = s.expression.map_or(0., |v| v.valence()) + s.reward + 0.68 * s.social
        - s.loss
        - s.threat
        - 0.52 * s.obstacle
        - s.disgust
        - s.embarrassment;
    if valence > 0.01 {
        Polarity::Positive
    } else if valence < -0.01 {
        Polarity::Negative
    } else {
        Polarity::Unclear
    }
}

/// The combined score uses the exact same eligibility and decision predicates
/// as the simulator. Ineligible texts keep their original lexical prediction.
pub fn evaluate(listener: &Listener, data: &[Example]) -> serde_json::Value {
    let [
        mut rules,
        mut model,
        mut certain,
        mut candidates,
        mut combined,
    ] = [Counts::default(); 5];
    let mut brier = 0.;
    let mut loss = 0.;
    for e in data {
        let s = Stimulus::parse(&e.text);
        let base = lexical(&s);
        let guess = listener.read(&e.text);
        let predicted = guess.strongest();
        let signed = if guess.expression().is_some() {
            predicted
        } else {
            Polarity::Unclear
        };
        let candidate = eligible(&s);
        rules.record(e.label, base);
        model.record(e.label, predicted);
        certain.record(e.label, signed);
        if candidate {
            candidates.record(e.label, signed);
        }
        combined.record(
            e.label,
            if candidate && signed != Polarity::Unclear {
                signed
            } else {
                base
            },
        );
        for (j, p) in guess.probabilities().into_iter().enumerate() {
            let actual = j == e.label as usize;
            brier += (f64::from(p) - f64::from(actual)).powi(2);
            if actual {
                loss -= f64::from(p.max(1e-12)).ln();
            }
        }
    }
    let n = data.len().max(1) as f64;
    serde_json::json!({
        "classes":["positive","negative","unclear"],"temperature":listener.temperature(),
        "threshold":THRESHOLD,"rules":rules.scores(),"model":model.scores(),
        "brier":brier/n,"log_loss":loss/n,"selective":certain.scores(),
        "eligible":candidates.scores(),"combined":combined.scores()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_ids_preserve_mixed_or_ambiguous_labels() {
        assert_eq!(target("17,20").unwrap(), Polarity::Positive);
        assert_eq!(target("24,6").unwrap(), Polarity::Negative);
        for ids in ["0,2", "27", "6,7", "22,26"] {
            assert_eq!(target(ids).unwrap(), Polarity::Unclear);
        }
        for ids in ["28", "9999", "-1", "0,", ""] {
            assert!(target(ids).is_err());
        }
    }
}
