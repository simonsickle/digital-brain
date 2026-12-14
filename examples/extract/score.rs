//! The scorer alone reads gold annotations. Compare both answerability
//! and exactness. A passage can be answerable despite a wrong span.
use super::*;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct Label {
    is_impossible: bool,
    answers: Vec<Reference>,
}
#[derive(Deserialize)]
struct Reference {
    text: String,
}
struct Item {
    margin: f64,
    supported: bool,
    exact: bool,
    f1: f64,
    windows: usize,
    truncated: bool,
}
fn words(text: &str) -> Vec<String> {
    let lower = text
        .to_lowercase()
        .replace(|c: char| c.is_ascii_punctuation(), "");
    static ARTICLES: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"\b(a|an|the)\b").unwrap());
    ARTICLES
        .replace_all(&lower, " ")
        .split_whitespace()
        .map(String::from)
        .collect()
}
fn metrics(pred: &[String], gold: &[String]) -> (bool, f64) {
    if pred.is_empty() || gold.is_empty() {
        return (pred == gold, f64::from(pred == gold));
    }
    let mut counts = BTreeMap::new();
    for w in gold {
        *counts.entry(w).or_insert(0usize) += 1
    }
    let mut common = 0;
    for w in pred {
        if let Some(n) = counts.get_mut(w)
            && *n > 0
        {
            *n -= 1;
            common += 1
        }
    }
    (
        pred == gold,
        2. * common as f64 / (pred.len() + gold.len()) as f64,
    )
}
fn labeled(file: &Path, spans: &Path) -> Result<(usize, Vec<Item>)> {
    let input = fs::read_to_string(spans)?;
    let mut lines = input.lines();
    let mut items = Vec::new();
    let a = articles::<Label>(file)?;
    for p in a.iter().flat_map(|a| a.paragraphs.iter()) {
        for q in &p.qas {
            let s: Span = serde_json::from_str(lines.next().context("missing reader prediction")?)?;
            ensure!(
                s.margin.is_finite() && s.start < s.end,
                "invalid prediction"
            );
            let pred = words(
                p.context
                    .get(s.start..s.end)
                    .context("span outside passage")?,
            );
            let mut best = (false, 0f64);
            for r in &q.answers {
                let gold = words(&r.text);
                if !gold.is_empty() {
                    let (exact, f1) = metrics(&pred, &gold);
                    best = (best.0 || exact, best.1.max(f1));
                }
            }
            // Emitting a nonempty source span counts as an attempted answer
            // even if the normalized string is empty.
            items.push(Item {
                margin: s.margin as f64,
                supported: !q.is_impossible,
                exact: best.0,
                f1: best.1,
                windows: s.windows,
                truncated: s.truncated,
            });
        }
    }
    ensure!(
        lines.next().is_none() && !items.is_empty(),
        "invalid prediction count"
    );
    Ok((a.len(), items))
}
#[derive(Deserialize, Serialize)]
struct Logistic {
    slope: f64,
    offset: f64,
}
impl Logistic {
    fn p(&self, v: f64) -> f64 {
        1. / (1. + (-self.offset - self.slope * v).exp())
    }
    fn fit(items: &[Item], yes: fn(&Item) -> bool) -> Self {
        let mut scale = Self {
            slope: 0.,
            offset: 0.,
        };
        for _ in 0..20 {
            let (mut a, mut b, mut c, mut dx, mut dy) = (1e-8, 0., 1e-8, 0., 0.);
            for v in items {
                let p = scale.p(v.margin);
                let w = p * (1. - p);
                let r = f64::from(yes(v)) - p;
                a += w * v.margin.powi(2);
                b += w * v.margin;
                c += w;
                dx += r * v.margin;
                dy += r;
            }
            let det = a * c - b * b;
            scale.slope += (c * dx - b * dy) / det;
            scale.offset += (a * dy - b * dx) / det;
        }
        scale
    }
}
#[derive(Deserialize, Serialize)]
struct Calibration {
    answerable: Logistic,
    exact: Logistic,
}
fn predictions(items: &[Item], scale: &Logistic, yes: fn(&Item) -> bool) -> Value {
    let n = items.len() as f64;
    let mut ordered = items
        .iter()
        .map(|v| (scale.p(v.margin), yes(v)))
        .collect::<Vec<_>>();
    ordered.sort_by(|a, b| a.0.total_cmp(&b.0));
    let pos = ordered.iter().filter(|x| x.1).count() as f64;
    let mut concordant = 0.;
    let mut negatives = 0.;
    for ties in ordered.chunk_by(|x, y| x.0 == y.0) {
        let k = ties.iter().filter(|x| x.1).count() as f64;
        let neg = ties.len() as f64 - k;
        concordant += k * (negatives + 0.5 * neg);
        negatives += neg;
    }
    let brier = ordered
        .iter()
        .map(|&(p, y)| (p - f64::from(y)).powi(2))
        .sum::<f64>()
        / n;
    let at = |cut: f64| {
        let emit = ordered.iter().filter(|x| x.0 >= cut).count();
        let tp = ordered.iter().filter(|x| x.0 >= cut && x.1).count();
        let tn = ordered.iter().filter(|x| x.0 < cut && !x.1).count();
        json!({"threshold":cut,"emitted":emit,"coverage":emit as f64/n,"positive":tp,"precision":(emit>0).then(||tp as f64/emit as f64),"balanced_accuracy":0.5*(tp as f64/pos+tn as f64/negatives)})
    };
    json!({"count":pos,"brier":brier,"auc":concordant/(pos*negatives),"cuts":[at(0.5),at(0.8),at(0.9)]})
}
pub(super) fn score(
    file: &Path,
    spans: &Path,
    output: Option<&Path>,
    model: Option<&Path>,
) -> Result<()> {
    let (articles, items) = labeled(file, spans)?;
    let scale: Calibration = match (output, model) {
        (Some(out), None) => {
            let c = Calibration {
                answerable: Logistic::fit(&items, |v| v.supported),
                exact: Logistic::fit(&items, |v| v.exact),
            };
            let mut f = fs::File::create_new(out)?;
            writeln!(f, "{}", serde_json::to_string_pretty(&c)?)?;
            c
        }
        (None, Some(path)) => serde_json::from_slice(&fs::read(path)?)?,
        _ => anyhow::bail!("choose fit or score"),
    };
    let n = items.len() as f64;
    let qa = |emit: fn(&Item) -> bool| {
        let mut em = 0;
        let mut f1 = 0.;
        for v in &items {
            let abstain = !emit(v);
            em += usize::from(if abstain { !v.supported } else { v.exact });
            f1 += if abstain {
                f64::from(!v.supported)
            } else {
                v.f1
            };
        }
        json!({"exact_count":em,"exact_match":em as f64/n,"f1":f1/n})
    };
    let report = json!({
        "articles":articles,"questions":items.len(),"truncated":items.iter().filter(|v|v.truncated).count(),"windows":items.iter().map(|v|v.windows).sum::<usize>(),
        "always_abstain":qa(|_|false),"always_answer":qa(|_|true),"positive_margin":qa(|v|v.margin>0.),
        "answerable":predictions(&items,&scale.answerable,|v|v.supported),
        "span_correct":predictions(&items,&scale.exact,|v|v.exact)
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn normalization_and_multiset_f1() {
        assert_eq!(metrics(&words("The Sun!"), &words("sun")), (true, 1.));
        assert_eq!(metrics(&words("dog dog dog"), &words("dog")), (false, 0.5));
    }
}
