//! Rank possible sources before looking at a reader margin. Training
//! labels are computed from the same search pool without changing it.
use super::{
    answers::{Selection, metrics},
    logistic,
    population::Case,
    stats,
};
use anyhow::{Context, Result, ensure};
use brain::research::{
    index::words,
    library::{
        Library,
        answers::{LEAD, Reading, THRESHOLD, estimates},
        prospects::{self, FIRST, Features, Query},
    },
    reader::Extractor,
};
use serde_json::{Value, json};
use std::{collections::BTreeSet, path::Path};

pub fn train(path: &Path, cases: &[Case]) -> Result<Features> {
    let library = Library::open(path)?;
    ensure!(
        library.calibrated_ranking(),
        "requires the measured archive"
    );
    let mut rows = Vec::new();
    for case in cases {
        let q = &case.question;
        if !brain::research::intent::eligible(q) || case.mentions_answer(q) {
            continue;
        }
        let pool = library.passages(q, 22)?;
        if prospects::applicable(q, &pool) {
            let query = Query::new(q);
            for p in &pool {
                rows.push((query.features(p), case.mentions_answer(&p.article.text)));
            }
        }
    }
    logistic::fit(&rows)
}

fn separate(dev: &[Case], test: &[Case]) -> Result<()> {
    let (mut ids, mut questions) = (BTreeSet::new(), BTreeSet::new());
    for c in dev.iter().chain(test) {
        ensure!(
            ids.insert(c.id) && questions.insert(words(&c.question).collect::<Vec<_>>()),
            "duplicate subject or question in the two samples"
        );
    }
    Ok(())
}

/// Use the exact runtime scorer. Check the alias only after selection.
fn best(c: &Case, readings: &[Reading]) -> Option<(usize, Selection)> {
    let ranked = estimates(&c.question, readings);
    if ranked.iter().any(|r| r.features[4] > 0.) {
        return None;
    }
    let found = ranked.first()?;
    let text = readings[found.index].candidate()?;
    Some((
        found.index,
        Selection {
            probability: found.score,
            exact: c.exact_alias(text),
            included: c.mentions_answer(text),
            ambiguous: false,
        },
    ))
}

#[derive(Clone, Copy)]
struct Pair {
    before: Selection,
    after: Selection,
    extra: usize,
    changed: bool,
}
fn outcome(pairs: &[Pair], threshold: f64) -> Value {
    let mut before = Vec::new();
    let mut after = Vec::new();
    let mut newly = Vec::new();
    let mut changes = Vec::with_capacity(pairs.len());
    for p in pairs {
        let was = p.before.probability >= threshold;
        let now = p.after.probability >= threshold;
        if was {
            before.push(p.before);
        }
        if now {
            after.push(p.after);
            if !was || p.changed {
                newly.push(p.after);
            }
        }
        changes.push(f64::from(now && p.after.exact) - f64::from(was && p.before.exact));
    }
    let n = pairs.len();
    let avg = changes.iter().sum::<f64>() / n as f64;
    let ci =
        stats::variance_of_mean(&changes).map(|v| [avg - 1.96 * v.sqrt(), avg + 1.96 * v.sqrt()]);
    json!({"threshold":threshold,"before":metrics(&before,n),"after":metrics(&after,n),
        "new_or_changed":metrics(&newly,n),
        "gained":changes.iter().filter(|x|**x>0.).count(),
        "lost":changes.iter().filter(|x|**x<0.).count(),
        "gain_per_question":avg,"interval_95":ci})
}
pub fn compare(path: &Path, dir: &Path, train: &[Case], test: &[Case]) -> Result<Value> {
    separate(train, test)?;
    let library = Library::open(path)?;
    let reader = Extractor::load(dir)?;
    let mut pairs = vec![];
    let mut initial_reads = 0;
    for case in test {
        let q = &case.question;
        if !brain::research::intent::eligible(q) || case.mentions_answer(q) {
            continue;
        }
        let all = library.check_readings(q, &reader)?;
        let initial = &all[..FIRST.min(all.len())];
        let Some((i, before)) = best(case, initial) else {
            continue;
        };
        initial_reads += initial.len();
        let (j, after) = best(case, &all).context("lost the initial candidate set")?;
        pairs.push(Pair {
            before,
            after,
            extra: all.len() - initial.len(),
            changed: i != j,
        });
    }
    ensure!(!pairs.is_empty(), "no eligible questions");
    Ok(
        json!({"total":test.len(),"measured":pairs.len(),"minimum":prospects::MINIMUM,
        "initial_reads":initial_reads,"extra_reads":pairs.iter().map(|p|p.extra).sum::<usize>(),
        "extended":pairs.iter().filter(|p|p.extra>0).count(),
        "selected":outcome(&pairs,0.),"leads_or_better":outcome(&pairs,LEAD),
        "endorsed":outcome(&pairs,THRESHOLD)}),
    )
}

#[test]
fn tally_gains_and_losses_across_the_whole_sample() {
    let sample = |probability, exact| Selection {
        probability,
        exact,
        included: exact,
        ambiguous: false,
    };
    let input = [
        Pair {
            before: sample(0.29, true),
            after: sample(0.3, true),
            extra: 1,
            changed: false,
        },
        Pair {
            before: sample(0.52, true),
            after: sample(0.75, false),
            extra: 2,
            changed: true,
        },
        Pair {
            before: sample(0.82, true),
            after: sample(0.82, true),
            extra: 0,
            changed: false,
        },
        Pair {
            before: sample(0.51, false),
            after: sample(0.65, true),
            extra: 1,
            changed: true,
        },
    ];
    let r = outcome(&input, LEAD);
    assert_eq!(r["gained"], 2);
    assert_eq!(r["lost"], 1);
    assert_eq!(r["gain_per_question"], 0.25);
    assert_eq!(r["new_or_changed"]["n"], 3);
    assert_eq!(r["new_or_changed"]["exact"], 2);
    assert_eq!(outcome(&input, THRESHOLD)["gained"], 0);
}
