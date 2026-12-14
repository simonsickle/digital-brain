//! Distractor task with identical mean attention gain in the matched fixed condition.
use brain::Brain;
use serde_json::{Value, json};
use std::collections::BTreeMap;
fn main() -> anyhow::Result<()> {
    let independent = std::env::args().any(|a| a == "--independent");
    let first = if independent { 3000 } else { 2000 };
    let mut report = vec![];
    for mask in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6] {
        let mut groups = BTreeMap::new();
        let mut paired = [0; 3];
        for seed in first..first + 64 {
            let arms = Brain::default().probe_schedule(mask, seed, independent)?;
            assert!((arms[0].mean_gain - arms[1].mean_gain).abs() < 1e-10);
            paired[match arms[0].hits.cmp(&arms[1].hits) {
                std::cmp::Ordering::Less => 0,
                std::cmp::Ordering::Equal => 1,
                std::cmp::Ordering::Greater => 2,
            }] += 1;
            for arm in arms {
                let entry = groups
                    .entry(arm.name)
                    .or_insert((0usize, 0usize, 0., 0usize));
                entry.0 += arm.hits;
                entry.1 += arm.reports;
                entry.2 += arm.mean_gain / 64.;
                entry.3 += arm.trials.len();
            }
        }
        let mut blocks = json!({"mask":mask,"adaptive_worse_tied_better":paired});
        for (name, (hits, reports, gain, trials)) in groups {
            blocks[&name] = json!({"hits":hits,"reports":reports,"mean_gain":gain,"trials":trials});
        }
        report.push(blocks);
    }
    println!("{}", serde_json::to_string_pretty(&Value::Array(report))?);
    Ok(())
}
