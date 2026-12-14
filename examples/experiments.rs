//! Learn which simulated switch drives a light. Interventions separate
//! hypotheses that agree on every passive observation.
use anyhow::Result;
use brain::causal::{
    Model, Node, Query,
    experiment::{Design, Hypothesis, Learner},
};
use serde::Serialize;
use std::collections::BTreeMap;
fn design(noise: f64) -> Design {
    let mut nodes = vec![Node {
        name: "input".into(),
        parents: vec![],
        p: vec![0.5],
    }];
    for j in 0..8 {
        nodes.push(Node {
            name: format!("s{j}"),
            parents: vec!["input".into()],
            p: vec![0., 1.],
        });
    }
    let hypotheses = (0..8)
        .map(|j| {
            let mut model = Model {
                nodes: nodes.clone(),
            };
            model.nodes.push(Node {
                name: "light".into(),
                parents: vec![format!("s{j}")],
                p: vec![noise, 1. - noise],
            });
            Hypothesis {
                label: format!("link{j}"),
                model,
                weight: 1.,
            }
        })
        .collect();
    let mut tests = vec![Query {
        target: "light".into(),
        set: Default::default(),
        observed: Default::default(),
    }];
    for mask in 1u32..8 {
        for invert in [false, true] {
            let set = (0u32..8)
                .map(|j| (format!("s{j}"), ((j & mask).count_ones() % 2 == 1) ^ invert))
                .collect();
            tests.push(Query {
                target: "light".into(),
                set,
                observed: Default::default(),
            });
        }
    }
    Design {
        hypotheses,
        tests,
        budget: 12,
    }
}
fn next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state >> 16
}
#[derive(Default, Serialize)]
struct Score {
    n: usize,
    correct: usize,
    brier: f64,
    measurements: usize,
}
fn main() -> Result<()> {
    let mut state = 52781u64;
    let mut results = BTreeMap::<String, BTreeMap<String, BTreeMap<usize, Score>>>::new();
    for noise in [0., 0.15, 0.30] {
        let learner = Learner::new(design(noise))?;
        let mut worlds: Vec<usize> = (0..512).map(|i| i % 8).collect();
        for k in (1..worlds.len()).rev() {
            worlds.swap(k, next(&mut state) as usize % (k + 1));
        }
        let group = results.entry(format!("{noise:.2}")).or_default();
        for truth in worlds {
            let flips: [bool; 12] =
                std::array::from_fn(|_| (next(&mut state) as f64 / ((1u64 << 48) as f64)) < noise);
            let passive: [bool; 12] = std::array::from_fn(|_| next(&mut state) & 1 == 1);
            let random: [usize; 12] = std::array::from_fn(|_| 1 + next(&mut state) as usize % 14);
            for mode in ["passive", "random", "cycle", "information"] {
                let mut agent = learner.clone();
                for i in 0..12 {
                    let index = match mode {
                        "passive" => Some(0),
                        "random" => Some(random[i]),
                        "cycle" => Some([1, 3, 7][i % 3]),
                        _ => agent.suggest().map(|c| c.test),
                    };
                    if let Some(j) = index {
                        let t = agent.request(i as u64, j)?;
                        // Only this virtual test fixture sees truth.
                        let actual = agent.tests()[j]
                            .set
                            .get(&format!("s{truth}"))
                            .copied()
                            .unwrap_or(passive[i]);
                        agent.observe(t.serial, actual ^ flips[i])?;
                    }
                    if [3, 6, 12].contains(&(i + 1)) {
                        let s = group
                            .entry(mode.to_string())
                            .or_default()
                            .entry(i + 1)
                            .or_default();
                        s.n += 1;
                        s.measurements += agent.completed() as usize;
                        s.correct +=
                            usize::from(agent.leading().unwrap().0 == format!("link{truth}"));
                        let loss = agent
                            .beliefs()
                            .enumerate()
                            .map(|(j, (_, p))| (p - f64::from(j == truth)).powi(2))
                            .sum::<f64>();
                        s.brier += (loss - s.brier) / s.n as f64;
                    }
                }
            }
        }
    }
    println!("{}", serde_json::to_string_pretty(&results)?);
    Ok(())
}
