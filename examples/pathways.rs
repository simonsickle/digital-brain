//! Does the circuit send credit to the signals that carry information?
//! Every arm sees the same trials. The learner receives a scalar preference
//! after acting, never the rule or the name of the relevant signal.
//!
//! cargo run --release --locked --example pathways -- [--seeds 1000..1032]
use anyhow::{Context, Result, ensure};
use brain::{
    Action, Brain, Command, Stage, Stimulus,
    cortex::Reflex,
    repl::{Growth, Link, Plasticity, Signal},
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, ops::Range, thread};

struct Random(u64);
impl Random {
    fn next(&mut self) -> f64 {
        // SplitMix64. Independent of any generator inside the library.
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }
    fn flip(&mut self) -> bool {
        self.next() < 0.5
    }
    fn between(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.next()
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Task {
    /// One signal says which of two replies will be rewarded.
    Context,
    /// The same rule, swapped at the midpoint.
    Reversal,
    /// The useful signal is weaker than every distractor.
    Faint,
    /// Neither of two signals predicts the reply alone.
    Either,
    /// Learn, live two unsupervised weeks, then answer without feedback.
    Retain,
    /// The context rule, but one reward in five has the wrong sign.
    Unreliable,
    /// Rewards are drawn without regard to the signal or the action.
    Noise,
    /// The same, eight times as long. Do chance links accumulate?
    LongNoise,
}

const TRIALS: usize = 400;
const BLOCKS: usize = 10;

fn awake(brain: &mut Brain, minutes: u32) {
    brain.advance(minutes);
    while brain.body.stage != Stage::Awake {
        brain.advance(15);
    }
}

fn trial(brain: &mut Brain, rng: &mut Random, task: Task, cues: [bool; 2]) -> Result<Action> {
    let faint = task == Task::Faint;
    let level = if faint { (0.15, 0.3) } else { (0.5, 0.9) };
    let loud = if faint { 0.6 } else { 0.4 };
    let s = Stimulus {
        text: "A bowl is on the table".into(),
        disgust: if cues[0] {
            rng.between(level.0, level.1)
        } else {
            0.
        },
        // Distractors have the same distribution in both contexts.
        obstacle: if task == Task::Either {
            if cues[1] { rng.between(0.5, 0.9) } else { 0. }
        } else {
            rng.between(0., 0.3)
        },
        novelty: rng.between(0., loud),
        ..Default::default()
    };
    Ok(brain.perceive(s, &Reflex)?.action)
}

fn all_links(brain: &Brain) -> Vec<Link> {
    let [a, b] = brain.circuit.grown();
    [brain.circuit.links(), a, b].concat()
}

/// Fraction of correct choices in each block, then what grew.
fn learn(mut brain: Brain, task: Task, seed: u64) -> Result<Value> {
    let mut rng = Random(seed);
    let start = (rng.next() * 600.) as u32;
    awake(&mut brain, start);
    let trials = TRIALS * if task == Task::LongNoise { 8 } else { 1 };
    let block = trials / BLOCKS;
    let mut blocks = vec![0.; BLOCKS];
    for i in 0..trials {
        let cues = [rng.flip(), rng.flip()];
        let cued = if task == Task::Either {
            cues[0] != cues[1]
        } else {
            cues[0]
        };
        let lucky = rng.flip();
        let wrong = task == Task::Unreliable && rng.next() < 0.2;
        let swapped = task == Task::Reversal && i >= trials / 2;
        let target = if cued != swapped {
            Action::Reflect
        } else {
            Action::Respond
        };
        if task == Task::Retain && i == trials - block {
            let end = brain.body.minute + 14 * 1440;
            while brain.body.minute < end {
                brain.think(&Reflex);
                brain.advance(15);
            }
            awake(&mut brain, 1);
        }
        let action = trial(&mut brain, &mut rng, task, cues)?;
        let good = action == target;
        blocks[i / block] += f64::from(good) / block as f64;
        let paid = match task {
            Task::Noise | Task::LongNoise => lucky,
            _ => good != wrong,
        };
        let taught = task != Task::Retain || i < trials - block;
        if taught && brain.last_action.is_some() {
            let reward = if paid { 0.8 } else { -0.8 };
            brain.execute(Command::Feedback { reward }, &Reflex)?;
        }
        awake(&mut brain, 40 + (rng.next() * 40.) as u32);
    }
    // The context can only reach the policy through disgust itself and the
    // moods it moves directly. Everything else is a distractor here.
    let (mut relevant, mut total) = (0., 0.);
    let links = all_links(&brain);
    for l in &links {
        total += l.weight.abs();
        if l.from == Signal::Disgust {
            relevant += l.weight.abs();
        }
    }
    Ok(json!({"blocks":blocks,"links":links.len(),
        "relevant_share":if total > 0. { relevant / total } else { 0. },"mass":total}))
}

/// Sixty days without a teacher. Outcomes are the simulator's own measurements.
/// If `moves`, the best and worst places trade payoffs halfway.
fn live(mut brain: Brain, seed: u64, moves: bool) -> Result<Value> {
    let mut rng = Random(seed);
    let start = (rng.next() * 900.) as u32;
    awake(&mut brain, start);
    for p in &mut brain.agency.payoffs {
        *p = rng.between(-0.6, 0.6);
    }
    let (mut reward, mut need, mut n) = (0., 0., 0.);
    let mut actions = BTreeMap::<String, u64>::new();
    let (mut late, mut late_reward, mut late_explore) = (0., 0., 0.);
    let first = brain.body.minute;
    let mut moved = !moves;
    while brain.body.minute < first + 60 * 1440 {
        let day = (brain.body.minute - first) / 1440;
        if day >= 30 && !moved {
            let p = &mut brain.agency.payoffs;
            let by = |a: &usize, b: &usize| p[*a].total_cmp(&p[*b]);
            let (low, high) = ((0..3).min_by(by).unwrap(), (0..3).max_by(by).unwrap());
            p.swap(low, high);
            moved = true;
        }
        if let Some(t) = brain.think(&Reflex) {
            reward += brain.agency.reward.total;
            if day >= 45 {
                late += 1.;
                late_reward += brain.agency.reward.total;
                late_explore += f64::from(t.action == Action::Explore);
            }
            need += brain::Embodiment::needs(&brain).iter().sum::<f64>() / 6.;
            n += 1.;
            *actions.entry(format!("{:?}", t.action)).or_default() += 1;
        }
        brain.advance(15);
    }
    let entropy = -actions
        .values()
        .map(|&c| c as f64 / n)
        .map(|p| p * p.log2())
        .sum::<f64>();
    let mut links = all_links(&brain);
    links.sort_by(|a, b| b.weight.abs().total_cmp(&a.weight.abs()));
    Ok(
        json!({"reward":reward / n,"need":need / n,"entropy":entropy,"links":links.len(),
        "late_reward":late_reward / late,"late_explore":late_explore / late,
        "stopped_exploring":f64::from(late_explore == 0.),"strongest":links.iter().take(6).collect::<Vec<_>>()}),
    )
}

fn arms() -> Vec<(&'static str, Brain)> {
    let off = Brain::default();
    let mut on = off.clone();
    on.circuit.set_learning(true);
    let mut out = vec![("off", off)];
    let mut add = |name, f: fn(&mut Plasticity)| {
        let mut b = on.clone();
        f(&mut b.wiring.plasticity);
        out.push((name, b));
    };
    add("loudest", |m| m.growth = Growth::Loudest);
    add("evidence", |_| {});
    // One mechanism removed at a time.
    add("raw_signals", |m| m.adapt = false);
    add("shared_modes", |m| m.separate = false);
    add("no_resting", |m| m.resting = false);
    add("from_zero", |m| m.inherit = false);
    // Connect the best candidate after every outcome, as a dense learner would.
    add("ungated", |m| {
        m.threshold = 0.;
        m.inherit = false
    });
    add("downscale", |m| m.downscale = 0.05);
    add("no_wonder", |m| m.wonder = 0.);
    out
}

fn summary(rows: &[Value], key: &str) -> Value {
    let xs: Vec<f64> = rows.iter().filter_map(|r| r[key].as_f64()).collect();
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.).max(1.);
    json!({"mean":mean,"se":(var / n).sqrt()})
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut seeds: Range<u64> = 0..32;
    if let Some(i) = args.iter().position(|a| a == "--seeds") {
        let (a, b) = args
            .get(i + 1)
            .and_then(|s| s.split_once(".."))
            .context("use --seeds FIRST..END")?;
        seeds = a.parse()?..b.parse()?;
    }
    ensure!(seeds.end > seeds.start + 1, "need at least two seeds");
    let only: Vec<String> = args
        .iter()
        .position(|a| a == "--arms")
        .and_then(|i| args.get(i + 1))
        .map(|s| s.split(',').map(String::from).collect())
        .unwrap_or_default();
    let detail = args.iter().any(|a| a == "--detail");
    let mut report = json!({"seeds":[seeds.start, seeds.end]});
    for (name, brain) in arms() {
        if !only.is_empty() && !only.iter().any(|a| a == name) {
            continue;
        }
        for (task, kind) in [
            ("context", Some(Task::Context)),
            ("reversal", Some(Task::Reversal)),
            ("faint", Some(Task::Faint)),
            ("either", Some(Task::Either)),
            ("retain", Some(Task::Retain)),
            ("unreliable", Some(Task::Unreliable)),
            ("noise", Some(Task::Noise)),
            ("long_noise", Some(Task::LongNoise)),
            ("live", None),
            ("moved", None),
        ] {
            let all: Vec<u64> = seeds.clone().collect();
            let width = all.len().div_ceil(3);
            let rows: Vec<Value> = thread::scope(|scope| {
                all.chunks(width)
                    .map(|chunk| {
                        let brain = &brain;
                        scope.spawn(move || {
                            chunk
                                .iter()
                                .map(|&s| match kind {
                                    Some(k) => learn(brain.clone(), k, s),
                                    None => live(brain.clone(), s, task == "moved"),
                                })
                                .collect::<Result<Vec<_>>>()
                        })
                    })
                    .collect::<Vec<_>>()
                    .into_iter()
                    .map(|h| h.join().expect("worker"))
                    .collect::<Result<Vec<_>>>()
                    .map(|v| v.concat())
            })?;
            let mut row = json!({"links":summary(&rows, "links")});
            if kind.is_some() {
                row["accuracy_by_block"] = json!(
                    (0..BLOCKS)
                        .map(|i| rows
                            .iter()
                            .filter_map(|r| r["blocks"][i].as_f64())
                            .sum::<f64>()
                            / rows.len() as f64)
                        .map(|x| (x * 1000.).round() / 1000.)
                        .collect::<Vec<_>>()
                );
                row["relevant_share"] = summary(&rows, "relevant_share");
                row["mass"] = summary(&rows, "mass");
            } else {
                for key in [
                    "reward",
                    "need",
                    "entropy",
                    "late_reward",
                    "late_explore",
                    "stopped_exploring",
                ] {
                    row[key] = summary(&rows, key);
                }
                row["example"] = rows[0]["strongest"].clone();
            }
            if detail {
                row["rows"] = json!(rows);
            }
            report[name][task] = row;
        }
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
