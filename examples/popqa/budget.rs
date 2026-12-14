//! Replay bounded local decisions. The selector sees a question, a
//! confidence and previous outcomes of its own searches. It cannot see
//! aliases, grades or the results of a lookup it hasn't made.
use super::{
    answers::{self, Record, Selection},
    availability::Availability,
    population::{Case, Dataset, Profile, Trial},
    stats,
};
use anyhow::{Result, ensure};
use brain::research::library::answers::THRESHOLD;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeSet;

const QUEUE: usize = 12;

#[derive(Clone, Copy)]
struct Guess<'a> {
    question: &'a str,
    p: f64,
}
#[derive(Clone, Copy)]
struct TrialPair<'a> {
    guess: Guess<'a>,
    matched: bool,
    reading: Option<Selection>,
}

#[derive(Default, Serialize, PartialEq, Debug)]
struct Totals {
    checks: usize,
    initially_matched: usize,
    ambiguous: usize,
    supported: usize,
    exact: usize,
    new_exact: usize,
    lost_mention: usize,
}
#[derive(Clone, Copy)]
enum Strategy {
    Oldest,
    LeastConfident,
    Curious,
    Adaptive,
}
impl Strategy {
    fn priority(self, g: Guess, experience: &Availability) -> f64 {
        match self {
            Self::Oldest => 0.,
            Self::LeastConfident => 1. - g.p,
            Self::Curious => 4. * g.p * (1. - g.p),
            Self::Adaptive => experience.priority(g.question, g.p),
        }
    }
}

fn simulate(cases: &[TrialPair], method: Strategy, limit: usize) -> Totals {
    let mut memory = Availability::default();
    let mut result = Totals::default();
    for batch in cases.chunks(QUEUE) {
        let mut pending = batch.to_vec();
        for _ in 0..limit.min(pending.len()) {
            let mut best = 0;
            let mut highest = f64::NEG_INFINITY;
            for (i, v) in pending.iter().enumerate() {
                let priority = method.priority(v.guess, &memory);
                if priority > highest {
                    highest = priority;
                    best = i;
                }
            }
            let chosen = pending.remove(best);
            result.checks += 1;
            result.initially_matched += usize::from(chosen.matched);
            let supported = chosen
                .reading
                .filter(|s| !s.ambiguous && s.probability >= THRESHOLD);
            memory.record(chosen.guess.question, supported.is_some());
            if let Some(s) = supported {
                result.supported += 1;
                result.exact += usize::from(s.exact);
                result.new_exact += usize::from(!chosen.matched && s.exact);
                result.lost_mention += usize::from(chosen.matched && !s.included);
            } else if chosen.reading.is_some_and(|s| s.ambiguous) {
                result.ambiguous += 1;
            }
        }
    }
    result
}

fn comparison(cases: &[TrialPair], limit: usize) -> Value {
    use Strategy::*;
    json!({"budget":limit,
        "oldest":simulate(cases,Oldest,limit),
        "least_confident":simulate(cases,LeastConfident,limit),
        "curious":simulate(cases,Curious,limit),
        "adaptive":simulate(cases,Adaptive,limit)})
}

fn orders(cases: &[TrialPair]) -> Value {
    use Strategy::*;
    let mut wins = 0;
    let mut deltas = vec![];
    for seed in 1..=32u64 {
        let mut order = cases.to_vec();
        let mut state = seed;
        for i in (1..order.len()).rev() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            order.swap(i, ((state >> 32) % (i as u64 + 1)) as usize);
        }
        let adaptive = simulate(&order, Adaptive, 3).new_exact;
        let curious = simulate(&order, Curious, 3).new_exact;
        deltas.push(adaptive as i64 - curious as i64);
        wins += usize::from(adaptive > curious);
    }
    json!({"budget":3,"adaptive_wins":wins,"permutations":deltas.len(),
        "smallest_delta":deltas.iter().min(),"largest_delta":deltas.iter().max(),
        "mean_delta":deltas.iter().sum::<i64>() as f64/deltas.len() as f64})
}

pub(super) fn evaluate(cases: &[Case], guesses: &[Trial], evidence: &[Record]) -> Result<Value> {
    stats::validate(guesses, &mut BTreeSet::new())?;
    answers::validate(evidence, &mut BTreeSet::new())?;
    ensure!(
        guesses.len() == evidence.len()
            && guesses[0].dataset == Dataset::Popqa
            && guesses[0].profile == Profile::Fast,
        "expected matching PopQA fast guesses and archive readings"
    );
    let mut pairs = vec![];
    for (g, r) in guesses.iter().zip(evidence) {
        ensure!(
            g.index == r.index
                && g.subject == r.subject
                && g.echo == r.echo
                && cases
                    .get(g.index)
                    .is_some_and(|c| c.id == g.subject && g.echo == c.mentions_answer(&c.question)),
            "misaligned sample {}",
            g.index
        );
        if g.echo || g.abstained {
            continue;
        }
        let Some(p) = g.likelihood.and_then(|l| l.fast_score(Default::default())) else {
            continue;
        };
        if p >= 0.85 {
            continue;
        }
        pairs.push(TrialPair {
            guess: Guess {
                question: &cases[g.index].question,
                p,
            },
            matched: g.matched,
            reading: r.reading(),
        });
    }
    ensure!(!pairs.is_empty(), "no eligible guesses");
    let results = [1, 3, 6].map(|limit| comparison(&pairs, limit));
    Ok(
        json!({"start":guesses[0].index,"rows":guesses.len(),"eligible":pairs.len(),
        "queue_size":QUEUE,"queues":pairs.len().div_ceil(QUEUE),"results":results,
        "complete":simulate(&pairs,Strategy::Oldest,QUEUE),
        "order_sensitivity":orders(&pairs)}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn outcomes_of_unselected_items_are_hidden_and_an_incomplete_queue_gets_one_turn() {
        let q = TrialPair {
            guess: Guess {
                question: "Who wrote it?",
                p: 0.5,
            },
            matched: false,
            reading: None,
        };
        let mut inputs = [q; QUEUE + 1];
        for v in &mut inputs[1..QUEUE] {
            v.guess.p = 0.05;
        }
        let baseline = simulate(&inputs, Strategy::Adaptive, 1);
        assert_eq!(baseline.checks, 2);
        assert_eq!(baseline.supported, 0);
        for v in &mut inputs[1..QUEUE] {
            v.matched = true;
            v.reading = Some(Selection {
                probability: 0.99,
                exact: true,
                included: true,
                ambiguous: false,
            });
        }
        assert_eq!(baseline, simulate(&inputs, Strategy::Adaptive, 1));
        let all = simulate(&inputs, Strategy::Adaptive, 12);
        assert_eq!(all.supported, 11);
        assert_eq!(all.new_exact, 0);
        inputs[0].reading = Some(Selection {
            probability: 0.99,
            exact: true,
            included: true,
            ambiguous: true,
        });
        let unresolved = simulate(&inputs, Strategy::Adaptive, 1);
        assert_eq!(unresolved.ambiguous, 1);
        assert_eq!(unresolved.supported, 0);
    }
}
