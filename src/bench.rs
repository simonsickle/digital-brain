//! Measure actual per-event elapsed time, including clock reads. No external services.
use anyhow::{Result, ensure};
use brain::{Brain, Stimulus, cortex::Reflex};
use serde_json::{Value, json};
use std::{hint::black_box, time::Instant};

fn measure(n: usize, mut f: impl FnMut(usize)) -> Value {
    for i in 0..1000 {
        f(i);
    }
    let mut timings = Vec::with_capacity(n);
    for i in 0..n {
        let start = Instant::now();
        f(i);
        timings.push(start.elapsed().as_nanos() as u64);
    }
    timings.sort_unstable();
    let p = |fraction: usize| timings[((n * fraction).div_ceil(1000)) - 1];
    json!({"p50":p(500),"p95":p(950),"p99":p(990),"p999":p(999),"max":timings[n-1],"over_1ms":timings.iter().filter(|&&v|v>1_000_000).count()})
}
pub fn run(mut brain: Brain, n: usize) -> Result<()> {
    ensure!(
        (1000..=1_000_000).contains(&n),
        "use 1000 to 1000000 samples"
    );
    let mut cases = [
        "hello",
        "emergency",
        "I am sad",
        "hmm",
        "thanks",
        "curious?",
        "bell",
        "touch",
    ]
    .map(Stimulus::parse);
    cases[3].senses.imbalance = 0.91;
    cases[4].senses.sight = 1.;
    cases[6].senses.sound = 0.96;
    cases[7].pain = 0.8;
    let reflex = measure(n, |i| {
        black_box(brain.wiring.reflex.decide(black_box(&cases[i % 8])));
    });
    let limbic = measure(n, |i| {
        black_box(
            brain
                .wiring
                .limbic
                .decide(black_box(&brain), black_box(&cases[i % 8])),
        );
    });
    let turn = measure(n, |i| {
        let mut s = cases[i % 8].clone();
        s.cue = format!("sample{}", i % 150);
        black_box(brain.perceive(s, &Reflex).unwrap());
    });
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"unit":"ns","samples":n,"optimized":!cfg!(debug_assertions),"reflex":reflex,"limbic_policy":limbic,"full_offline_turn":turn})
        )?
    );
    Ok(())
}
