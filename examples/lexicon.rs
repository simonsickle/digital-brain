//! Capacity check for the word-correction channel. No corpus or LLM needed.
use anyhow::{Result, ensure};
use brain::semantics::Reader;
use serde::Serialize;
use std::collections::BTreeMap;

fn draw(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}
#[derive(Serialize, Default)]
struct Counts {
    sequences: usize,
    questions: usize,
    before: usize,
    taught: usize,
    random_labels: usize,
    rejected_lessons: [usize; 2],
    by_sequence: Vec<usize>,
}
fn main() -> Result<()> {
    let mut by_size: BTreeMap<usize, Counts> = BTreeMap::new();
    for id in 0..8 {
        let mut seed = 0x4db1a95a6235f2c5 + id;
        let mut words = BTreeMap::new();
        let mut readers = [Reader::default(), Reader::default(), Reader::default()];
        let mut failures = [0, 0];
        for pair in 1..=512 {
            let first = draw(&mut seed) & 1 == 1;
            let random = draw(&mut seed) & 1 == 1;
            for (correct, noise) in [(first, random), (!first, !random)] {
                let link = format!("x{:016x}", draw(&mut seed));
                ensure!(words.insert(link.clone(), correct).is_none(), "duplicate");
                let train = format!("#open {link} #active");
                for (i, y) in [correct, noise].into_iter().enumerate() {
                    if readers[i + 1]
                        .teach(&train, if y { "open" } else { "active" })
                        .is_err()
                    {
                        failures[i] += 1;
                    }
                }
            }
            if !matches!(pair, 32 | 128 | 512) {
                continue;
            }
            let counts = by_size.entry(words.len()).or_default();
            counts.sequences += 1;
            counts.questions += words.len();
            counts.rejected_lessons[0] += failures[0];
            counts.rejected_lessons[1] += failures[1];
            let mut correct = [0, 0, 0];
            for (j, (word, &left)) in words.iter().enumerate() {
                let test = format!("@Tess is #q{j}. Being #p{j} {word} being extremely #q{j}.");
                let head = format!("{}{j}", if left { "p" } else { "q" });
                for (r, n) in readers.iter().zip(&mut correct) {
                    let answer = r.interpret(&test)?;
                    *n += usize::from(answer.directions[0].conclusion == head);
                }
            }
            counts.before += correct[0];
            counts.taught += correct[1];
            counts.random_labels += correct[2];
            counts.by_sequence.push(correct[1]);
        }
    }
    println!("{}", serde_json::to_string_pretty(&by_size)?);
    Ok(())
}
