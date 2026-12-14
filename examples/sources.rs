//! Synthetic source judgments using the same contents with and without a recent intention.
use brain::{cortex::Reflex, *};
use serde_json::{Value, json};

struct Draw(u64);
impl Draw {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / ((1_u64 << 53) as f64)
    }
}
fn event(b: &mut Brain, rng: &mut Draw, index: usize) -> anyhow::Result<Option<f64>> {
    let text = format!("Tile {index}");
    let real = index.is_multiple_of(2);
    let overlap = index.is_multiple_of(4);
    let vividness = 0.54 + 0.46 * rng.unit();
    let mask = 0.53 * rng.unit();
    let gap = (6. * rng.unit()) as u32;
    if !real || overlap {
        b.execute(
            Command::Imagine {
                text: text.clone(),
                vividness,
            },
            &Reflex,
        )?;
    }
    if real {
        if overlap {
            b.advance(gap);
        }
        b.perceive(
            Stimulus {
                text: text.clone(),
                channel: Some(Channel::Sight),
                mask,
                ..Stimulus::default()
            },
            &Reflex,
        )?;
    }
    // The last impression must belong to the actual scoring event. If it
    // failed admission, never score an earlier mental image in its place.
    Ok(b.perspective
        .latest(b.body.minute - 1)
        .filter(|r| r.content == text)
        .map(|r| r.p_external))
}
fn train(cue: bool) -> anyhow::Result<SourceModel> {
    let mut rng = Draw(9005);
    let mut model = SourceModel::default();
    for _ in 0..4 {
        let mut b = Brain::default();
        b.wiring.access.intention_cue = cue;
        b.perspective.model = model;
        for i in 0..64 {
            event(&mut b, &mut rng, i)?;
        }
        b.advance(1440);
        model = b.perspective.model;
    }
    Ok(model)
}
#[derive(Default)]
struct Counts {
    trials: usize,
    scored: usize,
    error: f64,
    correct: usize,
    selective: usize,
    hits: usize,
}
impl Counts {
    fn score(&mut self, p: Option<f64>, external: bool) {
        self.trials += 1;
        if let Some(p) = p {
            let right = usize::from((p >= 0.5) == external);
            self.scored += 1;
            self.error += (p - f64::from(external)).powi(2);
            self.correct += right;
            if p >= 0.68 || p <= 0.32 {
                self.selective += 1;
                self.hits += right;
            }
        }
    }
    fn summarize(&self) -> Value {
        json!({"trials":self.trials,"missed":self.trials-self.scored,"forced_correct":self.correct,
            "brier":self.error/self.scored as f64,"selective_answers":self.selective,"selective_correct":self.hits,
            "abstained":self.scored-self.selective})
    }
}
fn main() -> anyhow::Result<()> {
    let mut results = json!({});
    for cue in [false, true] {
        for trained in [false, true] {
            let model = if trained {
                train(cue)?
            } else {
                SourceModel::default()
            };
            let mut rng = Draw(7301);
            let mut counts: [Counts; 4] = Default::default();
            for i in 0..512 {
                let mut b = Brain::default();
                b.wiring.access.intention_cue = cue;
                b.wiring.access.source_learning = false;
                b.perspective.model = model.clone();
                let p = event(&mut b, &mut rng, i)?;
                let group = match i % 4 {
                    0 => 3,
                    2 => 2,
                    _ => 1,
                };
                for r in [0, group] {
                    counts[r].score(p, i % 2 == 0);
                }
            }
            let key = format!(
                "{}_{}",
                if cue { "both" } else { "strength" },
                if trained { "trained" } else { "initial" }
            );
            results[&key] = json!({"model":model,"all":counts[0].summarize(),"imagined":counts[1].summarize(),"external":counts[2].summarize(),"external_after_image":counts[3].summarize()});
        }
    }
    println!("{}", serde_json::to_string_pretty(&results)?);
    Ok(())
}
