//! Counterfactual interventions on identical event streams, with no language model.
use brain::{cortex::Reflex, *};
use serde_json::{Value, json};

struct Random(u64);
impl Random {
    fn sample(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / ((1_u64 << 53) as f64)
    }
}
fn item(text: &str, channel: Channel, x: f64) -> Stimulus {
    Stimulus {
        text: text.into(),
        channel: Some(channel),
        mask: x,
        ..Default::default()
    }
}
fn attention(cfg: &AccessModel) -> (Value, Vec<String>) {
    let mut hits = [0; 16];
    let mut decoded = vec![];
    let mut predictions = 0;
    let mut errors = 0;
    let mut last = Random(797);
    let mut delays = 0;
    let mut retrieved = 0;
    for block in 0..64 {
        let mut b = Brain::default();
        b.wiring.access = cfg.clone();
        let a = Channel::Sight;
        let z = Channel::Sound;
        let mut target = a;
        let mut rival = z;
        for t in 0..32 {
            if t == 16 || (t == 0 && block % 2 == 1) {
                std::mem::swap(&mut target, &mut rival);
            }
            if t % 16 == 0 {
                b.attend(Some(target));
            }
            let id = (last.sample() * 1_000_000_000.) as u64;
            let label = format!("token{id}");
            let lure = format!("token{}", (last.sample() * 1_000_000_000.) as u64);
            let mut items = vec![
                item(&label, target, 0.055 + 0.26 * last.sample()),
                item(&lure, rival, 0.11 * last.sample()),
            ];
            if last.sample() > 0.5 {
                items.reverse();
            }
            let response = b.perceive_scene(items, &Reflex).unwrap();
            let selected = response.context.map(|c| c.input).unwrap_or_default();
            hits[t % 16] += u32::from(selected == label);
            if t % 16 == 15 {
                delays += 1;
                b.advance(5);
                retrieved += u32::from(b.memory.working.last().is_some_and(|e| e.text == label));
            }
            decoded.push(selected);
        }
        predictions += b.workspace.schema.trials;
        errors += b.workspace.schema.errors;
    }
    let total: u32 = hits.iter().sum();
    (
        json!({"trials":decoded.len(),"correct":total,"by_position_of_128":hits,
        "target_retained_after_5min":retrieved,"probes":delays,
        "focus_predictions":predictions,"prediction_misses":errors}),
        decoded,
    )
}
fn mask(cfg: &AccessModel) -> Value {
    let mut results = vec![];
    let mut random = Random(244);
    for i in 0..=10 {
        let mut identified = 0;
        let mut blink = 0;
        let mut saved = 0;
        let mut reported = 0;
        let mut suppressed = 0;
        for _ in 0..64 {
            let mut b = Brain::default();
            b.wiring.access = cfg.clone();
            b.advance((random.sample() * 880.) as u32);
            let mask = i as f64 / 10.;
            let mut event = item("indigo", Channel::Sight, mask);
            event.senses.sight = 0.93 + 0.07 * random.sample();
            let t = b.perceive(event, &Reflex).unwrap();
            blink += u32::from(t.reflex.kind == ReflexKind::Blink);
            identified += u32::from(t.context.is_some_and(|c| c.input == "indigo"));
            saved += u32::from(b.memory.working.iter().any(|e| e.text == "indigo"));
            reported += u32::from(b.introspect().description.contains("indigo"));
            if !b.workspace.has(Origin::External) {
                suppressed += 1;
                assert!(!serde_json::to_string(&b).unwrap().contains("indigo"));
            }
        }
        results.push(json!({"mask":i as f64/10.,"trials":64,"blink":blink,"identified":identified,"encoded":saved,"mentioned":reported,"suppressed":suppressed}));
    }
    json!(results)
}
fn forward() -> Value {
    let mut rng = Random(483);
    let mut observed = vec![];
    for action in [Action::Drink, Action::Eat, Action::Rest, Action::Soothe] {
        let mut fitted = Embodiment::default();
        let mut error = 0.;
        let mut naive = 0.;
        for t in 0..144 {
            // Randomized starting conditions; 16 fitting trials, 128 predictions
            // on unseen values with coefficients frozen. The same intervention
            // gives an identity/persistence baseline for each pre-action state.
            let mut b = Brain {
                embodiment: fitted.clone(),
                ..Brain::default()
            };
            b.body.thirst = rng.sample();
            b.body.hunger = rng.sample();
            b.body.energy = rng.sample();
            b.affect.fear = 0.5 * rng.sample();
            b.affect.anger = 0.5 * rng.sample();
            b.affect.sadness = 0.5 * rng.sample();
            b.advance(1);
            b.execute(Command::Care { action }, &Reflex).unwrap();
            let p = b.embodiment.last.as_ref().unwrap();
            if t < 16 {
                fitted = b.embodiment;
            } else {
                error += p.mae;
                naive += p
                    .before
                    .iter()
                    .zip(p.observed)
                    .map(|(x, y)| (x - y).abs())
                    .sum::<f64>()
                    / NEEDS.len() as f64;
            }
        }
        observed.push(json!({"action":action,"fitted_mae":error/128.,"persistence_mae":naive/128.,"train":16,"test":128}));
    }
    json!(observed)
}
fn main() {
    let mut out = json!({});
    let mut intact = vec![];
    for name in [
        "full",
        "no_report",
        "no_schema",
        "no_recurrence",
        "no_broadcast",
    ] {
        let cfg = AccessModel {
            report: name != "no_report",
            schema: name != "no_schema",
            recurrence: name != "no_recurrence",
            broadcast: name != "no_broadcast",
            ..Default::default()
        };
        let (scores, choices) = attention(&cfg);
        if name == "full" {
            intact = choices.clone();
        }
        let changed = intact.iter().zip(choices).filter(|(a, b)| *a != b).count();
        if name == "no_report" {
            assert_eq!(changed, 0);
        }
        out[name] = json!({"attention":scores,"changed_vs_full":changed,"masking":mask(&cfg)});
    }
    out["prediction"] = forward();
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
}
