//! Paired access interventions. No model calls, external effects or writes to the measured state.
use crate::{Brain, Channel, Origin, Stage, Stimulus, clamp, cortex::Reflex};
use anyhow::{Result, ensure};
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct Trial {
    pub target: Channel,
    pub mask: f64,
    pub picked: Option<Channel>,
    pub gain: f64,
    pub reported: bool,
    pub awake: bool,
}
#[derive(Clone, Debug, Serialize)]
pub struct Arm {
    pub name: String,
    pub hits: usize,
    pub reports: usize,
    pub mean_gain: f64,
    pub trials: Vec<Trial>,
}

impl Brain {
    /// Alternating periods of weak and strong competition. The matched fixed arm
    /// receives the intact arm's mean gain across the whole run. It is an
    /// intentionally strong retrospective control, not an online policy.
    pub fn probe(&self, mask: f64, seed: u32) -> Result<Vec<Arm>> {
        self.probe_schedule(mask, seed, false)
    }
    pub fn probe_schedule(&self, mask: f64, seed: u32, independent: bool) -> Result<Vec<Arm>> {
        ensure!((0.0..=1.0).contains(&mask), "invalid mask");
        ensure!(
            self.body.stage == Stage::Awake,
            "attention experiment requires wakefulness"
        );
        let mut stream = vec![];
        let mut state = u64::from(seed);
        let mut draw = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / ((1_u64 << 53) as f64)
        };
        for t in 0..32 {
            let target = if (t / 16 + seed % 2).is_multiple_of(2) {
                Channel::Sound
            } else {
                Channel::Sight
            };
            let rival = if target == Channel::Sound {
                Channel::Sight
            } else {
                Channel::Sound
            };
            let easy = if independent {
                draw() < 0.5
            } else {
                (t / 8).is_multiple_of(2)
            };
            let level = clamp(mask + if easy { -0.14 } else { 0.14 } + 0.10 * (draw() - 0.5));
            let mut items = vec![
                Stimulus {
                    text: format!("signal {t} {target:?}"),
                    channel: Some(target),
                    mask: level,
                    ..Default::default()
                },
                Stimulus {
                    text: format!("signal {t} {rival:?}"),
                    channel: Some(rival),
                    mask: 0.12 * draw(),
                    ..Default::default()
                },
            ];
            if draw() > 0.5 {
                items.reverse();
            }
            stream.push((target, level, items));
        }
        let mut arms = vec![];
        let mut matched = 0.;
        for name in [
            "full",
            "fixed_matched",
            "no_schema",
            "no_recurrence",
            "no_report",
            "no_broadcast",
        ] {
            let mut b = self.clone();
            b.agency.plastic = false;
            let cfg = &mut b.wiring.access;
            cfg.recurrence = name != "no_recurrence";
            cfg.broadcast = name != "no_broadcast";
            cfg.schema = !matches!(name, "no_schema" | "fixed_matched");
            cfg.report = name != "no_report";
            if name == "fixed_matched" {
                cfg.attention_gain = matched;
            }
            let mut trials = vec![];
            for &(target, mask, ref scene) in &stream {
                b.attend(Some(target));
                let awake = b.body.stage == Stage::Awake;
                let out = b.perceive_scene(scene.clone(), &Reflex)?;
                let picked = if out.context.is_some() {
                    b.workspace.schema.actual
                } else {
                    None
                };
                let reported = b
                    .introspect()
                    .focus
                    .iter()
                    .any(|v| v.origin == Origin::External && v.channel == Some(target));
                trials.push(Trial {
                    target,
                    mask,
                    picked,
                    gain: if awake { b.workspace.schema.gain } else { 0. },
                    reported,
                    awake,
                });
            }
            let mean_gain = trials.iter().map(|t| t.gain).sum::<f64>()
                / trials.iter().filter(|t| t.awake).count().max(1) as f64;
            if name == "full" {
                matched = mean_gain.min(0.34);
            }
            arms.push(Arm {
                name: name.to_owned(),
                hits: trials.iter().filter(|t| t.picked == Some(t.target)).count(),
                reports: trials.iter().filter(|t| t.reported).count(),
                mean_gain,
                trials,
            });
        }
        Ok(arms)
    }
}
