//! Two deterministic policies on separate time scales. No I/O, RNG or model calls.
use crate::{Action, Brain, Stimulus};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Wiring {
    pub reflex: ReflexModel,
    pub limbic: LimbicModel,
    pub access: crate::AccessModel,
    pub motor: crate::motor::MotorPolicy,
    pub plasticity: crate::repl::Plasticity,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ReflexModel {
    pub withdraw: f64,
    pub brace: f64,
    pub blink: f64,
    pub startle: f64,
    pub orient: f64,
}
impl Default for ReflexModel {
    fn default() -> Self {
        Self {
            withdraw: 0.68,
            brace: 0.8,
            blink: 0.93,
            startle: 0.92,
            orient: 0.8,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReflexKind {
    Withdraw,
    Brace,
    Blink,
    Startle,
    Orient,
    Quiet,
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReflexDecision {
    pub kind: ReflexKind,
    pub intensity: f64,
    pub interrupts: bool,
}
impl ReflexModel {
    pub fn scene(&self, scene: &[Stimulus]) -> Result<ReflexDecision> {
        ensure!((1..=8).contains(&scene.len()), "a scene needs 1–8 inputs");
        for s in scene {
            s.validate()?;
        }
        Ok(scene
            .iter()
            .map(|s| self.decide(s))
            .max_by(|a, b| {
                a.interrupts
                    .cmp(&b.interrupts)
                    .then_with(|| a.intensity.total_cmp(&b.intensity))
            })
            .unwrap())
    }
    /// Fixed priority tree. Call with a validated stimulus. No string operations or heap allocation.
    pub fn decide(&self, s: &Stimulus) -> ReflexDecision {
        use ReflexKind::*;
        let alarm = s.urgency.max(s.threat);
        let sound = s.senses.sound.max(s.senses.touch * 0.96);
        let (kind, intensity) = if s.pain >= self.withdraw {
            (Withdraw, s.pain)
        } else if s.senses.imbalance >= self.brace {
            (Brace, s.senses.imbalance)
        } else if s.senses.sight >= self.blink {
            (Blink, s.senses.sight)
        } else if sound >= self.startle {
            (Startle, sound)
        } else if alarm >= self.orient {
            (Orient, alarm)
        } else {
            (Quiet, 0.)
        };
        // A simultaneous blink must not mask a stronger interrupt.
        ReflexDecision {
            kind,
            intensity,
            interrupts: matches!(kind, Withdraw | Brace | Startle | Orient)
                || sound >= self.startle
                || alarm >= self.orient,
        }
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LimbicModel {
    pub alarm_threshold: f64,
    pub distress_gain: f64,
    pub affiliation_gain: f64,
    pub empathy_gain: f64,
    pub curiosity_gain: f64,
    pub conditioning_rate: f64,
    pub extinction_rate: f64,
    pub reward_rate: f64,
    pub habit_gain: f64,
    pub habit_rate: f64,
    pub adapter_rate: f64,
    pub choice_margin: f64,
    pub bias: BTreeMap<Action, f64>,
}
impl Default for LimbicModel {
    fn default() -> Self {
        Self {
            alarm_threshold: 0.65,
            distress_gain: 1.,
            affiliation_gain: 1.,
            empathy_gain: 1.,
            curiosity_gain: 1.,
            conditioning_rate: 0.55,
            extinction_rate: 0.22,
            reward_rate: 0.32,
            habit_gain: 0.32,
            habit_rate: 0.3,
            adapter_rate: 0.65,
            choice_margin: 0.24,
            bias: BTreeMap::new(),
        }
    }
}
impl Wiring {
    pub fn validate(&self) -> Result<()> {
        self.access.validate()?;
        self.motor.validate()?;
        self.plasticity.validate()?;
        let r = &self.reflex;
        let l = &self.limbic;
        ensure!(
            [
                r.withdraw,
                r.brace,
                r.blink,
                r.startle,
                r.orient,
                l.alarm_threshold
            ]
            .into_iter()
            .all(|x| x > 0. && x <= 1.),
            "thresholds must be in (0,1]"
        );
        ensure!(
            [
                l.conditioning_rate,
                l.extinction_rate,
                l.reward_rate,
                l.habit_rate,
                l.adapter_rate,
                l.habit_gain,
                l.choice_margin
            ]
            .into_iter()
            .all(|x| (0.0..=1.0).contains(&x)),
            "rates must be in [0,1]"
        );
        ensure!(
            [
                l.distress_gain,
                l.affiliation_gain,
                l.curiosity_gain,
                l.empathy_gain
            ]
            .into_iter()
            .all(|x| (0.0..=3.0).contains(&x)),
            "gains must be in [0,3]"
        );
        ensure!(
            !l.bias.contains_key(&Action::Orient)
                && l.bias.values().all(|x| (-1.0..=1.0).contains(x)),
            "bias must be in [-1,1] and cannot target orient"
        );
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Decision {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub links: Option<crate::repl::Trace>,
    pub gate: String,
    pub scores: Vec<(Action, f64)>,
    pub preferred: Action,
    pub allowed: Vec<Action>,
}
impl Decision {
    fn force(action: Action, reason: &str) -> Self {
        Self {
            gate: reason.to_owned(),
            links: None,
            scores: vec![],
            preferred: action,
            allowed: vec![action],
        }
    }
}
impl LimbicModel {
    /// A hard interrupt tier followed by value competition and executive inhibition.
    pub fn decide(&self, brain: &Brain, s: &Stimulus) -> Decision {
        self.rank(brain, s, false)
    }
    pub fn autonomous(&self, brain: &Brain) -> Decision {
        self.rank(brain, &Stimulus::default(), true)
    }
    fn rank(&self, brain: &Brain, s: &Stimulus, internal: bool) -> Decision {
        use Action::*;
        let b = &brain.body;
        let a = &brain.affect;
        let c = &brain.chemistry;
        if b.alarm >= self.alarm_threshold || b.pain >= 0.75 {
            return Decision::force(Orient, "alarm");
        }
        if b.thirst >= 0.94 {
            return Decision::force(Drink, "thirst");
        }
        if b.hunger >= 0.94 {
            return Decision::force(Eat, "hunger");
        }
        if b.sleep_drive > 0.74 || b.energy < 0.08 {
            return Decision::force(Rest, "fatigue");
        }
        let x = &brain.experience;
        let creation_request = s.text.split_whitespace().any(|word| {
            ["create", "compose", "poem", "invent", "draw", "imagine"]
                .iter()
                .any(|key| word.eq_ignore_ascii_case(key))
        });
        let scores = [
            (
                Mourn,
                if x.can_mourn(b.minute) {
                    1.38 * x.yearning + 0.48 * x.grief
                } else {
                    -10.
                },
            ),
            (
                Repair,
                if x.shame > 0.2 {
                    1.2 * x.shame + 0.55 * x.social_pain
                } else {
                    -10.
                },
            ),
            (
                Create,
                if internal {
                    x.creativity * (0.68 + 0.4 * x.agency) + 0.1 * a.interest
                } else if creation_request {
                    1.1
                } else {
                    -10.
                },
            ),
            (
                Propagate,
                if internal && x.can_propagate() {
                    x.legacy * (0.75 + 0.3 * x.belonging)
                } else {
                    -10.
                },
            ),
            (Respond, 0.47 + 0.11 * brain.control),
            (
                Soothe,
                self.distress_gain
                    * (0.98 * a.sadness
                        + 0.87 * a.anger
                        + 0.8 * a.fear
                        + 0.52 * a.disgust
                        + 0.25 * crate::clamp(-x.prediction)),
            ),
            (
                Connect,
                self.affiliation_gain
                    * (0.85 * a.affection
                        + 0.42 * b.loneliness
                        + 0.18 * c.oxytocin
                        + 0.18 * x.concern
                        + if s.expression.is_some() {
                            1.25 * x.resonance.abs()
                        } else {
                            0.
                        }),
            ),
            (
                Explore,
                self.curiosity_gain
                    * (0.69 * a.interest
                        + 0.27 * c.dopamine
                        + 0.21 * a.surprise
                        + 0.27 * crate::clamp(x.prediction)),
            ),
            (
                Reflect,
                0.22 + 0.54 * brain.control * brain.attention.goal_match + 0.2 * s.obstacle,
            ),
            (Drink, 0.76 * b.thirst),
            (Eat, 0.76 * b.hunger),
            (Rest, 0.8 * b.sleep_drive),
        ];
        let needs = crate::Embodiment::needs(brain);
        let links = brain.circuit.evaluate(brain, internal);
        let biases = links.as_ref().map(crate::repl::Trace::biases);
        let mut ranked = scores.map(|(k, v)| {
            (
                k,
                v + if internal {
                    match k {
                        Respond => -10.,
                        Explore => {
                            0.34 / (1. + 0.015 * brain.agency.cycles as f64)
                                + self.curiosity_gain * brain.science.curiosity()
                        }
                        Reflect
                            if brain.to_review().is_some()
                                || brain.notebook.has_goal()
                                || brain.inquiry().is_some()
                                || brain.story.discrepancy().is_some() =>
                        {
                            0.91 + 0.22
                                * self.curiosity_gain
                                * brain.notebook.active_gap().map_or(0., |g| g.priority())
                        }
                        Reflect if let Some(g) = brain.notebook.library_gap() => {
                            self.curiosity_gain * (0.84 + 0.24 * g.priority())
                        }
                        Reflect if let Some(g) = brain.notebook.question_to_ask() => {
                            0.98 * self.curiosity_gain * g.priority()
                        }
                        Reflect if !brain.goal.is_empty() => 0.28,
                        Connect if brain.last_action == Some(Connect) => -0.55,
                        Connect => 0.22 * b.loneliness,
                        Rest => 0.32 * (1. - b.energy),
                        _ => 0.,
                    }
                } else {
                    0.
                } + brain.workspace.bias(brain, k)
                    + if brain.wiring.access.forward_model {
                        0.24 * brain.embodiment.value(k, needs)
                    } else {
                        0.
                    }
                    + self.habit_gain * brain.learning.habits.get(&k).copied().unwrap_or_default()
                    + self.bias.get(&k).copied().unwrap_or_default()
                    + biases.map_or(0., |b| b[k as usize]),
            )
        });
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let best = ranked[0];
        let allowed = ranked
            .iter()
            .filter(|(k, v)| {
                *k == best.0
                    || (*v >= best.1 - self.choice_margin * brain.control
                        && !matches!(k, Eat | Drink | Rest))
            })
            .map(|p| p.0)
            .collect();
        Decision {
            gate: "competition".into(),
            links,
            scores: ranked.to_vec(),
            preferred: best.0,
            allowed,
        }
    }
}
