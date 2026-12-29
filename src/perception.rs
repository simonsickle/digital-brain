//! Competition between symbolic sensory magnitudes and internal needs.
//! Input is already transduced. No microphone, camera or real actuators.
use crate::{Action, Brain, Stage, Stimulus, approach, clamp, terms};
use serde::{Deserialize, Serialize};

#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Senses {
    pub sight: f64,
    pub sound: f64,
    pub touch: f64,
    pub smell: f64,
    pub taste: f64,
    pub imbalance: f64,
    pub exertion: f64,
}
impl Senses {
    fn values(self) -> [f64; 7] {
        [
            self.sight,
            self.sound,
            self.touch,
            self.smell,
            self.taste,
            self.imbalance,
            self.exertion,
        ]
    }
    pub fn valid(self) -> bool {
        self.values().iter().all(|v| (0.0..=1.0).contains(v))
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Attention {
    pub adaptation: [f64; 7],
    pub focus: String,
    pub salience: f64,
    pub startle: f64,
    pub goal_match: f64,
    pub spontaneous_actions: u64,
    pub last_spontaneous: Option<Action>,
    pub reflection: String,
    pub reflections: u64,
}
impl Brain {
    pub(crate) fn transduce(&mut self, s: &mut Stimulus) {
        let senses = s.senses;
        let mut impressions = Vec::new();
        for (label, strength) in [
            "sight",
            "sound",
            "touch",
            "smell",
            "taste",
            "imbalance",
            "exertion",
        ]
        .into_iter()
        .zip(senses.values())
        {
            if strength > 0. {
                impressions.push(format!("{label} {:.0}%", 100. * strength));
            }
        }
        if !impressions.is_empty() {
            self.experience.last_sensation = impressions.join(", ");
        }
        let intensity = senses.smell.max(senses.taste).max(senses.touch);
        s.disgust = s.disgust.max(intensity * clamp(-s.pleasantness));
        s.reward = (s.reward + 0.44 * intensity * s.pleasantness).clamp(-1., 1.);
        let a = &mut self.attention;
        let mut winner = ("language", 0.16);
        let names = [
            "sight", "sound", "touch", "smell", "taste", "balance", "exertion",
        ];
        let mut surprise = 0.0_f64;
        for (i, x) in s.senses.values().into_iter().enumerate() {
            let contrast = x * (1. - 0.82 * a.adaptation[i]);
            a.adaptation[i] += 0.42 * (x - a.adaptation[i]);
            if contrast > winner.1 {
                winner = (names[i], contrast);
            }
            surprise = surprise.max(contrast);
        }
        a.startle = (s.senses.sound.max(s.senses.imbalance) * surprise).max(s.pain);
        s.urgency = s.urgency.max(a.startle);
        s.novelty = s.novelty.max(surprise);
        s.threat = s.threat.max(s.senses.imbalance * 0.82);
        a.goal_match = f64::from(!terms(&self.goal).is_disjoint(&terms(&s.text)));
        for (name, w) in [
            ("goal", a.goal_match * self.control),
            ("pain", s.pain),
            ("alarm", s.urgency.max(s.threat)),
            ("social", s.social.abs()),
            ("other", s.expression.map_or(0., |v| v.valence().abs())),
            ("reward", s.reward.abs()),
            ("loss", s.loss),
            ("thirst", self.body.thirst.powi(4)),
            ("hunger", self.body.hunger.powi(4)),
        ] {
            if w > winner.1 {
                winner = (name, w);
            }
        }
        if s.cue.is_empty() && surprise > 0.1 {
            let values = senses.values();
            let i = (0..7)
                .max_by(|&i, &j| values[i].total_cmp(&values[j]))
                .unwrap();
            s.cue = format!("sense/{}/{}", names[i], (values[i] * 4.).floor() as u8);
        }
        a.focus = winner.0.to_owned();
        a.salience = winner.1;
        if self.body.stage == Stage::Awake {
            self.body.energy = clamp(self.body.energy - 0.045 * s.senses.exertion);
            self.body.thirst = clamp(self.body.thirst + 0.04 * s.senses.exertion);
            self.chemistry.adrenaline = clamp(self.chemistry.adrenaline + 0.2 * s.senses.exertion);
        }
    }
    pub(crate) fn background(&mut self) {
        for x in &mut self.attention.adaptation {
            approach(x, 0., 12.);
        }
        approach(&mut self.attention.salience, 0., 8.);
        approach(&mut self.attention.startle, 0., 3.);
        if self.body.stage != Stage::Awake
            || !self.body.minute.is_multiple_of(15)
            || self.body.alarm > 0.35
        {
            return;
        }
        // The virtual environment supplies food and water. Never invoke an LLM in the background.
        // Anticipate overnight needs before entering the long sleep gate.
        let reserve = if self.body.sleep_drive > 0.67 {
            0.16
        } else {
            0.
        };
        let act = if self.body.thirst >= 0.77 - reserve {
            Action::Drink
        } else if self.body.hunger >= 0.8 - reserve {
            Action::Eat
        } else if self.affect.fear.max(self.affect.anger) > 0.55 {
            Action::Soothe
        } else if self.body.energy < 0.14 {
            Action::Rest
        } else if !self.goal.is_empty() && self.body.minute.is_multiple_of(60) && self.control > 0.3
        {
            let memory =
                self.memory
                    .recall_for(self.body.minute, &self.goal, self.affect.mood, 1, None);
            self.attention.reflection =
                memory.first().cloned().unwrap_or_else(|| self.goal.clone());
            self.attention.reflections += 1;
            self.affect.interest = clamp(self.affect.interest + 0.09);
            Action::Reflect
        } else {
            return;
        };
        self.act(act);
        self.attention.last_spontaneous = Some(act);
        self.attention.spontaneous_actions += 1;
    }
}
