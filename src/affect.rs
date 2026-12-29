use crate::{Brain, approach, clamp, memory::terms};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Stimulus {
    pub text: String,
    /// Fraction of sensory evidence obscured before semantic access.
    pub mask: f64,
    pub channel: Option<crate::Channel>,
    pub senses: crate::Senses,
    pub threat: f64,
    pub embarrassment: f64,
    pub pleasantness: f64,
    pub reward: f64,
    pub social: f64,
    pub loss: f64,
    pub obstacle: f64,
    pub novelty: f64,
    pub disgust: f64,
    pub pain: f64,
    pub urgency: f64,
    pub cue: String,
    pub speaker: String,
    /// A perceived experience of someone else, separate from direct feedback.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expression: Option<crate::Expression>,
    /// Set only by the English parser. Explicit JSON measurements never
    /// opt into learned tone estimation, even if their text sounds emotional.
    #[serde(skip)]
    pub infer_expression: bool,
    /// Present only for a deliberately supplied local image. The
    /// file name, raw stream and metadata never enter a stimulus.
    #[serde(skip)]
    pub frame: Option<crate::vision::Frame>,
}
impl Stimulus {
    pub fn parse(text: &str) -> Self {
        // Literal strings and presented choices are data for a task.
        // A direct Sense event can still interrupt it with real measurements.
        if crate::choice::recognized(text) || crate::operations::literal_task(text) {
            return Self {
                text: text.to_owned(),
                novelty: 0.67,
                ..Self::default()
            };
        }
        let w = terms(text);
        let any = |s: &str| s.split_whitespace().any(|k| w.contains(k));
        let mut s = Self {
            text: text.into(),
            ..Default::default()
        };
        if any("danger fire terrified scared threat afraid emergency panic")
            && !any("safe resolved pretend")
        {
            s.threat = 0.84;
        }
        if any("emergency fire") {
            s.urgency = 0.95;
        }
        if any("won great success happy excited wonderful proud") {
            s.reward = 0.82;
        }
        if any("thanks thank hug love friend kind grateful safe") {
            s.social = 0.8;
        }
        if any("hate insult betrayed cruel") {
            s.social = -0.8;
        }
        if any("sad lonely miss") {
            s.reward = -0.72;
        }
        if any("unfair stuck angry blocked frustrated") {
            s.obstacle = 0.82;
        }
        if any("gross disgusting rotten") {
            s.disgust = 0.88;
        }
        if any("surprise new discover curious why") || text.contains('?') {
            s.novelty = 0.67;
        }
        crate::social::interpret(&mut s);
        s.infer_expression = true;
        s
    }
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.expression
                .is_none_or(|e| (0.0..=1.).contains(&e.intensity))
                && self.senses.valid()
                && !self.text.trim().is_empty()
                && self.text.chars().count() <= 1200,
            "expected normalized senses and 1–1200 characters"
        );
        anyhow::ensure!(
            self.cue.len() <= 64 && self.speaker.len() <= 64,
            "cue or speaker too long"
        );
        anyhow::ensure!(
            [
                self.mask,
                self.threat,
                self.embarrassment,
                self.loss,
                self.obstacle,
                self.novelty,
                self.disgust,
                self.pain,
                self.urgency
            ]
            .into_iter()
            .all(|v| (0.0..=1.0).contains(&v))
                && [self.reward, self.social, self.pleasantness]
                    .into_iter()
                    .all(|v| (-1.0..=1.0).contains(&v)),
            "invalid stimulus intensity"
        );
        Ok(())
    }
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Affect {
    pub joy: f64,
    pub fear: f64,
    pub anger: f64,
    pub sadness: f64,
    pub disgust: f64,
    pub surprise: f64,
    pub affection: f64,
    pub interest: f64,
    pub mood: f64,
}
impl Affect {
    pub fn decay(&mut self, serotonin: f64) {
        for (v, tau) in [
            (&mut self.joy, 55.),
            (&mut self.fear, 32.),
            (&mut self.anger, 48.),
            (&mut self.sadness, 145.),
            (&mut self.disgust, 30.),
            (&mut self.surprise, 6.),
            (&mut self.affection, 130.),
            (&mut self.interest, 40.),
            (&mut self.mood, 310.),
        ] {
            approach(v, 0., tau / (0.75 + 0.5 * serotonin));
        }
    }
    pub fn dominant(&self) -> &'static str {
        let (name, value) = [
            ("joy", self.joy),
            ("fear", self.fear),
            ("anger", self.anger),
            ("sadness", self.sadness),
            ("disgust", self.disgust),
            ("surprise", self.surprise),
            ("affection", self.affection),
            ("curiosity", self.interest),
        ]
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
        if value < 0.18 { "calm" } else { name }
    }
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Prediction {
    /// Learned danger. Safe outcomes hide it and never erase it.
    pub danger: f64,
    pub expected_reward: f64,
    pub exposures: u64,
    /// What safe outcomes have taught since, and when the last one came.
    #[serde(default)]
    pub safety: f64,
    #[serde(default)]
    pub safe_minute: u64,
    /// Running average of how dangerous the outcomes were. Safety may hide
    /// the danger down to here. Older files kept only this value, as `danger`.
    #[serde(default)]
    pub usual: Option<f64>,
}
impl Prediction {
    /// Learned safety is recalled less well as days pass. Fear partly returns.
    fn safety_recall(&self, now: u64) -> f64 {
        let days = now.saturating_sub(self.safe_minute) as f64 / 1440.;
        (1. + days).sqrt().recip()
    }
    /// The danger this cue makes the brain expect now.
    pub fn expected_danger(&self, now: u64) -> f64 {
        clamp(self.danger - self.safety * self.safety_recall(now))
    }
    fn learn_danger(&mut self, threat: f64, now: u64, l: &crate::LimbicModel) {
        let expected = self.expected_danger(now);
        let usual = self.usual.unwrap_or(self.danger);
        let rate = if threat > usual {
            l.conditioning_rate
        } else {
            l.extinction_rate
        };
        let usual = usual + rate * (threat - usual);
        self.usual = Some(usual);
        if threat > expected {
            self.danger += l.conditioning_rate * (threat - self.danger).max(0.);
        } else {
            self.safety += l.extinction_rate * (expected - threat);
            self.safe_minute = now;
        }
        // Expect at least what just happened, as far as it was ever learned,
        // and never less than outcomes warrant on average. One bad outcome can
        // undo all the safety at once. A good one restores it down to there.
        let hidden = (self.danger - threat.max(usual)).max(0.);
        self.safety = clamp(self.safety.min(hidden / self.safety_recall(now)));
    }
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Learning {
    #[serde(default)]
    pub associations: BTreeMap<String, crate::Association>,
    #[serde(default)]
    pub active_features: Vec<String>,
    pub cues: BTreeMap<String, Prediction>,
    pub trust: BTreeMap<String, f64>,
    pub reward_error: f64,
    pub predicted_danger: f64,
    pub motor_error: f64,
    pub motor_estimate: f64,
    pub habits: BTreeMap<crate::Action, f64>,
}
impl Learning {
    pub fn validate(&self, now: u64) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.cues.values().all(|p| {
                (0.0..=1.0).contains(&p.danger)
                    && (0.0..=1.0).contains(&p.safety)
                    && p.safe_minute <= now
                    && p.usual.is_none_or(|x| (0.0..=1.0).contains(&x))
            }),
            "invalid cue history"
        );
        Ok(())
    }
}
fn rise(x: &mut f64, input: f64) {
    *x += clamp(input) * (1. - *x);
}
/// A full table gives up the entry that predicts least, so a new cue or person
/// can still be learned and a strong expectation is not lost to a neutral one.
fn make_room<T>(
    table: &mut BTreeMap<String, T>,
    key: &str,
    limit: usize,
    weight: impl Fn(&T) -> f64,
) {
    if table.len() < limit || table.contains_key(key) {
        return;
    }
    let least = table
        .iter()
        .min_by(|a, b| weight(a.1).total_cmp(&weight(b.1)))
        .map(|(k, _)| k.clone());
    if let Some(k) = least {
        table.remove(&k);
    }
}
impl Brain {
    pub(crate) fn appraise(&mut self, s: &Stimulus) -> f64 {
        let a = &mut self.affect;
        let b = &mut self.body;
        let c = &mut self.chemistry;
        let l = &mut self.learning;
        let mut novel = s.novelty;
        l.predicted_danger = 0.;
        l.reward_error = s.reward;
        if !s.cue.is_empty() {
            let weight = |p: &Prediction| p.danger + p.expected_reward.abs();
            make_room(&mut l.cues, &s.cue, 128, weight);
            let p = l.cues.entry(s.cue.clone()).or_default();
            l.predicted_danger = p.expected_danger(b.minute);
            l.reward_error -= p.expected_reward;
            novel = novel.max(0.55 / (1. + p.exposures as f64));
            p.expected_reward += self.wiring.limbic.reward_rate * l.reward_error;
            p.learn_danger(s.threat, b.minute, &self.wiring.limbic);
            p.exposures += 1;
        }
        let mut trust = 0.;
        if (s.expression.is_none() || s.social != 0.) && !s.speaker.is_empty() {
            make_room(&mut l.trust, &s.speaker, 64, |t| t.abs());
            let t = l.trust.entry(s.speaker.clone()).or_default();
            *t += 0.22 * (s.social - *t);
            trust = *t;
        }
        let safety = clamp(s.social + 0.28 * trust);
        let threat = s.threat.max(0.76 * l.predicted_danger).max(s.pain * 0.7);
        b.alarm = b.alarm.max(threat).max(s.urgency);
        b.pain = b.pain.max(s.pain);
        rise(&mut a.fear, threat * (1. - 0.24 * c.oxytocin));
        a.fear *= 1. - 0.5 * safety;
        rise(&mut a.anger, 0.8 * s.obstacle + 0.56 * clamp(-s.social));
        rise(&mut a.joy, 0.65 * clamp(s.reward) + 0.33 * safety);
        rise(
            &mut a.sadness,
            0.9 * s.loss + 0.5 * clamp(-s.reward) + 0.2 * clamp(-s.social),
        );
        rise(&mut a.disgust, s.disgust);
        rise(&mut a.affection, 0.82 * safety);
        rise(&mut a.interest, novel * (1. - 0.6 * threat));
        rise(&mut a.surprise, 0.65 * novel + 0.27 * l.reward_error.abs());
        let value =
            (s.reward + 0.58 * s.social - threat - s.loss - 0.6 * s.obstacle - s.disgust - s.pain)
                .clamp(-1., 1.);
        a.mood = (0.78 * a.mood + 0.22 * value).clamp(-1., 1.);
        rise(&mut c.adrenaline, b.alarm);
        rise(&mut c.norepinephrine, 0.75 * b.alarm + 0.3 * novel);
        rise(&mut c.oxytocin, 0.5 * safety);
        rise(&mut c.endorphins, 0.3 * safety + 0.25 * s.pain);
        c.dopamine = clamp(0.4 + 0.44 * l.reward_error + 0.1 * novel);
        b.loneliness *= 1. - 0.74 * safety;
        self.refresh();
        clamp(
            0.14 + 0.4 * value.abs()
                + 0.23 * novel
                + 0.31 * threat
                + 0.17 * self.learning.reward_error.abs()
                + 0.15 * s.urgency,
        )
    }
}
