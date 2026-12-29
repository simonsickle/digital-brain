//! Global access is a functional hypothesis, not a test of phenomenal experience.
//! Contents compete before broadcast. The readout is a separate, immutable consumer.
use crate::{Action, Brain, Embodiment, NEEDS, Stage, Stimulus, clamp, clip, terms};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AccessModel {
    pub threshold: f64,
    pub capacity: usize,
    pub recurrence: bool,
    pub broadcast: bool,
    pub schema: bool,
    pub attention_gain: f64,
    pub forward_model: bool,
    pub source_monitor: bool,
    pub source_learning: bool,
    pub intention_cue: bool,
    pub report: bool,
}
impl Default for AccessModel {
    fn default() -> Self {
        Self {
            threshold: 0.52,
            capacity: 2,
            recurrence: true,
            broadcast: true,
            schema: true,
            attention_gain: 0.055,
            forward_model: true,
            source_monitor: true,
            source_learning: true,
            intention_cue: true,
            report: true,
        }
    }
}
impl AccessModel {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (0.0..=0.34).contains(&self.attention_gain),
            "attention gain must be 0–0.34"
        );
        ensure!(
            (0.05..=1.).contains(&self.threshold),
            "access threshold must be in [0.05,1]"
        );
        ensure!(
            (1..=3).contains(&self.capacity),
            "access capacity must be in 1..=3"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "lowercase")]
#[repr(usize)]
pub enum Channel {
    Language,
    Sight,
    Sound,
    Touch,
    Smell,
    Taste,
    Balance,
    Exertion,
}
impl Channel {
    const ALL: [Self; 8] = [
        Self::Language,
        Self::Sight,
        Self::Sound,
        Self::Touch,
        Self::Smell,
        Self::Taste,
        Self::Balance,
        Self::Exertion,
    ];
    fn detect(s: &Stimulus) -> (Self, f64) {
        let x = s.senses;
        let strength = [
            0.0,
            x.sight,
            x.sound,
            x.touch,
            x.smell,
            x.taste,
            x.imbalance,
            x.exertion,
        ];
        let channel = s.channel.unwrap_or_else(|| {
            let mut best = Self::Language;
            for c in Self::ALL {
                if strength[c as usize] > strength[best as usize] {
                    best = c;
                }
            }
            best
        });
        (channel, strength[channel as usize])
    }
}
#[derive(Debug, Copy, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    External,
    Recall,
    Body,
    Feeling,
    Goal,
    Intention,
    Imagination,
    Conflict,
    Replay,
}
impl Origin {
    fn verb(self) -> &'static str {
        match self {
            Self::External => "I registered",
            Self::Recall => "I recalled",
            Self::Body => "I noticed in my body",
            Self::Feeling => "I felt",
            Self::Goal => "I was trying to attend to",
            Self::Intention => "I had intended",
            Self::Imagination => "I imagined",
            Self::Conflict => "I was unsure about",
            Self::Replay => "I replayed in sleep",
        }
    }
}
/// Diagnostics deliberately contain no content from a losing candidate.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Competition {
    pub origin: Origin,
    pub channel: Option<Channel>,
    pub activation: Vec<f64>,
    pub selected: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Broadcast {
    pub origin: Origin,
    pub channel: Option<Channel>,
    pub content: String,
    pub strength: f64,
    pub clarity: f64,
    pub minute: u64,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Schema {
    pub target: Option<Channel>,
    pub expected: Option<Channel>,
    pub actual: Option<Channel>,
    pub attraction: [f64; 8],
    pub observations: [u64; 8],
    pub correction: f64,
    #[serde(default)]
    pub gain: f64,
    pub error: f64,
    pub trials: u64,
    pub errors: u64,
}
impl Schema {
    fn priority(&self, channel: Channel) -> f64 {
        match self.target {
            None => 0.,
            Some(c) if channel == c => self.gain,
            Some(_) => -0.35 * self.gain,
        }
    }
    fn anticipate(&mut self, channels: &[(Channel, f64)], cfg: &AccessModel) {
        self.expected = None;
        let last_gain = self.gain;
        self.gain = if self.target.is_some() {
            cfg.attention_gain
        } else {
            0.
        };
        if !cfg.schema {
            return;
        }
        // Predict from past channel attractions before applying any correction for this scene.
        let mut best = 0.;
        for &(c, _) in channels {
            let i = c as usize;
            if self.observations[i] == 0 {
                continue;
            }
            let prior_bias = match self.target {
                Some(t) if t == c => last_gain,
                Some(_) => -0.35 * last_gain,
                None => 0.,
            };
            let score = self.attraction[i] * (1. + prior_bias);
            if score > best {
                best = score;
                self.expected = Some(c);
            }
        }
        let Some(t) = self.target else {
            return;
        };
        if channels.len() < 2 || self.observations[t as usize] == 0 {
            return;
        }
        // Only presemantic magnitudes are visible to the controller. Combine
        // short-term channel expectations with evidence for the present trial.
        let mut target = 0.0_f64;
        let mut rival = 0.0_f64;
        for &(c, x) in channels {
            let i = c as usize;
            let prior = self.attraction[i];
            let precision = if self.observations[i] == 0 {
                1.
            } else {
                (0.68 + (x - prior).abs()).min(0.94)
            };
            let estimate = prior + precision * (x - prior);
            if c == t {
                target = target.max(estimate);
            } else {
                rival = rival.max(estimate);
            }
        }
        if target > 0. && rival > 0. {
            // Approximate expected value of control. The logistic term
            // estimates the chance of beating the strongest rival. Avoid
            // paying for effort when it cannot plausibly affect selection.
            let uncertainty = 0.014 + 0.022 * self.error + 0.009 * self.correction;
            let utility = |g: f64| {
                let margin = target * (1. + g) - rival * (1. - 0.35 * g);
                let p = 1. / (1. + (-margin / uncertainty).exp());
                p - g * g
            };
            let mut best = utility(self.gain);
            for step in 1..=34 {
                let g = step as f64 / 100.;
                if g < cfg.attention_gain {
                    continue;
                }
                let candidate = utility(g);
                if candidate > best {
                    best = candidate;
                    self.gain = g;
                }
            }
        }
    }
    fn observe(&mut self, channels: &[(Channel, f64)], winner: Option<Channel>, enabled: bool) {
        self.actual = winner;
        if !enabled {
            return;
        }
        if let Some(predicted) = self.expected {
            self.trials += 1;
            self.errors += u64::from(Some(predicted) != winner);
        }
        let mut surprise = 0.0_f64;
        for &(c, x) in channels {
            let i = c as usize;
            let residual = x - self.attraction[i];
            surprise = surprise.max(residual.abs());
            self.attraction[i] += if self.observations[i] == 0 {
                residual
            } else {
                0.30 * residual
            };
            self.observations[i] += 1;
        }
        self.error = surprise;
        if let Some(goal) = self.target
            && channels.iter().any(|(c, _)| *c == goal)
        {
            let miss = f64::from(Some(goal) != winner);
            // Negative feedback, deployed on future events only. Do not train on verbal reports.
            self.correction = clamp(0.87 * self.correction + 0.38 * miss + 0.08 * surprise);
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Workspace {
    pub schema: Schema,
    pub competition: Vec<Competition>,
    pub contents: Vec<Broadcast>,
    pub history: Vec<Broadcast>,
    pub events: u64,
    pub misses: u64,
    pub last_intention: Option<Broadcast>,
    pub last_masked: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub stage: Stage,
    pub focus: Vec<Broadcast>,
    pub description: String,
    pub uncertainty: Vec<String>,
}
struct Candidate {
    origin: Origin,
    channel: Option<Channel>,
    content: String,
    evidence: f64,
    clarity: f64,
}
impl Candidate {
    fn inner(origin: Origin, content: String, evidence: f64) -> Self {
        Self {
            origin,
            channel: None,
            content,
            evidence: clamp(evidence),
            clarity: 1.,
        }
    }
}
impl Workspace {
    fn begin(&mut self) {
        self.contents.clear();
        self.competition.clear();
        self.last_masked = false;
        self.events += 1;
    }
    pub fn has(&self, origin: Origin) -> bool {
        self.contents.iter().any(|c| c.origin == origin)
    }
    pub(crate) fn bias(&self, b: &Brain, action: Action) -> f64 {
        if !b.wiring.access.broadcast {
            return 0.;
        }
        let mut total = if action == Action::Reflect && b.source_uncertainty() > 0.65 {
            0.21 * b.source_uncertainty()
        } else {
            0.
        };
        for item in &self.contents {
            if item.minute != b.body.minute {
                continue;
            }
            total += item.strength
                * match (item.origin, action) {
                    (Origin::Conflict, Action::Reflect) => 0.29,
                    (Origin::Goal | Origin::Recall, Action::Reflect) => 0.12,
                    (Origin::Imagination | Origin::Replay, Action::Create) => 0.15,
                    (Origin::Body, Action::Drink) => 0.17 * b.body.thirst,
                    (Origin::Body, Action::Eat) => 0.17 * b.body.hunger,
                    (Origin::Body, Action::Rest) => 0.13 * (1. - b.body.energy),
                    (Origin::Body | Origin::Feeling, Action::Soothe) => {
                        0.12 * clamp(-b.experience.valence)
                    }
                    (Origin::Feeling, Action::Mourn) => 0.07 * b.experience.yearning,
                    (Origin::Feeling, Action::Connect) => 0.09 * b.affect.affection,
                    (Origin::External, Action::Respond) => 0.025,
                    _ => 0.,
                };
        }
        total
    }
    /// Inputs are simultaneous within each pool. Recurrent updates are synchronous.
    /// One external item may win. Internal specialists compete for the remaining slots.
    fn compete(
        &mut self,
        pool: &[Candidate],
        limit: usize,
        config: &AccessModel,
        minute: u64,
    ) -> Option<usize> {
        let mut activation: Vec<f64> = pool.iter().map(|c| clamp(c.evidence)).collect();
        let base = self.competition.len();
        for (candidate, &value) in pool.iter().zip(&activation) {
            self.competition.push(Competition {
                origin: candidate.origin,
                channel: candidate.channel,
                activation: vec![value],
                selected: false,
            });
        }
        if config.recurrence {
            for _ in 0..3 {
                let previous = activation.clone();
                for (i, v) in activation.iter_mut().enumerate() {
                    let competitor = previous
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| *j != i)
                        .map(|(_, x)| *x)
                        .fold(0., f64::max);
                    let x = pool[i].evidence;
                    *v = clamp(x + (1. - x) * 0.68 * previous[i] - 0.105 * competitor);
                    self.competition[base + i].activation.push(*v);
                }
            }
        }
        let mut order = (0..pool.len()).collect::<Vec<_>>();
        order.sort_by(|i, j| activation[*j].total_cmp(&activation[*i]));
        let mut first = None;
        for &i in order.iter().take(limit) {
            if !config.broadcast
                || activation[i] < config.threshold
                || self.contents.len() >= config.capacity
            {
                break;
            }
            let c = &pool[i];
            let item = Broadcast {
                origin: c.origin,
                channel: c.channel,
                content: clip(&c.content, 160),
                strength: activation[i],
                clarity: c.clarity,
                minute,
            };
            self.contents.push(item.clone());
            self.history.push(item);
            self.competition[base + i].selected = true;
            first.get_or_insert(i);
        }
        if self.history.len() > 24 {
            self.history.drain(..self.history.len() - 24);
        }
        first
    }
}

impl Brain {
    pub fn attend(&mut self, target: Option<Channel>) {
        if self.workspace.schema.target != target {
            self.workspace.schema.target = target;
            self.workspace.schema.correction = 0.;
            self.workspace.schema.gain = if target.is_some() {
                self.wiring.access.attention_gain
            } else {
                0.
            };
        }
    }
    pub(crate) fn admit(&mut self, scene: &[Stimulus]) -> Option<usize> {
        let w = &mut self.workspace;
        let cfg = &self.wiring.access;
        w.begin();
        let mut measurements = vec![];
        let mut pool = vec![];
        for s in scene {
            let (channel, magnitude) = Channel::detect(s);
            let alarm = s.urgency.max(s.pain).max(s.threat);
            let clarity = 1. - s.mask;
            let drive = clamp(
                0.64 + 0.20 * magnitude + 0.09 * alarm + 0.04 * s.novelty + 0.06 * self.control
                    - 0.08 * self.body.sleep_drive,
            );
            let x = drive * clarity;
            measurements.push((channel, x));
            let evidence = x;
            pool.push(Candidate {
                origin: Origin::External,
                channel: Some(channel),
                content: clip(&s.text, 160),
                evidence,
                clarity,
            });
        }
        w.schema.anticipate(&measurements, cfg);
        for (c, &(channel, x)) in pool.iter_mut().zip(&measurements) {
            c.evidence = clamp(x * (1. + w.schema.priority(channel)));
        }
        let best = w.compete(&pool, 1, cfg, self.body.minute);
        let chosen = best.map(|i| measurements[i].0);
        w.schema.observe(&measurements, chosen, cfg.schema);
        if best.is_none() {
            w.misses += 1;
            w.last_masked = true;
        }
        best
    }
    /// A second competition is conditional on a sensory winner. Only that winner
    /// can be used as a retrieval cue. Spontaneous events have no sensory candidate.
    pub(crate) fn integrate(&mut self, s: Option<&Stimulus>, imagery: Option<(&str, f64)>) {
        if s.is_none() {
            self.workspace.begin();
        }
        let mut pool = vec![];
        let clock = self.body.minute;
        let cfg = &self.wiring.access;
        let query = s.map(|v| v.text.as_str()).unwrap_or(&self.goal);
        let who = s.map(|v| v.speaker.as_str());
        let remembered = self
            .memory
            .recall_for(clock, query, self.affect.mood, 1, who);
        if let Some(m) = remembered.first() {
            let common = terms(query).intersection(&terms(m)).count();
            // A question about something remembered asks for it as plainly as
            // the words below do. Two shared words outbid any need of the body
            // that is no worse than expected.
            let requested = crate::memory::personal::field(query).is_some()
                || (common > 1 && s.is_some() && query.trim_end().ends_with('?'))
                || query
                    .to_lowercase()
                    .split(|c: char| !c.is_alphanumeric())
                    .any(|w| {
                        matches!(
                            w,
                            "remember"
                                | "recall"
                                | "recollect"
                                | "earlier"
                                | "previously"
                                | "yesterday"
                                | "my"
                        )
                    });
            pool.push(Candidate::inner(
                Origin::Recall,
                m.clone(),
                0.44 + 0.07 * (common as f64).min(4.) + 0.25 * f64::from(requested),
            ));
        }
        if !self.goal.is_empty() {
            let relevance = if s.is_some() {
                self.attention.goal_match
            } else {
                0.75
            };
            pool.push(Candidate::inner(
                Origin::Goal,
                self.goal.clone(),
                0.23 + 0.44 * relevance,
            ));
        }
        if let Some(m) = self.motor.recent(clock) {
            pool.push(Candidate::inner(
                Origin::Body,
                crate::clip(&m.description(), 160),
                0.22 + 0.58 * m.surprise(),
            ));
        }
        let before = Embodiment::needs(self);
        let (i, &need) = before
            .iter()
            .enumerate()
            .max_by(|(_, x), (_, y)| x.total_cmp(y))
            .unwrap();
        let discrepancy = if cfg.forward_model {
            self.embodiment
                .last
                .as_ref()
                .filter(|p| clock.saturating_sub(p.minute) < 6)
                .map_or(0., |p| p.maximum)
        } else {
            0.
        };
        let pain = self.body.pain.max(self.experience.social_pain);
        let name = if pain > need { "discomfort" } else { NEEDS[i] };
        pool.push(Candidate::inner(
            Origin::Body,
            format!("{name} {:.0}%", 100. * need.max(pain)),
            0.10 + 0.70 * need.max(pain) + 0.34 * discrepancy,
        ));
        let x = &self.experience;
        let intensity = x
            .valence
            .abs()
            .max(x.shame)
            .max(x.yearning)
            .max(x.activation * 0.65);
        pool.push(Candidate::inner(
            Origin::Feeling,
            x.tone().to_owned(),
            0.13 + 0.60 * intensity,
        ));
        if self.needs_check() {
            pool.push(Candidate::inner(
                Origin::Conflict,
                "the previous answer".into(),
                0.58 + 0.18 * self.monitor.recent_error,
            ));
        }
        if let Some(last) = self.workspace.last_intention.as_ref() {
            let age = clock.saturating_sub(last.minute);
            if age < 8 {
                pool.push(Candidate::inner(
                    Origin::Intention,
                    last.content.clone(),
                    0.37 - 0.025 * age as f64,
                ));
            }
        }
        if let Some((text, vividness)) = imagery {
            let mut image =
                Candidate::inner(Origin::Imagination, text.to_string(), 0.83 * vividness);
            image.clarity = vividness;
            pool.push(image);
        } else if let Some(last) = self
            .workspace
            .history
            .iter()
            .rev()
            .find(|v| v.origin == Origin::Imagination)
            && clock.saturating_sub(last.minute) < 5
            && s.is_none()
        {
            let mut c = Candidate::inner(
                Origin::Imagination,
                last.content.clone(),
                last.clarity * 0.5,
            );
            c.clarity = last.clarity * 0.65;
            pool.push(c);
        }
        // Weak history-dependent persistence. A recently selected goal or memory
        // is easier to re-access than a competing item of the same current strength.
        if cfg.recurrence {
            for c in &mut pool {
                if self.workspace.history.iter().rev().take(4).any(|past| {
                    past.origin == c.origin
                        && past.content == c.content
                        && clock.saturating_sub(past.minute) < 6
                }) {
                    c.evidence = clamp(c.evidence + 0.055);
                }
            }
        }
        self.workspace.compete(&pool, cfg.capacity, cfg, clock);
        if self.workspace.has(Origin::Body) {
            self.experience.activation = clamp(self.experience.activation + 0.07 * discrepancy);
        }
        if self.workspace.has(Origin::Recall) {
            self.affect.interest = clamp(self.affect.interest + 0.06);
        }
    }
    pub(crate) fn remember_intention(&mut self, action: Action) {
        self.workspace.last_intention = Some(Broadcast {
            origin: Origin::Intention,
            channel: None,
            content: format!("to {}", format!("{action:?}").to_lowercase()),
            strength: 1.,
            clarity: 1.,
            minute: self.body.minute,
        });
    }
    pub(crate) fn shift_access(&mut self) {
        let w = &mut self.workspace;
        w.begin();
        w.schema.actual = None;
        w.schema.expected = None;
        w.last_intention = None;
        if self.body.stage == Stage::Rem && !self.memory.last_replay.is_empty() {
            let pool = self
                .memory
                .last_replay
                .iter()
                .enumerate()
                .map(|(i, m)| Candidate::inner(Origin::Replay, m.clone(), 0.64 - 0.07 * i as f64))
                .collect::<Vec<_>>();
            w.compete(&pool, 1, &self.wiring.access, self.body.minute);
        }
    }
    pub fn introspect(&self) -> Report {
        let mut uncertainty = vec![];
        let stage = self.body.stage;
        let mut focus = vec![];
        let mut sentences = vec![];
        if !self.wiring.access.report {
            sentences.push("Report disabled.".into());
        } else if stage == Stage::Nrem {
            sentences.push("No accessible episode during this sleep phase.".into());
        } else {
            for item in &self.workspace.contents {
                if self.body.minute.saturating_sub(item.minute) > 20 {
                    continue;
                }
                if item.clarity < 0.65 {
                    uncertainty.push("Signal was faint. Its identity may be unreliable.".into());
                }
                let content = item.content.trim_end_matches(['.', '!', '?']);
                if matches!(item.origin, Origin::External | Origin::Imagination) {
                    let estimate = self
                        .perspective
                        .latest(item.minute)
                        .filter(|v| v.content == item.content && self.wiring.access.source_monitor);
                    if let Some(e) = estimate {
                        sentences.push(format!("{} “{content}”.", e.judgment.phrase()));
                        if e.judgment == crate::Judgment::Uncertain {
                            uncertainty
                                .push("The sensory and intention cues are ambiguous.".into());
                        }
                    } else {
                        sentences.push(format!("In focus now is “{content}”."));
                    }
                } else if item.origin == Origin::Intention {
                    sentences.push(format!("I had intended {content}."));
                } else {
                    sentences.push(format!("{} “{content}”.", item.origin.verb()));
                }
                focus.push(item.clone());
            }
            if self.workspace.last_masked {
                uncertainty.push("No external item cleared the access threshold.".into());
            }
            if focus.is_empty() && self.motor.recent(self.body.minute).is_none() {
                sentences.push("I have no current item to describe.".into());
            }
            if stage == Stage::Awake {
                sentences.push(format!("My current tone is {}.", self.experience.tone()));
                if self.wiring.access.forward_model
                    && let Some(p) = &self.embodiment.last
                    && self.body.minute.saturating_sub(p.minute) < 6
                    && p.maximum > 0.12
                {
                    uncertainty.push(format!(
                        "My {} changed more or less than I predicted after {:?} (gap {:.0}%).",
                        p.largest,
                        p.action,
                        p.maximum * 100.
                    ));
                }
                if let Some(m) = self.motor.recent(self.body.minute) {
                    let description = m.description();
                    if !focus
                        .iter()
                        .any(|item| item.origin == Origin::Body && item.content == description)
                    {
                        sentences.push(description);
                    }
                    if self.motor.recent_change > 0.65 {
                        uncertainty
                            .push("My movements no longer seem to work the way I expected.".into());
                    }
                    if (m.goal_match - m.control).abs() > 0.6 {
                        uncertainty.push("My success and my sense of control disagree.".into());
                    }
                }
                if self.needs_check() {
                    uncertainty.push("The last answer needs checking.".into());
                }
            }
        }
        Report {
            stage,
            focus,
            description: sentences.join(" "),
            uncertainty,
        }
    }
}
