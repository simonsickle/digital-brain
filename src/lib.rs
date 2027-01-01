#![recursion_limit = "256"]
//! Deterministic embodied cognitive simulation with a replaceable language cortex.
mod agency;
pub mod appraisal;
pub use appraisal::{AppraisalTrace, Factor, FeelingReport, Feelings};
mod embodiment;
pub use embodiment::*;
mod access;
pub use access::*;
pub mod belief;
pub mod causal;
pub mod choice;
pub mod confidence;
pub use confidence::{Confidence, ConfidenceLevel};
pub mod deduction;
pub mod exact;
mod investigation;
pub use investigation::Investigation;
pub mod live;
pub mod motor;
pub mod operations;
pub mod ordering;
pub mod planning;
pub mod probes;
pub mod proof;
pub mod reason;
pub mod repl;
pub mod research;
pub mod self_model;
pub mod semantics;
pub use self_model::{Aspect, SelfModel, SelfReport};
pub mod sensors;
pub mod social;
pub use social::{Expression, Situation, Subject};
mod verification;
pub use agency::*;
mod affect;
mod body;
pub mod cortex;
mod decision;
mod experience;
mod memory;
pub mod monitor;
mod neural;
pub mod vision;
pub use experience::*;
pub use monitor::*;
mod perception;
mod perspective;
pub use affect::*;
use anyhow::{Result, ensure};
pub use body::*;
use cortex::{Context, Cortex, Proposal};
pub use decision::*;
pub use memory::*;
pub use perception::*;
pub use perspective::*;
use serde::{Deserialize, Serialize};

fn full() -> f64 {
    1.
}
fn clamp(x: f64) -> f64 {
    x.clamp(0., 1.)
}
fn approach(x: &mut f64, target: f64, tau: f64) {
    *x += (target - *x) / tau;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    Orient,
    Soothe,
    Connect,
    Explore,
    Reflect,
    Rest,
    Eat,
    Drink,
    Respond,
    Create,
    Propagate,
    Mourn,
    Repair,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Brain {
    pub version: u8,
    /// Process-local shared weights. Saved sessions contain no model bytes.
    #[serde(skip)]
    pub listener: Option<std::sync::Arc<social::Listener>>,
    #[serde(default, skip_serializing_if = "vision::Sight::is_empty")]
    pub sight: vision::Sight,
    #[serde(default)]
    pub circuit: repl::Circuit,
    #[serde(default)]
    pub self_model: SelfModel,
    #[serde(default)]
    pub notebook: research::Notebook,
    #[serde(default)]
    pub monitor: Monitor,
    #[serde(default)]
    pub embodiment: Embodiment,
    #[serde(default)]
    pub motor: motor::MotorModel,
    #[serde(default)]
    pub workspace: Workspace,
    #[serde(default)]
    pub perspective: Perspective,
    #[serde(default)]
    pub story: belief::Story,
    #[serde(default)]
    pub investigation: Option<Investigation>,
    #[serde(default)]
    pub reader: semantics::Reader,
    #[serde(default)]
    pub science: causal::experiment::Lab,
    #[serde(default)]
    pub experience: Experience,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub appraisal: Option<AppraisalTrace>,
    #[serde(default)]
    pub agency: Agency,
    pub body: Body,
    #[serde(default)]
    pub wiring: Wiring,
    pub attention: Attention,
    pub chemistry: Chemistry,
    pub affect: Affect,
    pub learning: Learning,
    pub control: f64,
    pub memory: Memory,
    pub goal: String,
    pub last_action: Option<Action>,
    pub turns: u64,
}
impl Default for Brain {
    fn default() -> Self {
        let mut b = Self {
            version: 1,
            listener: None,
            sight: Default::default(),
            circuit: Default::default(),
            self_model: Default::default(),
            notebook: Default::default(),
            monitor: Monitor::default(),
            embodiment: Embodiment::default(),
            motor: Default::default(),
            workspace: Workspace::default(),
            perspective: Perspective::default(),
            story: Default::default(),
            investigation: None,
            reader: Default::default(),
            science: Default::default(),
            experience: Experience::default(),
            appraisal: None,
            agency: Agency::default(),
            body: Body::default(),
            wiring: Wiring::default(),
            attention: Attention::default(),
            chemistry: Chemistry::default(),
            affect: Affect::default(),
            learning: Learning::default(),
            control: 0.,
            memory: Memory::default(),
            goal: String::new(),
            last_action: None,
            turns: 0,
        };
        b.refresh();
        b
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Transition {
    pub minute: u64,
    pub stage: Stage,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Turn {
    #[serde(default)]
    pub audit: Option<Audit>,
    pub reflex: ReflexDecision,
    pub decision: Option<Decision>,
    pub source: String,
    pub context: Option<Context>,
    pub action: Action,
    pub reply: String,
    pub warning: Option<String>,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
#[allow(
    clippy::large_enum_variant,
    reason = "Keep a measured stimulus inline so each reflex event can be decoded without a box"
)]
pub enum Command {
    Say {
        text: String,
    },
    Sense {
        stimulus: Stimulus,
    },
    LabelImage {
        label: String,
        #[serde(default)]
        view: Option<String>,
    },
    ForgetImage {
        label: String,
    },
    VisualMemory,
    Scene {
        items: Vec<Stimulus>,
    },
    Attend {
        channel: Option<Channel>,
    },
    Imagine {
        text: String,
        #[serde(default = "full")]
        vividness: f64,
    },
    Reach {
        target: f64,
        #[serde(default)]
        rig: Option<motor::Rig>,
    },
    Contact {
        observation: motor::Contact,
    },
    Report,
    Read {
        title: String,
        text: String,
    },
    ForgetReference {
        title: String,
    },
    ClearResearch,
    Dismiss {
        question: String,
    },
    /// Respond to one recent ambiguity. Require the displayed question,
    /// time and title so a delayed click cannot select a new subject.
    Clarify {
        minute: u64,
        question: String,
        title: String,
    },
    Research {
        question: String,
        #[serde(default)]
        public_topic: Option<String>,
        #[serde(default)]
        provider: research::Provider,
    },
    Pursue {
        question: String,
        #[serde(default)]
        public_topic: Option<String>,
        #[serde(default)]
        provider: research::Provider,
    },
    SelfReport {
        #[serde(default)]
        aspect: Aspect,
    },
    Tone {
        text: String,
    },
    Know {
        question: String,
    },
    Source {
        text: String,
    },
    Probe {
        mask: f64,
        #[serde(default)]
        seed: u32,
    },
    Vocabulary {
        names: Vec<String>,
        properties: Vec<String>,
    },
    TeachRule {
        sentence: String,
        consequence: String,
    },
    Causal {
        case: Box<causal::Case>,
    },
    CausalText {
        story: Box<causal::reading::Narrative>,
        #[serde(default)]
        model: Option<Box<causal::Model>>,
    },
    Study {
        design: Box<causal::experiment::Design>,
        #[serde(default)]
        world: Option<Box<causal::Model>>,
        #[serde(default)]
        seed: u64,
    },
    TrialResult {
        serial: u64,
        value: bool,
    },
    EndStudy,
    Prove {
        theory: String,
        query: String,
        #[serde(default)]
        abduce: bool,
    },
    Plan {
        problem: Box<planning::Problem>,
    },
    Advance {
        minutes: u32,
    },
    Light {
        level: Option<f64>,
    },
    Goal {
        text: String,
    },
    Feedback {
        reward: f64,
    },
    Grade {
        correct: bool,
    },
    Care {
        action: Action,
    },
    Status,
    Think,
    Rollback,
}
impl Command {
    pub fn read_only(&self) -> bool {
        matches!(
            self,
            Self::Probe { .. }
                | Self::Source { .. }
                | Self::Report
                | Self::Tone { .. }
                | Self::VisualMemory
                | Self::Know { .. }
                | Self::SelfReport { .. }
                | Self::Status
                | Self::Prove { .. }
                | Self::Causal { .. }
                | Self::CausalText { .. }
                | Self::Plan { .. }
        ) || matches!(self,Self::Say{text} if Aspect::detect(text).is_some() || Self::asks_for_report(text) || Self::source_question(text).is_some())
    }
    pub fn source_question(text: &str) -> Option<&str> {
        let line = text.trim().trim_end_matches('?');
        for prefix in [
            "did you imagine ",
            "do you remember seeing ",
            "what did you feel about ",
            "did you perceive ",
        ] {
            if line
                .get(..prefix.len())
                .is_some_and(|p| p.eq_ignore_ascii_case(prefix))
            {
                let query = line[prefix.len()..].trim().trim_matches(['“', '”', '"']);
                if !query.is_empty() && query.chars().count() <= 160 {
                    return Some(query);
                }
            }
        }
        None
    }
    pub fn asks_for_report(text: &str) -> bool {
        matches!(
            text.trim()
                .trim_end_matches('?')
                .to_ascii_lowercase()
                .as_str(),
            "what are you aware of"
                | "how do you feel"
                | "what do you feel"
                | "what are you experiencing"
                | "what are you feeling"
                | "what are you paying attention to"
        )
    }
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct Outcome {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visual_memory: Option<std::collections::BTreeMap<String, usize>>,
    pub turn: Option<Turn>,
    pub report: Option<Report>,
    pub self_report: Option<SelfReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tone_report: Option<social::ToneReport>,
    pub attribution: Option<Attribution>,
    pub reach: Option<motor::Reach>,
    pub movement: Option<motor::Movement>,
    pub plan: Option<planning::Plan>,
    pub proof: Option<proof::Report>,
    pub causal: Option<causal::Analysis>,
    pub causal_text: Option<causal::reading::Finding>,
    pub reading: Option<causal::experiment::Reading>,
    pub probe: Option<Vec<probes::Arm>>,
    pub transitions: Vec<Transition>,
}
impl Brain {
    /// Titles that can still refine the last local question. Both the lab
    /// and the command handler use the same expiration and access checks.
    pub fn clarification_titles(&self) -> Vec<&str> {
        if self.body.stage != Stage::Awake || !self.wiring.access.report {
            return Vec::new();
        }
        let Some(f) = self
            .notebook
            .latest()
            .filter(|f| f.verdict == research::Verdict::Ambiguous)
        else {
            return Vec::new();
        };
        f.citations
            .iter()
            .filter_map(|c| {
                self.notebook
                    .clarify(
                        &format!("I meant {}", c.title),
                        &self.memory,
                        self.body.minute,
                    )
                    .map(|_| c.title.as_str())
            })
            .collect()
    }
    pub fn advance(&mut self, minutes: u32) -> Vec<Transition> {
        let mut changes = vec![];
        for _ in 0..minutes {
            let old = self.body.stage;
            self.tick();
            if self.body.stage != old {
                changes.push(Transition {
                    minute: self.body.minute,
                    stage: self.body.stage,
                });
            }
        }
        changes
    }
    pub fn execute(&mut self, command: Command, cortex: &dyn Cortex) -> Result<Outcome> {
        use Command::*;
        let mut out = Outcome::default();
        match command {
            LabelImage { .. } | ForgetImage { .. } | VisualMemory => {
                match command {
                    LabelImage { label, view } => {
                        ensure!(
                            self.body.stage == Stage::Awake && self.wiring.access.report,
                            "no image in view"
                        );
                        self.sight.label(view.as_deref(), &label)?;
                    }
                    ForgetImage { label } => {
                        self.sight.concepts.forget(&label)?;
                        self.sight.dismiss();
                    }
                    _ => {}
                }
                out.visual_memory = Some(
                    self.sight
                        .concepts
                        .inventory()
                        .into_iter()
                        .map(|(s, n)| (s.to_owned(), n))
                        .collect(),
                );
            }
            Say { text } if Command::asks_for_report(&text) => out.report = Some(self.introspect()),
            Say { text } => {
                if let Some(aspect) = Aspect::detect(&text) {
                    out.self_report = Some(self.self_report(aspect, None));
                } else if let Some(query) = Command::source_question(&text) {
                    out.attribution = Some(self.attribute(query)?);
                } else {
                    out.turn = Some(self.perceive(Stimulus::parse(&text), cortex)?);
                }
            }
            Report => out.report = Some(self.introspect()),
            Read { title, text } => {
                ensure!(self.body.stage == Stage::Awake, "asleep");
                self.notebook.read(&title, &text)?;
            }
            ForgetReference { title } => self.notebook.forget(&title)?,
            ClearResearch => self.notebook.clear(),
            Dismiss { question } => {
                ensure!(self.notebook.dismiss(&question), "unknown open question");
            }
            Clarify {
                minute,
                question,
                title,
            } => {
                let text = format!("I meant {title}");
                ensure!(
                    self.notebook
                        .latest()
                        .is_some_and(|f| f.minute == minute && f.question == question)
                        && self.clarification_titles().contains(&title.as_str()),
                    "that clarification is no longer available"
                );
                // A work's title can contain a word like "fire". The
                // button carries a name, not a report of a sensory event.
                out.turn = Some(self.perceive(
                    Stimulus {
                        text,
                        ..Stimulus::default()
                    },
                    cortex,
                )?);
            }
            Pursue {
                question,
                public_topic,
                provider,
            } => {
                ensure!(self.body.stage == Stage::Awake, "asleep");
                let permit = public_topic
                    .as_deref()
                    .map(|s| research::Permission::new(s, provider))
                    .transpose()?;
                self.notebook.pursue(&question, self.body.minute, permit)?;
            }
            Research {
                question,
                public_topic,
                provider,
            } => {
                research::validate_question(&question)?;
                let permit = public_topic
                    .as_deref()
                    .map(|s| research::Permission::new(s, provider))
                    .transpose()?;
                out.turn = Some(self.perceive_with_search(
                    vec![Stimulus::parse(&question)],
                    cortex,
                    Some(permit),
                )?);
            }
            SelfReport { aspect } => out.self_report = Some(self.self_report(aspect, None)),
            Tone { text } => {
                ensure!(
                    self.body.stage == Stage::Awake && self.wiring.access.report,
                    "tone inspection unavailable"
                );
                ensure!(
                    !text.trim().is_empty() && text.chars().count() <= 1200,
                    "expected 1–1200 characters"
                );
                let listener = self
                    .listener
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("no tone model loaded, use --tone-model"))?;
                out.tone_report = Some(listener.report(&Stimulus::parse(&text)));
            }
            Know { question } => {
                ensure!(
                    !question.trim().is_empty() && question.chars().count() <= 1024,
                    "expected a question of 1 to 1024 characters"
                );
                out.self_report = Some(self.self_report(Aspect::Confidence, Some(&question)));
            }
            Reach { target, rig } => {
                let (attempt, motion) = self.perform_reach(target, rig)?;
                out.reach = Some(attempt);
                out.movement = motion;
                if motion.is_some() {
                    out.transitions = self.advance(1);
                }
            }
            Contact { observation } => {
                out.movement = Some(self.contact(observation)?);
                out.transitions = self.advance(1);
            }
            Source { text } => out.attribution = Some(self.attribute(&text)?),
            Probe { mask, seed } => out.probe = Some(self.probe(mask, seed)?),
            Vocabulary { names, properties } => {
                self.reader.vocabulary = semantics::Vocabulary::new(&names, &properties)?;
            }
            TeachRule {
                sentence,
                consequence,
            } => {
                ensure!(self.body.stage == Stage::Awake, "asleep");
                self.reader.teach(&sentence, &consequence)?;
            }
            Causal { case } => {
                ensure!(self.body.stage == Stage::Awake, "asleep");
                out.causal = Some(case.run()?);
            }
            CausalText { story, model } => {
                ensure!(self.body.stage == Stage::Awake, "asleep");
                out.causal_text = Some(if let Some(m) = model {
                    story.with_model(&m)?
                } else {
                    story.solve()?
                });
            }
            Study {
                design,
                world,
                seed,
            } => {
                ensure!(self.body.stage == Stage::Awake, "asleep");
                self.science.start(*design, world.as_deref(), seed)?;
            }
            EndStudy => self.science.clear(),
            TrialResult { serial, value } => {
                ensure!(self.body.stage == Stage::Awake, "asleep");
                let r = self.science.observe(serial, value)?;
                if let Some(bits) = r.learned_bits {
                    self.learn(
                        Action::Explore,
                        Reward {
                            novelty: causal::experiment::reward(bits),
                            ..Default::default()
                        },
                    );
                }
                out.reading = Some(r);
                out.transitions = self.advance(1);
            }
            Prove {
                theory,
                query,
                abduce,
            } => {
                ensure!(self.body.stage == Stage::Awake, "asleep");
                out.proof = Some(
                    proof::Theory::parse(&theory)?.solve(&proof::parse_claim(&query)?, abduce)?,
                );
            }
            Plan { problem } => {
                ensure!(self.body.stage == Stage::Awake, "asleep");
                out.plan = Some(problem.solve(16384)?);
            }
            Scene { items } => out.turn = Some(self.perceive_scene(items, cortex)?),
            Attend { channel } => self.attend(channel),
            Imagine { text, vividness } => {
                ensure!(self.body.stage == Stage::Awake, "asleep");
                ensure!(
                    !text.trim().is_empty()
                        && text.chars().count() <= 160
                        && (0.0..=1.0).contains(&vividness),
                    "expected 1–160 characters and vividness in [0,1]"
                );
                if self.wiring.access.source_monitor {
                    let effort = 0.42 + 0.55 * self.control - 0.15 * self.body.sleep_drive;
                    self.perspective.intend(&text, self.body.minute, effort);
                }
                self.integrate(None, Some((&text, vividness)));
                self.register_impression(Origin::Imagination);
                if self.workspace.has(Origin::Imagination) {
                    self.experience.creativity =
                        clamp(self.experience.creativity + 0.15 * vividness);
                }
                out.report = Some(self.introspect());
                out.transitions = self.advance(1);
            }
            Sense { stimulus } => out.turn = Some(self.perceive(stimulus, cortex)?),
            Advance { minutes } => {
                ensure!(minutes <= 43200, "maximum advance is 30 days");
                out.transitions = self.advance(minutes);
            }
            Light { level } => {
                ensure!(
                    level.is_none_or(|v| (0.0..=1.0).contains(&v)),
                    "invalid light"
                );
                self.body.light_override = level;
            }
            Goal { text } => {
                ensure!(text.chars().count() <= 180, "goal too long");
                self.goal = text;
            }
            Grade { correct } => {
                self.monitor.grade(correct)?;
                self.self_model.grade(correct);
                if let Some(a) = &self.self_model.latest {
                    if a.forecast.domain != self_model::Domain::Vision {
                        self.notebook.graded(a, correct);
                    }
                    if let Some(score) = a.assessment.and_then(|j| j.score) {
                        let error = (f64::from(correct) - score).abs();
                        let affect = &mut self.affect;
                        affect.surprise += (1. - affect.surprise) * 0.55 * error;
                        if !correct {
                            affect.interest += (1. - affect.interest)
                                * 0.25
                                * error
                                * self.wiring.limbic.curiosity_gain;
                        }
                    }
                }
                if correct
                    && let Some(review) = &self.monitor.review
                    && let Some(e) = self.memory.working.last_mut()
                    && review.question_minute == e.minute
                    && review.changed
                {
                    e.reply = review.answer.clone();
                }
            }
            Feedback { reward } => {
                ensure!((-1.0..=1.0).contains(&reward), "invalid reward");
                let action = self
                    .last_action
                    .take()
                    .ok_or_else(|| anyhow::anyhow!("no pending action"))?;
                self.learning
                    .reinforce(reward, self.body.minute, self.wiring.limbic.reward_rate);
                self.learn(
                    action,
                    Reward {
                        external: reward,
                        ..Default::default()
                    },
                );
                let r = &self.agency.reward;
                self.circuit
                    .reinforce(&self.wiring.plasticity, action, r.dopamine_pulse, r.total);
            }
            Care { action } => {
                ensure!(
                    matches!(
                        action,
                        Action::Eat | Action::Drink | Action::Soothe | Action::Rest
                    ),
                    "invalid care action"
                );
                ensure!(self.body.stage == Stage::Awake, "asleep");
                self.act(action);
                self.advance(1);
            }
            Think => {
                out.turn = self.think(cortex);
                out.transitions = self.advance(1);
            }
            Rollback => {
                let a = &mut self.agency.adapter;
                a.coefficients = a
                    .previous
                    .take()
                    .ok_or_else(|| anyhow::anyhow!("no adapter checkpoint"))?;
            }
            Status => {}
        }
        Ok(out)
    }
    fn enact(&mut self, action: Action) {
        let b = &mut self.body;
        let a = &mut self.affect;
        let c = &mut self.chemistry;
        let effort = match action {
            Action::Orient => {
                c.norepinephrine = clamp(c.norepinephrine + 0.12);
                0.8
            }
            Action::Soothe => {
                let factor = 0.83 - 0.28 * self.control;
                a.fear *= factor;
                a.anger *= factor;
                a.sadness *= 0.88;
                c.adrenaline *= 0.76;
                0.25
            }
            Action::Connect => {
                b.loneliness *= 0.64;
                c.oxytocin = clamp(c.oxytocin + 0.07);
                0.35
            }
            Action::Explore => {
                a.interest *= 0.88;
                0.65
            }
            Action::Reflect => {
                a.anger *= 0.84;
                0.55
            }
            Action::Rest => {
                b.energy = clamp(b.energy + 0.035);
                c.adrenaline *= 0.82;
                0.08
            }
            Action::Drink => {
                b.thirst *= 0.12;
                0.24
            }
            Action::Eat => {
                b.hunger *= 0.14;
                b.energy = clamp(b.energy + 0.08);
                0.42
            }
            Action::Create => {
                self.experience.creativity *= 0.16;
                0.7
            }
            Action::Propagate => 0.6,
            Action::Mourn => {
                let x = &mut self.experience;
                x.last_ritual = Some(b.minute);
                x.rituals += 1;
                x.yearning *= 0.72;
                a.sadness *= 0.95;
                0.3
            }
            Action::Repair => {
                self.experience.shame *= 0.64;
                self.experience.social_pain *= 0.9;
                0.48
            }
            Action::Respond => 0.4,
        };
        let l = &mut self.learning;
        l.motor_error = effort - l.motor_estimate;
        l.motor_estimate += 0.3 * l.motor_error;
        b.energy = clamp(b.energy - 0.002 * (effort + l.motor_error.abs()));
        self.refresh();
    }
    pub fn perceive(&mut self, s: Stimulus, cortex: &dyn Cortex) -> Result<Turn> {
        self.perceive_scene(vec![s], cortex)
    }
    pub fn perceive_scene(&mut self, scene: Vec<Stimulus>, cortex: &dyn Cortex) -> Result<Turn> {
        self.perceive_with_search(scene, cortex, None)
    }
    fn perceive_with_search(
        &mut self,
        mut scene: Vec<Stimulus>,
        cortex: &dyn Cortex,
        requested: Option<Option<research::Permission>>,
    ) -> Result<Turn> {
        let reflex = self.wiring.reflex.scene(&scene)?;
        self.sight.dismiss();
        if self.body.stage != Stage::Awake {
            if !reflex.interrupts {
                self.advance(1);
                return Ok(Turn {
                    source: "sleep gate".into(),
                    audit: None,
                    reflex,
                    decision: None,
                    context: None,
                    action: Action::Rest,
                    reply: String::new(),
                    warning: None,
                });
            }
            self.body.alarm = 1.;
            self.switch(Stage::Awake);
        }
        if reflex.interrupts {
            self.body.alarm = 1.;
            self.motor.pending = None;
        }
        // Fast somatic effects of every input survive selection. No unselected
        // text, speaker or cue identifier crosses into semantic memory.
        for v in &scene {
            self.body.pain = self.body.pain.max(v.pain);
        }
        let Some(winner) = self.admit(&scene) else {
            self.attention.startle = reflex.intensity;
            self.attention.focus = if reflex.interrupts {
                "alarm"
            } else {
                "unresolved"
            }
            .into();
            self.attention.goal_match = 0.;
            self.attention.salience = reflex.intensity;
            self.learning.active_features.clear();
            self.experience.last_sensation.clear();
            self.refresh();
            let action = if reflex.interrupts {
                Action::Orient
            } else {
                Action::Rest
            };
            if reflex.interrupts {
                self.act(action);
            }
            self.advance(1);
            return Ok(Turn {
                source: "access gate".into(),
                audit: None,
                reflex,
                decision: None,
                context: None,
                action,
                reply: String::new(),
                warning: None,
            });
        };
        let mut s = scene.swap_remove(winner);
        // A photograph is available only through deliberate local input.
        // A picture that lost attention or met the sleep gate cannot teach.
        let recognition = if !reflex.interrupts
            && self.wiring.access.report
            && requested.is_none()
            && s.mask == 0.
            && let Some(frame) = s.frame.take()
        {
            self.sight.see(&frame, self.body.minute)?
        } else {
            None
        };
        if let Some(seen) = &recognition {
            let curiosity = self.encoding_interest(seen.confidence.curiosity);
            s.novelty += (1. - s.novelty) * 0.65 * curiosity;
        }
        // Only a winning, unstructured statement may use the optional
        // listener. The hard interrupt and access gates have already run.
        let inferred = if s.infer_expression
            && !reflex.interrupts
            && requested.is_none()
            && let Some(listener) = &self.listener
            && social::tone::eligible(&s)
        {
            let estimate = listener.read(&s.text);
            s.expression = estimate.expression();
            s.expression.map(|_| estimate)
        } else {
            None
        };
        self.transduce(&mut s);
        if self.last_action == Some(Action::Connect) && s.social != 0. {
            self.learn(
                Action::Connect,
                Reward {
                    social: s.social,
                    ..Default::default()
                },
            );
            let r = &self.agency.reward;
            self.circuit.reinforce(
                &self.wiring.plasticity,
                Action::Connect,
                r.dopamine_pulse,
                r.total,
            );
        }
        self.interpret(&s);
        let salience = clamp(
            self.appraise(&s) + 0.13 * self.attention.salience + 0.16 * self.attention.goal_match,
        );
        self.integrate(Some(&s), None);
        self.register_impression(Origin::External);
        let salience = clamp(
            salience * (1. - 0.55 * s.mask)
                + 0.13 * f64::from(self.workspace.has(Origin::Recall))
                + 0.08 * f64::from(self.workspace.has(Origin::Goal)),
        );
        let decision = self.wiring.limbic.decide(self, &s);
        let capacity = 2 + (self.control * 4. + self.chemistry.acetylcholine).floor() as usize;
        let reply = requested.is_none()
            && recognition.is_none()
            && s.speaker.is_empty()
            && decision.preferred != Action::Orient
            && self.wiring.access.report
            && s.mask == 0.;
        let clarification = if reply {
            self.notebook
                .clarify(&s.text, &self.memory, self.body.minute)
        } else {
            None
        };
        let revision = if reply && clarification.is_none() {
            self.notebook
                .refine(&s.text, &self.memory, self.body.minute)
        } else {
            None
        };
        // Recompute recall and effort for the revised question. Keep the
        // original utterance for perception, the reflex and episodic memory.
        let revised = revision.as_ref().map(|r| {
            self.notebook.dismiss(&r.original);
            Stimulus {
                text: r.question.clone(),
                ..s.clone()
            }
        });
        let input = revised.as_ref().unwrap_or(&s);
        let mut context = Context::new(
            self,
            input,
            decision.preferred,
            decision.allowed.clone(),
            capacity,
            salience,
        );
        if let Some(estimate) = inferred
            && decision.preferred != Action::Orient
        {
            context.signals["tone_estimate"] = serde_json::json!(estimate);
        }
        let question = clarification.as_deref().unwrap_or(&input.text);
        let forecast = if recognition.is_some() {
            self.self_model.in_domain(self_model::Domain::Vision, false)
        } else {
            self.self_model.forecast(question, false)
        };
        let personal = if requested.is_none()
            && recognition.is_none()
            && clarification.is_none()
            && revision.is_none()
        {
            self.remember_personal(&context)
        } else {
            None
        };
        if decision.preferred != Action::Orient && personal.is_none() && recognition.is_none() {
            let search = if clarification.is_some() {
                // A selection only refines the local lookup. No new
                // grant, model instruction, or prior statement is implied.
                Some(self.notebook.selected_request(question, self.body.minute))
            } else if revision.is_some() {
                // The reply refines a question. Never inherit a permission
                // to send the original question or the detail to a provider.
                if self.notebook.library().is_some()
                    || self.notebook.should_check(question, forecast.domain)
                {
                    Some(self.notebook.request(
                        question,
                        self.body.minute,
                        &self.memory,
                        None,
                        None,
                        None,
                    ))
                } else {
                    None
                }
            } else if requested.is_some() || self.notebook.should_check(&s.text, forecast.domain) {
                let grant = requested
                    .flatten()
                    .or_else(|| self.notebook.take_grant(&s.text));
                Some(self.notebook.request(
                    &s.text,
                    self.body.minute,
                    &self.memory,
                    Some(&s.speaker),
                    grant,
                    None,
                ))
            } else {
                self.notebook.revisit_observations(
                    &s.text,
                    forecast.domain,
                    self.body.minute,
                    &self.memory,
                    &s.speaker,
                )
            };
            context.search = search.map(Box::new);
        }
        let (proposal, source, warning, audit) = if let Some(seen) = &recognition {
            context.signals["vision"] = serde_json::to_value(seen)?;
            let evidence = match &seen.neighbors {
                Some(n) if n.repeated => Evidence::Cited,
                Some(_) => Evidence::Unchecked,
                None => Evidence::Insufficient,
            };
            let proposal = Proposal {
                action: decision.preferred,
                reply: seen.describe(),
            };
            (
                proposal,
                "vision".to_owned(),
                None,
                Audit::new("vision", evidence, 0),
            )
        } else if let Some(answer) = personal
            .or_else(|| self.investigate(&context))
            .or_else(|| self.story_input(&context))
        {
            (
                answer.proposal,
                answer.audit.route.clone(),
                None,
                answer.audit,
            )
        } else {
            resolve(cortex, &context)
        };
        self.notebook.accept(&audit);
        let audit = self.monitor.record(audit);
        self.self_model.begin(
            self.body.minute,
            question,
            forecast,
            &audit,
            &proposal.reply,
        );
        if let Some(a) = &mut self.self_model.latest {
            if let Some(seen) = &recognition {
                a.assessment = Some(seen.confidence);
            } else {
                self.notebook.consider(&audit, a, question);
            }
        }
        let audit = Some(audit);
        self.monitor.answered_at = Some(self.body.minute);
        let Proposal { action, reply } = proposal;
        self.self_model.choice = Some(self_model::Choice::capture(
            self.body.minute,
            false,
            action,
            &decision,
            None,
        ));
        self.circuit
            .select(&self.wiring.plasticity, action, decision.links.as_ref());
        self.remember_intention(action);
        if let Some(row) = self.perspective.impressions.last_mut()
            && row.minute == self.body.minute
        {
            row.action = Some(action);
        }
        self.act(action);
        self.express(action, &reply);
        self.last_action = Some(action);
        self.turns += 1;
        self.memory.encode(
            Episode {
                minute: self.body.minute,
                speaker: Some(s.speaker),
                text: s.text,
                reply: reply.clone(),
                salience,
                valence: self.affect.mood,
                index: Default::default(),
            },
            capacity,
        );
        self.notebook
            .refresh_observations(&self.memory, Some(self.body.minute));
        self.notice_uncertainty();
        self.notice_evidence();
        self.advance(1);
        Ok(Turn {
            source,
            audit,
            reflex,
            decision: Some(decision),
            context: Some(context),
            action,
            reply,
            warning,
        })
    }
}

fn dispatch(cortex: &dyn Cortex, context: &Context) -> Result<Answer> {
    let mut answer = if let Some(request) = &context.search {
        research::investigate(cortex, request, context.preferred)
    } else {
        cortex.infer(context)
    }?;
    // Deferred actions return before any reader work. The worker assesses
    // the question alone, after the original proposal has been made.
    if !matches!(answer.audit.evidence, Evidence::Deferred | Evidence::Exact)
        && (!context.autonomous || context.search.is_some())
    {
        let question = context
            .search
            .as_ref()
            .map_or(context.input.as_str(), |s| s.question());
        if self_model::Domain::of(question) == self_model::Domain::Knowledge {
            answer.audit.ambiguity = cortex.ambiguity(question).filter(|a| a.valid(question));
        }
    }
    Ok(answer)
}

fn resolve(cortex: &dyn Cortex, context: &Context) -> (Proposal, String, Option<String>, Audit) {
    match dispatch(cortex, context).and_then(|a| {
        if a.audit.evidence == Evidence::Deferred {
            ensure!(
                a.proposal.action == context.preferred && a.proposal.reply.is_empty(),
                "invalid deferred action"
            );
            Ok((a.proposal, a.audit))
        } else {
            Ok((a.proposal.checked(context)?, a.audit))
        }
    }) {
        Ok((p, audit)) => (
            p,
            if audit.finding.is_some() {
                "research".into()
            } else {
                cortex.answered_by(context, &audit).to_owned()
            },
            None,
            audit,
        ),
        Err(e) => (
            Proposal::fallback(context),
            "reflex".into(),
            Some(format!("{e:#}")),
            Audit::new("fallback", Evidence::Fallback, 0),
        ),
    }
}
