//! A closed virtual environment with measured outcomes. Generated speech is never its own reward.
use crate::{
    Action, Brain, Stage, Stimulus, Turn, clamp,
    cortex::{Context, Cortex, Proposal},
};
use serde::{Deserialize, Serialize};

pub const PLASTIC_ACTIONS: [Action; 13] = [
    Action::Respond,
    Action::Reflect,
    Action::Soothe,
    Action::Connect,
    Action::Explore,
    Action::Eat,
    Action::Drink,
    Action::Rest,
    Action::Orient,
    Action::Mourn,
    Action::Repair,
    Action::Create,
    Action::Propagate,
];

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Adapter {
    pub coefficients: [f64; 13],
    pub previous: Option<[f64; 13]>,
    pub updates: u64,
}
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Reward {
    pub external: f64,
    pub relief: f64,
    pub novelty: f64,
    pub social: f64,
    pub cost: f64,
    pub total: f64,
    pub prediction_error: f64,
    pub dopamine_pulse: f64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Agency {
    pub cycles: u64,
    pub visits: [u64; 3],
    pub estimates: [f64; 3],
    pub payoffs: [f64; 3],
    pub last_outcome: String,
    pub reward: Reward,
    pub adapter: Adapter,
    #[serde(skip)]
    pub plastic: bool,
}
impl Default for Agency {
    fn default() -> Self {
        Self {
            cycles: 0,
            visits: [0; 3],
            estimates: [0.; 3],
            payoffs: [0.55, -0.45, 0.15],
            last_outcome: String::new(),
            reward: Reward::default(),
            adapter: Adapter::default(),
            plastic: false,
        }
    }
}
impl Agency {
    /// Upper confidence bound search. Payoffs are hidden from this policy.
    pub fn choose(&self) -> usize {
        if let Some(i) = self.visits.iter().position(|v| *v == 0) {
            return i;
        }
        let log = (self.visits.iter().sum::<u64>() as f64).ln();
        let score = |i: usize| self.estimates[i] + (1.4 * log / self.visits[i] as f64).sqrt();
        (0..3)
            .max_by(|&i, &j| score(i).total_cmp(&score(j)))
            .unwrap()
    }
    pub(crate) fn explore(&mut self) -> (String, f64, f64) {
        let i = self.choose();
        let value = self.payoffs[i];
        self.visits[i] += 1;
        self.estimates[i] += 0.35 * (value - self.estimates[i]);
        let place = ["garden", "noisy street", "library"][i];
        (
            format!("Visited the {place} ({value:+.2})"),
            value,
            0.24 / (self.visits[i] as f64).sqrt(),
        )
    }
}
impl Brain {
    pub(crate) fn learn(&mut self, action: Action, mut r: Reward) {
        r.total = (r.external + r.relief + r.novelty + r.social - r.cost).clamp(-1., 1.);
        let q = self.learning.habits.entry(action).or_default();
        r.prediction_error = r.total - *q;
        // Signed phasic signal, separate from tonic concentration and cue prediction.
        r.dopamine_pulse = (0.55 * r.prediction_error).clamp(-0.4, 0.6);
        self.chemistry.dopamine = clamp(0.4 + r.dopamine_pulse);
        self.learning.reward_error = r.prediction_error;
        *q += self.wiring.limbic.habit_rate * r.prediction_error;
        self.affect.mood = (0.8 * self.affect.mood + 0.2 * r.total).clamp(-1., 1.);
        // Sparse reward-modulated update of the selected output direction, with hard bounds.
        if self.agency.plastic && r.dopamine_pulse.abs() > 0.01 {
            let adapter = &mut self.agency.adapter;
            let id = PLASTIC_ACTIONS.iter().position(|a| *a == action).unwrap();
            adapter.previous = Some(adapter.coefficients);
            let w = &mut adapter.coefficients[id];
            *w = (*w * 0.995 + self.wiring.limbic.adapter_rate * r.dopamine_pulse).clamp(-3., 3.);
            adapter.updates += 1;
        }
        self.experience.mastery = clamp(self.experience.mastery + 0.06 * r.prediction_error);
        self.agency.reward = r;
    }
    /// One unprompted deliberation. No fake external message is added to episodic memory.
    pub fn think(&mut self, cortex: &dyn Cortex) -> Option<Turn> {
        if self.body.stage != Stage::Awake {
            return None;
        }
        self.learning.active_features.clear();
        let s = Stimulus::default();
        self.integrate(None, None);
        self.register_impression(crate::Origin::Imagination);
        let decision = self.wiring.limbic.autonomous(self);
        let mut context = Context::new(
            self,
            &s,
            decision.preferred,
            decision.allowed.clone(),
            2,
            0.,
        );
        context.autonomous = true;
        context.goal = self.goal.clone();
        context.input = format!(
            "No user is speaking. Last observation: {}. Select an allowed action. Give a short intention in the first person.",
            self.agency.last_outcome
        );
        if decision.allowed.contains(&Action::Explore) {
            context.input.push_str(&format!(
                " If exploring, the next destination is the {}.",
                ["garden", "noisy street", "library"][self.agency.choose()]
            ));
        }
        if decision.preferred == Action::Create {
            context.input="Make an original two-line poem inspired by today's sensations. Put the finished work in reply.".into();
        }
        if decision.preferred == Action::Mourn {
            context.input =
                "Take a moment to remember a loss gently. Do not invent details.".into();
        }
        context.signals["last_reward"] =
            serde_json::json!((self.agency.reward.total * 100.).round());
        if self.workspace.has(crate::Origin::Recall) {
            context.recalled = self.memory.recall(&self.goal, self.affect.mood, 2);
        }
        context.recent.clear();
        let question = if decision.preferred == Action::Reflect {
            self.to_review().cloned()
        } else {
            None
        };
        let inquiry = if decision.preferred == Action::Reflect && question.is_none() {
            self.inquiry().cloned()
        } else {
            None
        };
        let difference =
            if decision.preferred == Action::Reflect && question.is_none() && inquiry.is_none() {
                self.story.discrepancy()
            } else {
                None
            };
        let project = if decision.preferred == Action::Reflect
            && question.is_none()
            && inquiry.is_none()
            && difference.is_none()
        {
            self.notebook.next_goal(
                self.body.minute,
                &self.memory,
                self.wiring.limbic.curiosity_gain > 0.,
            )
        } else {
            None
        };
        let experiment = if decision.preferred == Action::Explore {
            self.science.try_study()
        } else {
            None
        };
        let (Proposal { action, reply }, source, warning, audit) = if let Some(q) = &question {
            let forecast = self.self_model.forecast(&q.text, true);
            let previous = Stimulus {
                text: q.text.clone(),
                speaker: q.speaker.clone().unwrap_or_default(),
                ..Stimulus::default()
            };
            context = Context::new(
                self,
                &previous,
                Action::Reflect,
                vec![Action::Reflect],
                2,
                q.salience,
            );
            context.autonomous = true;
            context.signals["reconsider"] = serde_json::json!(true);
            context.recent.clear();
            context.recalled.clear();
            let personal = self.remember_personal(&context);
            if personal.is_none() && self.notebook.should_review(&q.text, forecast.domain) {
                context.search = Some(Box::new(self.notebook.request(
                    &q.text,
                    self.body.minute,
                    &self.memory,
                    q.speaker.as_deref(),
                    None,
                    None,
                )));
            }
            let (p, source, warning, audit) =
                if let Some(a) = personal.or_else(|| self.investigate(&context)) {
                    (a.proposal, a.audit.route.clone(), None, a.audit)
                } else {
                    crate::resolve(cortex, &context)
                };
            let audit =
                self.monitor
                    .record_review(audit, q.minute, self.body.minute, &q.reply, &p.reply);
            self.self_model
                .begin(self.body.minute, &q.text, forecast, &audit, &p.reply);
            (p, source, warning, audit)
        } else if let Some(request) = project {
            context.input = request.question().to_owned();
            context.allowed = vec![Action::Reflect];
            context.search = Some(Box::new(request));
            context.recalled.clear();
            crate::resolve(cortex, &context)
        } else if let Some(request) = &inquiry {
            context.allowed = vec![Action::Reflect];
            context.input = "Check the origin of an uncertain impression.".into();
            if let Some(open) = self.perspective.inquiry.as_mut() {
                open.requested = true;
            }
            let reply = format!(
                "I am unsure where “{}” came from. Can you show or describe it again?",
                request.content.trim_end_matches(['.', '!', '?'])
            );
            (
                Proposal {
                    action: Action::Reflect,
                    reply,
                },
                "source monitor".into(),
                None,
                crate::Audit::new("inquiry", crate::Evidence::Insufficient, 0)
                    .checked("Awaiting another observation. No evidence was added."),
            )
        } else if let Some(ref difference) = difference {
            self.story.reflected = self.story.event;
            context.allowed = vec![Action::Reflect];
            context.input =
                "Check who might be working with outdated information in the story.".into();
            (
                Proposal {
                    action: Action::Reflect,
                    reply: difference.clone(),
                },
                "perspective".into(),
                None,
                crate::Audit::new("perspective", crate::Evidence::Exact, 0).checked(
                    "Compared first-person observations in the story. No character was informed.",
                ),
            )
        } else if decision.preferred == Action::Reflect
            && self.wiring.limbic.curiosity_gain > 0.
            && let Some((reply, kind)) = self.notebook.ask_once(self.body.minute)
        {
            context.allowed = vec![Action::Reflect];
            context.input = "Request information about an unresolved question.".into();
            use crate::research::RequestKind;
            let (route, reason) = match kind {
                RequestKind::Detail => (
                    "clarification",
                    "Asked which interpretation was intended. No evidence was added.",
                ),
                RequestKind::Clue => (
                    "clue",
                    "Earlier observations felt familiar. No answer was recalled.",
                ),
                RequestKind::Evidence => (
                    "curiosity",
                    "Asked once. The original answer is still awaiting evidence.",
                ),
            };
            (
                Proposal {
                    action: Action::Reflect,
                    reply,
                },
                "curiosity".into(),
                None,
                crate::Audit::new(route, crate::Evidence::Insufficient, 0).checked(reason),
            )
        } else if let Some(e) = &experiment {
            context.allowed = vec![Action::Explore];
            context.input = "Choose a virtual experiment from the active study.".into();
            (
                Proposal {
                    action: Action::Explore,
                    reply: e.text.clone(),
                },
                "experiment".into(),
                None,
                crate::Audit::new("experiment", crate::Evidence::Unchecked, 0)
                    .checked(e.note.clone()),
            )
        } else {
            crate::resolve(cortex, &context)
        };
        let discovery = self.notebook.accept(&audit);
        if let Some(q) = &question
            && let Some(a) = &self.self_model.latest
        {
            self.notebook.consider(&audit, a, &q.text);
        }
        if audit.evidence == crate::Evidence::Fallback
            && let Some(req) = &context.search
        {
            self.notebook.cancel(req.background());
        }
        let before = self.body.clone();
        let distress = self.affect.fear + self.affect.anger + self.affect.sadness;
        let old_works = self.experience.works.last().cloned();
        self.circuit
            .select(&self.wiring.plasticity, action, decision.links.as_ref());
        self.remember_intention(action);
        let pre = self.predict_action(action);
        self.enact(action);
        self.express(action, &reply);
        let mut r = Reward::default();
        let outcome = match action {
            Action::Create if reply.is_empty() => "Began a work".into(),
            Action::Create => {
                r.novelty = if old_works != self.experience.works.last().cloned() {
                    0.36
                } else {
                    0.
                };
                "Created a work".into()
            }
            Action::Mourn => "Made time to remember a loss".into(),
            Action::Propagate => "Passed a work and learned values to a virtual descendant".into(),
            Action::Repair => "Attempted social repair".into(),
            Action::Explore if let Some(ref study) = experiment => {
                r.novelty = study.novelty;
                study.text.clone()
            }
            Action::Explore => {
                let (event, value, novelty) = self.agency.explore();
                r.external = value;
                r.novelty = novelty;
                if value < 0. {
                    self.affect.fear = clamp(self.affect.fear - 0.4 * value);
                } else {
                    self.affect.joy = clamp(self.affect.joy + 0.25 * value);
                }
                event
            }
            Action::Reflect if question.is_some() => {
                self.attention.reflections += 1;
                "Revisited a disputed answer".into()
            }
            Action::Reflect if context.search.is_some() => {
                self.attention.reflections += 1;
                "Investigated an open question".into()
            }
            Action::Reflect if difference.is_some() => {
                self.attention.reflections += 1;
                "Considered a different viewpoint in the story".into()
            }
            Action::Reflect if source == "curiosity" => {
                self.attention.reflections += 1;
                if audit.route == "clarification" {
                    "Asked what the speaker meant".into()
                } else if audit.route == "clue" {
                    "Asked for another clue".into()
                } else {
                    "Requested evidence for a tentative answer".into()
                }
            }
            Action::Reflect if inquiry.is_some() => {
                self.attention.reflections += 1;
                "Requested another observation".into()
            }
            Action::Reflect => {
                if let Some(trace) = self
                    .memory
                    .long_term
                    .iter_mut()
                    .find(|t| context.recalled.contains(&t.gist))
                {
                    r.novelty = (1. - trace.strength) * 0.25;
                    trace.strength = clamp(trace.strength + 0.08);
                    self.attention.reflection = trace.gist.clone();
                } else {
                    self.attention.reflection = self.goal.clone();
                }
                self.attention.reflections += 1;
                "Rehearsed a goal or memory".into()
            }
            Action::Connect => {
                // Initiating contact is not evidence that someone answered.
                self.body.loneliness = before.loneliness;
                "Initiated contact, awaiting feedback".into()
            }
            _ => format!("Performed {action:?}"),
        };
        r.relief = (before.thirst - self.body.thirst)
            + (before.hunger - self.body.hunger)
            + (self.body.energy - before.energy).max(0.)
            + 0.5 * (distress - self.affect.fear - self.affect.anger - self.affect.sadness).max(0.);
        r.social = (before.loneliness - self.body.loneliness).max(0.);
        r.cost = (before.energy - self.body.energy).max(0.) * 8. + 0.02 * self.body.pain;
        self.learn(action, r);
        let r = &self.agency.reward;
        self.circuit
            .reinforce(&self.wiring.plasticity, action, r.dopamine_pulse, r.total);
        if let Some(d) = discovery {
            self.notice_discovery(d);
        }
        self.self_model.choice = Some(crate::self_model::Choice::capture(
            self.body.minute,
            true,
            action,
            &decision,
            Some(outcome.clone()),
        ));
        self.agency.last_outcome = outcome;
        self.agency.cycles += 1;
        self.last_action = Some(action);
        self.refresh();
        self.observe_action(pre);
        Some(Turn {
            audit: Some(audit),
            reflex: self.wiring.reflex.decide(&s),
            decision: Some(decision),
            context: Some(context),
            source,
            action,
            reply,
            warning,
        })
    }
}
