//! Snapshots and experiments are process-local. A commit first persists the
//! candidate using the caller's atomic save, then moves the history cursor.
use super::display;
use crate::{Action, Brain, Command, Decision, cortex::Cortex};
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::Arc,
};

const HISTORY: usize = 16;
const CHECKPOINTS: usize = 8;

pub(super) struct Experiment {
    pub command: Command,
    pub count: u32,
    pub minutes: u32,
}

#[derive(Default)]
pub(super) struct Observation {
    pub text: String,
    pub actions: Vec<Option<Action>>,
    pub last: Option<Decision>,
}

impl Experiment {
    pub fn step(command: Command) -> Self {
        Self {
            command,
            count: 1,
            minutes: 1,
        }
    }
    pub fn run(&self, brain: &mut Brain, cortex: &dyn Cortex) -> Result<Observation> {
        let mut result = Observation::default();
        let Self {
            ref command,
            count,
            minutes,
        } = *self;
        ensure!(
            (1..=128).contains(&count) && (1..=1440).contains(&minutes) && count * minutes <= 43200,
            "use 1–128 steps, 1–1440 minutes per step, at most 30 days total"
        );
        for _ in 0..count {
            let before = brain.circuit.updates();
            let minute = brain.body.minute;
            let mut out = brain.execute(command.clone(), cortex)?;
            if minutes > 1 {
                out.transitions.extend(brain.advance(minutes - 1));
            }
            result.actions.push(out.turn.as_ref().map(|t| t.action));
            display::outcome(
                &mut result.text,
                brain,
                minute,
                &out,
                matches!(command, Command::Think),
            )?;
            if let Some(turn) = out.turn {
                result.last = turn.decision;
            }
            if before != brain.circuit.updates() {
                display::update(&mut result.text, &brain.circuit)?;
            }
        }
        result.text.push_str(&display::status(brain));
        Ok(result)
    }
}

pub(super) struct Trial {
    start: Brain,
    input: Experiment,
    actions: Vec<Option<Action>>,
    pub last: Option<Decision>,
}

impl Trial {
    pub fn why(&self) -> Result<String> {
        let decision = self
            .last
            .as_ref()
            .context("no recorded decision · try :why now")?;
        let choice = self
            .actions
            .iter()
            .rev()
            .flatten()
            .next()
            .context("no recorded action")?;
        Ok(format!("Selected {choice:?} · {}", display::why(decision)?))
    }

    /// Re-use the measured input (including a decoded /observe) without
    /// re-opening any input files. Only the circuit changes between branches.
    pub fn replay(&self, current: &Brain, cortex: &dyn Cortex) -> Result<String> {
        let mut copy = self.start.clone();
        copy.circuit = current.circuit.clone();
        let candidate = self.input.run(&mut copy, cortex)?;
        let mut changes = Vec::new();
        let label = |a: Option<Action>| a.map_or("asleep".into(), |x| format!("{x:?}"));
        for (i, (&before, &after)) in self.actions.iter().zip(&candidate.actions).enumerate() {
            if before != after {
                changes.push(format!(
                    "  Step {} · {} → {}\n",
                    i + 1,
                    label(before),
                    label(after)
                ));
            }
        }
        Ok(format!(
            "Replay · discarded branch · {}/{} action changes\n{}{}",
            changes.len(),
            self.actions.len(),
            changes.concat(),
            candidate.text
        ))
    }
}

#[derive(Clone)]
pub(super) struct Snapshot {
    pub brain: Brain,
    pub trial: Option<Arc<Trial>>,
}

impl Snapshot {
    pub fn step(&mut self, input: Experiment, cortex: &dyn Cortex) -> Result<String> {
        let start = self.brain.clone();
        let observation = input.run(&mut self.brain, cortex)?;
        if matches!(
            input.command,
            Command::Say { .. } | Command::Sense { .. } | Command::Scene { .. } | Command::Think
        ) {
            self.trial = Some(Arc::new(Trial {
                start,
                input,
                actions: observation.actions,
                last: observation.last,
            }));
        }
        Ok(observation.text)
    }
}

pub(super) struct Journal<'a> {
    save: &'a mut dyn FnMut(&Brain) -> Result<()>,
    pub head: Arc<Snapshot>,
    staged: Option<Arc<Snapshot>>,
    past: VecDeque<Arc<Snapshot>>,
    future: Vec<Arc<Snapshot>>,
    pub points: BTreeMap<String, Arc<Snapshot>>,
}

impl<'a> Journal<'a> {
    pub fn new(brain: Brain, save: &'a mut dyn FnMut(&Brain) -> Result<()>) -> Self {
        Self {
            save,
            head: Arc::new(Snapshot { brain, trial: None }),
            staged: None,
            past: VecDeque::new(),
            future: Vec::new(),
            points: BTreeMap::new(),
        }
    }

    pub fn view(&self) -> &Snapshot {
        self.staged.as_ref().unwrap_or(&self.head)
    }

    pub fn pending(&self) -> bool {
        self.staged.is_some()
    }

    fn idle(&self) -> Result<()> {
        ensure!(!self.pending(), "transaction open");
        Ok(())
    }

    pub fn begin(&mut self) -> Result<String> {
        self.idle()?;
        self.staged = Some(self.head.clone());
        Ok("Transaction open · :commit or :abort".into())
    }

    pub fn abort(&mut self) -> bool {
        self.staged.take().is_some()
    }

    pub fn commit(&mut self) -> Result<String> {
        let next = self.staged.clone().context("no transaction")?;
        if !Arc::ptr_eq(&next, &self.head) {
            self.install(next)?;
        }
        self.staged = None;
        Ok("Committed".into())
    }

    pub fn edit(&mut self, f: impl FnOnce(&mut Snapshot) -> Result<String>) -> Result<String> {
        let mut next = self.view().clone();
        let text = f(&mut next)?;
        let b = &next.brain;
        b.wiring.validate()?;
        b.circuit.validate()?;
        let a = &b.agency.adapter;
        ensure!(
            a.coefficients
                .iter()
                .chain(a.previous.iter().flatten())
                .all(|x| (-3.0..=3.0).contains(x)),
            "invalid adapter"
        );
        ensure!(
            serde_json::to_vec(b)?.len() < 8 * 1024 * 1024,
            "state too large"
        );
        if self.pending() {
            self.staged = Some(Arc::new(next));
        } else {
            self.install(Arc::new(next))?;
        }
        Ok(text)
    }

    fn install(&mut self, next: Arc<Snapshot>) -> Result<()> {
        (self.save)(&next.brain).context("saving state")?;
        self.past.push_back(std::mem::replace(&mut self.head, next));
        if self.past.len() > HISTORY {
            self.past.pop_front();
        }
        self.future.clear();
        Ok(())
    }

    pub fn undo(&mut self) -> Result<String> {
        self.idle()?;
        let prev = self.past.back().context("nothing to undo")?;
        (self.save)(&prev.brain).context("saving state")?;
        self.future
            .push(std::mem::replace(&mut self.head, prev.clone()));
        self.past.pop_back();
        Ok(format!("Undone · {}", display::status(&self.head.brain)))
    }

    pub fn redo(&mut self) -> Result<String> {
        self.idle()?;
        let next = self.future.last().context("nothing to redo")?;
        (self.save)(&next.brain).context("saving state")?;
        self.past
            .push_back(std::mem::replace(&mut self.head, next.clone()));
        self.future.pop();
        Ok(format!("Redone · {}", display::status(&self.head.brain)))
    }

    pub fn checkpoint(&mut self, name: &str) -> Result<String> {
        self.idle()?;
        ensure!(
            (1..=32).contains(&name.len())
                && name
                    .bytes()
                    .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, b'-' | b'_')),
            "use 1–32 letters, digits, dash or underscore"
        );
        ensure!(!self.points.contains_key(name), "checkpoint already exists");
        ensure!(
            self.points.len() < CHECKPOINTS,
            "checkpoint limit reached · :drop NAME first"
        );
        self.points.insert(name.into(), self.head.clone());
        Ok(format!("Checkpoint {name}"))
    }

    pub fn drop_point(&mut self, name: &str) -> Result<String> {
        self.idle()?;
        self.points.remove(name).context("unknown checkpoint")?;
        Ok(format!("Dropped {name}"))
    }

    pub fn restore(&mut self, name: &str) -> Result<String> {
        self.idle()?;
        let next = self.points.get(name).context("unknown checkpoint")?.clone();
        self.install(next)?;
        Ok(format!(
            "Restored {name} · {}",
            display::status(&self.head.brain)
        ))
    }

    pub fn diff(&self, name: &str) -> Result<String> {
        let other = if !name.is_empty() {
            self.points.get(name).context("unknown checkpoint")?
        } else if self.pending() {
            &self.head
        } else {
            self.past.back().context("no earlier state")?
        };
        display::diff(&other.brain, &self.view().brain)
    }
}
