//! Split a turn into a committed local action and optional delayed speech.
//! No locks, disk access, language model calls or waiting in the local stage.
use crate::{
    Action, Answer, Audit, Brain, Command, Evidence, Monitor, Outcome, Review,
    cortex::{Context, Cortex, Proposal, Reflex},
    reason::Router,
};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::sync::Arc;

struct Deferred;
impl Cortex for Deferred {
    fn lookup(&self, _: &crate::research::Request) -> Result<Option<crate::research::Finding>> {
        Ok(None)
    }
    fn name(&self) -> &str {
        "pending"
    }
    fn propose(&self, ctx: &Context) -> Result<Proposal> {
        Ok(Proposal {
            action: ctx.preferred,
            reply: String::new(),
        })
    }
    fn infer(&self, ctx: &Context) -> Result<Answer> {
        Ok(Answer {
            proposal: self.propose(ctx)?,
            audit: Audit::new("pending", Evidence::Deferred, 0),
        })
    }
}

#[derive(Debug)]
enum Recipient {
    Conversation {
        minute: u64,
    },
    Review {
        question: u64,
        minute: u64,
        previous: String,
    },
    Intention,
}

/// Immutable snapshot. The worker can select wording, never change the action.
pub struct Request {
    id: u64,
    session: Arc<()>,
    context: Context,
    recipient: Recipient,
    monitor: Monitor,
    forecast: Option<(crate::self_model::Forecast, crate::confidence::Models)>,
}

/// Safe to send to a client. The recipient and original question do not
/// cross the transport boundary.
#[derive(Debug, Serialize)]
pub struct Speech {
    id: u64,
    #[serde(skip)]
    session: Arc<()>,
    source: String,
    reply: String,
    audit: Audit,
    #[serde(skip)]
    assessment: Option<crate::Confidence>,
    #[serde(skip)]
    action: Action,
    #[serde(skip)]
    recipient: Recipient,
}

impl Speech {
    /// The estimate for this specific event. It can be displayed with
    /// that event's ID even if a newer turn now owns the next grade.
    pub fn assessment(&self) -> Option<crate::Confidence> {
        self.assessment
    }
}

impl Request {
    pub fn id(&self) -> u64 {
        self.id
    }
    pub fn research(&self) -> bool {
        self.context.search.is_some()
    }
    pub fn project(&self) -> Option<u64> {
        self.context.search.as_ref().and_then(|r| r.background())
    }
    pub fn speak(mut self, cortex: &dyn Cortex) -> Result<Speech> {
        let answer = crate::dispatch(cortex, &self.context)?;
        ensure!(
            answer.audit.evidence != Evidence::Deferred,
            "recursive speech request"
        );
        let p = answer.proposal.checked(&self.context)?;
        let mut audit = answer.audit;
        match &self.recipient {
            Recipient::Conversation { .. } => audit = self.monitor.record(audit),
            Recipient::Review {
                question,
                minute,
                previous,
            } => {
                audit = self
                    .monitor
                    .record_review(audit, *question, *minute, previous, &p.reply);
            }
            Recipient::Intention => {}
        }
        let assessment = self.forecast.as_ref().and_then(|(forecast, models)| {
            crate::Confidence::assess(forecast, &audit, &p.reply, models)
        });
        Ok(Speech {
            id: self.id,
            session: self.session,
            source: if audit.finding.is_some() {
                "research".into()
            } else {
                cortex.answered_by(&self.context, &audit).to_owned()
            },
            reply: p.reply,
            audit,
            assessment,
            action: p.action,
            recipient: self.recipient,
        })
    }
}

#[derive(Default, Clone)]
pub struct Live {
    /// No persisted ticket can authenticate a response from a different run.
    session: Arc<()>,
    next: u64,
    eligible: Option<u64>,
}
impl Live {
    /// Commit an action. Exact answers, story updates, inquiries and access
    /// gates are completed locally, even when a language model is connected.
    pub fn step(
        &mut self,
        brain: &mut Brain,
        cmd: Command,
        enabled: bool,
    ) -> Result<(Outcome, Option<Request>)> {
        let id = self
            .next
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("speech serial exhausted"))?;
        let local = Router {
            fast: if enabled {
                Box::new(Deferred)
            } else {
                Box::new(Reflex)
            },
            deep: None,
        };
        // A tick at the end of a turn can enter NREM and compact working
        // memory. Keep the old wording separate from model context.
        let comparison = if enabled && matches!(cmd, Command::Think) {
            brain.to_review().map(|e| e.reply.clone())
        } else {
            None
        };
        let mut out = brain.execute(cmd, &local)?;
        self.next = id;
        let Some(turn) = out.turn.as_mut() else {
            return Ok((out, None));
        };
        let Some(ctx) = &turn.context else {
            return Ok((out, None));
        };
        if !ctx.autonomous || ctx.reconsidering() {
            self.eligible = None;
        }
        if !turn
            .audit
            .as_ref()
            .is_some_and(|a| a.evidence == Evidence::Deferred)
        {
            return Ok((out, None));
        }
        let recipient = if ctx.reconsidering() {
            let review = brain
                .monitor
                .review
                .as_ref()
                .expect("review reserved before dispatch");
            self.eligible = Some(id);
            Recipient::Review {
                question: review.question_minute,
                minute: review.minute,
                previous: comparison.expect("reconsidering a previously answered question"),
            }
        } else if ctx.autonomous {
            Recipient::Intention
        } else {
            self.eligible = Some(id);
            Recipient::Conversation {
                minute: brain.monitor.answered_at.expect("observation timestamp"),
            }
        };
        let mut context = ctx.clone();
        context.allowed = vec![turn.action];
        context.preferred = turn.action;
        turn.audit = None;
        let forecast = if !matches!(recipient, Recipient::Intention)
            && brain.wiring.access.report
            && brain.body.stage == crate::Stage::Awake
        {
            brain
                .self_model
                .latest
                .as_ref()
                .map(|a| (a.forecast.clone(), brain.self_model.models))
        } else {
            None
        };
        let request = Request {
            id,
            session: self.session.clone(),
            context,
            recipient,
            monitor: brain.monitor.clone(),
            forecast,
        };
        Ok((out, Some(request)))
    }

    /// Apply only to the original, still-eligible observation. Ordinary
    /// unprompted speech never creates an observation or consumes a grade.
    pub fn receive(&mut self, brain: &mut Brain, speech: Speech) -> bool {
        if !Arc::ptr_eq(&self.session, &speech.session) {
            return false;
        }
        if speech
            .audit
            .finding
            .as_ref()
            .is_some_and(|f| !brain.notebook.fresh(f))
        {
            return false;
        }
        if matches!(speech.recipient, Recipient::Intention) {
            if let Some(d) = brain.notebook.accept(&speech.audit) {
                brain.notice_discovery(d);
            }
            if speech.action == Action::Create {
                brain.express(Action::Create, &speech.reply);
            }
            return false;
        }
        if self.eligible != Some(speech.id) {
            return false;
        }
        self.eligible = None;
        let Some(e) = brain.memory.working.last_mut() else {
            return false;
        };
        if brain.monitor.answered_at != Some(e.minute) {
            return false;
        }
        match &speech.recipient {
            Recipient::Conversation { minute } if e.minute == *minute && e.reply.is_empty() => {
                e.reply = speech.reply.clone();
                brain.monitor.record(speech.audit.clone());
                if speech.action == Action::Create {
                    brain.express(Action::Create, &speech.reply);
                }
            }
            Recipient::Review {
                question,
                minute,
                previous,
            } if e.minute == *question
                && &e.reply == previous
                && brain.monitor.review.as_ref().is_some_and(|r| {
                    r.minute == *minute && r.question_minute == *question && r.answer.is_empty()
                }) =>
            {
                if speech.audit.calls > 0
                    || speech.audit.evidence == Evidence::Exact
                    || speech.audit.finding.is_some()
                {
                    brain.monitor.record(speech.audit.clone());
                }
                brain.monitor.unresolved = speech.audit.evidence != Evidence::Exact;
                brain.monitor.review = Some(Review {
                    question_minute: *question,
                    minute: *minute,
                    changed: *previous != speech.reply,
                    answer: speech.reply.clone(),
                });
            }
            _ => return false,
        }
        brain.notebook.accept(&speech.audit);
        brain.self_model.delivered(&speech.audit, &speech.reply);
        if let Some(a) = &brain.self_model.latest {
            let text = brain
                .memory
                .working
                .last()
                .map_or(a.question.as_str(), |e| &e.text);
            // Use the complete question reconstructed after a clarification.
            // Preserve the length check on the original user input.
            if text.chars().count() <= 512 {
                brain.notebook.consider(&speech.audit, a, &a.question);
            }
        }
        brain.notice_uncertainty();
        brain.monitor.pending.is_some()
    }
}
