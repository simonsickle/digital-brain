//! Remember evidence separately from questions, assessments and model output.
use super::{Document, Finding, Origin, Provider, Request, Verdict, index::keywords};
use crate::{Audit, Memory, clip};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const SOURCES: usize = 32;
pub const GOALS: usize = 8;
pub const RESULTS: usize = 8;

pub fn validate_question(text: &str) -> Result<()> {
    ensure!(valid_text(text, 512), "use 1–512 characters for a question");
    Ok(())
}

pub(crate) fn valid_text(text: &str, n: usize) -> bool {
    !text.trim().is_empty()
        && text.chars().count() <= n
        && !text
            .chars()
            .any(|c| c.is_control() && !matches!(c, '\n' | '\t' | '\r'))
}

#[derive(Clone, Debug)]
pub struct Permission {
    pub(crate) topic: String,
    pub(crate) provider: Provider,
    spent: std::sync::Arc<std::sync::atomic::AtomicBool>,
}
impl Permission {
    /// A single explicit topic, never inferred from personal text.
    pub fn new(text: &str, provider: Provider) -> Result<Self> {
        let text = text.trim();
        ensure!(
            !text.is_empty()
                && text.chars().count() <= 96
                && text
                    .chars()
                    .all(|c| c.is_alphanumeric() || " -',()".contains(c))
                && text.chars().any(char::is_alphanumeric),
            "public topics accept letters, digits, spaces and - ' , ( ) up to 96 characters"
        );
        Ok(Self {
            spent: Default::default(),
            topic: text.to_owned(),
            provider,
        })
    }
    // Share this latch across cloned worlds, undo and REPL checkpoints.
    pub(super) fn claim(&self) -> bool {
        !self.spent.swap(true, std::sync::atomic::Ordering::AcqRel)
    }
    fn matches(&self, text: &str) -> bool {
        if self.spent.load(std::sync::atomic::Ordering::Acquire) {
            return false;
        }
        let q = keywords(text);
        let t = keywords(&self.topic);
        !t.is_empty() && t.iter().all(|w| q.contains(w))
    }
    pub fn topic(&self) -> &str {
        &self.topic
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Goal {
    pub question: String,
    pub opened: u64,
    // A saved brain, replayed text or a quote cannot authorize egress.
    #[serde(skip)]
    pub(crate) permit: Option<Permission>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Notebook {
    pub(crate) sources: Vec<Document>,
    pub(crate) gaps: Vec<super::Gap>,
    pub(crate) goals: Vec<Goal>,
    pub(crate) findings: Vec<Finding>,
    #[serde(skip)]
    permits: Vec<Permission>,
    #[serde(skip)]
    revision: u64,
    #[serde(skip)]
    ticket: u64,
    #[serde(skip)]
    open: Option<u64>,
}

impl Notebook {
    pub fn sources(&self) -> &[Document] {
        &self.sources
    }
    pub fn findings(&self) -> &[Finding] {
        &self.findings
    }
    pub fn goals(&self) -> &[Goal] {
        &self.goals
    }
    pub fn latest(&self) -> Option<&Finding> {
        self.findings.last()
    }
    pub fn pending(&self) -> bool {
        self.open.is_some()
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.sources.len() <= SOURCES
                && self.goals.len() <= GOALS
                && self.findings.len() <= RESULTS,
            "invalid notebook size"
        );
        ensure!(self.verify_gaps(), "invalid open question memory");
        for d in &self.sources {
            ensure!(
                d.origin == Origin::Reference
                    && d.url.is_none()
                    && valid_text(&d.title, 120)
                    && valid_text(&d.text, 4000),
                "invalid reference"
            );
        }
        for g in &self.goals {
            validate_question(&g.question)?
        }
        for f in &self.findings {
            f.validate()?
        }
        Ok(())
    }
    pub fn read(&mut self, title: &str, text: &str) -> Result<()> {
        let (title, text) = (title.trim(), text.trim());
        ensure!(
            valid_text(title, 120) && !title.contains(['\n', '\r', '\t']) && valid_text(text, 4000),
            "supply a one-line title up to 120 characters and 1–4000 characters of text"
        );
        let source = Document {
            origin: Origin::Reference,
            title: title.to_owned(),
            text: text.to_owned(),
            url: None,
        };
        if let Some(old) = self
            .sources
            .iter_mut()
            .find(|v| v.title.eq_ignore_ascii_case(title))
        {
            if old.text == text {
                return Ok(());
            }
            *old = source;
            self.invalidate(title);
        } else {
            ensure!(self.sources.len() < SOURCES, "reference library is full");
            self.sources.push(source);
        }
        self.cue(title);
        Ok(())
    }
    fn invalidate(&mut self, title: &str) {
        self.retire_trigger(title);
        self.findings.retain(|f| {
            !f.citations
                .iter()
                .any(|s| s.origin == Origin::Reference && s.title.eq_ignore_ascii_case(title))
        });
        self.reconcile_cues();
        self.revision = self.revision.wrapping_add(1);
        self.open = None;
    }
    pub fn forget(&mut self, title: &str) -> Result<()> {
        let before = self.sources.len();
        self.sources
            .retain(|s| !s.title.eq_ignore_ascii_case(title.trim()));
        ensure!(self.sources.len() < before, "unknown reference");
        self.invalidate(title.trim());
        Ok(())
    }
    pub fn clear(&mut self) {
        self.sources.clear();
        self.goals.clear();
        self.gaps.clear();
        self.findings.clear();
        self.permits.clear();
        self.open = None;
        self.revision = self.revision.wrapping_add(1);
    }
    /// A one-use topic supplied by a human at launch. Several goals may
    /// compete for attention but only one lookup can consume a given grant.
    pub fn allow_once(&mut self, permission: Permission) -> Result<()> {
        ensure!(
            self.permits.len() < GOALS,
            "at most eight search permissions"
        );
        self.permits.push(permission);
        Ok(())
    }
    pub fn pursue(&mut self, q: &str, minute: u64, permit: Option<Permission>) -> Result<()> {
        validate_question(q)?;
        let goal = Goal {
            question: q.trim().to_owned(),
            opened: minute,
            permit,
        };
        if let Some(old) = self
            .goals
            .iter_mut()
            .find(|g| g.question.eq_ignore_ascii_case(q.trim()))
        {
            *old = goal;
        } else {
            ensure!(
                self.goals.len() < GOALS,
                "finish a question before adding another"
            );
            self.goals.push(goal);
        }
        Ok(())
    }
    pub(crate) fn has_goal(&self) -> bool {
        !self.pending() && (!self.goals.is_empty() || self.active_gap().is_some())
    }
    pub(crate) fn next_goal(&mut self, minute: u64, memory: &Memory) -> Option<Request> {
        if !self.has_goal() {
            return None;
        }
        let goal = if self.goals.is_empty() {
            let g = self.active_gap()?;
            Goal {
                question: g.question.clone(),
                opened: g.opened,
                permit: None,
            }
        } else {
            self.goals.remove(0)
        };
        self.ticket = self.ticket.wrapping_add(1);
        self.open = Some(self.ticket);
        Some(self.request(
            &goal.question,
            minute,
            memory,
            "",
            goal.permit,
            Some(self.ticket),
        ))
    }
    pub(crate) fn should_check(&self, q: &str, domain: crate::self_model::Domain) -> bool {
        matches!(
            domain,
            crate::self_model::Domain::Knowledge | crate::self_model::Domain::Recall
        ) && validate_question(q).is_ok()
            && self.eligible(q)
    }
    pub(crate) fn eligible(&self, question: &str) -> bool {
        // Ordinary questions trigger search only when the user has supplied
        // material on this subject, or granted one public topic.
        if self.permits.iter().any(|t| t.matches(question)) {
            return true;
        }
        let terms = keywords(question);
        let matches = |text: &str| keywords(text).iter().any(|w| terms.contains(w));
        self.sources
            .iter()
            .any(|d| matches(&d.title) || matches(&d.text))
            || self
                .findings
                .iter()
                .rev()
                .flat_map(|f| &f.citations)
                .any(|c| c.url.is_some() && matches(&c.quote))
    }
    pub(crate) fn request(
        &mut self,
        q: &str,
        minute: u64,
        memory: &Memory,
        speaker: &str,
        permission: Option<Permission>,
        background: Option<u64>,
    ) -> Request {
        self.scheduled(q);
        let permission = permission.or_else(|| {
            // Background work may carry its own explicit approval. A cue
            // must never consume a new grant meant for the conversation.
            if background.is_some() {
                return None;
            }
            self.permits
                .iter()
                .position(|t| t.matches(q))
                .map(|i| self.permits.remove(i))
        });
        let mut docs = self.sources.clone();
        for f in self.findings.iter().rev() {
            for c in &f.citations {
                if c.url.is_some() && !docs.iter().any(|d| d.url == c.url) {
                    docs.push(Document {
                        origin: c.origin,
                        title: c.title.clone(),
                        text: c.quote.clone(),
                        url: c.url.clone(),
                    });
                }
            }
        }
        // Preserve the source of each observation. Never consult e.reply,
        // imagined material, replayed text, the dormant world or past queries.
        let mut seen = BTreeSet::new();
        let mut add = |stamp: u64, raw: &str, origin: Origin| {
            let text = raw.trim();
            if !valid_text(text, 4096)
                || text.contains('?')
                || text.eq_ignore_ascii_case(q.trim())
                || !seen.insert(text.to_lowercase())
            {
                return;
            }
            // A quotation inside a task is part of that conversation.
            // Do not let it become independent evidence after compaction.
            use crate::self_model::Domain;
            if matches!(
                Domain::of(text),
                Domain::Knowledge | Domain::Creative | Domain::Text | Domain::Selection
            ) {
                return;
            }
            docs.push(Document {
                origin,
                title: format!("Observation at minute {stamp}"),
                text: clip(text, 800),
                url: None,
            });
        };
        for e in memory
            .working
            .iter()
            .rev()
            .chain(memory.episodic.iter().rev())
            .filter(|e| e.speaker.as_deref() == Some(speaker))
        {
            add(e.minute, &e.text, Origin::Observation)
        }
        for t in memory
            .long_term
            .iter()
            .filter(|t| !t.truncated && t.speaker.as_deref() == Some(speaker))
        {
            add(t.minute, &t.gist, Origin::Gist)
        }
        Request {
            question: q.trim().to_owned(),
            minute,
            permission,
            docs,
            revision: self.revision,
            background,
        }
    }

    pub(crate) fn fresh(&self, f: &Finding) -> bool {
        f.revision == self.revision && f.background.is_none_or(|id| self.open == Some(id))
    }
    pub fn cancel(&mut self, id: Option<u64>) {
        if id == self.open {
            self.open = None;
        }
    }
    pub(crate) fn accept(&mut self, audit: &Audit) {
        let Some(f) = &audit.finding else { return };
        if f.revision != self.revision || f.background.is_some_and(|id| Some(id) != self.open) {
            return;
        }
        self.cancel(f.background);
        self.after_search(f);
        if self.findings.len() >= RESULTS {
            self.findings.remove(0);
        }
        self.findings.push((**f).clone());
        self.reconcile_cues();
    }
    pub(crate) fn gap(&self) -> Option<String> {
        if let Some(goal) = self.goals.first() {
            return Some(format!("I intend to investigate “{}”", goal.question));
        }
        if let Some(g) = self.active_gap() {
            return Some(format!("I have a new source to check for “{}”", g.question));
        }
        if let Some(g) = self.gaps.last()
            && self.latest().is_none_or(|f| f.question != g.question)
        {
            return Some(format!("I still need evidence for “{}”", g.question));
        }
        let f = self.latest()?;
        if !self
            .gaps
            .iter()
            .any(|g| g.question.eq_ignore_ascii_case(&f.question))
        {
            return None;
        }
        match f.verdict {
            Verdict::Missing => Some(format!(
                "I could find no useful evidence for “{}”",
                f.question
            )),
            Verdict::Conflict => Some(format!(
                "The sources for “{}” differ. I need an independent check.",
                f.question
            )),
            Verdict::Related if self.follow_up(&f.question).is_some() => Some(f.summary()),
            Verdict::Related => Some(format!(
                "I have related material for “{}” but no reliable answer yet.",
                f.question
            )),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn restoring_a_copy_cannot_renew_a_public_query() {
        let p = Permission::new("lunar eclipse", Provider::Wikipedia).unwrap();
        let copy = p.clone();
        assert!(copy.matches("Describe a lunar eclipse."));
        assert!(p.claim());
        assert!(!copy.matches("Describe a lunar eclipse."));
        assert!(!copy.claim());
    }
}
