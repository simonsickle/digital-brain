//! Remember evidence separately from questions, assessments and model output.
use super::availability::History;
use super::discovery::{Information, Prospect};
use super::index::{keywords, stems};
use super::library::Library;
use super::{Document, Finding, Origin, Provider, Request, Verdict};
use crate::{Audit, Memory};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Work {
    Assigned,
    Revisit,
    ConsultLibrary,
}
#[derive(Clone, Debug)]
struct Project {
    ticket: u64,
    question: String,
    work: Work,
    prospect: Option<Prospect>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Notebook {
    pub(crate) sources: Vec<Document>,
    pub(crate) gaps: Vec<super::Gap>,
    pub(crate) goals: Vec<Goal>,
    pub(crate) findings: Vec<Finding>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) history: Option<History>,
    #[serde(skip_serializing_if = "Information::empty")]
    pub(super) information: Information,
    #[serde(skip)]
    pub(super) library: Option<Arc<Library>>,
    #[serde(skip)]
    permits: Vec<Permission>,
    #[serde(skip)]
    revision: u64,
    #[serde(skip)]
    ticket: u64,
    #[serde(skip)]
    open: Option<Project>,
}

impl Notebook {
    pub fn library(&self) -> Option<&Arc<Library>> {
        self.library.as_ref()
    }
    /// A launch-time resource. Neither a checkpoint nor a reply can
    /// request a filesystem path. Retire jobs from the previous mount.
    pub fn attach_library(&mut self, collection: Option<Arc<Library>>) {
        if let (Some(c), Some(h)) = (&collection, &self.history)
            && c.stats().fingerprint != h.collection
        {
            self.history = None;
        }
        self.library = collection;
        self.open = None;
        self.revision = self.revision.wrapping_add(1);
    }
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
        ensure!(self.information.valid(), "invalid information history");
        ensure!(
            self.history.as_ref().is_none_or(|h| h.availability.valid()),
            "invalid search history"
        );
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
        // A relevant new document may contradict an in-flight answer.
        // Leave its cue on the gap and read the current sources together.
        // Unrelated additions do not invalidate the outstanding check.
        if self.open.as_ref().is_some_and(|p| {
            p.work != Work::Assigned
                && self.gaps.iter().any(|g| {
                    g.question.eq_ignore_ascii_case(&p.question)
                        && g.triggered_by.as_deref() == Some(title)
                })
        }) {
            self.open = None;
        }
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
        self.history = None;
        self.information = Information::default();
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
    pub(super) fn checking_reply(&self) -> Option<String> {
        let open = self.open.as_ref()?;
        (open.prospect.as_ref()?.kind == super::SearchKind::Reply).then(|| open.question.clone())
    }
    fn reserve(&mut self, question: &str, work: Work) -> u64 {
        self.ticket = self.ticket.wrapping_add(1);
        // Capture the motive and expected yield before the scheduler
        // consumes the cue. Only a voluntary, local reread is eligible.
        let prospect = self
            .gaps
            .iter()
            .find(|g| work == Work::Revisit && g.question.eq_ignore_ascii_case(question))
            .map(|g| self.information.forecast(g));
        self.open = Some(Project {
            ticket: self.ticket,
            question: question.to_owned(),
            work,
            prospect,
        });
        self.ticket
    }
    pub(super) fn retire_question(&mut self, q: &str) {
        if self
            .open
            .as_ref()
            .is_some_and(|p| p.work != Work::Assigned && p.question.eq_ignore_ascii_case(q.trim()))
        {
            self.open = None;
        }
    }
    pub(crate) fn next_goal(
        &mut self,
        minute: u64,
        memory: &Memory,
        curious: bool,
    ) -> Option<Request> {
        if self.pending() {
            return None;
        }
        self.refresh_observations(memory, None);
        let spontaneous = self.goals.is_empty();
        let (question, permit, speaker) = if !spontaneous {
            let goal = self.goals.remove(0);
            (goal.question, goal.permit, Some(""))
        } else if let Some(g) = self.active_gap() {
            if g.triggered_by.is_none() {
                let q = g.question.clone();
                return self.read_observations(q, minute, memory);
            }
            (
                g.question.clone(),
                None,
                super::observations::solo(memory, g).then_some(""),
            )
        } else if curious && let Some(g) = self.library_gap() {
            // Only the question reaches this local check. It carries no
            // grant, speaker history or previous model answer.
            let question = g.question.clone();
            let id = self.reserve(&question, Work::ConsultLibrary);
            return Some(Request {
                selected: false,
                question,
                minute,
                permission: None,
                docs: vec![],
                library: self.library.clone(),
                revision: self.revision,
                background: Some(id),
            });
        } else if curious {
            return self.recall(minute, memory);
        } else {
            return None;
        };
        let id = self.reserve(
            &question,
            if spontaneous {
                Work::Revisit
            } else {
                Work::Assigned
            },
        );
        Some(self.request(&question, minute, memory, speaker, permit, Some(id)))
    }
    /// Before asking someone else, look for a relevant observation once.
    /// No public grants, generated answers or new conversational grade.
    fn recall(&mut self, minute: u64, memory: &Memory) -> Option<Request> {
        let g = self.question_to_ask()?;
        if g.checks > 0
            || !super::observations::solo(memory, g)
            || self
                .findings
                .iter()
                .any(|f| f.minute >= g.opened && f.question.eq_ignore_ascii_case(&g.question))
        {
            return None;
        }
        self.read_observations(g.question.clone(), minute, memory)
    }
    fn read_observations(
        &mut self,
        question: String,
        minute: u64,
        memory: &Memory,
    ) -> Option<Request> {
        let docs: Vec<_> = super::observations::documents(memory, "", &question, true).collect();
        if docs.is_empty() {
            return None;
        }
        let id = self.reserve(&question, Work::Revisit);
        Some(self.observation_request(question, minute, docs, Some(id)))
    }

    fn observation_request(
        &mut self,
        question: String,
        minute: u64,
        docs: Vec<Document>,
        background: Option<u64>,
    ) -> Request {
        self.scheduled(&question);
        Request {
            selected: false,
            question,
            minute,
            docs,
            library: None,
            permission: None,
            revision: self.revision,
            background,
        }
    }

    /// A previous finding can remind us where to look. Reread the
    /// surviving statements, including any newer contradictory evidence.
    /// A stored citation alone cannot bring a forgotten fact back.
    pub(crate) fn revisit_observations(
        &mut self,
        question: &str,
        domain: crate::self_model::Domain,
        minute: u64,
        memory: &Memory,
        speaker: &str,
    ) -> Option<Request> {
        let q = question.trim();
        if !Self::searchable(q, domain) {
            return None;
        }
        let gap = self
            .gaps
            .iter()
            .find(|g| g.question.eq_ignore_ascii_case(q));
        if gap.is_some_and(|g| g.reason == super::Reason::Wrong) {
            return None;
        }
        // An immediate repeat can preempt a scheduled observation check.
        let fresh = gap
            .filter(|g| {
                speaker.is_empty()
                    && g.observation.is_some()
                    && super::observations::solo(memory, g)
            })
            .and_then(|g| g.observation);
        let anchors = self
            .findings
            .iter()
            .rev()
            .filter(|f| {
                f.question.eq_ignore_ascii_case(q)
                    && matches!(f.verdict, Verdict::Supported | Verdict::Conflict)
            })
            .flat_map(|f| &f.citations)
            .filter(|c| {
                matches!(c.origin, Origin::Observation | Origin::Gist)
                    && c.answer.is_some()
                    && !c.truncated
                    && !c.indirect
            })
            .collect::<Vec<_>>();
        if fresh.is_none() && anchors.is_empty() {
            return None;
        }
        let docs = super::observations::documents(memory, speaker, q, true).collect::<Vec<_>>();
        let title = fresh.map(|t| format!("Observation at minute {t}"));
        if !docs.iter().any(|d| {
            title.as_ref() == Some(&d.title)
                || anchors
                    .iter()
                    .any(|c| c.title == d.title && d.text.contains(&c.quote))
        }) {
            return None;
        }
        self.retire_question(q);
        Some(self.observation_request(q.to_owned(), minute, docs, None))
    }
    pub(crate) fn should_check(&self, q: &str, domain: crate::self_model::Domain) -> bool {
        Self::searchable(q, domain)
            && (self.permits.iter().any(|p| p.matches(q)) || self.has_source(q))
    }
    pub(crate) fn should_review(&self, q: &str, domain: crate::self_model::Domain) -> bool {
        Self::searchable(q, domain) && self.has_source(q)
    }
    fn searchable(q: &str, domain: crate::self_model::Domain) -> bool {
        matches!(
            domain,
            crate::self_model::Domain::Knowledge | crate::self_model::Domain::Recall
        ) && validate_question(q).is_ok()
    }
    /// Only a new foreground question can claim a launch-time grant.
    pub(crate) fn take_grant(&mut self, q: &str) -> Option<Permission> {
        self.permits
            .iter()
            .position(|p| p.matches(q))
            .map(|i| self.permits.remove(i))
    }
    fn has_source(&self, question: &str) -> bool {
        if let Some(index) = &self.library
            && self
                .findings
                .iter()
                .rev()
                .find(|f| f.question.eq_ignore_ascii_case(question.trim()))
                .is_some_and(|f| {
                    f.collection == Some(index.stats().fingerprint)
                        && matches!(
                            f.verdict,
                            Verdict::Supported
                                | Verdict::Conflict
                                | Verdict::Ambiguous
                                | Verdict::Mismatch
                                | Verdict::Tentative
                        )
                })
        {
            return true;
        }
        let terms = keywords(question);
        let matches = |text: &str| stems(text).any(|w| terms.contains(&w));
        self.sources
            .iter()
            .any(|d| matches(&d.title) || matches(&d.text))
            || self
                .findings
                .iter()
                .rev()
                .flat_map(|f| &f.citations)
                .any(|c| {
                    matches!(c.origin, Origin::Wikipedia | Origin::EuropePmc)
                        && c.url.is_some()
                        && matches(&c.quote)
                })
    }
    /// A title selection reads only the selected entry. It carries no
    /// earlier conversational observations or permission to search online.
    pub(crate) fn selected_request(&mut self, question: &str, minute: u64) -> Request {
        self.scheduled(question);
        Request {
            question: question.into(),
            minute,
            selected: true,
            library: self.library.clone(),
            permission: None,
            docs: Vec::new(),
            revision: self.revision,
            background: None,
        }
    }
    pub(crate) fn request(
        &mut self,
        q: &str,
        minute: u64,
        memory: &Memory,
        speaker: Option<&str>,
        permission: Option<Permission>,
        background: Option<u64>,
    ) -> Request {
        self.scheduled(q);
        let mut docs = self.sources.clone();
        for f in self.findings.iter().rev() {
            for c in &f.citations {
                if matches!(c.origin, Origin::Wikipedia | Origin::EuropePmc)
                    && c.url.is_some()
                    && !docs.iter().any(|d| d.url == c.url)
                {
                    docs.push(Document {
                        origin: c.origin,
                        title: c.title.clone(),
                        text: c.quote.clone(),
                        url: c.url.clone(),
                    });
                }
            }
        }
        if let Some(who) = speaker {
            docs.extend(super::observations::documents(memory, who, q, false));
        }
        Request {
            selected: false,
            question: q.trim().to_owned(),
            minute,
            permission,
            docs,
            library: self.library.clone(),
            revision: self.revision,
            background,
        }
    }

    pub(crate) fn fresh(&self, f: &Finding) -> bool {
        f.revision == self.revision
            && f.background.is_none_or(|id| {
                self.open
                    .as_ref()
                    .is_some_and(|p| p.ticket == id && p.question == f.question)
            })
    }
    pub fn cancel(&mut self, id: Option<u64>) {
        if id == self.open.as_ref().map(|p| p.ticket) {
            self.open = None;
        }
    }
    pub(crate) fn accept(&mut self, audit: &Audit) -> Option<super::Discovery> {
        let f = audit.finding.as_ref()?;
        if !self.fresh(f) {
            return None;
        }
        let discovery = f
            .background
            .and_then(|_| self.open.as_ref()?.prospect.as_ref())
            .and_then(|p| p.measure(f, &self.findings));
        // Only learn about access to evidence from a completed, current
        // local check. Foreground answers, assigned projects and canceled
        // jobs do not teach these counters. This is never a grade.
        if f.background.is_some()
            && self
                .open
                .as_ref()
                .is_some_and(|p| p.work == Work::ConsultLibrary)
            && let Some(collection) = f.collection
            && self
                .library()
                .is_some_and(|l| l.stats().fingerprint == collection)
            && f.public_topic.is_none()
        {
            let h = self.history.get_or_insert_with(|| History {
                collection,
                availability: Default::default(),
            });
            h.availability
                .record(&f.question, f.verdict == Verdict::Supported);
        }
        self.cancel(f.background);
        if f.background.is_none()
            && let Some(old) = self.resolved_question(&f.question)
        {
            self.dismiss(&old);
        }
        // An unsuccessful independent lookup does not erase the initial
        // uncertainty. It may still be worth asking for a new source.
        let untouched = f.background.is_some()
            && f.collection.is_some()
            && f.verdict == Verdict::Missing
            && self
                .gaps
                .iter()
                .any(|g| g.question.eq_ignore_ascii_case(&f.question));
        if !untouched {
            self.after_search(f, audit.ambiguity);
        }
        if let Some(signature) = f.collection
            && let Some(g) = self
                .gaps
                .iter_mut()
                .find(|g| g.question.eq_ignore_ascii_case(&f.question))
        {
            g.checked_library = Some(signature);
        }
        if self.findings.len() >= RESULTS {
            self.findings.remove(0);
        }
        self.findings.push((**f).clone());
        self.reconcile_cues();
        discovery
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
            Verdict::Ambiguous | Verdict::Tentative | Verdict::Mismatch => Some(f.summary()),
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
