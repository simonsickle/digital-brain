//! Search is independent of the language model. A retrieved statement
//! preserves its source and remains evidence to evaluate.
pub mod index;
pub mod intent;
pub mod library;
pub mod paths;
pub mod reader;
mod refinement;
mod rephrase;
pub use rephrase::Recheck;
pub mod support;

mod agenda;
mod assess;
mod attribution;
pub mod availability;
mod category;
mod chain;
mod clarify;
mod collection;
mod discovery;
pub use discovery::{Discovery, SearchKind};
mod familiarity;
pub use chain::Chain;
pub use familiarity::Familiarity;
mod notebook;
mod observations;
pub(crate) use agenda::RequestKind;
pub use agenda::{Gap, Reason};
mod web;
use crate::{
    Action, Answer, Audit, Evidence, clip,
    cortex::{Context, Cortex, Proposal},
};
use anyhow::{Result, ensure};
pub use notebook::{Goal, Notebook, Permission, validate_question};
use reader::Extractor;
use serde::{Deserialize, Serialize};
pub use web::Web;

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Provider {
    #[default]
    Wikipedia,
    EuropePmc,
    Both,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    Reference,
    Library,
    Dbpedia,
    Observation,
    Gist,
    Wikipedia,
    EuropePmc,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Document {
    pub origin: Origin,
    pub title: String,
    pub text: String,
    pub url: Option<String>,
}

/// Private request. This is never included in the language prompt or checkpoint.
#[derive(Clone, Debug)]
pub struct Request {
    /// The last user turn chose a specific citation, possibly one with
    /// a bare title that is exactly the same as the original subject.
    selected: bool,
    question: String,
    minute: u64,
    permission: Option<Permission>,
    docs: Vec<Document>,
    library: Option<std::sync::Arc<library::Library>>,
    revision: u64,
    background: Option<u64>,
}
impl Request {
    pub fn question(&self) -> &str {
        &self.question
    }
    pub fn public_topic(&self) -> Option<&str> {
        self.permission.as_ref().map(Permission::topic)
    }
    pub(crate) fn background(&self) -> Option<u64> {
        self.background
    }
    pub fn read(&self, model: Option<&Extractor>, web: Option<&Web>) -> Finding {
        let mut docs = self.docs.clone();
        let mut notes = vec![];
        if let Some(grant) = &self.permission {
            if let Some(web) = web {
                if grant.claim() {
                    web.search(grant, &mut docs, &mut notes)
                } else {
                    notes.push("This public search permission has already been used.".into())
                }
            } else {
                notes.push("Public lookup disabled. Use --web to enable approved topics.".into())
            }
        }
        collection::read(self, docs, model, notes)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Supported,
    /// One plausible reading remains below the threshold for an answer.
    Tentative,
    /// Several subjects match the name and the answer can depend on which one was intended.
    Ambiguous,
    /// Another source describes the candidate as a different kind of place.
    Mismatch,
    Related,
    Conflict,
    Missing,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Citation {
    pub origin: Origin,
    pub title: String,
    pub url: Option<String>,
    pub quote: String,
    pub answer: Option<String>,
    pub coverage: f64,
    pub answerable: f64,
    pub exact: Option<f64>,
    pub margin: Option<f32>,
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub indirect: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recheck: Option<Recheck>,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Finding {
    pub minute: u64,
    pub question: String,
    /// Content fingerprint of the particular library consulted. The
    /// operating system path and the resource itself are never saved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collection: Option<u64>,
    pub public_topic: Option<String>,
    pub documents: usize,
    pub verdict: Verdict,
    pub notes: Vec<String>,
    pub citations: Vec<Citation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain: Option<Chain>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub connections: Vec<paths::Connection>,
    #[serde(skip)]
    pub(crate) revision: u64,
    #[serde(skip)]
    pub(crate) background: Option<u64>,
}
impl Finding {
    pub fn validate(&self) -> Result<()> {
        use notebook::valid_text;
        validate_question(&self.question)?;
        ensure!(
            self.citations.len() <= 3
                && self.connections.len() <= 3
                && self.notes.len() <= 8
                && self.notes.iter().all(|s| valid_text(s, 240)),
            "invalid research report"
        );
        if let Some(t) = &self.public_topic {
            Permission::new(t, Provider::Wikipedia)?;
        }
        if let Some(c) = &self.chain {
            c.validate(self)?;
        }
        for connection in &self.connections {
            connection.validate(&self.citations)?;
        }
        for (i, s) in self.citations.iter().enumerate() {
            if let Some(recheck) = &s.recheck {
                let q = self
                    .chain
                    .as_ref()
                    .map_or(self.question.as_str(), |c| c.question_for(i));
                recheck.validate(q, s)?;
            }
            if s.indirect {
                ensure!(
                    i != 0
                        && s.answer.is_none()
                        && s.margin.is_none()
                        && s.exact.is_none()
                        && self.connections.iter().any(|l| l.from == i || l.to == i),
                    "an indirect lead must have a source connection and cannot assert an answer"
                );
            }
            ensure!(
                valid_text(&s.title, 160)
                    && valid_text(&s.quote, 480)
                    && web::valid_url(s.origin, s.url.as_deref())
                    && s.answer
                        .as_ref()
                        .is_none_or(|v| valid_text(v, 200) && s.quote.contains(v))
                    && [s.coverage, s.answerable, s.exact.unwrap_or(0.)]
                        .iter()
                        .all(|v| (0.0..=1.).contains(v))
                    && s.margin.is_none_or(f32::is_finite),
                "invalid citation"
            );
        }
        ensure!(
            !matches!(self.verdict, Verdict::Supported | Verdict::Tentative)
                || self.citations.first().is_some_and(|c| c.answer.is_some()),
            "missing extract"
        );
        if matches!(self.verdict, Verdict::Mismatch) {
            ensure!(
                self.collection.is_some()
                    && self.chain.is_none()
                    && self.connections.is_empty()
                    && self.citations.iter().all(|c| c.origin == Origin::Dbpedia
                        && c.url.is_some()
                        && c.answer.is_none()
                        && c.exact.is_none()
                        && c.margin.is_none()
                        && !c.indirect
                        && !c.truncated
                        && c.recheck.is_none())
                    && category::explanation(self).is_some(),
                "invalid category check"
            );
        }
        if matches!(self.verdict, Verdict::Tentative | Verdict::Ambiguous) {
            ensure!(
                self.collection.is_some()
                    && self.chain.is_none()
                    && self.citations.iter().all(|c| c.origin == Origin::Dbpedia
                        && c.exact.is_some() == c.margin.is_some()
                        && !c.indirect
                        && !c.truncated
                        && c.recheck.is_none()),
                "invalid archive reading"
            );
            if self.verdict == Verdict::Tentative {
                ensure!(
                    self.citations.len() == 1
                        && self.citations[0]
                            .exact
                            .is_some_and(|p| (library::answers::LEAD..library::answers::THRESHOLD)
                                .contains(&p)),
                    "invalid tentative reading"
                );
            } else {
                ensure!(
                    (2..=3).contains(&self.citations.len())
                        && self
                            .citations
                            .iter()
                            .enumerate()
                            .all(|(i, c)| c.answer.is_none()
                                && self.citations[..i].iter().all(|seen| seen.url != c.url)),
                    "missing alternatives"
                );
            }
        }
        Ok(())
    }
    pub fn summary(&self) -> String {
        if let Some(chain) = &self.chain
            && let Some(text) = chain.summary(self)
        {
            return text;
        }
        let Some(first) = self.citations.first() else {
            return "I couldn’t find evidence for that question. I need a relevant source or a more specific observation.".into();
        };
        let line = match self.verdict {
            Verdict::Supported => format!(
                "{} [1] — {}",
                first.answer.as_deref().unwrap_or(""),
                first.title
            ),
            Verdict::Tentative => format!(
                "My best lead is “{}” [1] from {}. I need another source to check it.",
                first.answer.as_deref().unwrap_or(""),
                first.title
            ),
            Verdict::Ambiguous => self.clarification(),
            Verdict::Mismatch => category::explanation(self)
                .unwrap_or_else(|| "I need another source for this kind of answer.".into()),
            Verdict::Related => format!(
                "I found related material, but I’m unsure it answers the question. [1] {} — “{}”",
                first.title, first.quote
            ),
            Verdict::Missing => "I need another source.".into(),
            Verdict::Conflict => {
                let mut s =
                    "The sources appear to disagree. I need an independent check.".to_string();
                for (i, c) in self.citations.iter().enumerate().take(2) {
                    s.push_str(&format!(
                        " [{}] {} — “{}”",
                        i + 1,
                        clip(&c.title, 72),
                        clip(c.answer.as_deref().unwrap_or(&c.quote), 220)
                    ));
                }
                s
            }
        };
        line.replace(['\r', '\t'], " ")
    }
}

pub(crate) fn investigate(
    cortex: &dyn Cortex,
    request: &Request,
    action: Action,
) -> Result<Answer> {
    let Some(finding) = cortex.lookup(request)? else {
        return Ok(Answer {
            proposal: Proposal {
                action,
                reply: String::new(),
            },
            audit: Audit::new("pending", Evidence::Deferred, 0),
        });
    };
    finding.validate()?;
    let evidence = if finding.verdict == Verdict::Supported {
        Evidence::Cited
    } else {
        Evidence::Insufficient
    };
    let mut audit = Audit::new("research", evidence, 0);
    audit.checks = finding.notes.clone();
    let reply = finding.summary();
    audit.finding = Some(Box::new(finding));
    Ok(Answer {
        proposal: Proposal { action, reply },
        audit,
    })
}

/// Attach optional read-only resources to any language cortex. The
/// network client receives a bounded public topic, never the chat context.
pub struct Equipped {
    pub inner: Box<dyn Cortex + Sync>,
    pub reader: Option<Extractor>,
    pub web: Option<Web>,
}
impl Cortex for Equipped {
    fn ambiguity(&self, question: &str) -> Option<intent::Estimate> {
        intent::estimate(question, self.reader.as_ref())
    }
    fn resources(&self) -> (bool, bool) {
        (self.reader.is_some(), self.web.is_some())
    }
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn source(&self, c: &Context) -> &str {
        self.inner.source(c)
    }
    fn answered_by<'a>(&'a self, c: &Context, audit: &'a Audit) -> &'a str {
        if audit.finding.is_some() {
            "research"
        } else {
            self.inner.answered_by(c, audit)
        }
    }
    fn propose(&self, c: &Context) -> Result<Proposal> {
        self.inner.propose(c)
    }
    fn infer(&self, c: &Context) -> Result<Answer> {
        self.inner.infer(c)
    }
    fn lookup(&self, request: &Request) -> Result<Option<Finding>> {
        Ok(Some(request.read(self.reader.as_ref(), self.web.as_ref())))
    }
}
