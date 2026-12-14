//! A bounded model of a narrated scene. Beliefs are evidence-indexed records,
//! not a copy of the latest world state. These stories do not assert facts
//! about the real user. A private message can change a belief without moving
//! an object, and a move can change a location without updating every belief.
use crate::deduction::Deduction;
use anyhow::{Context, Result, ensure};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::LazyLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PerspectiveMode {
    /// Everyone sees every location or relocation, even from another room.
    AllSee,
    /// Keep each person's view but project it onto everyone else.
    Projection,
    /// Distinct first and second order estimates.
    Witnesses,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Basis {
    Seen,
    Told,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Belief {
    pub at: String,
    pub event: u64,
    pub basis: Basis,
}
type View = BTreeMap<String, Belief>;
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Person {
    pub room: Option<String>,
    pub own: View,
    pub others: BTreeMap<String, View>,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Object {
    pub room: String,
    pub first: Belief,
    pub current: Belief,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Story {
    pub event: u64,
    pub people: BTreeMap<String, Person>,
    pub objects: BTreeMap<String, Object>,
    #[serde(default)]
    pub reflected: u64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Question {
    Initial(String),
    Current(String),
    Own {
        who: String,
        object: String,
    },
    Other {
        who: String,
        other: String,
        object: String,
    },
}
impl Question {
    pub fn object(&self) -> &str {
        match self {
            Self::Initial(k)
            | Self::Current(k)
            | Self::Own { object: k, .. }
            | Self::Other { object: k, .. } => k,
        }
    }
    fn perspective(&self) -> String {
        match self {
            Self::Initial(_) => "initial location".into(),
            Self::Current(_) => "latest location".into(),
            Self::Own { who, .. } => format!("{who}'s view"),
            Self::Other { who, other, .. } => format!("{who}'s estimate of {other}'s view"),
        }
    }
}
fn normalize(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}
impl Story {
    fn person(&mut self, name: &str) -> Result<&mut Person> {
        ensure!(
            self.people.len() < 8 || self.people.contains_key(name),
            "at most eight characters"
        );
        Ok(self.people.entry(name.to_owned()).or_default())
    }
    /// If there are multiple rooms, an unqualified public statement refers
    /// to the unique group present together. Otherwise ask for the room.
    fn scene(&self) -> Result<String> {
        let mut rooms: BTreeMap<&str, usize> = BTreeMap::new();
        for person in self.people.values() {
            if let Some(room) = &person.room {
                *rooms.entry(room).or_default() += 1;
            }
        }
        if rooms.len() > 1 {
            rooms.retain(|_, n| *n > 1);
        }
        ensure!(
            rooms.len() == 1,
            "specify the room where the object is visible"
        );
        Ok(rooms.first_key_value().unwrap().0.to_string())
    }
    /// Mutual observation. An absent person does not learn a later move
    /// merely because the narrator knows about it.
    fn observe(&mut self, key: &str, mode: PerspectiveMode) {
        let object = &self.objects[key];
        let view = Belief {
            at: object.current.at.clone(),
            event: self.event,
            basis: Basis::Seen,
        };
        let witnesses = self
            .people
            .iter()
            .filter(|(_, p)| {
                mode == PerspectiveMode::AllSee || p.room.as_ref() == Some(&object.room)
            })
            .map(|(k, _)| k.clone())
            .collect::<Vec<_>>();
        for name in &witnesses {
            let p = self.people.get_mut(name).unwrap();
            p.own.insert(key.to_string(), view.clone());
            if mode != PerspectiveMode::Projection {
                for other in &witnesses {
                    if other != name {
                        p.others
                            .entry(other.clone())
                            .or_default()
                            .insert(key.to_string(), view.clone());
                    }
                }
            }
        }
    }

    fn apply(&mut self, line: &str, mode: PerspectiveMode) -> Result<()> {
        static VISIT: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(
                r"^([a-z][a-z0-9_-]{0,31}) (entered|is in|was in|left|exited) (?:the )?([a-z][a-z0-9_-]{0,31})$",
            )
            .unwrap()
        });
        static PLACE: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"^(?:the |a |an )?([a-z][a-z0-9_-]{0,31}) (?:is|was|are|were) in (?:the |a |an )?([a-z][a-z0-9_-]{0,31})(?: in (?:the )?([a-z][a-z0-9_-]{0,31}))?$").unwrap()
        });
        static MOVE: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"^([a-z][a-z0-9_-]{0,31}) (?:moved|put|placed) (?:the )?([a-z][a-z0-9_-]{0,31}) (?:in|into|to) (?:the |a |an )?([a-z][a-z0-9_-]{0,31})$").unwrap()
        });
        static TELL: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"^([a-z][a-z0-9_-]{0,31}) (?:privately )?told ([a-z][a-z0-9_-]{0,31}) (?:that )?(?:the )?([a-z][a-z0-9_-]{0,31}) (?:is|was|are|were) in (?:the )?([a-z][a-z0-9_-]{0,31})$").unwrap()
        });
        static OPINION: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"^[a-z][a-z0-9_-]{0,31} (?:likes|loves|dislikes|hates) (?:the )?[a-z][a-z0-9_-]{0,31}$").unwrap()
        });
        self.event = self.event.checked_add(1).context("story clock exhausted")?;
        if let Some(c) = VISIT.captures(line)
            && !(matches!(&c[2], "is in" | "was in") && self.objects.contains_key(&c[1]))
        {
            let person = self.person(&c[1])?;
            if matches!(&c[2], "entered" | "is in" | "was in") {
                person.room = Some(c[3].to_string());
                let visible = self
                    .objects
                    .iter()
                    .filter(|(_, x)| x.room == c[3])
                    .map(|(k, _)| k.clone())
                    .collect::<Vec<_>>();
                for key in visible {
                    self.observe(&key, mode);
                }
            } else {
                ensure!(
                    person.room.as_deref() == Some(&c[3]),
                    "exit from an unoccupied room"
                );
                person.room = None;
            }
        } else if let Some(c) = PLACE.captures(line) {
            let room = match c.get(3) {
                Some(room) => room.as_str().to_string(),
                None => self.scene()?,
            };
            self.locate(&c[1], &c[2], room, mode)?;
        } else if let Some(c) = MOVE.captures(line) {
            let room = self
                .people
                .get(&c[1])
                .and_then(|v| v.room.clone())
                .context("actor needs a room")?;
            if let Some(item) = self.objects.get(&c[2]) {
                ensure!(item.room == room, "actor cannot reach the object");
            }
            self.locate(&c[2], &c[3], room, mode)?;
        } else if let Some(c) = TELL.captures(line) {
            let (from, to, key) = (&c[1], &c[2], &c[3]);
            ensure!(
                from != to && self.objects.contains_key(key),
                "need two people and a known object"
            );
            // Private, trusted communication. The speaker can be mistaken
            // or misleading. Their utterance cannot change their own view.
            let claim = Belief {
                at: c[4].to_string(),
                event: self.event,
                basis: Basis::Told,
            };
            let target = self.person(to)?;
            target.own.insert(key.to_string(), claim.clone());
            target
                .others
                .entry(from.to_string())
                .or_default()
                .insert(key.to_string(), claim.clone());
            self.person(from)?
                .others
                .entry(to.to_string())
                .or_default()
                .insert(key.to_string(), claim);
        } else {
            ensure!(OPINION.is_match(line), "unrecognized event");
        }
        Ok(())
    }
    fn locate(&mut self, key: &str, at: &str, room: String, mode: PerspectiveMode) -> Result<()> {
        let location = Belief {
            at: at.to_owned(),
            event: self.event,
            basis: Basis::Seen,
        };
        ensure!(
            self.objects.contains_key(key) || self.objects.len() < 16,
            "at most sixteen objects"
        );
        let object = self
            .objects
            .entry(key.to_string())
            .or_insert_with(|| Object {
                room: room.clone(),
                first: location.clone(),
                current: location.clone(),
            });
        object.current = location;
        object.room = room;
        self.observe(key, mode);
        Ok(())
    }
    /// Apply a batch atomically. There is no learning from an ignored or
    /// unsupported clause, no partial move and no assignment from a query.
    pub fn extend(&mut self, events: &str, mode: PerspectiveMode) -> Result<()> {
        ensure!(
            events.len() <= 4096 && !events.trim().is_empty(),
            "expected a short story"
        );
        let text = normalize(events);
        let mut next = self.clone();
        for (i, part) in text.trim_end_matches('.').split(['.', ';']).enumerate() {
            ensure!(i < 48, "at most 48 events per batch");
            next.apply(part.trim(), mode)
                .with_context(|| format!("event {}", i + 1))?;
        }
        *self = next;
        Ok(())
    }
    pub fn answer(&self, q: &Question, mode: PerspectiveMode) -> Option<&Belief> {
        match q {
            Question::Initial(key) => Some(&self.objects.get(key)?.first),
            Question::Current(key) => Some(&self.objects.get(key)?.current),
            Question::Own { who, object } => self.people.get(who)?.own.get(object),
            Question::Other { who, other, object } => {
                let p = self.people.get(who)?;
                if mode == PerspectiveMode::Projection || who == other {
                    p.own.get(object)
                } else {
                    p.others.get(other)?.get(object)
                }
            }
        }
    }
}

pub fn question(input: &str) -> Option<Question> {
    static WHERE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^where (is|was|are|were) (?:the )?([a-z][a-z0-9_-]{0,31})( really| now| at the beginning| initially| at first)?$").unwrap()
    });
    static FIRST: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^where (?:will|would|does) ([a-z][a-z0-9_-]{0,31}) (?:look|search) for (?:the )?([a-z][a-z0-9_-]{0,31})$").unwrap()
    });
    static THINKS: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^where (?:does|would) ([a-z][a-z0-9_-]{0,31}) (?:think|believe) (?:that )?(?:the )?([a-z][a-z0-9_-]{0,31}) (?:is|was|are|were)$").unwrap()
    });
    static NESTED: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^where (?:does|would) ([a-z][a-z0-9_-]{0,31}) (?:think|believe) (?:that )?([a-z][a-z0-9_-]{0,31}) (?:(?:will |would )?(?:look|search)|looks|searches) for (?:the )?([a-z][a-z0-9_-]{0,31})$").unwrap()
    });
    let normalized = normalize(input);
    let text = normalized.strip_suffix('?')?;
    if let Some(c) = WHERE.captures(text) {
        let past = matches!(&c[1], "was" | "were");
        return match (past, c.get(3).map(|s| s.as_str())) {
            (true, Some(" at the beginning" | " initially" | " at first")) => {
                Some(Question::Initial(c[2].into()))
            }
            (false, None | Some(" now" | " really")) => Some(Question::Current(c[2].into())),
            _ => None,
        };
    }
    if let Some(c) = FIRST.captures(text).or_else(|| THINKS.captures(text)) {
        return Some(Question::Own {
            who: c[1].into(),
            object: c[2].into(),
        });
    }
    let c = NESTED.captures(text)?;
    Some(Question::Other {
        who: c[1].into(),
        other: c[2].into(),
        object: c[3].into(),
    })
}

impl Story {
    fn explain(&self, q: &Question, mode: PerspectiveMode) -> Deduction {
        let (reply, check) = if let Some(b) = self.answer(q, mode) {
            let basis = match b.basis {
                Basis::Seen => "Observation",
                Basis::Told => "Private report",
            };
            (
                b.at.clone(),
                format!(
                    "{basis} at event {} supports {} for the {}. Assumes that people see contents on entry and trust private reports.",
                    b.event,
                    q.perspective(),
                    q.object()
                ),
            )
        } else {
            (
                "Unknown. There is no recorded observation or report for that perspective.".into(),
                format!("No evidence for {} on the {}.", q.perspective(), q.object()),
            )
        };
        Deduction {
            route: "perspective".into(),
            reply,
            check,
        }
    }
    /// A discrepancy is only a reason to reflect, never an event in the story.
    pub(crate) fn discrepancy(&self) -> Option<String> {
        if self.reflected >= self.event {
            return None;
        }
        for (name, p) in &self.people {
            for (key, view) in &p.own {
                let current = self.objects.get(key)?;
                if view.at != current.current.at
                    && view.event.max(current.current.event) > self.reflected
                {
                    let mut label = name.clone();
                    label.get_mut(..1)?.make_ascii_uppercase();
                    return Some(format!(
                        "In the story, {label} may look for the {key} in the {}. I have it in the {}. I should check what {label} saw or was told before assuming we agree.",
                        view.at, current.current.at
                    ));
                }
            }
        }
        None
    }
}
/// Solve a complete story without changing a previously tracked one.
pub fn solve_text(input: &str, mode: PerspectiveMode) -> Option<Deduction> {
    if input.len() > 4096 || !input.trim_end().ends_with('?') || !input.contains('.') {
        return None;
    }
    let (events, ask) = input.rsplit_once('.')?;
    let q = question(ask)?;
    let mut story = Story::default();
    story.extend(events, mode).ok()?;
    if !story.objects.contains_key(q.object()) {
        return None;
    }
    Some(story.explain(&q, mode))
}

impl crate::Brain {
    /// Only process an explicit story command *after* semantic admission.
    /// No side effects from imagined, recalled or model-generated material.
    pub(crate) fn story_input(&mut self, c: &crate::cortex::Context) -> Option<crate::Answer> {
        use crate::{Action, Answer, Audit, Evidence, cortex::Proposal};
        if c.autonomous || c.preferred == Action::Orient {
            return None;
        }
        let text = c.input.trim().to_ascii_lowercase();
        let mode = PerspectiveMode::Witnesses;
        let (reply, audit) = if let Some(q) = text.strip_prefix("in the story, ").and_then(question)
        {
            let d = self.story.explain(&q, mode);
            let e = if self.story.answer(&q, mode).is_some() {
                Evidence::Exact
            } else {
                Evidence::Insufficient
            };
            (d.reply, Audit::new("perspective", e, 0).checked(d.check))
        } else {
            let (mut next, events) = if let Some(events) = text.strip_prefix("story:") {
                (Story::default(), events)
            } else {
                let events = text.strip_prefix("continue story:")?;
                (self.story.clone(), events)
            };
            let (events, ask) = if let Some((body, ask)) = events.rsplit_once('.')
                && let Some(q) = question(ask)
            {
                (body, Some(q))
            } else {
                (events, None)
            };
            match next.extend(events, mode) {
                Ok(()) => {
                    self.story = next;
                    if let Some(q) = ask {
                        let d = self.story.explain(&q, mode);
                        let evidence = if self.story.answer(&q, mode).is_some() {
                            Evidence::Exact
                        } else {
                            Evidence::Insufficient
                        };
                        (
                            d.reply,
                            Audit::new("perspective", evidence, 0).checked(d.check),
                        )
                    } else {
                        (
                            format!(
                                "The story now has {} {} and {} {}.",
                                self.story.people.len(),
                                if self.story.people.len() == 1 {
                                    "person"
                                } else {
                                    "people"
                                },
                                self.story.objects.len(),
                                if self.story.objects.len() == 1 {
                                    "object"
                                } else {
                                    "objects"
                                }
                            ),
                            Audit::new("story", Evidence::Exact, 0).checked(
                                "Recorded the supplied events separately from real observations.",
                            ),
                        )
                    }
                }
                Err(error) => (
                    format!("I preserved the existing story. Please clarify {error:#}."),
                    Audit::new("story", Evidence::Insufficient, 0).checked("No events applied."),
                ),
            }
        };
        Some(Answer {
            proposal: Proposal {
                action: c.preferred,
                reply,
            },
            audit,
        })
    }
}
