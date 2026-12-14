//! Estimate who experienced a reported event before interpreting its effect.
//! Explicit sensory measurements always take precedence over text guesses.
use serde::{Deserialize, Serialize};
pub mod tone;
pub mod train;
pub use tone::{Listener, ToneReport};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Subject {
    Speaker,
    Other,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Situation {
    Bereavement,
    Separation,
    Setback,
    Embarrassment,
    Distress,
    Celebration,
    Pleasant,
    Unpleasant,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Expression {
    pub subject: Subject,
    pub situation: Situation,
    pub intensity: f64,
}
impl Expression {
    pub(crate) fn valence(self) -> f64 {
        let perspective = if self.subject == Subject::Speaker {
            1.
        } else {
            0.58
        };
        let sign = if matches!(self.situation, Situation::Celebration | Situation::Pleasant) {
            1.
        } else {
            -1.
        };
        sign * self.intensity * perspective
    }

    pub(crate) fn reply(self) -> &'static str {
        if self.subject == Subject::Other {
            return match self.situation {
                Situation::Celebration | Situation::Pleasant => {
                    "That sounds like good news for them."
                }
                Situation::Bereavement => {
                    "That sounds like a difficult loss. How is everyone coping?"
                }
                _ => "How are they doing? Is there a way you’d like to support them?",
            };
        }
        match self.situation {
            Situation::Bereavement => {
                "I’m sorry for your loss. If you’d like to talk about them, I’m listening."
            }
            Situation::Separation => "What do you miss most about them?",
            Situation::Embarrassment => {
                "That sounds uncomfortable. How did the people around you react?"
            }
            Situation::Setback => {
                "That sounds frustrating. What happened just before it went wrong?"
            }
            Situation::Distress => "That sounds hard. Would it help to talk through what happened?",
            Situation::Celebration => "I’m glad to hear it. What part meant the most to you?",
            Situation::Pleasant => "That sounds like a bright spot. What stood out to you?",
            Situation::Unpleasant => "That sounds difficult. Am I reading it right?",
        }
    }
}

const PEOPLE: &str = "mother mom mum father dad papa parent parents grandmother grandma nana grandfather grandpa grandparents son daughter child baby brother sister sibling friend friends neighbor neighbour colleague cousin aunt uncle partner spouse husband wife boyfriend girlfriend mentor teacher relative family dog cat pet puppy kitten hamster horse bird someone somebody loved";
fn member(s: &str, group: &str) -> bool {
    group.split_ascii_whitespace().any(|w| w == s)
}
fn any(words: &[&str], group: &str) -> bool {
    words.iter().any(|w| member(w, group))
}
fn contains(words: &[&str], phrase: &[&str]) -> bool {
    words.windows(phrase.len()).any(|w| w == phrase)
}

// Only a small set of English constructions is interpreted. An undetermined
// loss must not create a durable autobiographical grief trace by default.
pub(crate) fn interpret(s: &mut crate::Stimulus) {
    let raw = s.text.to_ascii_lowercase();
    let words: Vec<&str> = raw
        .split(|c: char| !c.is_alphanumeric())
        .filter(|x| !x.is_empty())
        .collect();
    let w = &words[..];
    let first = w.first().copied().unwrap_or("");
    let named = |p: &[&str]| any(p, PEOPLE);
    let cue = |group: &str| w.iter().position(|v| member(v, group));
    let loss = cue("lost died dead grieving bereaved grief bereavement")
        .or_else(|| contains(w, &["passed", "away"]).then(|| cue("passed").unwrap()));
    let embarrassment = cue("cringe cringey embarrassing embarrassed awkward humiliated mortified");
    let separation = cue("miss missing");
    let distress = cue(
        "sad lonely anxious devastated depressed miserable heartbroken overwhelmed upset exhausted ashamed frustrated",
    );
    let celebration = cue("won happy excited proud thrilled delighted");
    let Some(position) = loss
        .or(embarrassment)
        .or(separation)
        .or(distress)
        .or(celebration)
    else {
        return;
    };
    let before = &w[..position];
    let after = &w[position + 1..];
    let prefix = &before[before.len().saturating_sub(5)..];
    let unasserted = member(
        first,
        "if imagine suppose pretend translate write define explain who when what why did has have would will could can should",
    ) || any(prefix, "if never not neither pretend")
        || contains(prefix, &["didn", "t"])
        || contains(prefix, &["wasn", "t"])
        || contains(prefix, &["hasn", "t"])
        || contains(prefix, &["isn", "t"])
        || contains(prefix, &["hadn", "t"])
        || contains(prefix, &["haven", "t"])
        || contains(w, &["in", "the", "story"]);
    if unasserted {
        if any(w, "friend") && !any(w, "love thanks kind grateful") {
            s.social = s.social.min(0.);
        }
        if !any(w, "great success wonderful") {
            s.reward = 0.;
        }
        return;
    }
    // The affected person and the owner of the thing lost may differ.
    // "My sister lost her keys" is about her. "My sister died" is a loss
    // for the speaker. Preserve the most local explicit addressee.
    let directed = prefix
        .iter()
        .rev()
        .find(|v| member(v, "i my me he she his her their they we our you your"))
        .is_some_and(|v| member(v, "you your"));
    let subject = if directed {
        None
    } else if named(prefix)
        && !member(w[position], "died dead passed")
        && !contains(prefix, &["i", "am"])
        && !contains(prefix, &["i", "feel"])
    {
        Some(Subject::Other)
    } else if any(prefix, "i my me we our") || (before.is_empty() && after.first() == Some(&"my")) {
        Some(Subject::Speaker)
    } else if any(prefix, "she he her him his they them their") || named(prefix) {
        Some(Subject::Other)
    } else {
        None
    };
    let mut hear = |who: Subject, situation: Situation, intensity: f64| {
        // A word such as "friend" in a description of someone else is
        // not praise or rejection directed at the listener.
        s.social = 0.;
        s.reward = 0.;
        s.obstacle = 0.;
        s.expression = Some(Expression {
            subject: who,
            situation,
            intensity,
        });
    };
    if loss.is_some() {
        let lost = w[position] == "lost";
        let person = if lost {
            let object = &after[..after.len().min(5)];
            !any(&object[..object.len().min(1)], "to at in against") && named(object)
        } else {
            named(prefix) || member(w[position], "grieving grief bereaved bereavement")
        };
        let figurative = any(
            w,
            "laughing game games batteries battery phone laptop computer tablet keys key wallet connection internet signal match contest competition job train bus bet password file data",
        ) || contains(w, &["lost", "touch"])
            || contains(w, &["lost", "contact"])
            || (lost && any(after, "crowd station store mall race temporarily"));
        let bereavement = person && !figurative;
        let shared = directed || any(prefix, "we our");
        if bereavement && shared {
            s.loss = 0.83;
            s.social = 0.;
        } else if bereavement {
            hear(
                subject.unwrap_or(Subject::Other),
                Situation::Bereavement,
                0.92,
            );
        } else if let Some(who) = subject {
            hear(who, Situation::Setback, 0.45);
        }
    } else if embarrassment.is_some() {
        if let Some(who) = subject
            && (member(w[position], "embarrassed mortified humiliated")
                || any(prefix, "feel felt was am myself m")
                || contains(w, &["my", "joke"]))
        {
            hear(who, Situation::Embarrassment, 0.73);
        } else {
            s.embarrassment = 0.84;
            s.social = -0.5;
        }
    } else if let Some(who) = subject {
        if separation.is_some() && (named(after) || any(after, "them her him you")) {
            hear(who, Situation::Separation, 0.62);
        } else if distress.is_some() {
            hear(who, Situation::Distress, 0.76);
        } else if celebration.is_some() && !any(after, "you your") {
            hear(who, Situation::Celebration, 0.79);
        }
    }
}
