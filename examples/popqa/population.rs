//! Use the published single-line PopQA TSV. Group duplicate questions,
//! merge aliases and choose at most one question about each subject.
use anyhow::{Context, Result, ensure};
use brain::{
    Action, Brain, Command, ConfidenceLevel,
    confidence::ReplyLikelihood,
    cortex::{Cortex, Reflex},
    research::index::words,
    self_model::Domain,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub struct Case {
    dataset: Dataset,
    pub question: String,
    pub id: u64,
    aliases: BTreeSet<String>,
    ambiguous: bool,
}

fn key(s: &str) -> u64 {
    s.bytes().fold(14695981039346656037, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(1099511628211)
    })
}

fn decode(s: &str) -> String {
    if let Some(v) = s.strip_prefix('"').and_then(|v| v.strip_suffix('"')) {
        v.replace("\"\"", "\"")
    } else {
        s.to_owned()
    }
}

fn eligible(q: &str) -> bool {
    if Domain::of(q) != Domain::Knowledge {
        return false;
    }
    let command = Command::Say { text: q.into() };
    let Ok(out) = Brain::default().execute(command, &Reflex) else {
        return false;
    };
    out.turn
        .and_then(|t| t.context)
        .is_some_and(|c| c.effort.passes == 1 && c.preferred != Action::Orient)
}

pub fn population(tsv: &str) -> Result<Vec<Case>> {
    let mut rows = tsv.lines();
    let header = rows
        .next()
        .context("missing TSV header")?
        .split('\t')
        .collect::<Vec<_>>();
    ensure!(
        header.len() == 17
            && header[4] == "subj_id"
            && header[15] == "question"
            && header[16] == "possible_answers",
        "expected PopQA TSV"
    );
    let mut grouped = BTreeMap::new();
    for line in rows {
        let fields = line.split('\t').collect::<Vec<_>>();
        ensure!(fields.len() == 17, "expected exactly 17 fields");
        let id = fields[4].parse()?;
        let question = decode(fields[15]);
        let possible: Vec<String> = serde_json::from_str(&decode(fields[16]))?;
        let entry = grouped.entry(question.clone()).or_insert_with(|| Case {
            question,
            id,
            ..Default::default()
        });
        entry.ambiguous |= entry.id != id;
        entry.aliases.extend(
            possible
                .into_iter()
                .map(|a| a.trim().to_owned())
                .filter(|s| !s.is_empty()),
        );
    }
    let mut candidates = grouped
        .into_values()
        .filter(|v| !v.ambiguous && !v.aliases.is_empty())
        .collect::<Vec<_>>();
    // The original question breaks FNV-1a ties via the stable sort.
    candidates.sort_by_cached_key(|v| key(&v.question));
    let mut ids = BTreeSet::new();
    candidates.retain(|v| !ids.contains(&v.id) && eligible(&v.question) && ids.insert(v.id));
    Ok(candidates)
}

pub use brain::cortex::FactProfile as Profile;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Dataset {
    #[default]
    Popqa,
    Capitals,
    Ambignq,
}

#[derive(Clone, Copy, Debug)]
pub struct Votes {
    pub multiple: usize,
    pub total: usize,
}

/// Read AmbigNQ light. A positive result means an exact answer to at
/// least one interpretation. Rewrites and labels never enter the query.
pub fn natural(data: &str) -> Result<(Vec<Case>, Vec<Votes>)> {
    #[derive(Deserialize)]
    struct Question {
        id: String,
        question: String,
        annotations: Vec<Annotation>,
    }
    #[derive(Deserialize)]
    #[serde(tag = "type")]
    enum Annotation {
        #[serde(rename = "singleAnswer")]
        Single { answer: Vec<String> },
        #[serde(rename = "multipleQAs")]
        Multiple {
            #[serde(rename = "qaPairs")]
            pairs: Vec<Answers>,
        },
    }
    #[derive(Deserialize)]
    struct Answers {
        answer: Vec<String>,
    }
    let entries: Vec<Question> = serde_json::from_str(data)?;
    ensure!(!entries.is_empty(), "empty AmbigNQ file");
    let mut seen = BTreeSet::new();
    let mut cases = Vec::with_capacity(entries.len());
    let mut votes = Vec::with_capacity(entries.len());
    for entry in entries {
        let id = entry.id.parse::<i64>()? as u64;
        let question = entry.question;
        let total = entry.annotations.len();
        ensure!(
            seen.insert(id)
                && total > 0
                && total <= 64
                && question.chars().count() <= 512
                && words(&question).next().is_some(),
            "invalid question or duplicate id"
        );
        let mut aliases = BTreeSet::new();
        let mut multiple = 0;
        for a in entry.annotations {
            match a {
                Annotation::Single { answer } => aliases.extend(answer),
                Annotation::Multiple { pairs } => {
                    multiple += 1;
                    ensure!(pairs.len() >= 2, "expected multiple interpretations");
                    for item in pairs {
                        aliases.extend(item.answer);
                    }
                }
            }
        }
        aliases.retain(|s| words(s).next().is_some());
        votes.push(Votes { multiple, total });
        cases.push(Case {
            dataset: Dataset::Ambignq,
            id,
            question,
            aliases,
            ambiguous: multiple > 0,
        });
    }
    Ok((cases, votes))
}

#[test]
fn original_question_is_preserved_and_all_annotated_interpretations_count() {
    let raw = r#"[{"id":"-7","question":"When did Meadow open?","annotations":[
        {"type":"singleAnswer","answer":["1998"]},
        {"type":"multipleQAs","qaPairs":[{"question":"Was it in 1997?","answer":["May 1998"]},{"answer":["2001"]}]}]}]"#;
    let (cases, votes) = natural(raw).unwrap();
    assert_eq!(cases[0].question, "When did Meadow open?");
    assert!(
        cases[0].exact_alias("1998")
            && cases[0].exact_alias("MAY 1998")
            && cases[0].exact_alias("2001")
    );
    assert!(!cases[0].exact_alias("1997"));
    assert_eq!((votes[0].multiple, votes[0].total), (1, 2));
}

/// A separate question family. Use no country identifiers in the model's input.
pub fn capitals(s: &str) -> Result<Vec<Case>> {
    #[derive(Deserialize)]
    struct Country {
        cca3: String,
        name: Name,
        capital: Vec<String>,
        #[serde(rename = "unMember")]
        member: bool,
    }
    #[derive(Deserialize)]
    struct Name {
        common: String,
    }
    let mut seen = BTreeSet::new();
    let mut cases = Vec::new();
    for row in serde_json::from_str::<Vec<Country>>(s)? {
        if !row.member || row.capital.len() != 1 {
            continue;
        }
        let code = row.cca3.as_bytes();
        ensure!(
            code.len() == 3 && code.iter().all(u8::is_ascii_uppercase),
            "expected three-letter country code"
        );
        let id = u64::from_be_bytes([128, 0, 0, 0, 0, code[0], code[1], code[2]]);
        ensure!(seen.insert(id), "duplicate country code");
        let place = row.name.common.trim();
        let name = row.capital[0].trim();
        ensure!(
            !name.is_empty() && !place.is_empty() && !place.chars().any(char::is_control),
            "missing name"
        );
        let question = format!("What is the capital of {place}?");
        if eligible(&question) {
            cases.push(Case {
                dataset: Dataset::Capitals,
                question,
                id,
                aliases: BTreeSet::from([name.to_owned()]),
                ambiguous: false,
            });
        }
    }
    cases.sort_by_cached_key(|r| (key(&r.question), r.id));
    ensure!(!cases.is_empty(), "no eligible questions");
    Ok(cases)
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Trial {
    #[serde(default)]
    pub dataset: Dataset,
    #[serde(default)]
    pub profile: Profile,
    #[serde(default)]
    pub reply_words: Option<usize>,
    #[serde(default)]
    pub exact_alias: bool,
    pub index: usize,
    pub subject: u64,
    pub matched: bool,
    pub echo: bool,
    pub abstained: bool,
    pub likelihood: Option<ReplyLikelihood>,
}

fn mentions(s: &str, aliases: &BTreeSet<String>) -> bool {
    let text = words(s).collect::<Vec<_>>();
    aliases.iter().any(|alias| {
        let span = words(alias).collect::<Vec<_>>();
        !span.is_empty() && text.windows(span.len()).any(|w| w == span)
    })
}
impl Case {
    pub fn mentions_answer(&self, text: &str) -> bool {
        mentions(text, &self.aliases)
    }
    pub fn exact_alias(&self, text: &str) -> bool {
        words(text).next().is_some()
            && self
                .aliases
                .iter()
                .any(|alias| words(alias).eq(words(text)))
    }
    pub fn trial(&self, index: usize, model: &dyn Cortex, profile: Profile) -> Result<Trial> {
        let mut agent = Brain::default();
        let cmd = Command::Say {
            text: self.question.clone(),
        };
        let turn = agent.execute(cmd, model)?.turn.context("expected a turn")?;
        if let Some(warning) = &turn.warning {
            ensure!(
                !warning.contains("model unavailable"),
                "local model unavailable at sample {index}"
            );
        }
        let now = agent.assessment();
        // Consult aliases only after the answer is final.
        let reply_words = turn.warning.is_none().then(|| words(&turn.reply).count());
        let exact_alias = reply_words.is_some() && self.exact_alias(&turn.reply);
        Ok(Trial {
            dataset: self.dataset,
            profile,
            reply_words,
            exact_alias,
            index,
            subject: self.id,
            echo: mentions(&self.question, &self.aliases),
            matched: turn.warning.is_none() && mentions(&turn.reply, &self.aliases),
            abstained: now.is_none_or(|j| j.level == ConfidenceLevel::Unknown),
            likelihood: turn.audit.and_then(|a| a.likelihood),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn match_whole_sequences_ignore_case_and_skip_empty_aliases() {
        let aliases = BTreeSet::from(["Cape Town".to_string(), "art".into(), ".".into()]);
        assert!(mentions("Born in CAPE Town.", &aliases));
        assert!(!mentions("a cart in Cape Newtown.", &aliases));
        assert_eq!(decode("\"a \"\"quote\"\"\""), "a \"quote\"");
    }
}

#[test]
fn only_the_grader_sees_aliases_and_ambiguous_subjects_are_filtered() {
    let mut rows =
        "x\tx\tx\tx\tsubj_id\tx\tx\tx\tx\tx\tx\tx\tx\tx\tx\tquestion\tpossible_answers\n"
            .to_owned();
    for (id, q, a) in [
        (10, "Who owns it?", "Ava"),
        (10, "Who owns it?", "Eva"),
        (11, "Who bought it?", "Ben"),
        (12, "Who bought it?", "Hugo"),
    ] {
        rows.push_str(&format!(
            "x\tx\tx\tx\t{id}\tx\tx\tx\tx\tx\tx\tx\tx\tx\tx\t{q}\t[\"{a}\"]\n"
        ));
    }
    let cases = population(&rows).unwrap();
    assert_eq!(cases.len(), 1);
    assert_eq!(cases[0].id, 10);
    assert_eq!(cases[0].aliases.len(), 2);
    assert!(!cases[0].question.contains("Ava"));
}

#[test]
fn transfer_questions_omit_non_members_and_multiple_capitals() {
    let ok = r#"{"cca3":"FRA","name":{"common":"France"},"unMember":true,"capital":["Paris"]}"#;
    let other = r#"{"cca3":"QQQ","name":{"common":"Other"},"unMember":false,"capital":["A"]}"#;
    let both =
        r#"{"cca3":"XYZ","name":{"common":"Two cities"},"unMember":true,"capital":["B","C"]}"#;
    let cases = capitals(&format!("[{ok},{other},{both}]")).unwrap();
    assert_eq!(cases.len(), 1);
    assert_eq!(cases[0].question, "What is the capital of France?");
    assert_eq!(cases[0].dataset, Dataset::Capitals);
    assert!(cases[0].aliases.contains("Paris"));
    assert!(capitals(&format!("[{ok},{ok}]")).is_err());
}
