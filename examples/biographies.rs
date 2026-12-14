//! Controlled reading experiment. Each query starts with an empty notebook.
//! The expected value is held outside the agent and only used for scoring.
use anyhow::{Context, Result, ensure};
use brain::{
    Brain, Command,
    cortex::Reflex,
    research::{Equipped, Provider, Verdict, reader::Extractor},
};
use serde::Serialize;
use std::{collections::BTreeMap, path::PathBuf};

const PROFILES: [(&str, &str); 16] = [
    ("Ada Fenwick", "Paris"),
    ("Leon Marlow", "Brussels"),
    ("Naomi Patel", "Singapore"),
    ("Kofi Adeyemi", "New York"),
    ("Marco Salas", "Accra"),
    ("Sora Tanaka", "Osaka"),
    ("Elise Navarro", "Lima"),
    ("Jules Mercier", "Dakar"),
    ("Ravi Desai", "Chicago"),
    ("Sophie Lund", "Montevideo"),
    ("Max Holloway", "Tunis"),
    ("Pia Norberg", "Prague"),
    ("Amira Shah", "Rome"),
    ("Felix Costa", "Lisbon"),
    ("Imani Reed", "Warsaw"),
    ("Harper Lin", "London"),
];
const TRANSFER: [(&str, &str); 16] = [
    ("Mara Silva", "Oslo"),
    ("Elena Müller", "Bogotá"),
    ("Robin Carr", "Montréal"),
    ("Noor Haddad", "Lisbon"),
    ("Zoë Hart", "Milan"),
    ("Neha Mehta", "Sydney"),
    ("Thiago Pinto", "Bristol"),
    ("Nora Kim", "Bern"),
    ("Alma Ortega", "Quito"),
    ("Eli Lyons", "Lagos"),
    ("Ali Javed", "Cape Town"),
    ("Neve Reid", "Madrid"),
    ("Nico Weber", "Cairo"),
    ("Layla Morgan", "Helsinki"),
    ("Léa Fournier", "Venice"),
    ("Saanvi Bose", "Vienna"),
];

#[derive(Default, Debug, Serialize)]
struct Counts {
    questions: usize,
    answerable: usize,
    exact: usize,
    abstentions_with_answer: usize,
    wrong_span: usize,
    correct_abstentions: usize,
    unsupported: usize,
}
impl Counts {
    fn score(&mut self, target: Option<&str>, answer: Option<&str>) {
        self.questions += 1;
        self.answerable += usize::from(target.is_some());
        match (target, answer) {
            (Some(x), Some(y)) if x == y => self.exact += 1,
            (Some(_), Some(_)) => self.wrong_span += 1,
            (Some(_), None) => self.abstentions_with_answer += 1,
            (None, None) => self.correct_abstentions += 1,
            (None, Some(_)) => self.unsupported += 1,
        }
    }
}

struct Case {
    question: String,
    passages: Vec<(&'static str, String)>,
    target: Option<String>,
}
fn cases(group: &str) -> Vec<Case> {
    let profiles = if group == "transfer" {
        TRANSFER
    } else {
        PROFILES
    };
    let mut out = Vec::new();
    for (i, (n, city)) in profiles.iter().copied().enumerate() {
        let year = 1811 + i * 7;
        let (other, town) = profiles[(i + 1) % profiles.len()];
        let born = format!("{n} was born in {city} in {year}.");
        let died = format!("{n} died in {city} in {}.", year + 55);
        let distractor = format!("{other} was born in {town} in {}.", year + 1);
        let (role, verb, item) = if group == "transfer" {
            [
                ("author", "wrote", "The Violet Room"),
                ("composer", "composed", "Moonlit Cove"),
                ("director", "directed", "The Red Tram"),
                ("inventor", "invented", "the amber clock"),
            ][i % 4]
        } else {
            ("designer", "designed", "the copper barometer")
        };
        let catalogue = if group == "transfer" {
            format!("{n} {verb} {item}.")
        } else {
            format!("The copper barometer was designed by {n}.")
        };
        let who = if group == "direct" {
            n.to_string()
        } else {
            format!("the {role} of {item}")
        };
        let q = format!("Where was {who} born?");
        let mut add = |question: String, document: &str, profile: &str, target: Option<String>| {
            let mut passages = vec![("Profile", profile.to_owned())];
            if group != "direct" {
                passages.insert(0, ("Catalogue", document.to_owned()));
                passages.push(("Archive", distractor.clone()));
            }
            out.push(Case {
                question,
                passages,
                target,
            });
        };
        add(q.clone(), &catalogue, &born, Some(city.to_owned()));
        add(
            format!("When was {who} born?"),
            &catalogue,
            &born,
            Some(year.to_string()),
        );
        add(
            format!("Where did {who} die?"),
            &catalogue,
            &died,
            Some(city.to_owned()),
        );
        add(
            format!("When did {who} die?"),
            &catalogue,
            &died,
            Some((year + 55).to_string()),
        );
        add(
            q.clone(),
            &catalogue,
            &format!("{n} was not born in {city}."),
            None,
        );
        if group == "direct" {
            add(
                q.clone(),
                &catalogue,
                &format!("{n} was a composer. {other} was born in {city}."),
                None,
            );
            add(q.clone(), &catalogue, &died, None);
            add(
                q,
                &catalogue,
                &format!("{n} moved to {city} in {year}."),
                None,
            );
        } else {
            add(q.clone(), &catalogue, &died, None);
            add(q.clone(), &catalogue.replace(verb, "repaired"), &born, None);
            let denial = if group == "transfer" {
                format!("{n} never {verb} {item}.")
            } else {
                catalogue.replace("was", "was not")
            };
            add(q, &denial, &born, None);
        }
    }
    out
}

fn main() -> Result<()> {
    let dir = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| ".local/reader".into());
    let model = Equipped {
        inner: Box::new(Reflex),
        reader: Some(Extractor::load(&dir)?),
        web: None,
    };
    let mut results = BTreeMap::new();
    for group in ["direct", "composite", "transfer"] {
        let mut counts = Counts::default();
        for case in cases(group) {
            let mut b = Brain::default();
            for (title, text) in &case.passages {
                b.notebook.read(title, text)?;
            }
            let cmd = Command::Research {
                question: case.question,
                public_topic: None,
                provider: Provider::Wikipedia,
            };
            let turn = b.execute(cmd, &model)?.turn.context("no turn")?;
            ensure!(
                turn.source == "research",
                "lookup failed, {:?}",
                turn.warning
            );
            let f = b.notebook.latest().context("no finding")?;
            let answer = if f.verdict == Verdict::Supported {
                f.citations[0].answer.as_deref()
            } else {
                None
            };
            counts.score(case.target.as_deref(), answer);
        }
        results.insert(group, counts);
    }
    println!("{}", serde_json::to_string_pretty(&results)?);
    Ok(())
}

#[test]
fn controls_change_the_evidence_while_preserving_the_question() {
    for group in ["direct", "composite", "transfer"] {
        let cases = cases(group);
        assert_eq!(cases.len(), 128);
        for profile in cases.chunks_exact(8) {
            assert!(profile[..4].iter().all(|v| v.target.is_some()));
            for control in &profile[4..] {
                assert!(control.target.is_none());
                assert_eq!(control.question, profile[0].question);
                assert_ne!(control.passages, profile[0].passages);
            }
        }
    }
}
