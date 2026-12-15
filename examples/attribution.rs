//! Check complete research turns, including the search, margins, any second
//! reading and contradiction handling. Expected answers stay outside the agent.
use anyhow::{Context, Result, ensure};
use brain::{
    Brain, Command,
    cortex::Reflex,
    research::{Equipped, Provider, Verdict, index::words, reader::Extractor},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
};

struct Case {
    group: &'static str,
    q: String,
    sources: Vec<String>,
    expected: Vec<String>,
}
const ROLES: [(&str, &str); 9] = [
    ("designed", "designed"),
    ("wrote", "written"),
    ("painted", "painted"),
    ("invented", "invented"),
    ("discovered", "discovered"),
    ("directed", "directed"),
    ("composed", "composed"),
    ("created", "created"),
    ("founded", "founded"),
];
fn cases() -> Vec<Case> {
    let names = [
        "Nila Rivers",
        "Ari Park",
        "Kiran Lane",
        "Helen Farrow",
        "Nora Álvarez",
        "Evan Shaw",
    ];
    let nouns = [
        "relay",
        "novel",
        "mural",
        "receiver",
        "island",
        "film",
        "anthem",
        "sculpture",
        "college",
    ];
    let labels = ["jade", "silver", "autumn", "sunrise", "elm", "cedar"];
    let mut out = vec![];
    for ((verb, passive), noun) in ROLES.into_iter().zip(nouns) {
        for (index, name) in names.iter().enumerate() {
            let item = format!("the {} {noun}", labels[index]);
            let alt = names[(index + 1) % names.len()];
            let year = 1902 + index * 9;
            let q = format!("Who {verb} {item}?");
            let active = format!("{name} {verb} {item}.");
            let other = format!("{alt} {verb} {item}.");
            for (group, source) in [
                ("active", active.clone()),
                ("date", format!("{name} {verb} {item} in {year}.")),
                (
                    "passive",
                    format!("The {} {noun} was {passive} by {name}.", labels[index]),
                ),
                (
                    "paragraph",
                    format!(
                        "A catalogue credits the local archives. {active} Records survive from {year}."
                    ),
                ),
            ] {
                out.push(Case {
                    group,
                    q: q.clone(),
                    sources: vec![source],
                    expected: vec![name.to_string()],
                });
            }
            for (group, source) in [
                (
                    "negative",
                    format!("The {} {noun} was not {passive} by {name}.", labels[index]),
                ),
                ("hedge", format!("{name} allegedly {verb} {item}.")),
                ("other object", format!("{name} {verb} {item} replica.")),
                (
                    "different role",
                    format!("{name} described {item} in {year}."),
                ),
            ] {
                out.push(Case {
                    group,
                    q: q.clone(),
                    sources: vec![source],
                    expected: vec![],
                });
            }
            let both = format!("{name} and {alt}");
            out.push(Case {
                group: "joint credit",
                q: q.clone(),
                sources: vec![format!("{both} {verb} {item}.")],
                expected: vec![both],
            });
            out.push(Case {
                group: "conflict",
                q,
                sources: vec![active, other],
                expected: vec![],
            });
        }
    }
    out
}

#[derive(Deserialize)]
struct Article {
    paragraphs: Vec<Paragraph>,
}
#[derive(Deserialize)]
struct Paragraph {
    context: String,
    qas: Vec<Item>,
}
#[derive(Deserialize)]
struct Item {
    question: String,
    answers: Vec<Answer>,
}
#[derive(Deserialize)]
struct Answer {
    text: String,
}
fn articles(path: &Path) -> Result<Vec<Case>> {
    let mut out = vec![];
    for line in fs::read_to_string(path)?.lines() {
        let article: Article = serde_json::from_str(line)?;
        for paragraph in article.paragraphs {
            for item in paragraph.qas {
                let lower = item.question.to_ascii_lowercase();
                if ROLES
                    .iter()
                    .any(|(v, _)| lower.starts_with(&format!("who {v} ")))
                {
                    out.push(Case {
                        group: if item.answers.is_empty() {
                            "squad absent"
                        } else {
                            "squad answer"
                        },
                        q: item.question,
                        sources: vec![paragraph.context.clone()],
                        expected: item.answers.into_iter().map(|a| a.text).collect(),
                    });
                }
            }
        }
    }
    Ok(out)
}

#[derive(Default, Serialize)]
struct Counts {
    n: usize,
    supported: usize,
    exact: usize,
    conflicts: usize,
    second_read: usize,
    second_exact: usize,
}
fn main() -> Result<()> {
    let mut args = env::args_os().skip(1).map(PathBuf::from);
    let dir = args
        .next()
        .context("supply the MiniLM directory and optionally an article file")?;
    let tasks = if let Some(file) = args.next() {
        articles(&file)?
    } else {
        cases()
    };
    let model = Equipped {
        inner: Box::new(Reflex),
        reader: Some(Extractor::load(&dir)?),
        web: None,
    };
    let mut counts = BTreeMap::new();
    for task in tasks {
        let mut b = Brain::default();
        for (i, s) in task.sources.iter().enumerate() {
            b.notebook.read(&format!("Source {i}"), s)?;
        }
        let cmd = Command::Research {
            question: task.q,
            provider: Provider::Wikipedia,
            public_topic: None,
        };
        let turn = b.execute(cmd, &model)?.turn.context("missing turn")?;
        ensure!(
            turn.source == "research" && turn.warning.is_none(),
            "unexpected routing"
        );
        b.notebook.validate()?;
        let f = b.notebook.latest().context("no finding")?;
        let n = counts.entry(task.group).or_insert_with(Counts::default);
        n.n += 1;
        n.conflicts += usize::from(f.verdict == Verdict::Conflict);
        if f.verdict == Verdict::Supported {
            n.supported += 1;
            let c = &f.citations[0];
            let answer = c.answer.as_ref().context("supported without answer")?;
            let correct = task.expected.iter().any(|a| words(a).eq(words(answer)));
            n.exact += usize::from(correct);
            if c.recheck.is_some() {
                n.second_read += 1;
                n.second_exact += usize::from(correct);
            }
        }
    }
    println!("{}", serde_json::to_string_pretty(&counts)?);
    Ok(())
}

#[test]
fn paired_sources_disagree_and_answers_do_not_appear_in_the_questions() {
    let tasks = cases();
    assert_eq!(tasks.len(), 540);
    for t in tasks {
        assert_eq!(t.sources.len(), if t.group == "conflict" { 2 } else { 1 });
        if t.sources.len() == 2 {
            assert_ne!(t.sources[0], t.sources[1]);
        }
        for a in t.expected {
            assert!(!t.q.contains(&a) && t.sources[0].contains(&a));
        }
    }
}
