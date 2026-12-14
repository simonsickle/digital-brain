//! Paired evaluation on CLadder v1. Only the scorer sees IDs or answer keys.
//! Neither the ground truth computations nor the supplied rationales are loaded
//! into the problem representation.
use anyhow::{Context as _, Result, ensure};
use brain::causal::{
    Model, Node,
    reading::{Finding, Narrative},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeMap, env, fs::File};

#[derive(Deserialize)]
struct Background {
    model_id: u64,
    story_id: String,
    background: String,
    variable_mapping: BTreeMap<String, String>,
    params: BTreeMap<String, Value>,
}
#[derive(Deserialize)]
struct Meta {
    model_id: u64,
    story_id: String,
    query_type: String,
}
#[derive(Deserialize)]
struct Row {
    question_id: u64,
    given_info: String,
    question: String,
    answer: String,
    meta: Meta,
}

fn flatten(table: &Value, values: &mut Vec<f64>) -> Result<()> {
    if let Some(rows) = table.as_array() {
        for child in rows {
            flatten(child, values)?;
        }
    } else {
        values.push(table.as_f64().context("invalid mechanism")?);
    }
    Ok(())
}
impl Background {
    fn model(&self) -> Result<Model> {
        let lookup = |key: &str| -> Result<String> {
            Ok(self
                .variable_mapping
                .get(&format!("{}name", key.trim()))
                .context("missing variable name")?
                .to_ascii_lowercase())
        };
        let mut nodes = vec![];
        for (key, table) in &self.params {
            let formula = key
                .strip_prefix("p(")
                .and_then(|s| s.strip_suffix(')'))
                .context("missing probability table")?;
            let (target, parents) = if let Some((a, b)) = formula.split_once('|') {
                (a, b.split(',').map(lookup).collect::<Result<Vec<_>>>()?)
            } else {
                (formula, vec![])
            };
            let mut p = vec![];
            flatten(table, &mut p)?;
            nodes.push(Node {
                name: lookup(target)?,
                parents,
                p,
            });
        }
        Ok(Model { nodes })
    }
}

fn rename(n: &Narrative, m: &Model) -> (Narrative, Model) {
    let mut names = m.nodes.iter().map(|a| a.name.clone()).collect::<Vec<_>>();
    names.sort();
    let map = |word: &str| {
        let w = word.to_ascii_lowercase();
        names
            .iter()
            .position(|v| *v == w)
            .map(|i| format!("symbol{}", names.len() - i))
            .unwrap_or(w)
    };
    let translate = |s: &str| {
        let mut a = String::new();
        let mut word = String::new();
        for c in s.chars() {
            if c.is_ascii_alphanumeric() || c == '_' {
                word.push(c);
            } else {
                if !word.is_empty() {
                    a.push_str(&map(&word));
                    word.clear();
                }
                a.push(c);
            }
        }
        if !word.is_empty() {
            a.push_str(&map(&word));
        }
        a
    };
    let renamed = Narrative {
        background: translate(&n.background),
        given: translate(&n.given),
        question: translate(&n.question),
    };
    let mut model = m.clone();
    for node in &mut model.nodes {
        node.name = map(&node.name);
        for parent in &mut node.parents {
            *parent = map(parent);
        }
    }
    (renamed, model)
}
#[derive(Default, Serialize)]
struct Counts {
    total: usize,
    correct: usize,
    wrong: usize,
    undetermined: usize,
    rejected: usize,
    renaming_changes: usize,
}
impl Counts {
    fn add(&mut self, out: &Result<Finding>, key: bool, changed: bool) {
        self.total += 1;
        self.renaming_changes += usize::from(changed);
        match out {
            Ok(v) => match v.answer {
                Some(a) if a == key => self.correct += 1,
                Some(_) => self.wrong += 1,
                None => self.undetermined += 1,
            },
            Err(_) => self.rejected += 1,
        }
    }
}
#[derive(Default, Serialize)]
struct Stats {
    all: Counts,
    by_type: BTreeMap<String, Counts>,
    by_method: BTreeMap<String, Counts>,
    errors: BTreeMap<String, usize>,
}
impl Stats {
    fn record(&mut self, q: &Row, out: Result<Finding>, renamed: Result<Finding>, debug: bool) {
        let key = q.answer == "yes";
        let (changed, basis) = match (&out, &renamed) {
            (Ok(a), Ok(b)) => {
                let same = match (a.contrast, b.contrast) {
                    (Some(a), Some(b)) => {
                        (a.low - b.low).abs() < 1e-9 && (a.high - b.high).abs() < 1e-9
                    }
                    (None, None) => true,
                    _ => false,
                };
                (
                    a.answer != b.answer || a.basis != b.basis || !same,
                    format!("{:?}", a.basis),
                )
            }
            _ => (out.is_ok() != renamed.is_ok(), "Rejected".to_owned()),
        };
        if debug && !matches!(&out,Ok(v) if v.answer==Some(key)) {
            eprintln!(
                "{} {} expected {} {:?}",
                q.question_id, q.meta.query_type, q.answer, out
            );
        }
        if let Err(e) = &out {
            *self.errors.entry(e.to_string()).or_default() += 1;
        }
        self.all.add(&out, key, changed);
        self.by_type
            .entry(q.meta.query_type.clone())
            .or_default()
            .add(&out, key, changed);
        self.by_method
            .entry(basis)
            .or_default()
            .add(&out, key, changed);
    }
}
fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    ensure!(
        args.len() == 3,
        "expected dev|test, questions.json, models.json"
    );
    let dev = match args[0].as_str() {
        "dev" => true,
        "test" => false,
        _ => anyhow::bail!("choose dev or test"),
    };
    let accepted = |story: &str| {
        story
            .strip_prefix("nonsense")
            .and_then(|s| s.parse::<usize>().ok())
            .is_some_and(|k| k < 10 && (k < 3) == dev)
    };
    let models: Vec<Background> = serde_json::from_reader(File::open(&args[2])?)?;
    let models = models
        .into_iter()
        .filter(|m| accepted(&m.story_id))
        .map(|m| (m.model_id, m))
        .collect::<BTreeMap<_, _>>();
    let rows: Vec<Row> = serde_json::from_reader(File::open(&args[1])?)?;
    let (mut text, mut model) = (Stats::default(), Stats::default());
    let debug = dev && env::var_os("SHOW_MISSES").is_some();
    for q in rows.into_iter().filter(|q| accepted(&q.meta.story_id)) {
        let m = models.get(&q.meta.model_id).context("missing background")?;
        ensure!(m.story_id == q.meta.story_id && matches!(q.answer.as_str(), "yes" | "no"));
        let n = Narrative {
            background: m.background.clone(),
            given: q.given_info.clone(),
            question: q.question.clone(),
        };
        let structure = m.model()?;
        let (r, renamed) = rename(&n, &structure);
        text.record(&q, n.solve(), r.solve(), debug);
        model.record(&q, n.with_model(&structure), r.with_model(&renamed), debug);
    }
    ensure!(text.all.total > 0);
    println!(
        "{}",
        serde_json::to_string_pretty(
            &serde_json::json!({"split":args[0],"text":text,"model":model})
        )?
    );
    Ok(())
}
