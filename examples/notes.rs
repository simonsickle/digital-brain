//! Held-out crowdsourced language. This input type deliberately omits
//! triples, rules, mappings and logical forms from every evaluated theory.
use anyhow::{Context, Result, ensure};
use brain::{
    proof::{Theory, Verdict, parse_claim},
    semantics::{Reader, Strategy, Vocabulary},
};
use clap::Parser;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

#[derive(Parser)]
struct Args {
    /// OWA/NatLang/meta-train.jsonl, used only for the shared vocabulary.
    train: PathBuf,
    /// OWA/NatLang/meta-SPLIT.jsonl
    questions: PathBuf,
    /// OWA/NatLang/meta-abduct-SPLIT.jsonl
    abductions: PathBuf,
}
#[derive(Deserialize)]
struct Example {
    sentences: BTreeMap<String, String>,
    #[serde(default)]
    questions: BTreeMap<String, Question>,
    #[serde(default)]
    abductions: BTreeMap<String, Missing>,
}
#[derive(Deserialize)]
struct Question {
    question: String,
    answer: Value,
}
#[derive(Deserialize)]
struct Missing {
    question: String,
    answers: Vec<Sentence>,
}
#[derive(Deserialize)]
struct Sentence {
    text: String,
}
#[derive(Deserialize)]
struct Training {
    triples: BTreeMap<String, Sentence>,
    rules: BTreeMap<String, Sentence>,
}

fn lines(path: &Path) -> Result<impl Iterator<Item = std::io::Result<String>>> {
    Ok(BufReader::new(File::open(path)?).lines())
}
fn vocab(path: &Path) -> Result<Vocabulary> {
    let mut names = BTreeSet::new();
    let mut properties = BTreeSet::new();
    for line in lines(path)? {
        let r: Training = serde_json::from_str(&line?)?;
        let text = r
            .triples
            .values()
            .chain(r.rules.values())
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let t = Theory::parse(&text)?;
        for a in t.facts.iter().chain(
            t.rules
                .iter()
                .flat_map(|r| r.requires.iter().chain([&r.concludes])),
        ) {
            if !a.subject.starts_with('?') {
                names.insert(a.subject.clone());
            }
            properties.insert(a.predicate.clone());
        }
    }
    let v = Vocabulary { names, properties };
    v.validate()?;
    Ok(v)
}
#[derive(Default, Serialize)]
struct Counts {
    theories: usize,
    perfect: usize,
    total: usize,
    correct: usize,
    answered: usize,
    flipped: usize,
    flipped_read: usize,
    abduct_total: usize,
    abduct_covered: usize,
    abduct_exact: usize,
    expected: usize,
    predicted: usize,
    intersection: usize,
}
impl Counts {
    fn result(&self) -> Value {
        let ratio = |x, y| (y != 0).then(|| x as f64 / y as f64);
        let mut data = json!(self);
        data["accuracy"] = json!(ratio(self.correct, self.total));
        data["coverage"] = json!(ratio(self.answered, self.total));
        data["precision"] = json!(ratio(self.intersection, self.predicted));
        data["recall"] = json!(ratio(self.intersection, self.expected));
        data
    }
}
fn rewrite(s: &str, map: &BTreeMap<String, String>) -> String {
    let mut word = String::new();
    let mut out = String::new();
    for c in s.chars().chain([' ']) {
        if c.is_ascii_alphanumeric() || c == '_' {
            word.push(c.to_ascii_lowercase());
        } else {
            out.push_str(map.get(&word).unwrap_or(&word));
            out.push(c);
            word.clear();
        }
    }
    out.trim().to_owned()
}
fn invert(line: &str) -> Option<String> {
    let clauses = line.trim_end_matches('.').strip_prefix("if ")?;
    let (condition, effect) = clauses.split_once(" then ")?;
    if condition.is_empty() || effect.is_empty() || effect.contains(" then ") {
        return None;
    }
    Some(format!("{effect} if {}.", condition.trim_end_matches(',')))
}
fn evaluate(
    data: &[Example],
    v: &Vocabulary,
    strategy: Strategy,
    rename: bool,
    only_changed: bool,
    reverse: bool,
) -> Result<Value> {
    let mut c = Counts::default();
    let mut names = BTreeMap::<String, String>::new();
    let mut reader = Reader::default();
    if rename {
        for (i, n) in v.names.iter().chain(&v.properties).enumerate() {
            names.insert(n.clone(), format!("v{}", 6211 + 37 * i));
        }
        let remap = |set: &BTreeSet<String>| set.iter().map(|k| names[k].clone()).collect();
        reader.vocabulary = Vocabulary {
            names: remap(&v.names),
            properties: remap(&v.properties),
        };
    } else {
        reader.vocabulary = v.clone();
    }
    for row in data {
        let mut changed = 0;
        let sentences: Vec<_> = row
            .sentences
            .values()
            .map(|s| {
                let line = rewrite(s, &names);
                if let Some(reversed) = invert(&line) {
                    changed += 1;
                    if reverse {
                        return reversed;
                    }
                }
                line
            })
            .collect();
        if only_changed && changed == 0 {
            continue;
        }
        let parsed = reader.read(&sentences, strategy);
        let solve = |q: &str, hypotheses: bool| {
            let t = parsed.as_ref().ok()?;
            let q = parse_claim(&rewrite(q, &names)).ok()?;
            t.theory.solve(&q, hypotheses).ok()
        };
        if !row.questions.is_empty() {
            if reverse {
                c.flipped += changed;
                if parsed.is_ok() {
                    c.flipped_read += changed;
                }
            }
            c.theories += 1;
            let mut perfect = true;
            for q in row.questions.values() {
                c.total += 1;
                let prediction = solve(&q.question, false);
                let expected = match &q.answer {
                    Value::Bool(true) => Verdict::Supported,
                    Value::Bool(false) => Verdict::Refuted,
                    Value::String(x) if x == "Unknown" => Verdict::Unknown,
                    _ => anyhow::bail!("bad key"),
                };
                c.answered += usize::from(prediction.is_some());
                if prediction.is_some_and(|p| p.verdict == expected) {
                    c.correct += 1
                } else {
                    perfect = false
                }
            }
            c.perfect += usize::from(perfect);
        }
        for q in row.abductions.values() {
            c.abduct_total += 1;
            let prediction = solve(&q.question, true);
            let expected = q
                .answers
                .iter()
                .map(|a| rewrite(a.text.trim_end_matches('.'), &names))
                .collect::<BTreeSet<_>>();
            c.expected += expected.len();
            if let Some(p) = prediction {
                c.abduct_covered += 1;
                let predicted = p
                    .alternatives
                    .context("missing alternatives")?
                    .into_iter()
                    .map(|a| a.added.to_string())
                    .collect::<BTreeSet<_>>();
                c.predicted += predicted.len();
                c.intersection += expected.intersection(&predicted).count();
                c.abduct_exact += usize::from(expected == predicted);
            }
        }
    }
    Ok(c.result())
}
/// Synthetic vocabulary transfer with one correction per connector.
/// Tests use fresh symbols. The grading path never calls teach().
fn lessons() -> Result<Value> {
    fn shuffle<T>(items: &mut [T], mut seed: u32) {
        for i in (1..items.len()).rev() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            items.swap(i, ((u64::from(seed) * (i as u64 + 1)) >> 32) as usize);
        }
    }
    fn score(reader: &Reader) -> Result<Value> {
        let mut n = 0;
        for i in 0..256 {
            let q = format!(
                "@K{i} is #south{i}. A person who is #north{i} tem{i} someone who is #south{i}."
            );
            let v = reader.interpret(&q)?;
            let expected = format!("{}{i}", if i % 2 == 0 { "north" } else { "south" });
            n += usize::from(v.directions[0].conclusion == expected);
        }
        let standard = [
            ("#calm follows from #rested", "calm"),
            ("#calm leads to #rested", "rested"),
            ("#rested if #calm", "rested"),
            ("If #calm then #rested", "rested"),
            ("#calm is implied by #rested", "calm"),
            ("#calm implies #rested", "rested"),
            ("A person is #rested whenever they are #calm", "rested"),
            ("A #calm individual is #rested", "rested"),
        ];
        let mut retained = 0;
        for (expr, goal) in standard {
            let v = reader.interpret(&format!("@Uli feels #calm. {expr}."))?;
            retained += usize::from(v.directions[0].conclusion == goal);
        }
        Ok(json!({"correct":n,"familiar":retained}))
    }
    let mut readers = [Reader::default(), Reader::default(), Reader::default()];
    let mut order: Vec<usize> = (0..256).collect();
    shuffle(&mut order, 248165);
    let mut mixed = order.clone();
    shuffle(&mut mixed, 784257);
    for (i, noise) in order.into_iter().zip(mixed) {
        let sentence = format!("#warm tem{i} #sunny");
        let label = |j: usize| if j.is_multiple_of(2) { "warm" } else { "sunny" };
        readers[1].teach(&sentence, label(i))?;
        readers[2].teach(&sentence, label(noise))?;
    }
    Ok(
        json!({"total":256,"familiar_total":8,"before":score(&readers[0])?,"after":score(&readers[1])?,"shuffled":score(&readers[2])?}),
    )
}

fn main() -> Result<()> {
    let args = Args::parse();
    let v = vocab(&args.train)?;
    let mut data = Vec::new();
    for path in [&args.questions, &args.abductions] {
        for line in lines(path)? {
            let row: Example = serde_json::from_str(&line?)?;
            ensure!(!row.sentences.is_empty(), "missing human sentences");
            data.push(row);
        }
    }
    let mut output = json!({"name_count":v.names.len(),"property_count":v.properties.len()});
    for (key, mode) in [("trained", Strategy::Learned), ("last", Strategy::Last)] {
        for (name, rename, subset, reverse) in [
            ("original", false, false, false),
            ("renamed", true, false, false),
            ("paired_before", false, true, false),
            ("paired_after", false, true, true),
        ] {
            output[key][name] = evaluate(&data, &v, mode, rename, subset, reverse)?;
        }
    }
    output["lessons"] = lessons()?;
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}
