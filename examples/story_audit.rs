//! Post-hoc consistency analysis of six-label vectors. This reads the
//! answers, so no code from this analysis is used for prediction.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde_json::json;
use std::{collections::BTreeMap, fs, path::PathBuf};

#[derive(Parser)]
struct Args {
    data: PathBuf,
}

type Buckets = BTreeMap<Vec<String>, BTreeMap<Vec<usize>, usize>>;
fn index<'a>(map: &mut BTreeMap<&'a str, usize>, word: &'a str) -> usize {
    let n = map.len();
    *map.entry(word).or_insert(n)
}
/// Normalize names by the question roles and room/container names by
/// first mention. Keep ordered events. Opinions do not alter visibility.
fn group(
    block: &[(&str, &str); 6],
    events: &[&str],
    simplify: bool,
    buckets: &mut Buckets,
) -> Result<()> {
    let mut people = BTreeMap::new();
    for (q, _) in block {
        if let Some(s) = q.strip_prefix("Where will ") {
            index(
                &mut people,
                s.split_whitespace().next().context("missing character")?,
            );
        }
    }
    ensure!(people.len() == 2, "expected two queried characters");
    let mut rooms = BTreeMap::new();
    let mut places = BTreeMap::new();
    let mut pattern = vec![];
    for line in events {
        let words = line.split_whitespace().collect::<Vec<_>>();
        ensure!(words.len() >= 3, "short event");
        let end = words.last().unwrap();
        if words[0] == "The" {
            pattern.push(format!("initial {}", index(&mut places, end)));
            continue;
        }
        if matches!(words[1], "likes" | "loves" | "hates" | "dislikes") {
            continue;
        }
        let who = index(&mut people, words[0]);
        if words[1] == "moved" {
            ensure!(who < 2, "bystander moved the object");
            pattern.push(format!("{who} moved {}", index(&mut places, end)));
            continue;
        }
        if simplify && who >= 2 {
            continue;
        }
        let verb = match words[1] {
            "is" if simplify => "entered",
            v @ ("entered" | "exited" | "is") => v,
            _ => anyhow::bail!("unrecognized event"),
        };
        pattern.push(format!("{who} {verb} {}", index(&mut rooms, end)));
    }
    let labels = block
        .iter()
        .map(|(_, key)| places.get(key).copied().context("unknown answer"))
        .collect::<Result<Vec<_>>>()?;
    *buckets
        .entry(pattern)
        .or_default()
        .entry(labels)
        .or_default() += 1;
    Ok(())
}
fn summarize(b: &Buckets) -> serde_json::Value {
    let conflict = b.values().filter(|g| g.len() > 1).collect::<Vec<_>>();
    json!({"groups":b.len(),"conflicting_groups":conflict.len(),
           "stories_in_conflicting_groups":conflict.iter().flat_map(|g|g.values()).sum::<usize>(),
           "sum_of_modal_counts":b.values().map(|g|g.values().max().unwrap()).sum::<usize>()})
}
fn main() -> Result<()> {
    let data = fs::read_to_string(Args::parse().data)?;
    let mut normalized = Buckets::new();
    let mut visibility = Buckets::new();
    let mut events = vec![];
    let mut questions = vec![];
    let mut last: Vec<&str> = vec![];
    let mut stories = 0;
    for line in data.lines() {
        let text = line.split_once(' ').context("missing line number")?.1;
        if let Some((q, right)) = text.split_once('\t') {
            ensure!(
                last.is_empty() || last == events,
                "events differ across questions"
            );
            questions.push((q, right.split('\t').next().context("missing label")?));
            last = std::mem::take(&mut events);
            if questions.len() == 6 {
                let block: &[(&str, &str); 6] = questions.as_slice().try_into().unwrap();
                group(block, &last, false, &mut normalized)?;
                group(block, &last, true, &mut visibility)?;
                questions.clear();
                last.clear();
                stories += 1;
            }
        } else {
            events.push(text.trim_end_matches('.'));
        }
    }
    ensure!(
        events.is_empty() && questions.is_empty() && stories > 0,
        "incomplete input"
    );
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"stories":stories,"normalized":summarize(&normalized),"visibility":summarize(&visibility)})
        )?
    );
    Ok(())
}
