//! Score a local file in the public ToMi format, with no data in the repo.
//! Labels, the other questions and all traces stay outside the solver.
use anyhow::{Context, Result, ensure};
use brain::belief::{PerspectiveMode, Question, question, solve_text};
use clap::Parser;
use serde::Serialize;
use serde_json::json;
use std::{collections::BTreeMap, fs, path::PathBuf};

#[derive(Parser)]
struct Args {
    /// Generated train.txt, val.txt or test.txt
    data: PathBuf,
    /// Show local row IDs of failures (use development data only).
    #[arg(long)]
    failures: bool,
    /// Use a prefix of complete stories for development
    #[arg(long)]
    stories: Option<usize>,
}
struct Trial {
    events: String,
    ask: String,
    key: String,
}
fn read(path: PathBuf, limit: Option<usize>) -> Result<Vec<Trial>> {
    let data = fs::read_to_string(path)?;
    let mut out = vec![];
    let mut events = String::new();
    let mut expected = 1;
    for line in data.lines() {
        let (i, body) = line.split_once(' ').context("missing line number")?;
        ensure!(
            i.parse::<usize>()? == expected,
            "inconsistent line numbering"
        );
        if let Some((ask, rest)) = body.split_once('\t') {
            let key = rest
                .split('\t')
                .next()
                .context("missing label")?
                .trim()
                .to_ascii_lowercase();
            ensure!(
                !key.is_empty() && ask.ends_with('?'),
                "expected a question and answer"
            );
            out.push(Trial {
                events: std::mem::take(&mut events),
                ask: ask.into(),
                key,
            });
            expected = 1;
            if limit.is_some_and(|n| out.len() >= n * 6) {
                break;
            }
        } else {
            events.push_str(body.trim().trim_end_matches('.'));
            events.push_str(". ");
            expected += 1;
        }
    }
    ensure!(
        events.is_empty() && !out.is_empty() && out.len() % 6 == 0,
        "incomplete story or question group"
    );
    Ok(out)
}
#[derive(Default, Serialize)]
struct Count {
    right: usize,
    n: usize,
}
impl Count {
    fn add(&mut self, ok: bool) {
        self.n += 1;
        self.right += usize::from(ok);
    }
}
#[derive(Default, Serialize)]
struct Scores {
    stories: Count,
    stories_with_different_views: Count,
    questions: Count,
    by_type: BTreeMap<&'static str, Count>,
    differs_from_location: Count,
    unparsed: usize,
}
fn score(rows: &[Trial], mode: PerspectiveMode, failures: bool) -> Result<Scores> {
    let mut scores = Scores::default();
    for (index, story) in rows.as_chunks::<6>().0.iter().enumerate() {
        ensure!(
            story.iter().all(|t| t.events == story[0].events),
            "questions from different stories"
        );
        let mut all = true;
        let mut difference = false;
        let current = story
            .iter()
            .find(|r| r.ask.starts_with("Where is "))
            .context("no reality question")?;
        for t in story {
            let s = format!("{}{}", t.events, t.ask);
            let result = solve_text(&s, mode);
            if result.is_none() {
                scores.unparsed += 1;
            }
            let ok = result.as_ref().is_some_and(|d| d.reply == t.key);
            let kind = match question(&t.ask) {
                Some(Question::Initial(_)) => "initial",
                Some(Question::Current(_)) => "current",
                Some(Question::Own { .. }) => "first",
                Some(Question::Other { .. }) => "second",
                None => "unsupported",
            };
            scores.by_type.entry(kind).or_default().add(ok);
            if t.key != current.key && matches!(kind, "first" | "second") {
                scores.differs_from_location.add(ok);
                difference = true;
            }
            if failures && !ok && mode == PerspectiveMode::Witnesses {
                let mut scene = brain::belief::Story::default();
                let diagnosis = match scene.extend(&t.events, mode) {
                    Err(e) => format!("{e:#}"),
                    Ok(()) if result.is_none() => "unsupported question".into(),
                    Ok(()) => format!(
                        "expected {} predicted {}",
                        t.key,
                        result.as_ref().unwrap().reply
                    ),
                };
                eprintln!("{} {kind} {diagnosis}", index);
            }
            scores.questions.add(ok);
            all &= ok;
        }
        scores.stories.add(all);
        if difference {
            scores.stories_with_different_views.add(all);
        }
    }
    Ok(scores)
}
fn main() -> Result<()> {
    let args = Args::parse();
    let rows = read(args.data, args.stories)?;
    let mut out = json!({});
    for mode in [
        PerspectiveMode::AllSee,
        PerspectiveMode::Projection,
        PerspectiveMode::Witnesses,
    ] {
        out[format!("{mode:?}")] = json!(score(&rows, mode, args.failures)?);
    }
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}
