//! Run predictions without labels. Join by input order only in the scoring pass.
mod score;
use anyhow::{Context, Result, ensure};
use brain::research::reader::{Extractor, Span};
use clap::{Parser, Subcommand};
use serde::Deserialize;
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{
        OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

#[derive(Parser)]
struct Options {
    #[command(subcommand)]
    command: Mode,
}

#[derive(Subcommand)]
enum Mode {
    /// Fit on development articles. Refuses to overwrite a calibration.
    Fit {
        articles: PathBuf,
        spans: PathBuf,
        output: PathBuf,
    },
    /// Score all items using a frozen calibration.
    Score {
        articles: PathBuf,
        spans: PathBuf,
        model: PathBuf,
    },
    /// Only the question and passage enter inference.
    Run {
        directory: PathBuf,
        articles: PathBuf,
        #[arg(long, default_value_t = 2)]
        threads: usize,
    },
}
#[derive(Deserialize)]
struct Article<T> {
    paragraphs: Vec<Paragraph<T>>,
}
#[derive(Deserialize)]
struct Paragraph<T> {
    context: String,
    qas: Vec<T>,
}
#[derive(Deserialize)]
struct Input {
    question: String,
}

fn articles<T: serde::de::DeserializeOwned>(file: &Path) -> Result<Vec<Article<T>>> {
    fs::read_to_string(file)?
        .lines()
        .map(|l| Ok(serde_json::from_str(l)?))
        .collect()
}

fn run(directory: &Path, file: &Path, threads: usize) -> Result<()> {
    ensure!((1..=16).contains(&threads), "expected 1–16 threads");
    let reader = Extractor::load(directory)?;
    let source = articles::<Input>(file)?;
    let data: Vec<_> = source
        .iter()
        .flat_map(|a| a.paragraphs.iter())
        .flat_map(|p| p.qas.iter().map(|q| (&q.question, &p.context)))
        .collect();
    let start = Instant::now();
    let next = AtomicUsize::new(0);
    let answers: Vec<OnceLock<Span>> = (0..data.len()).map(|_| OnceLock::new()).collect();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some((q, p)) = data.get(i) else { break };
                    if let Some(s) = reader.read(q, p) {
                        answers[i].set(s).unwrap()
                    }
                    if (i + 1).is_multiple_of(250) {
                        eprintln!(
                            "{}/{} scheduled, {:.1}s",
                            i + 1,
                            data.len(),
                            start.elapsed().as_secs_f64()
                        )
                    }
                }
            });
        }
    });
    let mut out = io::BufWriter::new(io::stdout().lock());
    for a in &answers {
        serde_json::to_writer(&mut out, a.get().context("empty or invalid input")?)?;
        writeln!(out)?;
    }
    out.flush()?;
    eprintln!(
        "{} questions in {:.1}s",
        data.len(),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() -> Result<()> {
    match Options::parse().command {
        Mode::Fit {
            articles,
            spans,
            output,
        } => score::score(&articles, &spans, Some(&output), None),
        Mode::Score {
            articles,
            spans,
            model,
        } => score::score(&articles, &spans, None, Some(&model)),
        Mode::Run {
            directory,
            articles,
            threads,
        } => run(&directory, &articles, threads),
    }
}
