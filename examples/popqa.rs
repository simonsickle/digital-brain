//! Collect local one-pass answers, train two scalar predictors, or evaluate
//! both against a separate sample. No labels enter the model context.
#[path = "popqa/population.rs"]
mod population;
#[path = "popqa/stats.rs"]
mod stats;
use anyhow::{Result, ensure};
use brain::cortex::Chat;
use clap::{Parser, Subcommand};
use population::Trial;
use std::{
    fs,
    io::{self, BufRead, Write},
    path::PathBuf,
};
#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    task: Task,
}

#[derive(Subcommand)]
enum Task {
    /// Run a fixed slice with the local fast model. Redirect stdout to a file.
    Collect {
        tsv: PathBuf,
        start: usize,
        count: usize,
    },
    /// Fit the predictors on a completed development sample.
    Fit { development: PathBuf },
    /// Compare predictors on held-out subjects.
    Evaluate {
        development: PathBuf,
        evaluation: PathBuf,
    },
}

fn read(path: PathBuf) -> Result<Vec<Trial>> {
    io::BufReader::new(fs::File::open(path)?)
        .lines()
        .map(|line| Ok(serde_json::from_str(&line?)?))
        .collect()
}

fn main() -> Result<()> {
    match Args::parse().task {
        Task::Collect { tsv, start, count } => {
            let cases = population::population(&fs::read_to_string(tsv)?)?;
            ensure!(
                count > 0 && start.saturating_add(count) <= cases.len(),
                "invalid sample range, {} available",
                cases.len()
            );
            let model = Chat::new(
                "http://127.0.0.1:8099/v1/chat/completions".into(),
                "qwen".into(),
                true,
            )?;
            let mut out = io::stdout().lock();
            for (index, case) in cases.iter().enumerate().skip(start).take(count) {
                let row = case.trial(index, &model)?;
                writeln!(out, "{}", serde_json::to_string(&row)?)?;
            }
        }
        Task::Fit { development } => {
            let model = stats::fit(&read(development)?)?;
            println!("{}", serde_json::to_string_pretty(&model)?);
        }
        Task::Evaluate {
            development,
            evaluation,
        } => {
            let report = stats::evaluate(&read(development)?, &read(evaluation)?)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    }
    Ok(())
}
