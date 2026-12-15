//! Collect local one-pass answers, train two scalar predictors, or evaluate
//! both against a separate sample. No labels enter the model context.
#[path = "popqa/ambiguity.rs"]
mod ambiguity;
#[path = "popqa/answers.rs"]
mod answers;
#[path = "popqa/budget.rs"]
mod budget;
#[path = "popqa/comparison.rs"]
mod comparison;
#[path = "popqa/definitions.rs"]
mod definitions;
#[path = "common/logistic.rs"]
mod logistic;
#[path = "popqa/passages.rs"]
mod passages;
#[path = "popqa/population.rs"]
mod population;
#[path = "popqa/prospects.rs"]
mod prospects;
#[path = "popqa/review.rs"]
mod review;
#[path = "popqa/ridge.rs"]
mod ridge;
#[path = "popqa/stats.rs"]
mod stats;
use anyhow::{Result, ensure};
use brain::cortex::Chat;
use brain::research::{availability, intent};
use clap::{Parser, Subcommand};
use population::{Profile, Trial};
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
    /// Fit a question-only ambiguity predictor on AmbigNQ light.
    TrainIntent {
        training: PathBuf,
        #[arg(long)]
        reader: Option<PathBuf>,
    },
    /// Evaluate against disjoint original questions, one vote distribution each.
    TestIntent {
        training: PathBuf,
        evaluation: PathBuf,
        #[arg(long)]
        reader: Option<PathBuf>,
    },
    /// Read original AmbigNQ questions and score against all supplied interpretations.
    ReadNatural {
        index: PathBuf,
        reader: PathBuf,
        json: PathBuf,
        start: usize,
        count: usize,
    },
    /// Estimate the chance an unopened passage contains an accepted answer.
    TrainProspects { index: PathBuf, training: PathBuf },
    /// Measure the value and cost of reading up to two more passages.
    TestProspects {
        index: PathBuf,
        reader: PathBuf,
        training: PathBuf,
        evaluation: PathBuf,
        /// Use a range in the PopQA TSV in place of the AmbigNQ evaluation file.
        #[arg(long, num_args=2, value_names=["START","COUNT"])]
        popqa: Vec<usize>,
    },
    /// Fit span probabilities on the questions that relied on word search.
    TrainNatural {
        training: PathBuf,
        readings: PathBuf,
    },
    /// Compare against the original archive estimator on the same spans.
    TestNatural {
        training: PathBuf,
        readings: PathBuf,
        evaluation: PathBuf,
        held_readings: PathBuf,
    },
    /// Re-score the original PopQA readings using the word search gate.
    TransferNatural { tsv: PathBuf, readings: PathBuf },
    /// Which independent check helps most when time is limited?
    Budget {
        tsv: PathBuf,
        guesses: PathBuf,
        readings: PathBuf,
    },
    /// Check direct definitions on PopQA and an independent country list.
    Definitions {
        index: PathBuf,
        tsv: PathBuf,
        countries: PathBuf,
    },
    /// Grade spans from up to three ranked abstracts. No source text is saved.
    Read {
        index: PathBuf,
        reader: PathBuf,
        tsv: PathBuf,
        start: usize,
        count: usize,
    },
    /// Fit exact span confidence after retrieval, using development data only.
    TrainAnswers { development: PathBuf },
    /// Test selection, confidence and abstention on held-out subjects.
    TestAnswers {
        development: PathBuf,
        evaluation: PathBuf,
    },
    /// Rank local references before looking at the answer aliases.
    Passages {
        index: PathBuf,
        tsv: PathBuf,
        start: usize,
        count: usize,
    },
    /// Fit the passage ranker, excluding questions that contain an alias.
    TrainRanker { development: PathBuf },
    /// Compare name, word, and fitted ranking on disjoint subjects.
    TestRanker {
        development: PathBuf,
        evaluation: PathBuf,
    },
    /// Run a fixed slice with a local model. Redirect stdout to a file.
    Collect {
        tsv: PathBuf,
        start: usize,
        count: usize,
        #[arg(long,value_enum,default_value_t=Profile::Fast)]
        profile: Profile,
    },
    /// Run the same system on an independent set of capital-city questions.
    Capitals {
        countries: PathBuf,
        #[arg(long,value_enum,default_value_t=Profile::Fast)]
        profile: Profile,
    },
    /// Compare a short 4B answer style against detailed answers on identical questions.
    Compare { detailed: PathBuf, direct: PathBuf },
    /// Replay the decision to ask for a second opinion on paired answers.
    CompareReview {
        fast: PathBuf,
        quiz: PathBuf,
        /// Also report the subset that accepts the short-answer prompt.
        #[arg(long)]
        questions: Option<PathBuf>,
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

fn collect(cases: &[population::Case], start: usize, count: usize, profile: Profile) -> Result<()> {
    let model = if profile == Profile::Fast {
        Chat::new(
            "http://127.0.0.1:8099/v1/chat/completions".into(),
            "qwen".into(),
            true,
        )?
    } else {
        let mut chat = Chat::new(
            "http://127.0.0.1:8101/v1/chat/completions".into(),
            "deep".into(),
            true,
        )?;
        chat.detailed = true;
        chat.study_facts(profile)?;
        chat
    };
    let mut out = io::stdout().lock();
    for (index, case) in cases.iter().enumerate().skip(start).take(count) {
        let row = case.trial(index, &model, profile)?;
        writeln!(out, "{}", serde_json::to_string(&row)?)?;
    }
    Ok(())
}
fn main() -> Result<()> {
    match Args::parse().task {
        Task::TrainIntent { training, reader } => {
            let sample = ambiguity::Sample::load(&fs::read_to_string(training)?)?;
            let w = if let Some(path) = reader {
                sample.fit_encoded(&brain::research::reader::Extractor::load(&path)?)?
            } else {
                sample.fit()?.to_vec()
            };
            println!("{}", serde_json::to_string_pretty(w.as_slice())?);
        }
        Task::TestIntent {
            training,
            evaluation,
            reader,
        } => {
            let dev = ambiguity::Sample::load(&fs::read_to_string(training)?)?;
            let test = ambiguity::Sample::load(&fs::read_to_string(evaluation)?)?;
            let extractor = reader
                .as_deref()
                .map(brain::research::reader::Extractor::load)
                .transpose()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&dev.compare(&test, extractor.as_ref())?)?
            );
        }
        Task::ReadNatural {
            index,
            reader,
            json,
            start,
            count,
        } => {
            let (cases, _) = population::natural(&fs::read_to_string(json)?)?;
            ensure!(
                count > 0 && start.saturating_add(count) <= cases.len(),
                "invalid AmbigNQ sample"
            );
            answers::collect(&index, &reader, &cases, start, count)?;
        }
        Task::TrainProspects { index, training } => {
            let (cases, _) = population::natural(&fs::read_to_string(training)?)?;
            let result = prospects::train(&index, &cases)?;
            println!("{}", serde_json::to_string_pretty(result.as_slice())?);
        }
        Task::TestProspects {
            index,
            reader,
            training,
            evaluation,
            popqa,
        } => {
            let (dev, _) = population::natural(&fs::read_to_string(training)?)?;
            let data = fs::read_to_string(evaluation)?;
            let (test, range) = match popqa.as_slice() {
                [] => (population::natural(&data)?.0, None),
                &[start, count] if count > 0 => (
                    population::population(&data)?,
                    Some(start..start.saturating_add(count)),
                ),
                _ => anyhow::bail!("specify a single PopQA range with a positive count"),
            };
            let sample = match range {
                Some(r) => test
                    .get(r)
                    .ok_or_else(|| anyhow::anyhow!("invalid PopQA range"))?,
                None => &test,
            };
            let result = prospects::compare(&index, &reader, &dev, sample)?;
            println!("{}", serde_json::to_string_pretty(&result)?);
        }
        Task::TrainNatural { training, readings } => {
            let sample = answers::natural::Sample::load(&training, &readings)?;
            println!(
                "{}",
                serde_json::to_string_pretty(sample.fit()?.as_slice())?
            );
        }
        Task::TestNatural {
            training,
            readings,
            evaluation,
            held_readings,
        } => {
            let dev = answers::natural::Sample::load(&training, &readings)?;
            let test = answers::natural::Sample::load(&evaluation, &held_readings)?;
            println!("{}", serde_json::to_string_pretty(&dev.compare(&test)?)?);
        }
        Task::TransferNatural { tsv, readings } => {
            let report = answers::natural::transfer(
                &population::population(&fs::read_to_string(tsv)?)?,
                &answers::load(&readings)?,
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Task::Budget {
            tsv,
            guesses,
            readings,
        } => {
            let report = budget::evaluate(
                &population::population(&fs::read_to_string(tsv)?)?,
                &read(guesses)?,
                &answers::load(&readings)?,
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Task::Definitions {
            index,
            tsv,
            countries,
        } => {
            let library = brain::research::library::Library::open(&index)?;
            let report = definitions::evaluate(
                &library,
                &population::population(&fs::read_to_string(tsv)?)?,
                &population::capitals(&fs::read_to_string(countries)?)?,
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Task::Read {
            index,
            reader,
            tsv,
            start,
            count,
        } => {
            let cases = population::population(&fs::read_to_string(tsv)?)?;
            ensure!(
                count > 0 && start.saturating_add(count) <= cases.len(),
                "invalid reading sample"
            );
            answers::collect(&index, &reader, &cases, start, count)?;
        }
        Task::TrainAnswers { development } => {
            let model = answers::fit(&answers::load(&development)?)?;
            println!("{}", serde_json::to_string_pretty(&model[..])?);
        }
        Task::TestAnswers {
            development,
            evaluation,
        } => {
            let report =
                answers::evaluate(&answers::load(&development)?, &answers::load(&evaluation)?)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Task::Passages {
            index,
            tsv,
            start,
            count,
        } => {
            let cases = population::population(&fs::read_to_string(tsv)?)?;
            ensure!(
                count > 0 && start.saturating_add(count) <= cases.len(),
                "invalid passage sample"
            );
            passages::collect(&index, &cases, start, count)?;
        }
        Task::TrainRanker { development } => {
            let data = passages::load(&development)?;
            println!("{}", serde_json::to_string_pretty(&passages::fit(&data)?)?);
        }
        Task::TestRanker {
            development,
            evaluation,
        } => {
            let train = passages::load(&development)?;
            let test = passages::load(&evaluation)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&passages::evaluate(&train, &test)?)?
            );
        }
        Task::Collect {
            tsv,
            start,
            count,
            profile,
        } => {
            let cases = population::population(&fs::read_to_string(tsv)?)?;
            ensure!(
                count > 0 && start.saturating_add(count) <= cases.len(),
                "invalid sample range, {} available",
                cases.len()
            );
            collect(&cases, start, count, profile)?;
        }
        Task::Capitals { countries, profile } => {
            let cases = population::capitals(&fs::read_to_string(countries)?)?;
            collect(&cases, 0, cases.len(), profile)?;
        }
        Task::Compare { detailed, direct } => {
            let report = comparison::compare(&read(detailed)?, &read(direct)?)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Task::CompareReview {
            fast,
            quiz,
            questions,
        } => {
            let fast = read(fast)?;
            let quiz = read(quiz)?;
            let mut report = review::compare(&fast, &quiz)?;
            if let Some(path) = questions {
                let cases = population::population(&fs::read_to_string(path)?)?;
                report["direct_questions"] = review::direct(&fast, &quiz, &cases)?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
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
