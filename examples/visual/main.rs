//! Calibrate and test open-set recognition using local CIFAR-10 binary batches.
mod stats;
use anyhow::{Context, Result, ensure};
use brain::vision::{Concepts, Embedding, Encoder};
use clap::{Parser, Subcommand};
use image::RgbImage;
use serde::Serialize;
use std::{
    collections::BTreeSet,
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = ".local/vision")]
    model: PathBuf,
    #[arg(long)]
    trials: Option<PathBuf>,
    #[command(subcommand)]
    command: Study,
}

#[derive(Subcommand)]
enum Study {
    /// Estimate coefficients on data_batch_1.bin.
    Fit { development: PathBuf },
    /// Use fresh support from data_batch_2.bin and evaluate on test_batch.bin.
    Test { support: PathBuf, test: PathBuf },
}

const NAMES: [&str; 10] = [
    "airplane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck",
];
const RESERVE: usize = 200;
const RECORD: usize = 3073;

struct Example {
    label: usize,
    features: Embedding,
    coarse: [f32; 192],
}

#[derive(Serialize)]
struct Trial {
    categories: usize,
    shots: usize,
    known: bool,
    correct: bool,
    baseline: bool,
    score: f64,
    predictors: [f64; 7],
}

struct Random(u64);
impl Random {
    fn index(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((self.0 >> 32) * n as u64) >> 32) as usize
    }
    fn sample<const N: usize>(&mut self, items: &mut [usize; N], count: usize) {
        for i in 0..count {
            let j = i + self.index(N - i);
            items.swap(i, j);
        }
    }
}

fn episode(
    query: &Example,
    pool: &[Vec<Example>; 10],
    index: usize,
    rng: &mut Random,
) -> Result<Trial> {
    let categories = [1, 2, 4, 8][index % 4];
    let shots = [1, 2, 5, 10][index / 4 % 4];
    let known = (index / 16).is_multiple_of(2);
    let mut labels: [usize; 9] = std::array::from_fn(|j| j + usize::from(j >= query.label));
    rng.sample(&mut labels, categories);
    if known {
        labels[rng.index(categories)] = query.label;
    }
    let mut concepts = Concepts::default();
    let mut coarse_choice = None;
    for &label in &labels[..categories] {
        let mut indices: [usize; RESERVE] = std::array::from_fn(|j| j);
        rng.sample(&mut indices, shots);
        let mut center = [0.; 192];
        for &id in &indices[..shots] {
            let support = &pool[label][id];
            concepts.teach(&support.features, NAMES[label])?;
            for (a, b) in center.iter_mut().zip(support.coarse) {
                *a += b;
            }
        }
        let dist: f32 = query
            .coarse
            .iter()
            .zip(center)
            .map(|(a, b)| (a - b / shots as f32).powi(2))
            .sum();
        if coarse_choice.is_none_or(|(d, _)| dist < d) {
            coarse_choice = Some((dist, label));
        }
    }
    let recognition = concepts.inspect(&query.features);
    let neighbors = recognition.neighbors.context("no categories")?;
    ensure!(!neighbors.repeated, "repeated query crop");
    Ok(Trial {
        categories,
        shots,
        known,
        correct: neighbors.closest.label == NAMES[query.label],
        baseline: coarse_choice.unwrap().1 == query.label,
        score: recognition.confidence.score.unwrap(),
        predictors: neighbors.predictors(),
    })
}

enum Use {
    Support,
    Query,
    Both,
}

#[derive(Default)]
struct Dataset {
    crops: BTreeSet<Vec<u8>>,
    pool: [Vec<Example>; 10],
    queries: Vec<Example>,
}

impl Dataset {
    fn add(&mut self, encoder: &Encoder, path: &Path, purpose: Use) -> Result<()> {
        let file = File::open(path)?;
        ensure!(
            file.metadata()?.len() == 10_000 * RECORD as u64,
            "expected 10,000 binary CIFAR-10 records"
        );
        let mut file = BufReader::new(file);
        for i in 0..10_000 {
            let mut data = [0; RECORD];
            file.read_exact(&mut data)?;
            let label = data[0] as usize;
            ensure!(label < 10, "unknown class");
            let training = !matches!(purpose, Use::Query) && self.pool[label].len() < RESERVE;
            if !training && matches!(purpose, Use::Support) {
                continue;
            }
            let pixels = RgbImage::from_fn(32, 32, |x, y| {
                let j = 1 + (y * 32 + x) as usize;
                image::Rgb([data[j], data[j + 1024], data[j + 2048]])
            });
            // Remove duplicates at the exact crop, irrespective of class.
            let crop = image::imageops::crop_imm(&pixels, 2, 2, 28, 28).to_image();
            if !self.crops.insert(crop.into_raw()) {
                continue;
            }
            let mut coarse = [0.; 192];
            for (x, y, rgb) in pixels.enumerate_pixels() {
                let j = 3 * ((y / 4) * 8 + x / 4) as usize;
                for k in 0..3 {
                    coarse[j + k] += rgb[k] as f32 / 16.;
                }
            }
            let row = Example {
                label,
                features: encoder.encode(&pixels)?,
                coarse,
            };
            if training {
                self.pool[label].push(row);
            } else {
                self.queries.push(row);
            }
            if (i + 1) % 500 == 0 {
                eprintln!("{} images processed", i + 1);
            }
        }
        Ok(())
    }
    fn trials(&self) -> Result<Vec<Trial>> {
        ensure!(
            self.pool.iter().all(|v| v.len() == RESERVE),
            "insufficient support"
        );
        let mut rng = Random(768649197);
        // Finish whole balanced blocks. No class is selected using features.
        let n = self.queries.len() / 32 * 32;
        ensure!(n >= 32, "insufficient queries");
        self.queries[..n]
            .iter()
            .enumerate()
            .map(|(i, q)| episode(q, &self.pool, i, &mut rng))
            .collect()
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let encoder = Encoder::load(&args.model)?;
    let mut data = Dataset::default();
    let fit = match args.command {
        Study::Fit { development } => {
            data.add(&encoder, &development, Use::Both)?;
            true
        }
        Study::Test { support, test } => {
            data.add(&encoder, &support, Use::Support)?;
            data.add(&encoder, &test, Use::Query)?;
            false
        }
    };
    let mut rows = data.trials()?;
    let result = if fit {
        stats::fit(&mut rows)?
    } else {
        stats::evaluate(&rows)
    };

    if let Some(path) = args.trials {
        let mut out = BufWriter::new(File::create_new(path)?);
        for row in &rows {
            serde_json::to_writer(&mut out, row)?;
            writeln!(out)?;
        }
        out.flush()?;
    }
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
