//! A small, optional observer of expressed tone. It estimates the sign of
//! an utterance, never a speaker's identity, a particular loss or a diagnosis.
use super::{Expression, Situation, Subject};
use crate::Stimulus;
use anyhow::{Result, ensure};
use serde::Serialize;
use std::{
    fmt, fs,
    io::{Read, Write},
    path::Path,
};

pub(super) const WIDTH: usize = 1 << 18;
pub(super) const CLASSES: usize = 3;
pub(super) type Scores = [f32; CLASSES];
pub(super) type Bag = Vec<(usize, f32)>;
pub const THRESHOLD: f32 = 0.75;
const MAGIC: &[u8; 8] = b"TONE001\0";
const FILE_BYTES: usize = MAGIC.len() + 4 * (1 + CLASSES * (WIDTH + 1));

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[repr(usize)]
pub enum Polarity {
    Positive,
    Negative,
    Unclear,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Estimate {
    pub positive: f32,
    pub negative: f32,
    pub unclear: f32,
}
impl Estimate {
    pub(super) fn from_logits(mut z: Scores, temperature: f32) -> Self {
        let top = z.into_iter().fold(f32::NEG_INFINITY, f32::max);
        for x in &mut z {
            *x = ((*x - top) / temperature).exp();
        }
        let sum = z.iter().sum::<f32>();
        let [positive, negative, unclear] = z.map(|x| x / sum);
        Self {
            positive,
            negative,
            unclear,
        }
    }
    pub(super) fn probabilities(self) -> Scores {
        [self.positive, self.negative, self.unclear]
    }
    pub fn strongest(self) -> Polarity {
        if self.positive > self.negative && self.positive > self.unclear {
            Polarity::Positive
        } else if self.negative > self.positive && self.negative > self.unclear {
            Polarity::Negative
        } else {
            Polarity::Unclear
        }
    }
    /// An uncertain or mixed result never creates a social measurement.
    pub fn expression(self) -> Option<Expression> {
        let p = self.probabilities();
        if !p.iter().all(|x| (0.0..=1.0).contains(x)) || (p.iter().sum::<f32>() - 1.).abs() > 1e-5 {
            return None;
        }
        let situation = if self.positive >= THRESHOLD {
            Situation::Pleasant
        } else if self.negative >= THRESHOLD {
            Situation::Unpleasant
        } else {
            return None;
        };
        // Confidence and emotional intensity are different quantities.
        // Use the same modest input amplitude for every accepted estimate.
        Some(Expression {
            subject: Subject::Speaker,
            situation,
            intensity: 0.48,
        })
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ToneReport {
    pub estimate: Estimate,
    pub eligible: bool,
    pub inferred: Option<Expression>,
    pub threshold: f32,
}

/// Only first-person statements can activate an inferred response. Concrete
/// observations, social rules, commands and information requests come first.
pub fn eligible(s: &Stimulus) -> bool {
    if s.expression.is_some()
        || s.speaker.len() > 64
        || s.text.contains(['?', '"', '“', '”', '‘', '\n', '|', '`'])
        // A leading apostrophe may introduce a quotation. Keep contractions.
        || s.text.split_whitespace().any(|token| token.starts_with(['\'','’']))
        || s.text.chars().count() > 400
        || [
            s.pain,
            s.threat,
            s.urgency,
            s.obstacle,
            s.loss,
            s.social,
            s.reward,
            s.pleasantness,
            s.embarrassment,
            s.disgust,
            s.mask,
        ]
        .iter()
        .any(|v| *v != 0.)
    {
        return false;
    }
    let raw = s.text.trim().to_ascii_lowercase();
    let mut words = raw
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty());
    if !matches!(words.next(), Some("i" | "my" | "we" | "our")) {
        return false;
    }
    if raw.starts_with("my name ")
        || raw.starts_with("i need you ")
        || raw.starts_with("i want you ")
        || raw.starts_with("i would like you ")
    {
        return false;
    }
    !words.any(|w| {
        matches!(
            w,
            "if" | "pretend"
                | "suppose"
                | "imagine"
                | "translate"
                | "pretending"
                | "asked"
                | "said"
                | "wrote"
                | "quoted"
                | "says"
                | "reported"
        )
    })
}

/// Kept outside saved brain state. All weights are loaded before the first
/// event. Sharing a brain snapshot never duplicates or exports the model.
pub struct Listener {
    pub(super) weights: Box<[Scores]>,
    pub(super) bias: Scores,
    pub(super) temperature: f32,
}
impl fmt::Debug for Listener {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Listener")
            .field("width", &WIDTH)
            .field("temperature", &self.temperature)
            .finish_non_exhaustive()
    }
}
impl Listener {
    pub fn temperature(&self) -> f32 {
        self.temperature
    }
    pub fn read(&self, text: &str) -> Estimate {
        Estimate::from_logits(self.logits(&features(text)), self.temperature)
    }
    pub fn report(&self, s: &Stimulus) -> ToneReport {
        let estimate = self.read(&s.text);
        let eligible = eligible(s);
        ToneReport {
            estimate,
            eligible,
            inferred: if eligible {
                estimate.expression()
            } else {
                None
            },
            threshold: THRESHOLD,
        }
    }
    pub(super) fn logits(&self, bag: &Bag) -> Scores {
        let mut z = self.bias;
        for &(index, x) in bag {
            for (v, w) in z.iter_mut().zip(self.weights[index]) {
                *v += w * x;
            }
        }
        z
    }
    pub fn save_new(&self, path: &Path) -> Result<()> {
        let mut out = std::io::BufWriter::new(fs::File::create_new(path)?);
        out.write_all(MAGIC)?;
        out.write_all(&self.temperature.to_le_bytes())?;
        for x in self.bias.iter().chain(self.weights.iter().flatten()) {
            out.write_all(&x.to_le_bytes())?;
        }
        out.flush()?;
        Ok(())
    }
    pub fn load(path: &Path) -> Result<Self> {
        let file = fs::File::open(path)?;
        ensure!(
            file.metadata()?.len() == FILE_BYTES as u64,
            "unexpected tone model size"
        );
        let mut data = vec![0; FILE_BYTES];
        file.take(FILE_BYTES as u64).read_exact(&mut data)?;
        ensure!(data.starts_with(MAGIC), "unknown tone model");
        let mut scalars = data[MAGIC.len()..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v));
        let temperature = scalars.next().unwrap();
        ensure!(
            (0.1..=10.).contains(&temperature),
            "invalid tone temperature"
        );
        let mut weights = vec![[0.; CLASSES]; WIDTH].into_boxed_slice();
        let mut bias = [0.; CLASSES];
        for v in bias.iter_mut().chain(weights.iter_mut().flatten()) {
            let w = scalars.next().unwrap();
            ensure!((-128.0..=128.).contains(&w), "invalid tone coefficient");
            *v = w;
        }
        Ok(Self {
            weights,
            bias,
            temperature,
        })
    }
}

// A signed feature hash gives a fixed memory bound and needs no stored
// dictionary of words, usernames, sentences or training example IDs.
fn digest(namespace: u32, bytes: &[u8]) -> u32 {
    bytes.iter().fold(2166136261u32 ^ namespace, |h, &b| {
        (h ^ u32::from(b)).wrapping_mul(16777619)
    })
}
pub(super) fn features(text: &str) -> Bag {
    let mut bag = Vec::new();
    let mut emit = |key: u32, value: f32| {
        let index = key as usize & (WIDTH - 1);
        bag.push((index, if key >> 31 == 0 { value } else { -value }));
    };
    let mut prev = None;
    let mut negate = 0;
    let raw = text
        .chars()
        .take(1200)
        .collect::<String>()
        .to_lowercase()
        .replace('’', "'");
    for word in raw
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|s| !s.is_empty())
    {
        let word = word.trim_matches('\'');
        if word.is_empty() {
            continue;
        }
        let token = digest(1, word.as_bytes());
        emit(token, 1.);
        if let Some(p) = prev {
            emit(digest(p, &token.to_le_bytes()), 0.42);
        }
        prev = Some(token);
        if negate > 0 {
            emit(token ^ 0x438f_aea3, 0.7);
            negate -= 1;
        }
        if matches!(word, "not" | "no" | "never" | "without") || word.ends_with("n't") {
            negate = 3;
        }
        if (4..=32).contains(&word.len()) && word.is_ascii() {
            let padded = format!("^{word}$");
            for part in padded.as_bytes().windows(4) {
                emit(digest(2, part), 0.19);
            }
        }
    }
    for c in raw
        .chars()
        .filter(|v| matches!(v, '!' | '?' | ':') || !v.is_ascii() && !v.is_alphanumeric())
    {
        emit(digest(3, &(c as u32).to_le_bytes()), 0.7);
    }
    bag.sort_unstable_by_key(|v| v.0);
    bag.dedup_by_key(|v| v.0);
    let norm = bag.iter().map(|(_, x)| x * x).sum::<f32>().max(1.).sqrt();
    for (_, v) in &mut bag {
        *v /= norm;
    }
    bag
}
