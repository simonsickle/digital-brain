//! Local extractive reader for the pinned deepset/MiniLM SQuAD 2 checkpoint.
//! The network chooses byte ranges in a passage. It cannot generate text.
mod kernel;
mod tokenizer;

use anyhow::{Context, Result, ensure};
use kernel::Dense;
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};
use tokenizer::{Piece, Tokenizer};

const D: usize = 384;
const H: usize = 32;
const INTER: usize = 1536;
const SEQUENCE: usize = 384;
const MAX_SPAN: usize = 30;
const MAX_QUESTION: usize = 64;
const MAX_WINDOWS: usize = 4;

struct Tensors<'a> {
    header: serde_json::Value,
    data: &'a [u8],
}
#[derive(Deserialize)]
struct Meta {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}
impl<'a> Tensors<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self> {
        let size = u64::from_le_bytes(
            bytes
                .get(..8)
                .context("missing safetensors header")?
                .try_into()?,
        );
        ensure!(size <= 1024 * 1024, "invalid safetensors header length");
        let end = 8 + size as usize;
        let header = serde_json::from_slice(bytes.get(8..end).context("truncated header")?)?;
        Ok(Self {
            header,
            data: &bytes[end..],
        })
    }
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let meta: Meta = serde_json::from_value(self.header[name].clone())
            .with_context(|| format!("missing tensor {name}"))?;
        let [a, b] = meta.data_offsets;
        let bytes = self.data.get(a..b).context("invalid tensor location")?;
        ensure!(
            meta.shape == shape
                && meta.dtype == "F32"
                && bytes.len() == shape.iter().product::<usize>() * 4,
            "incorrect tensor layout for {name}"
        );
        let values: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect();
        ensure!(
            values.iter().all(|x| x.is_finite()),
            "non-finite values in {name}"
        );
        Ok(values)
    }
    fn norm(&self, name: &str) -> Result<Norm> {
        Ok(Norm {
            w: self.get(&format!("{name}.weight"), &[D])?,
            b: self.get(&format!("{name}.bias"), &[D])?,
        })
    }
    fn layer(&self, i: usize) -> Result<Layer> {
        let prefix = format!("bert.encoder.layer.{i}");
        let dense = |name: &str, from, to| -> Result<Dense> {
            let weight = self.get(&format!("{prefix}.{name}.weight"), &[to, from])?;
            let bias = self.get(&format!("{prefix}.{name}.bias"), &[to])?;
            Ok(Dense::new(from, &weight, bias))
        };
        Ok(Layer {
            q: dense("attention.self.query", D, D)?,
            k: dense("attention.self.key", D, D)?,
            v: dense("attention.self.value", D, D)?,
            attn: dense("attention.output.dense", D, D)?,
            attn_norm: self.norm(&format!("{prefix}.attention.output.LayerNorm"))?,
            up: dense("intermediate.dense", D, INTER)?,
            down: dense("output.dense", INTER, D)?,
            norm: self.norm(&format!("{prefix}.output.LayerNorm"))?,
        })
    }
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}
impl Norm {
    fn apply(&self, x: &mut [f32], residual: Option<&[f32]>) {
        if let Some(skip) = residual {
            for (a, b) in x.iter_mut().zip(skip) {
                *a += *b
            }
        }
        for row in x.as_chunks_mut::<D>().0.iter_mut() {
            let mean = row.iter().sum::<f32>() / D as f32;
            let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / D as f32;
            let inv = 1. / (var + 1e-12).sqrt();
            for (j, a) in row.iter_mut().enumerate() {
                *a = (*a - mean) * inv * self.w[j] + self.b[j];
            }
        }
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0.; 8];
    for (a, b) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0.iter()) {
        for i in 0..8 {
            sums[i] += a[i] * b[i]
        }
    }
    sums.iter().sum()
}

fn attend(q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    let n = q.len() / D;
    let mut y = vec![0.; q.len()];
    let mut scores = vec![0f32; n];
    let scale = 1. / (H as f32).sqrt();
    for h in (0..D).step_by(H) {
        for (row, out) in q
            .as_chunks::<D>()
            .0
            .iter()
            .zip(y.as_chunks_mut::<D>().0.iter_mut())
        {
            let head = &row[h..h + H];
            let mut best = f32::NEG_INFINITY;
            for (s, key) in scores.iter_mut().zip(k.as_chunks::<D>().0.iter()) {
                *s = dot(head, &key[h..h + H]) * scale;
                best = best.max(*s);
            }
            let mut den = 0.;
            for s in &mut scores {
                *s = (*s - best).exp();
                den += *s
            }
            let dest = &mut out[h..h + H];
            let inv = 1. / den;
            for (s, values) in scores.iter().zip(v.as_chunks::<D>().0.iter()) {
                let prob = s * inv;
                let value = &values[h..h + H];
                for j in 0..H {
                    dest[j] += prob * value[j]
                }
            }
        }
    }
    y
}

// erf approximation from Abramowitz and Stegun, 7.1.26.
#[inline]
fn gelu(x: f32) -> f32 {
    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1. / (1. + 0.3275911 * z);
    let p = ((((1.0614054 * t - 1.4531521) * t + 1.4214138) * t - 0.28449672) * t + 0.2548296) * t;
    let tail = 0.5 * p * (-z * z).exp();
    x * if x < 0. { tail } else { 1. - tail }
}
struct Layer {
    q: Dense,
    k: Dense,
    v: Dense,
    attn: Dense,
    attn_norm: Norm,
    up: Dense,
    down: Dense,
    norm: Norm,
}
impl Layer {
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let heads = attend(&self.q.run(x), &self.k.run(x), &self.v.run(x));
        let mut y = self.attn.run(&heads);
        self.attn_norm.apply(&mut y, Some(x));
        let mut hidden = self.up.run(&y);
        for a in &mut hidden {
            *a = gelu(*a)
        }
        let mut z = self.down.run(&hidden);
        self.norm.apply(&mut z, Some(&y));
        z
    }
}

/// Share a loaded checkpoint across research workers. No session state is stored here.
pub struct Extractor {
    tokens: Tokenizer,
    words: Vec<f32>,
    position: Vec<f32>,
    roles: Vec<f32>,
    norm: Norm,
    layers: Vec<Layer>,
    output: Vec<f32>,
    bias: Vec<f32>,
}

/// The best source span even when the no-answer score wins. A negative
/// margin favors abstention. This score is not a truth probability.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub margin: f32,
    pub windows: usize,
    pub truncated: bool,
}

impl Extractor {
    pub fn load(directory: &Path) -> Result<Self> {
        let path = directory.join("model.safetensors");
        ensure!(
            fs::metadata(&path)?.len() <= 150_000_000
                && fs::metadata(directory.join("vocab.txt"))?.len() <= 400_000,
            "oversized reader checkpoint"
        );
        let tokens = Tokenizer::load(&fs::read_to_string(directory.join("vocab.txt"))?)?;
        let bytes = fs::read(path)?;
        let t = Tensors::parse(&bytes)?;
        Ok(Self {
            tokens,
            words: t.get("bert.embeddings.word_embeddings.weight", &[30522, D])?,
            position: t.get("bert.embeddings.position_embeddings.weight", &[512, D])?,
            roles: t.get("bert.embeddings.token_type_embeddings.weight", &[2, D])?,
            norm: t.norm("bert.embeddings.LayerNorm")?,
            layers: (0..12).map(|i| t.layer(i)).collect::<Result<_>>()?,
            output: t.get("qa_outputs.weight", &[2, D])?,
            bias: t.get("qa_outputs.bias", &[2])?,
        })
    }

    fn logits(&self, ids: &[usize], first: usize) -> Vec<[f32; 2]> {
        let mut x = vec![0.; ids.len() * D];
        for (i, (row, id)) in x.as_chunks_mut::<D>().0.iter_mut().zip(ids).enumerate() {
            let role = usize::from(i >= first) * D;
            for (j, v) in row.iter_mut().enumerate() {
                *v = self.words[id * D + j] + self.roles[role + j] + self.position[i * D + j];
            }
        }
        self.norm.apply(&mut x, None);
        for layer in &self.layers {
            x = layer.apply(&x)
        }
        x.as_chunks::<D>()
            .0
            .iter()
            .map(|row| {
                [
                    dot(row, &self.output[..D]) + self.bias[0],
                    dot(row, &self.output[D..]) + self.bias[1],
                ]
            })
            .collect()
    }

    fn window(&self, question: &[Piece], passage: &[Piece]) -> Option<Span> {
        let mut ids = Vec::with_capacity(question.len() + passage.len() + 3);
        ids.push(101);
        ids.extend(question.iter().map(|p| p.id));
        ids.push(102);
        let first = ids.len();
        ids.extend(passage.iter().map(|p| p.id));
        ids.push(102);
        let logits = self.logits(&ids, first);
        let null = logits[0][0] + logits[0][1];
        let logits = &logits[first..first + passage.len()];
        let mut best: Option<Span> = None;
        for (i, p) in passage.iter().enumerate() {
            for j in i..passage.len().min(i + MAX_SPAN) {
                let margin = logits[i][0] + logits[j][1] - null;
                if margin.is_finite() && best.as_ref().is_none_or(|s| s.margin < margin) {
                    best = Some(Span {
                        start: p.start,
                        end: passage[j].end,
                        margin,
                        windows: 1,
                        truncated: false,
                    });
                }
            }
        }
        best
    }

    /// Up to four overlapping windows, capped at 384 tokens per pass.
    pub fn read(&self, question: &str, passage: &str) -> Option<Span> {
        if question.len() > 16_384 || passage.len() > 65_536 {
            return None;
        }
        let mut q = self.tokens.split(question);
        let p = self.tokens.split(passage);
        if q.is_empty() || p.is_empty() {
            return None;
        }
        let shortened = q.len() > MAX_QUESTION;
        q.truncate(MAX_QUESTION);
        let capacity = SEQUENCE - 3 - q.len();
        let mut begin = 0;
        let mut best: Option<Span> = None;
        for step in 1..=MAX_WINDOWS {
            let end = p.len().min(begin + capacity);
            let candidate = self.window(&q, &p[begin..end])?;
            if best.as_ref().is_none_or(|s| s.margin < candidate.margin) {
                best = Some(candidate)
            }
            if end == p.len() || step == MAX_WINDOWS {
                if let Some(s) = best.as_mut() {
                    s.windows = step;
                    s.truncated = shortened || end < p.len()
                }
                break;
            }
            begin = end - MAX_SPAN;
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn truncated_or_badly_shaped_tensors_fail_closed() {
        for raw in [&[][..], &[0; 7], &[255; 8], &[32, 0, 0, 0, 0, 0, 0, 0]] {
            assert!(Tensors::parse(raw).is_err());
        }
        let mut t = Tensors {
            header: serde_json::json!({"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}),
            data: &[0; 8],
        };
        assert_eq!(t.get("x", &[2]).unwrap(), vec![0., 0.]);
        assert!(t.get("x", &[2, 1]).is_err());
        assert!(t.get("missing", &[2]).is_err());
        t.data = &[255; 8];
        assert!(t.get("x", &[2]).is_err());
        t.data = &[0; 4];
        assert!(t.get("x", &[2]).is_err());
    }
}
