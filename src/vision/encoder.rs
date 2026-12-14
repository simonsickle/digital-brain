//! Eval-only timm MobileNetV3 Small 1.0. Filters are packed at load time.
//! Spatial buffers are square and channel-last throughout.
use super::Embedding;
use crate::neural::{Dense, Tensors};
use anyhow::{Result, ensure};
use image::{RgbImage, imageops};
use std::{fs::File, io::Read, path::Path};

const SIDE: usize = 224;
const CHANNELS: usize = 576;

fn hard_sigmoid(x: f32) -> f32 {
    (x + 3.).clamp(0., 6.) * (1. / 6.)
}

fn activate(x: &mut [f32], swish: bool) {
    if swish {
        for a in x {
            *a *= hard_sigmoid(*a);
        }
    } else {
        for a in x {
            *a = a.max(0.);
        }
    }
}

fn pool(x: &[f32], channels: usize) -> Vec<f32> {
    let mut y = vec![0.; channels];
    for row in x.chunks_exact(channels) {
        for (a, b) in y.iter_mut().zip(row) {
            *a += b;
        }
    }
    let scale = 1. / (x.len() / channels) as f32;
    for a in &mut y {
        *a *= scale;
    }
    y
}

// Weight and bias for a convolution followed by frozen batch normalization.
// All shapes originate from the architecture below, never the weight file.
fn folded(t: &Tensors, conv: &str, bn: &str, shape: [usize; 4]) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut weights = t.get(&format!("{conv}.weight"), &shape)?;
    let param = |part| t.get(&format!("{bn}.{part}"), &[shape[0]]);
    let gamma = param("weight")?;
    let mut bias = param("bias")?;
    let mean = param("running_mean")?;
    let var = param("running_var")?;
    for (o, out) in weights
        .chunks_exact_mut(shape[1..].iter().product())
        .enumerate()
    {
        ensure!(var[o] >= 0., "negative batch variance");
        let scale = gamma[o] / (var[o] + 1e-5).sqrt();
        bias[o] -= scale * mean[o];
        for w in out {
            *w *= scale;
        }
    }
    ensure!(
        weights.iter().chain(&bias).all(|x| x.is_finite()),
        "invalid folded weights"
    );
    Ok((weights, bias))
}

/// Use the same matrix kernel as the text reader. Non-aligned channel
/// counts need padding only while computing the projection.
struct Projection {
    matrix: Dense,
    output: usize,
}

impl Projection {
    fn new(input: usize, (mut w, mut b): (Vec<f32>, Vec<f32>)) -> Self {
        let output = b.len();
        let stride = output.next_multiple_of(32);
        b.resize(stride, 0.);
        w.resize(input * stride, 0.);
        Self {
            matrix: Dense::new(input, &w, b),
            output,
        }
    }
    fn biased(t: &Tensors, conv: &str, input: usize, output: usize) -> Result<Self> {
        let w = t.get(&format!("{conv}.weight"), &[output, input, 1, 1])?;
        let b = t.get(&format!("{conv}.bias"), &[output])?;
        Ok(Self::new(input, (w, b)))
    }
    fn normalized(t: &Tensors, conv: &str, bn: &str, input: usize, output: usize) -> Result<Self> {
        Ok(Self::new(
            input,
            folded(t, conv, bn, [output, input, 1, 1])?,
        ))
    }
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut y = self.matrix.run(x);
        let stride = self.output.next_multiple_of(32);
        if self.output != stride {
            let n = y.len() / stride;
            for row in 1..n {
                let i = row * stride;
                y.copy_within(i..i + self.output, row * self.output);
            }
            y.truncate(n * self.output);
        }
        y
    }
}

struct Depthwise {
    weights: Vec<f32>,
    bias: Vec<f32>,
    width: usize,
    stride: usize,
}

impl Depthwise {
    fn new(
        t: &Tensors,
        conv: &str,
        bn: &str,
        c: usize,
        width: usize,
        stride: usize,
    ) -> Result<Self> {
        let (raw, bias) = folded(t, conv, bn, [c, 1, width, width])?;
        let mut weights = vec![0.; raw.len()];
        for (i, row) in weights.chunks_exact_mut(c).enumerate() {
            for (j, w) in row.iter_mut().enumerate() {
                *w = raw[j * width * width + i];
            }
        }
        Ok(Self {
            weights,
            bias,
            width,
            stride,
        })
    }
    fn apply(&self, x: &[f32], side: usize) -> Vec<f32> {
        let c = self.bias.len();
        let m = side.div_ceil(self.stride);
        let pad = self.width / 2;
        let mut y = self.bias.repeat(m * m);
        for (i, kernel) in self.weights.chunks_exact(c).enumerate() {
            let dy = i / self.width;
            let dx = i % self.width;
            for oy in 0..m {
                let iy = (oy * self.stride + dy).wrapping_sub(pad);
                if iy >= side {
                    continue;
                }
                for ox in 0..m {
                    let ix = (ox * self.stride + dx).wrapping_sub(pad);
                    if ix >= side {
                        continue;
                    }
                    let dst = (oy * m + ox) * c;
                    let src = (iy * side + ix) * c;
                    let out = &mut y[dst..dst + c];
                    let pixel = &x[src..src + c];
                    for j in 0..c {
                        out[j] += pixel[j] * kernel[j];
                    }
                }
            }
        }
        y
    }
}

struct Block {
    expand: Option<Projection>,
    depth: Depthwise,
    attention: Option<(Projection, Projection)>,
    project: Projection,
    swish: bool,
    residual: bool,
}

impl Block {
    fn apply(&self, x: Vec<f32>, side: usize) -> Vec<f32> {
        let mut z = if let Some(layer) = &self.expand {
            let mut h = layer.apply(&x);
            activate(&mut h, self.swish);
            self.depth.apply(&h, side)
        } else {
            self.depth.apply(&x, side)
        };
        activate(&mut z, self.swish);
        if let Some((reduce, expand)) = &self.attention {
            let mut pooled = reduce.apply(&pool(&z, self.depth.bias.len()));
            activate(&mut pooled, false);
            let mut scale = expand.apply(&pooled);
            for a in &mut scale {
                *a = hard_sigmoid(*a);
            }
            for pixel in z.chunks_exact_mut(scale.len()) {
                for (a, b) in pixel.iter_mut().zip(&scale) {
                    *a *= b;
                }
            }
        }
        let mut y = self.project.apply(&z);
        if self.residual {
            for (a, b) in y.iter_mut().zip(x) {
                *a += b;
            }
        }
        y
    }
}

pub struct Encoder {
    stem: Projection,
    blocks: Vec<Block>,
    final_conv: Projection,
    head: Projection,
}

impl Encoder {
    pub fn load(dir: &Path) -> Result<Self> {
        let file = File::open(dir.join("model.safetensors"))?;
        const BYTES: u64 = 10_241_912;
        ensure!(
            file.metadata()?.is_file() && file.metadata()?.len() == BYTES,
            "expected the checkpoint from scripts/vision.sh"
        );
        let mut bytes = Vec::new();
        file.take(BYTES).read_to_end(&mut bytes)?;
        ensure!(bytes.len() as u64 == BYTES, "incomplete checkpoint");
        Self::build(&Tensors::parse(&bytes)?)
    }

    fn build(t: &Tensors) -> Result<Self> {
        let stem = Projection::new(27, folded(t, "conv_stem", "bn1", [16, 3, 3, 3])?);
        let mut blocks = vec![];
        let mut input = 16;
        // Stage, block, expansion width, output width, stride, squeeze width.
        for (stage, index, hidden, output, stride, squeeze) in [
            (0, 0, 16, 16, 2, 8),
            (1, 0, 72, 24, 2, 0),
            (1, 1, 88, 24, 1, 0),
            (2, 0, 96, 40, 2, 24),
            (2, 1, 240, 40, 1, 64),
            (2, 2, 240, 40, 1, 64),
            (3, 0, 120, 48, 1, 32),
            (3, 1, 144, 48, 1, 40),
            (4, 0, 288, 96, 2, 72),
            (4, 1, 576, 96, 1, 144),
            (4, 2, 576, 96, 1, 144),
        ] {
            let p = format!("blocks.{stage}.{index}");
            let conv = |name, bn, from, to| {
                Projection::normalized(t, &format!("{p}.{name}"), &format!("{p}.bn{bn}"), from, to)
            };
            let first = stage == 0;
            let expand = if first {
                None
            } else {
                Some(conv("conv_pw", 1, input, hidden)?)
            };
            let depth = Depthwise::new(
                t,
                &format!("{p}.conv_dw"),
                &format!("{p}.bn{}", if first { 1 } else { 2 }),
                hidden,
                if stage < 2 { 3 } else { 5 },
                stride,
            )?;
            let attention = if squeeze == 0 {
                None
            } else {
                Some((
                    Projection::biased(t, &format!("{p}.se.conv_reduce"), hidden, squeeze)?,
                    Projection::biased(t, &format!("{p}.se.conv_expand"), squeeze, hidden)?,
                ))
            };
            let project = if first {
                conv("conv_pw", 2, hidden, output)?
            } else {
                conv("conv_pwl", 3, hidden, output)?
            };
            blocks.push(Block {
                expand,
                depth,
                attention,
                project,
                swish: stage >= 2,
                residual: input == output && stride == 1,
            });
            input = output;
        }
        let final_conv =
            Projection::normalized(t, "blocks.5.0.conv", "blocks.5.0.bn1", input, CHANNELS)?;
        let head = Projection::biased(t, "conv_head", CHANNELS, 1024)?;
        Ok(Self {
            stem,
            blocks,
            final_conv,
            head,
        })
    }

    /// Center crop at source resolution first to bound the work on thin images.
    pub fn encode(&self, image: &RgbImage) -> Result<Embedding> {
        self.describe(&Self::prepare(image)?)
    }

    pub(super) fn prepare(image: &RgbImage) -> Result<RgbImage> {
        let (w, h) = image.dimensions();
        ensure!(
            (1..=4096).contains(&w) && (1..=4096).contains(&h),
            "invalid image size"
        );
        let size = (w.min(h) * 7 + 4) / 8;
        let crop = imageops::crop_imm(image, (w - size) / 2, (h - size) / 2, size, size);
        let pixels = imageops::resize(
            &*crop,
            SIDE as u32,
            SIDE as u32,
            imageops::FilterType::CatmullRom,
        );
        Ok(pixels)
    }

    fn features(&self, pixels: &RgbImage) -> Vec<f32> {
        let mut image = vec![[0.; 3]; (SIDE + 2) * (SIDE + 2)];
        for (x, y, p) in pixels.enumerate_pixels() {
            image[(y as usize + 1) * (SIDE + 2) + x as usize + 1] = std::array::from_fn(|c| {
                (p.0[c] as f32 / 255. - [0.485, 0.456, 0.406][c]) / [0.229, 0.224, 0.225][c]
            });
        }
        let mut side = SIDE / 2;
        let mut patches = vec![0.; side * side * 27];
        for (i, row) in patches.as_chunks_mut::<27>().0.iter_mut().enumerate() {
            let origin = (i / side * (SIDE + 2) + i % side) * 2;
            for j in 0..9 {
                let pixel = image[origin + j / 3 * (SIDE + 2) + j % 3];
                for c in 0..3 {
                    row[c * 9 + j] = pixel[c];
                }
            }
        }
        let mut x = self.stem.apply(&patches);
        activate(&mut x, true);
        for block in &self.blocks {
            x = block.apply(x, side);
            side = side.div_ceil(block.depth.stride);
        }
        let mut y = self.final_conv.apply(&x);
        activate(&mut y, true);
        pool(&y, CHANNELS)
    }

    pub(super) fn describe(&self, pixels: &RgbImage) -> Result<Embedding> {
        let mut y = self.head.apply(&self.features(pixels));
        activate(&mut y, true);
        let norm = y.iter().map(|a| a * a).sum::<f32>().sqrt();
        ensure!(norm.is_finite() && norm > 1e-8, "invalid image descriptor");
        for a in &mut y {
            *a /= norm;
        }
        // A duplicate check on the normalized crop. This is independent
        // of model arithmetic, file names, EXIF and the original codec.
        let crop = pixels.as_raw().iter().fold(0xcbf29ce484222325u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        });
        Ok(Embedding { values: y, crop })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_compacts_the_unaligned_tail() {
        for c in [8, 16, 24, 32, 40, 72, 88, 96, 120] {
            let bias = (0..c).map(|j| j as f32 / 4.).collect();
            let layer = Projection::new(3, ([0.5, 1., -0.5].repeat(c), bias));
            let input: Vec<_> = (0..57).map(|j| j as f32).collect();
            let result = layer.apply(&input);
            assert_eq!(result.len(), 19 * c);
            for (i, &v) in result.iter().enumerate() {
                assert_eq!(v, (i / c * 3) as f32 + (i % c) as f32 / 4.);
            }
        }
    }

    #[test]
    fn depthwise_keeps_channels_and_padding_separate() {
        let x = vec![
            1., 10., 2., 20., 3., 30., 4., 40., 5., 50., 6., 60., 7., 70., 8., 80., 9., 90.,
        ];
        let dw = Depthwise {
            weights: [1., -1.].repeat(9),
            bias: vec![1., 2.],
            width: 3,
            stride: 2,
        };
        assert_eq!(
            dw.apply(&x, 3),
            vec![13., -118., 17., -158., 25., -238., 29., -278.]
        );
        assert_eq!(pool(&x, 2), vec![5., 50.]);
    }
}
