//! Local transducers. Raw files and paths never go to the language model.
use crate::{Senses, Stimulus, clamp};
use anyhow::{Result, bail, ensure};
use std::{io::Cursor, path::Path};
pub fn read(path: &Path) -> Result<Stimulus> {
    read_media(path, false)
}
/// Keep a bounded crop for the optional image encoder.
pub fn capture(path: &Path) -> Result<Stimulus> {
    read_media(path, true)
}
fn read_media(path: &Path, with_frame: bool) -> Result<Stimulus> {
    ensure!(
        path.is_file() && path.metadata()?.len() <= 16 * 1024 * 1024,
        "expected a regular file up to 16 MiB"
    );
    use std::io::Read;
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(16 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    decode_media(&bytes, with_frame)
}
pub fn decode(data: &[u8]) -> Result<Stimulus> {
    decode_media(data, false)
}
pub fn decode_media(data: &[u8], with_frame: bool) -> Result<Stimulus> {
    ensure!(data.len() <= 16 * 1024 * 1024, "sensor data too large");
    if data.starts_with(b"RIFF") {
        audio(data)
    } else {
        vision(data, with_frame)
    }
}
fn vision(data: &[u8], with_frame: bool) -> Result<Stimulus> {
    let mut reader = image::ImageReader::new(Cursor::new(data)).with_guessed_format()?;
    let mut limit = image::Limits::default();
    limit.max_image_width = Some(4096);
    limit.max_image_height = Some(4096);
    limit.max_alloc = Some(96 * 1024 * 1024);
    reader.limits(limit);
    let decoded = reader.decode()?;
    let im = decoded.thumbnail(128, 128).to_rgb8();
    let frame = if with_frame {
        Some(crate::vision::Frame::new(&decoded.into_rgb8())?)
    } else {
        None
    };
    let mut totals = [0.; 3];
    let mut light = 0.;
    let mut sq = 0.;
    let n = (im.width() * im.height()) as f64;
    ensure!(n > 0., "empty image");
    for p in im.pixels() {
        let [r, g, b] = p.0.map(|v| v as f64 / 255.);
        for (t, v) in totals.iter_mut().zip([r, g, b]) {
            *t += v / n;
        }
        let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        light += l / n;
        sq += l * l / n;
    }
    let contrast = (sq - light * light).max(0.).sqrt();
    let [r, g, b] = totals;
    let hue = if r.max(g).max(b) - r.min(g).min(b) < 0.07 {
        "neutral"
    } else if r > g && r > b {
        "red"
    } else if g > b {
        "green"
    } else {
        "blue"
    };
    Ok(Stimulus {
        text: format!(
            "Visual input. Dominant tone {hue}, brightness {:.0}%, contrast {:.0}%.",
            light * 100.,
            contrast * 100.
        ),
        senses: Senses {
            sight: clamp(light + contrast * 0.6),
            ..Default::default()
        },
        novelty: clamp(contrast * 2.),
        frame,
        ..Default::default()
    })
}
fn audio(data: &[u8]) -> Result<Stimulus> {
    let mut reader = hound::WavReader::new(Cursor::new(data))?;
    let spec = reader.spec();
    ensure!(
        spec.sample_rate > 0 && spec.channels > 0 && spec.channels <= 8,
        "bad audio format"
    );
    let mut count = 0;
    let mut peak = 0.0_f64;
    let mut sq = 0.;
    let mut ingest = |s: f64| -> Result<()> {
        ensure!(s.is_finite(), "nonfinite audio sample");
        let s = s.abs().min(1.);
        peak = peak.max(s);
        sq += s * s;
        count += 1;
        Ok(())
    };
    match spec.sample_format {
        hound::SampleFormat::Int if (1..=32).contains(&spec.bits_per_sample) => {
            let scale = (1_u64 << (spec.bits_per_sample - 1)) as f64;
            for s in reader.samples::<i32>() {
                ingest(s? as f64 / scale)?;
            }
        }
        hound::SampleFormat::Float => {
            for s in reader.samples::<f32>() {
                ingest(s? as f64)?;
            }
        }
        _ => bail!("unsupported WAV sample format"),
    }
    ensure!(count > 0, "empty audio");
    let rms = (sq / count as f64).sqrt();
    Ok(Stimulus {
        text: format!(
            "Sound lasting {:.2}s. Peak {:.0}%, RMS {:.0}%.",
            count as f64 / spec.channels as f64 / spec.sample_rate as f64,
            100. * peak,
            100. * rms
        ),
        senses: Senses {
            sound: peak,
            ..Default::default()
        },
        novelty: clamp(peak - rms),
        ..Default::default()
    })
}
