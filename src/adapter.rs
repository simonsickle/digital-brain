//! Sparse rank-one GGUF LoRA bases for the pinned Qwen 2.5 0.5B output head.
//! Each coefficient multiplies e_token * h_ref^T / ||h_ref||².
use anyhow::{Result, ensure};
use std::{fs, path::Path};
fn string(buf: &mut Vec<u8>, s: &str) {
    buf.extend((s.len() as u64).to_le_bytes());
    buf.extend(s.as_bytes());
}
fn tensor(buf: &mut Vec<u8>, name: &str, shape: [u64; 2], offset: u64) {
    string(buf, name);
    buf.extend(2_u32.to_le_bytes());
    for n in shape {
        buf.extend(n.to_le_bytes());
    }
    buf.extend(0_u32.to_le_bytes()); // GGML_TYPE_F32
    buf.extend(offset.to_le_bytes());
}
fn basis(token: usize, h: &[f32]) -> Vec<u8> {
    let mut buf = b"GGUF".to_vec();
    buf.extend(3_u32.to_le_bytes());
    buf.extend(2_u64.to_le_bytes());
    buf.extend(4_u64.to_le_bytes());
    for (name, value) in [
        ("general.architecture", "qwen2"),
        ("general.type", "adapter"),
        ("adapter.type", "lora"),
    ] {
        string(&mut buf, name);
        buf.extend(8_u32.to_le_bytes());
        string(&mut buf, value);
    }
    string(&mut buf, "adapter.lora.alpha");
    buf.extend(6_u32.to_le_bytes());
    buf.extend(1_f32.to_le_bytes());
    tensor(&mut buf, "output.weight.lora_a", [896, 1], 0);
    tensor(&mut buf, "output.weight.lora_b", [1, 151936], 896 * 4);
    buf.resize(buf.len().next_multiple_of(32), 0);
    let norm2: f32 = h.iter().map(|v| v * v).sum();
    for v in h {
        buf.extend((v / norm2).to_le_bytes());
    }
    let pos = buf.len() + token * 4;
    buf.resize(buf.len() + 151936 * 4, 0);
    buf[pos..pos + 4].copy_from_slice(&1_f32.to_le_bytes());
    buf
}
pub fn write(dir: &Path) -> Result<()> {
    let h: Vec<f32> = serde_json::from_str(include_str!("../calibration/hidden.json"))?;
    ensure!(h.len() == 896, "wrong calibration dimension");
    fs::create_dir_all(dir)?;
    // Token IDs for the first piece in each action, in the same order as PLASTIC_ACTIONS.
    for (i, token) in [
        6818, 34913, 704, 6459, 4580, 32066, 97327, 3927, 14881, 76, 76439, 3182, 2674,
    ]
    .into_iter()
    .enumerate()
    {
        let path = dir.join(format!("action-{i}.gguf"));
        fs::write(path, basis(token, &h))?;
    }
    Ok(())
}
