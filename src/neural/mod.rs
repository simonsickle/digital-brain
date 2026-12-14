//! Small CPU primitives shared by the local image encoder and text reader.
mod kernel;
use anyhow::{Context, Result, ensure};
pub(crate) use kernel::Dense;
use serde::Deserialize;

pub(crate) struct Tensors<'a> {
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
    pub(crate) fn parse(bytes: &'a [u8]) -> Result<Self> {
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
    pub(crate) fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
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
