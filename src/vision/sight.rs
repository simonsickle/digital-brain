use super::{Concepts, Embedding, Encoder, Recognition};
use anyhow::{Context, Result, ensure};
use image::RgbImage;
use serde::{Deserialize, Serialize};
use std::{fmt, sync::Arc};

/// A bounded crop for admission and optional in-memory REPL replay.
/// Never serialized, even as part of a saved stimulus.
#[derive(Clone)]
pub struct Frame(Arc<RgbImage>);
impl Frame {
    pub fn new(image: &RgbImage) -> Result<Self> {
        Ok(Self(Arc::new(Encoder::prepare(image)?)))
    }
}
impl fmt::Debug for Frame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Frame")
    }
}

#[derive(Clone, Serialize)]
pub struct View {
    pub id: String,
    pub recognition: Recognition,
    #[serde(skip)]
    features: Embedding,
}

/// Only taught categories are persisted. Even with a checkpoint on disk,
/// an unlabelled image is available to teach only in the active session.
#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Sight {
    pub concepts: Concepts,
    #[serde(skip)]
    pub encoder: Option<Arc<Encoder>>,
    #[serde(skip)]
    view: Option<Arc<View>>,
}
impl fmt::Debug for Sight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sight")
            .field("concepts", &self.concepts)
            .field("enabled", &self.encoder.is_some())
            .finish()
    }
}

impl Sight {
    pub fn is_empty(&self) -> bool {
        self.concepts.is_empty()
    }
    pub fn current(&self) -> Option<&View> {
        self.view.as_deref()
    }
    pub(crate) fn dismiss(&mut self) {
        self.view = None;
    }
    pub(crate) fn see(&mut self, frame: &Frame, minute: u64) -> Result<Option<Recognition>> {
        let Some(encoder) = &self.encoder else {
            return Ok(None);
        };
        let features = encoder.describe(&frame.0)?;
        let recognition = self.concepts.inspect(&features);
        self.view = Some(Arc::new(View {
            id: format!("image-{minute}"),
            recognition: recognition.clone(),
            features,
        }));
        Ok(Some(recognition))
    }
    pub(crate) fn label(&mut self, expected: Option<&str>, label: &str) -> Result<usize> {
        let view = self
            .view
            .as_ref()
            .context("observe an image before teaching a label")?;
        ensure!(
            expected.is_none_or(|id| id == view.id),
            "a different image is now in view"
        );
        let count = self.concepts.teach(&view.features, label)?;
        self.dismiss();
        Ok(count)
    }
}
