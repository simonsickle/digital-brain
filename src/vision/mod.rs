//! Local image features. Labels have to be supplied by an observer.
mod concepts;
mod encoder;
mod sight;
pub use concepts::{Comparison, Concepts, Neighbor, Recognition};
pub use encoder::Encoder;
pub use sight::{Frame, Sight, View};

/// A unit length descriptor. Contains no class name, image path or EXIF data.
#[derive(Clone)]
pub struct Embedding {
    values: Vec<f32>,
    crop: u64,
}

impl Embedding {
    pub fn values(&self) -> &[f32] {
        &self.values
    }
}
