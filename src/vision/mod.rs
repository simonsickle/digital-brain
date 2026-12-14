//! Local image features. Labels have to be supplied by an observer.
mod encoder;
pub use encoder::Encoder;

/// A unit length descriptor. Contains no class name, image path or EXIF data.
#[derive(Clone)]
pub struct Embedding(Vec<f32>);

impl Embedding {
    pub fn values(&self) -> &[f32] {
        &self.0
    }
}
