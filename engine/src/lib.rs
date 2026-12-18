//! Splits a song into vocals and instrumental, entirely on this machine.
pub mod audio;
pub mod model;
pub mod separate;
pub mod stft;

pub use audio::Audio;
pub use model::{Device, MODEL_RATE, Model, Part};
pub use separate::{Cancelled, Stems, Step, separate};
