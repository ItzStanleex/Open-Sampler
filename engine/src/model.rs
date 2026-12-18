use crate::stft::{BINS, Stft};
use anyhow::{Result, ensure};
use ort::{
    environment::Environment,
    ep,
    session::{Session, builder::GraphOptimizationLevel},
    value::Tensor,
};
use realfft::num_complex::Complex32;
use std::{path::Path, sync::Mutex};

/// Samples per model run: 8 s at 44.1 kHz.
pub const SEGMENT: usize = 352_800;
/// The sample rate both models work at.
pub const MODEL_RATE: u32 = 44_100;

/// Each stem has its own model. One made for vocals keeps them clean, but what is left after
/// subtracting them has holes wherever the two overlapped; one made for music fills those in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Part {
    Vocals,
    Music,
}

impl Part {
    pub fn name(self) -> &'static str {
        match self {
            Part::Vocals => "vocals",
            Part::Music => "music",
        }
    }

    /// Samples between spectrum frames, fixed by how the model was trained.
    fn hop(self) -> usize {
        match self {
            Part::Vocals => 441,
            Part::Music => 512,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Device {
    Gpu,
    Cpu,
}

pub struct Model {
    session: Session,
    stft: Stft,
    frames: usize,
    pub device: Device,
}

fn err(e: impl std::fmt::Display) -> anyhow::Error {
    anyhow::anyhow!("{e}")
}

/// ONNX Runtime allows one environment per process, so every model shares it.
fn environment(runtime: &Path) -> Result<&'static Environment> {
    static ENVIRONMENT: Mutex<Option<&'static Environment>> = Mutex::new(None);
    let mut shared = ENVIRONMENT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(environment) = *shared {
        return Ok(environment);
    }
    // Nothing leaves this machine, ONNX Runtime's own telemetry included.
    let builder = ort::init_from(runtime).map_err(err)?.with_name("open-sampler").with_telemetry(false);
    Ok(shared.insert(Box::leak(Box::new(builder.build().map_err(err)?))))
}

impl Model {
    /// `runtime` is the path to `onnxruntime.dll`. `dir` holds the graphs and the weights.
    pub fn load(runtime: &Path, dir: &Path, part: Part, device: Device) -> Result<Self> {
        let mut builder = Session::builder(environment(runtime)?)
            .map_err(err)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(err)?;
        if device == Device::Gpu {
            builder = builder
                .with_execution_providers([ep::WebGPU::default()
                    .with_storage_buffer_cache_mode(ep::webgpu::BufferCacheMode::Simple)
                    .build().error_on_failure()])
                .map_err(err)?;
        }
        let precision = if device == Device::Gpu { "half" } else { "full" };
        let graph = dir.join(format!("{}.{precision}.onnx", part.name()));
        let session = builder.commit_from_file(graph).map_err(err)?;
        Ok(Self { session, stft: Stft::new(part.hop()), frames: SEGMENT / part.hop() + 1, device })
    }

    /// Takes one stereo segment of `SEGMENT` samples and returns the part the model is for.
    pub fn extract(&mut self, segment: &[Vec<f32>; 2]) -> Result<[Vec<f32>; 2]> {
        ensure!(segment.iter().all(|c| c.len() == SEGMENT), "segment has the wrong length");
        let mut spec = [self.stft.forward(&segment[0]), self.stft.forward(&segment[1])];
        self.apply_mask(&mut spec)?;
        let [left, right] = &mut spec;
        Ok([self.stft.inverse(left, SEGMENT), self.stft.inverse(right, SEGMENT)])
    }

    /// Input is frame x (bin, channel, re/im); output is a complex mask, (bin, channel) x frame x re/im.
    fn apply_mask(&mut self, spec: &mut [Vec<Complex32>; 2]) -> Result<()> {
        let frames = self.frames;
        let mut input = vec![0f32; frames * BINS * 4];
        for (c, channel) in spec.iter().enumerate() {
            for (i, z) in channel.iter().enumerate() {
                input[i * 4 + c * 2] = z.re;
                input[i * 4 + c * 2 + 1] = z.im;
            }
        }
        let tensor = Tensor::from_array(([1, frames, BINS * 4], input)).map_err(err)?;
        let outputs = self.session.run(ort::inputs![tensor]).map_err(err)?;
        let (_, mask) = outputs[0].try_extract_tensor::<f32>().map_err(err)?;
        ensure!(mask.len() == BINS * 2 * frames * 2, "unexpected model output");
        // A GPU driver that gets this wrong tends to do so loudly. The caller falls back to the CPU.
        ensure!(mask.iter().all(|m| m.is_finite()), "model output is not a number");
        for (c, channel) in spec.iter_mut().enumerate() {
            for (i, z) in channel.iter_mut().enumerate() {
                let (t, f) = (i / BINS, i % BINS);
                let at = ((f * 2 + c) * frames + t) * 2;
                *z *= Complex32::new(mask[at], mask[at + 1]);
            }
        }
        Ok(())
    }
}
