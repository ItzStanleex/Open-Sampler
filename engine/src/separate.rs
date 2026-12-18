use crate::{
    audio::Audio,
    model::{MODEL_RATE, Model, SEGMENT},
    stft::reflect,
};
use anyhow::{Result, ensure};
use std::ops::{ControlFlow, Range};

const FADE: usize = SEGMENT / 10;

pub struct Stems {
    pub vocals: Audio,
    pub instrumental: Audio,
}

#[derive(Debug)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// Reported after every model run.
pub struct Step<'a> {
    /// 0.0..=1.0
    pub fraction: f32,
    /// The stretch of `output` that has just become final.
    pub finished: Range<usize>,
    pub output: &'a [Vec<f32>; 2],
}

/// Pulls the model's part out of a song, which must be at `MODEL_RATE`. `overlap` is how many
/// segments cover each moment of the song. Return `Break` to cancel.
pub fn separate(
    model: &mut Model,
    input: &Audio,
    overlap: usize,
    mut on_step: impl FnMut(Step) -> ControlFlow<()>,
) -> Result<Audio> {
    ensure!(input.rate == MODEL_RATE, "wrong sample rate");
    let len = input.len();
    let step = SEGMENT / overlap;
    // Start early enough that the first samples get as many passes as the rest.
    let border = SEGMENT - step;
    let runs = (len + border).div_ceil(step);

    let window: Vec<f32> = (0..SEGMENT)
        .map(|i| (i.min(SEGMENT - 1 - i) as f32 / FADE as f32).clamp(1e-3, 1.0))
        .collect();
    let mut sum = [vec![0f32; len], vec![0f32; len]];
    let mut weight = vec![0f32; len];

    let mut finished = 0;
    for run in 0..runs {
        let start = (run * step) as isize - border as isize;
        let segment = [0, 1].map(|c| {
            (0..SEGMENT as isize).map(|i| input.channels[c][reflect(start + i, len)]).collect::<Vec<f32>>()
        });
        // The model has nothing to find in digital silence.
        let silent = segment.iter().flatten().all(|s| s.abs() < 1e-5);
        let part = if silent { None } else { Some(model.extract(&segment)?) };
        for i in 0..SEGMENT {
            let Some(at) = usize::try_from(start + i as isize).ok().filter(|at| *at < len) else { continue };
            weight[at] += window[i];
            if let Some(part) = &part {
                sum[0][at] += part[0][i] * window[i];
                sum[1][at] += part[1][i] * window[i];
            }
        }
        // The next segment starts here, so everything before it has had all its passes.
        let end = if run + 1 == runs { len } else { ((run + 1) * step).saturating_sub(border).min(len) };
        for channel in &mut sum {
            for (s, w) in channel[finished..end].iter_mut().zip(&weight[finished..end]) {
                *s /= w;
            }
        }
        let step = Step {
            fraction: (run + 1) as f32 / runs as f32,
            finished: finished..end,
            output: &sum,
        };
        finished = end;
        if on_step(step).is_break() {
            return Err(Cancelled.into());
        }
    }

    Ok(Audio { rate: MODEL_RATE, channels: sum })
}

impl Stems {
    /// Brings both parts back to the rate and length of the song.
    pub fn new(song: &Audio, vocals: Audio, instrumental: Audio) -> Result<Self> {
        let fit = |part: Audio| -> Result<Audio> {
            let mut part = part.resampled(song.rate)?;
            for channel in &mut part.channels {
                channel.resize(song.len(), 0.0);
            }
            Ok(part)
        };
        let (mut vocals, mut instrumental) = (fit(vocals)?, fit(instrumental)?);
        // Loud masters can push a lone stem past full scale. Lower both equally instead of clipping.
        let peak = vocals.peak().max(instrumental.peak());
        if peak > 1.0 {
            for s in vocals.channels.iter_mut().chain(&mut instrumental.channels).flatten() {
                *s /= peak;
            }
        }
        Ok(Self { vocals, instrumental })
    }
}
