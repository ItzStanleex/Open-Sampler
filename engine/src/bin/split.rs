//! split <model dir> <song> <out dir> [gpu|cpu] [overlap]
use engine::{Audio, Device, MODEL_RATE, Model, Part, Stems, separate};
use std::{ops::ControlFlow, path::Path, time::Instant};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let [_, model, song, out, rest @ ..] = &args[..] else {
        anyhow::bail!("usage: split <model dir> <song> <out dir> [gpu|cpu] [overlap]")
    };
    let device = if rest.first().is_some_and(|d| d == "cpu") { Device::Cpu } else { Device::Gpu };
    let overlap = rest.get(1).map_or(Ok(2), |o| o.parse())?;
    let song = Audio::open(Path::new(song))?;
    let input = song.resampled(MODEL_RATE)?;
    let run = |part| -> anyhow::Result<Audio> {
        let t = Instant::now();
        let mut model =
            Model::load(&std::path::absolute("runtime/onnxruntime.dll")?, Path::new(model), part, device)?;
        eprintln!("{part:?}: load {:.1}s", t.elapsed().as_secs_f32());
        let t = Instant::now();
        let output = separate(&mut model, &input, overlap, |_| ControlFlow::Continue(()))?;
        eprintln!("{part:?}: {:.0}s of audio in {:.1}s", song.seconds(), t.elapsed().as_secs_f32());
        Ok(output)
    };
    let (vocals, music) = (run(Part::Vocals)?, run(Part::Music)?);
    let stems = Stems::new(&song, vocals, music)?;
    std::fs::create_dir_all(out)?;
    stems.vocals.save_wav(&Path::new(out).join("vocals.wav"))?;
    stems.instrumental.save_wav(&Path::new(out).join("instrumental.wav"))?;
    Ok(())
}
