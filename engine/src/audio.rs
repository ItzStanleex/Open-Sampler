use anyhow::{Context, Result, bail};
use audioadapter_buffers::direct::SequentialSliceOfVecs;
use rubato::{Fft, FixedSync, Resampler};
use std::{
    fs::File,
    io::{BufWriter, Seek, Write},
    path::Path,
};
use symphonia::core::{
    codecs::{audio::AudioDecoderOptions, registry::CodecRegistry},
    common::Tier,
    errors::Error,
    formats::{FormatOptions, TrackType, probe::Hint},
    io::MediaSourceStream,
    meta::MetadataOptions,
};

/// Stereo audio, one buffer per channel.
#[derive(Clone)]
pub struct Audio {
    pub rate: u32,
    pub channels: [Vec<f32>; 2],
}

impl Audio {
    pub fn len(&self) -> usize {
        self.channels[0].len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn seconds(&self) -> f64 {
        self.len() as f64 / self.rate as f64
    }

    /// Decodes any supported audio file, or the audio track of a video.
    pub fn open(path: &Path) -> Result<Self> {
        let source = MediaSourceStream::new(Box::new(File::open(path)?), Default::default());
        let mut hint = Hint::new();
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            hint.with_extension(ext);
        }
        let mut format = symphonia::default::get_probe()
            .probe(&hint, source, FormatOptions::default(), MetadataOptions::default())
            .context("unsupported format")?;
        let track = format.default_track(TrackType::Audio).context("no audio track")?;
        let id = track.id;
        let params = track.codec_params.as_ref().and_then(|p| p.audio()).context("no audio track")?;
        let mut codecs = CodecRegistry::new();
        symphonia::default::register_enabled_codecs(&mut codecs);
        codecs.register_audio_decoder_at_tier::<symphonia_opus::OpusDecoder>(Tier::Fallback);
        let mut decoder = codecs
            .make_audio_decoder(params, &AudioDecoderOptions::default())
            .context("unsupported codec")?;

        let (mut left, mut right) = (Vec::new(), Vec::new());
        let mut rate = 0;
        let mut block: Vec<f32> = Vec::new();
        loop {
            let packet = match format.next_packet() {
                Ok(Some(packet)) => packet,
                Ok(None) => break,
                // A file cut off mid-download still has everything before the cut.
                Err(Error::IoError(_)) if !left.is_empty() => break,
                Err(e) => return Err(e.into()),
            };
            if packet.track_id != id {
                continue;
            }
            let decoded = match decoder.decode(&packet) {
                Ok(decoded) => decoded,
                Err(Error::DecodeError(_) | Error::IoError(_)) => continue,
                Err(e) => return Err(e.into()),
            };
            let channels = decoded.spec().channels().count();
            let this_rate = decoded.spec().rate();
            if rate != 0 && rate != this_rate {
                bail!("sample rate changes inside the file");
            }
            rate = this_rate;
            block.resize(decoded.samples_interleaved(), 0.0);
            decoded.copy_to_slice_interleaved(&mut block);
            for frame in block.chunks_exact(channels.max(1)) {
                let (l, r) = downmix(frame);
                left.push(l);
                right.push(r);
            }
        }
        if left.is_empty() {
            bail!("no audio in file");
        }
        Ok(Self { rate, channels: [left, right] })
    }

    pub fn resampled(&self, rate: u32) -> Result<Self> {
        if rate == self.rate {
            return Ok(self.clone());
        }
        let mut resampler = Fft::<f32>::new(self.rate as usize, rate as usize, 4096, 2, FixedSync::Both)?;
        let capacity = resampler.process_all_needed_output_len(self.len());
        let mut out = vec![vec![0f32; capacity]; 2];
        let input = SequentialSliceOfVecs::new(&self.channels, 2, self.len())?;
        let mut output = SequentialSliceOfVecs::new_mut(&mut out, 2, capacity)?;
        let (_, written) = resampler.process_all_into_buffer(&input, &mut output, self.len(), None)?;
        let mut out = out.into_iter().map(|mut c| {
            c.truncate(written);
            c
        });
        Ok(Self { rate, channels: [out.next().unwrap(), out.next().unwrap()] })
    }

    pub fn peak(&self) -> f32 {
        self.channels.iter().flatten().fold(0f32, |p, s| p.max(s.abs()))
    }

    /// 24-bit WAV, which every video editor reads.
    pub fn save_wav(&self, path: &Path) -> Result<()> {
        self.write_wav(BufWriter::new(File::create(path)?))
    }

    pub fn write_wav(&self, out: impl Write + Seek) -> Result<()> {
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: self.rate,
            bits_per_sample: 24,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::new(out, spec)?;
        const MAX: f32 = 8_388_607.0;
        for (l, r) in self.channels[0].iter().zip(&self.channels[1]) {
            writer.write_sample((l * MAX).round().clamp(-MAX, MAX) as i32)?;
            writer.write_sample((r * MAX).round().clamp(-MAX, MAX) as i32)?;
        }
        writer.finalize()?;
        Ok(())
    }
}

fn downmix(frame: &[f32]) -> (f32, f32) {
    const C: f32 = std::f32::consts::FRAC_1_SQRT_2;
    match *frame {
        [m] => (m, m),
        [l, r] => (l, r),
        // FL FR FC LFE SL SR
        [l, r, c, _, sl, sr, ..] => ((l + C * c + C * sl) * 0.5, (r + C * c + C * sr) * 0.5),
        [l, r, ..] => (l, r),
        [] => (0.0, 0.0),
    }
}
