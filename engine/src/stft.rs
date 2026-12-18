//! STFT matching `torch.stft(center=True, pad_mode="reflect")` with a periodic Hann window.
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::sync::Arc;

pub const N_FFT: usize = 2048;
pub const BINS: usize = N_FFT / 2 + 1;

pub struct Stft {
    hop: usize,
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    window: Vec<f32>,
}

impl Stft {
    pub fn new(hop: usize) -> Self {
        let mut planner = RealFftPlanner::new();
        let window = (0..N_FFT)
            .map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / N_FFT as f64).cos()) as f32)
            .collect();
        Self {
            hop,
            forward: planner.plan_fft_forward(N_FFT),
            inverse: planner.plan_fft_inverse(N_FFT),
            window,
        }
    }
}

/// Index into `0..len` as if the signal were mirrored endlessly at both ends.
pub fn reflect(index: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len as isize - 1);
    let i = index.rem_euclid(period);
    if i < len as isize { i as usize } else { (period - i) as usize }
}

impl Stft {
    /// Returns frames back to back, `BINS` values each.
    pub fn forward(&self, signal: &[f32]) -> Vec<Complex32> {
        let frames = signal.len() / self.hop + 1;
        let mut out = vec![Complex32::default(); frames * BINS];
        let mut buf = self.forward.make_input_vec();
        for (t, spectrum) in out.chunks_exact_mut(BINS).enumerate() {
            let start = (t * self.hop) as isize - (N_FFT / 2) as isize;
            for (i, (b, w)) in buf.iter_mut().zip(&self.window).enumerate() {
                *b = signal[reflect(start + i as isize, signal.len())] * w;
            }
            self.forward.process(&mut buf, spectrum).expect("buffer sizes are fixed");
        }
        out
    }

    pub fn inverse(&self, spec: &mut [Complex32], len: usize) -> Vec<f32> {
        let frames = spec.len() / BINS;
        let total = (frames - 1) * self.hop + N_FFT;
        let (mut sum, mut norm) = (vec![0f32; total], vec![0f32; total]);
        let mut buf = self.inverse.make_output_vec();
        for (t, spectrum) in spec.chunks_exact_mut(BINS).enumerate() {
            // A real signal has no imaginary part at DC and Nyquist; a mask can introduce one.
            spectrum[0].im = 0.0;
            spectrum[BINS - 1].im = 0.0;
            self.inverse.process(spectrum, &mut buf).expect("buffer sizes are fixed");
            for (i, (b, w)) in buf.iter().zip(&self.window).enumerate() {
                sum[t * self.hop + i] += b * w / N_FFT as f32;
                norm[t * self.hop + i] += w * w;
            }
        }
        (0..len)
            .map(|i| {
                let i = i + N_FFT / 2;
                if norm[i] > 1e-8 { sum[i] / norm[i] } else { 0.0 }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let signal: Vec<f32> = (0..44_100).map(|i| (i as f32 * 0.07).sin() * 0.5 + (i as f32 * 0.9).cos() * 0.2).collect();
        for hop in [441, 512] {
            let stft = Stft::new(hop);
            let mut spec = stft.forward(&signal);
            let back = stft.inverse(&mut spec, signal.len());
            for (a, b) in signal.iter().zip(&back) {
                assert!((a - b).abs() < 1e-4, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn reflects_like_numpy() {
        let got: Vec<_> = (-4..7).map(|i| reflect(i, 4)).collect();
        assert_eq!(got, [2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0]);
        assert_eq!(reflect(-5, 1), 0);
    }
}
