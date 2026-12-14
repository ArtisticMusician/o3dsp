//! EQ Match: reference spectrum capture, WAV/audio spectrum analysis, and
//! corrective parametric band fitting.

use crate::synthesis::filters::{FilterShape, FittedBand};
use crate::synthesis::spectral::log_spectrum::LogSpectrumAnalyzer;

/// Power-domain spectrum accumulator across multiple analyzer frames.
#[derive(Debug, Clone)]
pub struct SpectrumAccumulator {
    bins: usize,
    power_sum: Vec<f64>,
    frames: usize,
}

impl SpectrumAccumulator {
    pub fn new(bins: usize) -> Self {
        let b = bins.max(1);
        Self {
            bins: b,
            power_sum: vec![0.0; b],
            frames: 0,
        }
    }

    #[inline]
    pub fn bins(&self) -> usize {
        self.bins
    }

    #[inline]
    pub fn frame_count(&self) -> usize {
        self.frames
    }

    pub fn reset(&mut self) {
        self.power_sum.fill(0.0);
        self.frames = 0;
    }

    /// Accumulates one spectrum frame in dB into the power average.
    pub fn push_db(&mut self, mags_db: &[f32]) {
        let n = self.bins.min(mags_db.len());
        for i in 0..n {
            let db = mags_db[i];
            let lin = if db.is_finite() {
                10.0_f64.powf((db.clamp(-144.0, 24.0) as f64) / 10.0)
            } else {
                0.0
            };
            self.power_sum[i] += lin;
        }
        self.frames += 1;
    }

    /// Writes the time-averaged spectrum in dB into `out_db`.
    pub fn averaged_db(&self, out_db: &mut [f32]) {
        let n = self.bins.min(out_db.len());
        if self.frames == 0 {
            out_db[..n].fill(-144.0);
            return;
        }
        let inv = 1.0 / self.frames as f64;
        for i in 0..n {
            let p = (self.power_sum[i] * inv).max(1e-14);
            out_db[i] = (10.0 * p.log10()) as f32;
        }
    }
}

/// Result of an EQ Match computation.
#[derive(Debug, Clone, PartialEq)]
pub struct EqMatchResult {
    pub bands: Vec<FittedBand>,
    pub diff_db: Vec<f32>,
    pub rms_error_db: f32,
}

/// Analyzes a mono audio buffer into log-spaced dB bins matching `target_freqs_hz`.
pub fn analyze_audio_buffer_spectrum(
    samples: &[f32],
    sample_rate: f32,
    target_freqs_hz: &[f64],
) -> Vec<f32> {
    let bins = target_freqs_hz.len();
    if bins == 0 || samples.is_empty() {
        return vec![-144.0; bins];
    }
    let sr = if sample_rate.is_finite() {
        sample_rate.clamp(8_000.0, 768_000.0)
    } else {
        48_000.0
    };
    let f_min = target_freqs_hz.first().copied().unwrap_or(20.0).max(10.0);
    let f_max = target_freqs_hz
        .last()
        .copied()
        .unwrap_or(20_000.0)
        .min(sr as f64 * 0.48)
        .max(f_min * 1.1);

    let mut analyzer = LogSpectrumAnalyzer::new(sr, 2048, bins, f_min, f_max);
    let mut acc = SpectrumAccumulator::new(bins);
    let chunk = 512;
    let mut pos = 0usize;
    while pos < samples.len() {
        let end = (pos + chunk).min(samples.len());
        if analyzer.push_stereo_block(&samples[pos..end], &samples[pos..end]) {
            acc.push_db(analyzer.magnitudes_db());
        }
        pos = end;
    }
    if acc.frame_count() == 0 {
        let mut padded = samples.to_vec();
        padded.resize(2048, 0.0);
        if analyzer.push_stereo_block(&padded, &padded) {
            acc.push_db(analyzer.magnitudes_db());
        }
    }
    let mut out = vec![-144.0; bins];
    acc.averaged_db(&mut out);
    out
}

/// Computes corrective parametric bands that match `input_db` toward `reference_db`.
pub fn compute_eq_match(
    input_db: &[f32],
    reference_db: &[f32],
    freqs_hz: &[f64],
    sample_rate: f32,
    max_bands: usize,
    amount: f32,
) -> EqMatchResult {
    let n = input_db.len().min(reference_db.len()).min(freqs_hz.len());
    if n < 4 || max_bands == 0 {
        return EqMatchResult {
            bands: Vec::new(),
            diff_db: vec![0.0; n],
            rms_error_db: 0.0,
        };
    }

    let amt = if amount.is_finite() {
        amount.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let sr = if sample_rate.is_finite() {
        sample_rate.clamp(8_000.0, 768_000.0)
    } else {
        48_000.0
    };

    // Raw difference & mean offset over 100..8000 Hz so overall loudness doesn't skew EQ
    let mut raw_diff = vec![0.0_f32; n];
    let mut mean_sum = 0.0_f64;
    let mut mean_cnt = 0usize;
    for i in 0..n {
        let r = if reference_db[i].is_finite() {
            reference_db[i]
        } else {
            -144.0
        };
        let inp = if input_db[i].is_finite() {
            input_db[i]
        } else {
            -144.0
        };
        let d = (r - inp).clamp(-36.0, 36.0);
        raw_diff[i] = d;
        if freqs_hz[i] >= 100.0 && freqs_hz[i] <= 8_000.0 && r > -120.0 && inp > -120.0 {
            mean_sum += d as f64;
            mean_cnt += 1;
        }
    }
    let offset = if mean_cnt > 0 {
        (mean_sum / mean_cnt as f64) as f32
    } else {
        0.0
    };

    // Smooth 5-tap difference curve scaled by amount
    let mut diff_db = vec![0.0_f32; n];
    for i in 0..n {
        let mut s = 0.0_f32;
        let mut w = 0.0_f32;
        for off in -2isize..=2 {
            let j = (i as isize + off).clamp(0, (n - 1) as isize) as usize;
            let wt = if off == 0 {
                0.35
            } else if off.abs() == 1 {
                0.225
            } else {
                0.1
            };
            s += (raw_diff[j] - offset) * wt;
            w += wt;
        }
        diff_db[i] = ((s / w) * amt).clamp(-24.0, 24.0);
    }

    // Greedy multi-band fitting (LowShelf / HighShelf at edges + Bell interior)
    let mut residual = diff_db.clone();
    let mut bands = Vec::new();
    let limit = max_bands.clamp(1, 24);
    let max_f = (sr as f64 * 0.45).max(200.0);

    let eval_bell = |f: f64, fc: f64, gain: f32, q: f32| -> f32 {
        let oct = (f / fc.max(10.0)).log2();
        let bw = (1.0 / q.clamp(0.2, 16.0) as f64).clamp(0.08, 4.0);
        let z = oct / (0.5 * bw);
        gain * (-0.5 * z * z).exp() as f32
    };

    // Edge LowShelf if strong low-end tilt
    let lo_avg: f32 = residual.iter().take((n / 8).max(2)).sum::<f32>() / ((n / 8).max(2) as f32);
    if lo_avg.abs() >= 2.0 && bands.len() < limit {
        let fc = freqs_hz[(n / 10).min(n - 1)].clamp(30.0, 350.0);
        bands.push(FittedBand {
            shape: FilterShape::LowShelf,
            frequency_hz: fc as f32,
            gain_db: lo_avg.clamp(-18.0, 18.0),
            q: 0.707,
        });
        for i in 0..n {
            let w = 1.0 / (1.0 + (freqs_hz[i] / fc).powi(2));
            residual[i] -= lo_avg * w as f32;
        }
    }

    // Edge HighShelf if strong high-end tilt
    let hi_n = (n / 8).max(2);
    let hi_avg: f32 = residual[n - hi_n..].iter().sum::<f32>() / (hi_n as f32);
    if hi_avg.abs() >= 2.0 && bands.len() < limit {
        let fc = freqs_hz[n - hi_n].clamp(2_500.0, 14_000.0);
        bands.push(FittedBand {
            shape: FilterShape::HighShelf,
            frequency_hz: fc as f32,
            gain_db: hi_avg.clamp(-18.0, 18.0),
            q: 0.707,
        });
        for i in 0..n {
            let w = 1.0 / (1.0 + (fc / freqs_hz[i].max(10.0)).powi(2));
            residual[i] -= hi_avg * w as f32;
        }
    }

    while bands.len() < limit {
        let mut best_i = 0usize;
        let mut best_abs = 0.0_f32;
        for (i, &r) in residual.iter().enumerate() {
            if freqs_hz[i] > max_f {
                continue;
            }
            if r.abs() > best_abs {
                let too_close = bands.iter().any(|b: &FittedBand| {
                    b.shape == FilterShape::Bell
                        && ((freqs_hz[i] / b.frequency_hz as f64).log2().abs() < 0.22)
                });
                if !too_close {
                    best_abs = r.abs();
                    best_i = i;
                }
            }
        }
        if best_abs < 0.8 {
            break;
        }
        let peak_g = residual[best_i].clamp(-24.0, 24.0);
        let half_abs = 0.5 * peak_g.abs();
        let mut li = best_i;
        while li > 0 && (residual[li] * peak_g.signum()) > half_abs {
            li -= 1;
        }
        let mut ri = best_i;
        while ri + 1 < n && (residual[ri] * peak_g.signum()) > half_abs {
            ri += 1;
        }
        let bw_oct = (freqs_hz[ri] / freqs_hz[li].max(10.0)).log2().clamp(0.14, 3.5);
        let q = (1.0 / bw_oct).clamp(0.4, 8.0) as f32;
        let fc = freqs_hz[best_i].clamp(15.0, max_f);
        bands.push(FittedBand {
            shape: FilterShape::Bell,
            frequency_hz: fc as f32,
            gain_db: peak_g,
            q,
        });
        for i in 0..n {
            residual[i] -= eval_bell(freqs_hz[i], fc, peak_g, q);
        }
    }

    let mse = residual.iter().map(|&r| (r as f64) * (r as f64)).sum::<f64>() / n as f64;
    EqMatchResult {
        bands,
        diff_db,
        rms_error_db: mse.sqrt() as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::wav;

    fn log_freqs(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| 20.0 * (20_000.0_f64 / 20.0).powf(i as f64 / (n - 1) as f64))
            .collect()
    }

    #[test]
    fn eq_match_recovers_known_spectral_difference() {
        let freqs = log_freqs(128);
        let inp = vec![-20.0_f32; 128];
        let mut ref_spec = vec![-20.0_f32; 128];
        for (i, &f) in freqs.iter().enumerate() {
            let oct = (f / 1_000.0).log2();
            ref_spec[i] += 8.0 * (-0.5 * (oct / 0.4).powi(2)).exp() as f32;
        }
        let res = compute_eq_match(&inp, &ref_spec, &freqs, 48_000.0, 8, 1.0);
        assert!(!res.bands.is_empty());
        assert!(res
            .bands
            .iter()
            .any(|b| b.shape == FilterShape::Bell && b.frequency_hz > 600.0 && b.frequency_hz < 1600.0 && b.gain_db > 3.0));
    }

    #[test]
    fn analyze_audio_buffer_spectrum_from_wav_roundtrip() {
        let sr = 48_000u32;
        let frames = 4096usize;
        let mut pcm = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let s = (0.5 * (std::f64::consts::TAU * 1_000.0 * i as f64 / sr as f64).sin()) as f32;
            let v = (s * 32767.0) as i16;
            pcm.extend_from_slice(&v.to_le_bytes());
        }
        let data_len = pcm.len() as u32;
        let mut wav_bytes = Vec::new();
        wav_bytes.extend_from_slice(b"RIFF");
        wav_bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav_bytes.extend_from_slice(b"WAVEfmt ");
        wav_bytes.extend_from_slice(&16u32.to_le_bytes());
        wav_bytes.extend_from_slice(&1u16.to_le_bytes());
        wav_bytes.extend_from_slice(&1u16.to_le_bytes());
        wav_bytes.extend_from_slice(&sr.to_le_bytes());
        wav_bytes.extend_from_slice(&(sr * 2).to_le_bytes());
        wav_bytes.extend_from_slice(&2u16.to_le_bytes());
        wav_bytes.extend_from_slice(&16u16.to_le_bytes());
        wav_bytes.extend_from_slice(b"data");
        wav_bytes.extend_from_slice(&data_len.to_le_bytes());
        wav_bytes.extend_from_slice(&pcm);

        let decoded = wav::decode(&wav_bytes).expect("decode wav");
        let freqs = log_freqs(128);
        let spec = analyze_audio_buffer_spectrum(&decoded.channels()[0], decoded.sample_rate(), &freqs);
        assert_eq!(spec.len(), 128);
        let (peak_idx, _) = spec
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        assert!(freqs[peak_idx] > 750.0 && freqs[peak_idx] < 1350.0);
    }

    #[test]
    fn eq_match_respects_max_bands_and_amount() {
        let freqs = log_freqs(128);
        let inp = vec![-24.0_f32; 128];
        let mut ref_spec = vec![-24.0_f32; 128];
        for (i, &f) in freqs.iter().enumerate() {
            ref_spec[i] += (6.0 * (f / 1_000.0).log2()).clamp(-12.0, 12.0) as f32;
        }
        let res_half = compute_eq_match(&inp, &ref_spec, &freqs, 48_000.0, 3, 0.5);
        assert!(res_half.bands.len() <= 3);
        let res_zero = compute_eq_match(&inp, &ref_spec, &freqs, 48_000.0, 8, 0.0);
        assert!(res_zero.bands.is_empty());
    }
}
