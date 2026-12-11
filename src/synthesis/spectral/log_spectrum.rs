//! Log-spaced real-time spectrum analyzer and wait-free audio-to-UI spectrum feed.

use std::f64::consts::TAU;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::synthesis::spectral::fft::{Complex, Fft};

/// Maximum number of log-spaced bins supported by [`SpectrumFeed`].
pub const MAX_SPECTRUM_BINS: usize = 256;

/// Default log-spaced bin count.
pub const DEFAULT_SPECTRUM_BINS: usize = 128;

const SILENCE_DB: f32 = -144.0;

#[inline(always)]
fn sanitize(v: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

/// Real-time, zero-allocation log-spaced FFT magnitude analyzer.
#[derive(Debug, Clone)]
pub struct LogSpectrumAnalyzer {
    sample_rate: f32,
    fft: Fft,
    hop_size: usize,
    ring: Vec<f32>,
    write_pos: usize,
    samples_since_hop: usize,
    window: Vec<f32>,
    window_gain: f32,
    windowed: Vec<f32>,
    fft_buf: Vec<Complex>,
    min_freq_hz: f64,
    max_freq_hz: f64,
    bin_freqs_hz: Vec<f64>,
    mags_db: Vec<f32>,
}

impl LogSpectrumAnalyzer {
    /// Pre-allocates all buffers for `fft_size` (rounded to power of two in `256..=16384`)
    /// and `num_bins` log-spaced columns in `[min_freq_hz, max_freq_hz]`.
    pub fn new(
        sample_rate: f32,
        fft_size: usize,
        num_bins: usize,
        min_freq_hz: f64,
        max_freq_hz: f64,
    ) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let fft_len = fft_size.clamp(256, 16_384).next_power_of_two();
        let hop_size = (fft_len / 4).max(64);
        let bins = num_bins.clamp(8, MAX_SPECTRUM_BINS);
        let f_lo = if min_freq_hz.is_finite() {
            min_freq_hz.clamp(1.0, 20_000.0)
        } else {
            20.0
        };
        let f_hi = if max_freq_hz.is_finite() {
            max_freq_hz.clamp(f_lo * 1.1, 48_000.0)
        } else {
            20_000.0
        };

        let mut window = Vec::with_capacity(fft_len);
        let mut win_sum = 0.0_f64;
        for i in 0..fft_len {
            let w = 0.5 * (1.0 - (TAU * i as f64 / fft_len as f64).cos());
            win_sum += w;
            window.push(w as f32);
        }
        let window_gain = (2.0 / win_sum.max(1.0)) as f32;

        let mut bin_freqs_hz = Vec::with_capacity(bins);
        for i in 0..bins {
            let t = i as f64 / (bins - 1) as f64;
            bin_freqs_hz.push(f_lo * (f_hi / f_lo).powf(t));
        }

        Self {
            sample_rate: sr,
            fft: Fft::new(fft_len),
            hop_size,
            ring: vec![0.0; fft_len],
            write_pos: 0,
            samples_since_hop: 0,
            window,
            window_gain,
            windowed: vec![0.0; fft_len],
            fft_buf: vec![Complex::zero(); fft_len],
            min_freq_hz: f_lo,
            max_freq_hz: f_hi,
            bin_freqs_hz,
            mags_db: vec![SILENCE_DB; bins],
        }
    }

    #[inline]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        self.reset();
    }

    #[inline]
    pub fn num_bins(&self) -> usize {
        self.mags_db.len()
    }

    #[inline]
    pub fn bin_freqs_hz(&self) -> &[f64] {
        &self.bin_freqs_hz
    }

    #[inline]
    pub fn magnitudes_db(&self) -> &[f32] {
        &self.mags_db
    }

    #[inline]
    pub fn min_freq_hz(&self) -> f64 {
        self.min_freq_hz
    }

    #[inline]
    pub fn max_freq_hz(&self) -> f64 {
        self.max_freq_hz
    }

    pub fn reset(&mut self) {
        self.ring.fill(0.0);
        self.write_pos = 0;
        self.samples_since_hop = 0;
        self.mags_db.fill(SILENCE_DB);
    }

    /// Pushes one mono sample (strictly zero-alloc). Returns `true` when a new FFT frame ran.
    #[inline]
    pub fn push_sample(&mut self, sample: f32) -> bool {
        let s = if sample.is_finite() { sample } else { 0.0 };
        let len = self.ring.len();
        self.ring[self.write_pos] = s;
        self.write_pos = if self.write_pos + 1 >= len { 0 } else { self.write_pos + 1 };
        self.samples_since_hop += 1;
        if self.samples_since_hop >= self.hop_size {
            self.samples_since_hop = 0;
            self.compute_frame();
            true
        } else {
            false
        }
    }

    /// Pushes a stereo sample pair (averaged to mono, zero-alloc).
    #[inline]
    pub fn push_stereo(&mut self, left: f32, right: f32) -> bool {
        let l = if left.is_finite() { left } else { 0.0 };
        let r = if right.is_finite() { right } else { 0.0 };
        self.push_sample(0.5 * (l + r))
    }

    /// Pushes a mono block (zero-alloc). Returns `true` if at least one FFT frame updated.
    pub fn push_block(&mut self, samples: &[f32]) -> bool {
        let mut updated = false;
        for &s in samples {
            updated |= self.push_sample(s);
        }
        updated
    }

    /// Pushes a stereo block (zero-alloc). Returns `true` if at least one FFT frame updated.
    pub fn push_stereo_block(&mut self, left: &[f32], right: &[f32]) -> bool {
        let mut updated = false;
        for (&l, &r) in left.iter().zip(right.iter()) {
            updated |= self.push_stereo(l, r);
        }
        updated
    }

    fn compute_frame(&mut self) {
        let n = self.ring.len();
        let split = self.write_pos;
        let tail = n - split;
        for i in 0..tail {
            self.windowed[i] = self.ring[split + i] * self.window[i];
        }
        for i in 0..split {
            self.windowed[tail + i] = self.ring[i] * self.window[tail + i];
        }

        self.fft.forward_real(&self.windowed, &mut self.fft_buf);

        let nyq_bin = n / 2;
        let hz_per_bin = self.sample_rate as f64 / n as f64;
        let num_cols = self.bin_freqs_hz.len();
        let gain = self.window_gain;

        for col in 0..num_cols {
            let f_center = self.bin_freqs_hz[col];
            let f_lo = if col == 0 {
                f_center * 0.9
            } else {
                (self.bin_freqs_hz[col - 1] * f_center).sqrt()
            };
            let f_hi = if col + 1 >= num_cols {
                f_center * 1.1
            } else {
                (f_center * self.bin_freqs_hz[col + 1]).sqrt()
            };

            let b_lo = ((f_lo / hz_per_bin).floor() as usize).clamp(1, nyq_bin);
            let b_hi = ((f_hi / hz_per_bin).ceil() as usize).clamp(b_lo, nyq_bin);

            let mut peak = 0.0_f32;
            for k in b_lo..=b_hi {
                let m = self.fft_buf[k].magnitude() * gain;
                if m > peak {
                    peak = m;
                }
            }
            self.mags_db[col] = if peak <= 1e-7 {
                SILENCE_DB
            } else {
                (20.0 * peak.log10()).clamp(SILENCE_DB, 24.0)
            };
        }
    }
}

/// Lock-free, wait-free, zero-allocation spectrum bridge from the audio thread to the UI.
pub struct SpectrumFeed {
    bins: [AtomicU32; MAX_SPECTRUM_BINS],
    num_bins: usize,
    min_freq_hz: AtomicU32,
    max_freq_hz: AtomicU32,
    sequence: AtomicU64,
}

impl SpectrumFeed {
    pub fn new(num_bins: usize, min_freq_hz: f32, max_freq_hz: f32) -> Self {
        let count = num_bins.clamp(8, MAX_SPECTRUM_BINS);
        let init_bits = SILENCE_DB.to_bits();
        let bins = std::array::from_fn(|_| AtomicU32::new(init_bits));
        Self {
            bins,
            num_bins: count,
            min_freq_hz: AtomicU32::new(sanitize(min_freq_hz, 20.0, 1.0, 20_000.0).to_bits()),
            max_freq_hz: AtomicU32::new(sanitize(max_freq_hz, 20_000.0, 20.0, 48_000.0).to_bits()),
            sequence: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn num_bins(&self) -> usize {
        self.num_bins
    }

    #[inline]
    pub fn min_freq_hz(&self) -> f32 {
        f32::from_bits(self.min_freq_hz.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn max_freq_hz(&self) -> f32 {
        f32::from_bits(self.max_freq_hz.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn sequence(&self) -> u64 {
        self.sequence.load(Ordering::Acquire)
    }

    /// Publishes magnitude bins from the audio thread (zero-alloc, wait-free).
    #[inline]
    pub fn publish(&self, mags_db: &[f32]) {
        let n = mags_db.len().min(self.num_bins);
        for i in 0..n {
            let v = if mags_db[i].is_finite() {
                mags_db[i]
            } else {
                SILENCE_DB
            };
            self.bins[i].store(v.to_bits(), Ordering::Relaxed);
        }
        self.sequence.fetch_add(1, Ordering::Release);
    }

    /// Reads the latest spectrum into `out` on the UI thread, returning the sequence number.
    pub fn read_into(&self, out: &mut [f32]) -> u64 {
        let seq = self.sequence.load(Ordering::Acquire);
        let n = out.len().min(self.num_bins);
        for i in 0..n {
            out[i] = f32::from_bits(self.bins[i].load(Ordering::Relaxed));
        }
        seq
    }
}
