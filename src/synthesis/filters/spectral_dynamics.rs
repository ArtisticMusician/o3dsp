//! Linear-phase frequency-selective (inside-band) dynamics processor.
//!
//! Uses a 75%-overlap Hann STFT overlap-add engine with symmetric real-valued
//! per-bin gain scaling, so processing is always linear-phase regardless of
//! any global EQ mode. Within a single wide band, a loud tone can be attenuated
//! at its own frequency while quieter neighboring tones remain untouched,
//! controlled by `selectivity` (`0.0..=1.0`) and `trigger_tilt_db_per_oct`.

use std::f32::consts::TAU;

use crate::synthesis::filters::{DynamicEqMode, SampleRateChange};
use crate::synthesis::math_utils::{db_to_linear_approx, linear_to_db_approx};
use crate::synthesis::spectral::{Complex, Fft};

/// Default STFT FFT size for [`SpectralDynamicsBand`].
pub const DEFAULT_SPECTRAL_FFT_SIZE: usize = 2048;

/// Configuration for [`SpectralDynamicsBand`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpectralDynamicsConfig {
    pub enabled: bool,
    pub center_hz: f32,
    pub q: f32,
    /// `0.0` = whole-band uniform gain reduction; `1.0` = per-bin surgical selectivity.
    pub selectivity: f32,
    /// Detector sensitivity tilt in dB/oct around `center_hz` (`-12.0..=12.0`).
    pub trigger_tilt_db_per_oct: f32,
    pub threshold_db: f32,
    pub ratio: f32,
    pub range_db: f32,
    pub knee_db: f32,
    pub attack_ms: f32,
    pub release_ms: f32,
    pub mode: DynamicEqMode,
}

impl Default for SpectralDynamicsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            center_hz: 1_000.0,
            q: 0.707,
            selectivity: 0.85,
            trigger_tilt_db_per_oct: 0.0,
            threshold_db: -24.0,
            ratio: 4.0,
            range_db: 18.0,
            knee_db: 3.0,
            attack_ms: 10.0,
            release_ms: 80.0,
            mode: DynamicEqMode::Compress,
        }
    }
}

impl SpectralDynamicsConfig {
    /// Builds a config centered geometrically between `low_hz` and `high_hz` with matching Q.
    pub fn from_frequency_range(low_hz: f32, high_hz: f32) -> Self {
        let lo = low_hz.clamp(20.0, 20_000.0);
        let hi = high_hz.clamp(lo * 1.05, 22_000.0);
        let center = (lo * hi).sqrt();
        let bw = hi - lo;
        let q = (center / bw.max(1.0)).clamp(0.05, 40.0);
        Self {
            enabled: true,
            center_hz: center,
            q,
            ..Self::default()
        }
    }

    /// Returns the `-3 dB` band edges `(low_hz, high_hz)` derived from `center_hz` and `q`.
    #[inline]
    pub fn band_edges_hz(self) -> (f32, f32) {
        let q = self.q.clamp(0.05, 40.0);
        let half_inv_q = 0.5 / q;
        let term = (1.0 + half_inv_q * half_inv_q).sqrt();
        let ratio = term + half_inv_q;
        (self.center_hz / ratio, self.center_hz * ratio)
    }
}

#[inline(always)]
fn sanitize(v: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

/// Linear-phase STFT inside-band dynamics processor (zero audio-thread allocations).
#[derive(Debug, Clone)]
pub struct SpectralDynamicsBand {
    sample_rate: f32,
    fft_size: usize,
    hop_size: usize,
    fft: Fft,
    config: SpectralDynamicsConfig,
    window: Vec<f32>,
    in_l: Vec<f32>,
    in_r: Vec<f32>,
    out_l: Vec<f32>,
    out_r: Vec<f32>,
    in_write: usize,
    out_pos: usize,
    hop_counter: usize,
    fft_buf_l: Vec<Complex>,
    fft_buf_r: Vec<Complex>,
    band_mask: Vec<f32>,
    bin_gr_db: Vec<f32>,
    smooth_gr_db: Vec<f32>,
    band_gr_db: f32,
    attack_coef: f32,
    release_coef: f32,
}

impl SpectralDynamicsBand {
    /// Creates a new processor with default FFT size (`2048`) at `sample_rate` Hz.
    pub fn new(sample_rate: f32) -> Self {
        Self::with_fft_size(sample_rate, DEFAULT_SPECTRAL_FFT_SIZE)
    }

    /// Creates a new processor with a power-of-two `fft_size` (minimum `256`).
    pub fn with_fft_size(sample_rate: f32, fft_size: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 768_000.0);
        let n = fft_size.max(256).next_power_of_two();
        let hop = (n / 4).max(1);
        let bins = n / 2 + 1;
        let window: Vec<f32> = (0..n)
            .map(|i| 0.5 * (1.0 - (TAU * i as f32 / n as f32).cos()))
            .collect();

        let mut inst = Self {
            sample_rate: sr,
            fft_size: n,
            hop_size: hop,
            fft: Fft::new(n),
            config: SpectralDynamicsConfig::default(),
            window,
            in_l: vec![0.0; n],
            in_r: vec![0.0; n],
            out_l: vec![0.0; n],
            out_r: vec![0.0; n],
            in_write: 0,
            out_pos: 0,
            hop_counter: 0,
            fft_buf_l: vec![Complex::zero(); n],
            fft_buf_r: vec![Complex::zero(); n],
            band_mask: vec![0.0; bins],
            bin_gr_db: vec![0.0; bins],
            smooth_gr_db: vec![0.0; bins],
            band_gr_db: 0.0,
            attack_coef: 0.0,
            release_coef: 0.0,
        };
        inst.rebuild_mask_and_coeffs();
        inst
    }

    /// Always runs linear phase regardless of global EQ mode.
    #[inline]
    pub const fn is_linear_phase(&self) -> bool {
        true
    }

    /// Exact STFT overlap-add delay in samples (`fft_size`).
    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.fft_size
    }

    #[inline]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    #[inline]
    pub fn config(&self) -> SpectralDynamicsConfig {
        self.config
    }

    #[inline]
    pub fn bin_gain_reduction_db(&self) -> &[f32] {
        &self.smooth_gr_db
    }

    /// Updates band and dynamics parameters without allocating.
    pub fn set_config(&mut self, mut config: SpectralDynamicsConfig) {
        config.center_hz = sanitize(config.center_hz, 1_000.0, 20.0, self.sample_rate * 0.45);
        config.q = sanitize(config.q, 0.707, 0.05, 40.0);
        config.selectivity = sanitize(config.selectivity, 0.85, 0.0, 1.0);
        config.trigger_tilt_db_per_oct = sanitize(config.trigger_tilt_db_per_oct, 0.0, -12.0, 12.0);
        config.threshold_db = sanitize(config.threshold_db, -24.0, -96.0, 12.0);
        config.ratio = sanitize(config.ratio, 4.0, 1.0, 20.0);
        config.range_db = sanitize(config.range_db, 18.0, 0.0, 48.0);
        config.knee_db = sanitize(config.knee_db, 3.0, 0.0, 24.0);
        config.attack_ms = sanitize(config.attack_ms, 10.0, 0.1, 500.0);
        config.release_ms = sanitize(config.release_ms, 80.0, 1.0, 5_000.0);
        self.config = config;
        self.rebuild_mask_and_coeffs();
    }

    /// Updates sample rate in place, returning a [`SampleRateChange`] descriptor.
    pub fn set_sample_rate(&mut self, sample_rate: f32) -> SampleRateChange {
        let old_lat = self.latency_samples();
        self.sample_rate = sanitize(sample_rate, 48_000.0, 8_000.0, 768_000.0);
        self.config.center_hz = self.config.center_hz.clamp(20.0, self.sample_rate * 0.45);
        self.rebuild_mask_and_coeffs();
        self.reset();
        let new_lat = self.latency_samples();
        SampleRateChange {
            old_latency_samples: old_lat,
            new_latency_samples: new_lat,
            latency_changed: new_lat != old_lat,
        }
    }

    /// Resets ring buffers and per-bin envelopes.
    pub fn reset(&mut self) {
        self.in_l.fill(0.0);
        self.in_r.fill(0.0);
        self.out_l.fill(0.0);
        self.out_r.fill(0.0);
        self.in_write = 0;
        self.out_pos = 0;
        self.hop_counter = 0;
        self.bin_gr_db.fill(0.0);
        self.smooth_gr_db.fill(0.0);
        self.band_gr_db = 0.0;
    }

    fn rebuild_mask_and_coeffs(&mut self) {
        let (f_lo, f_hi) = self.config.band_edges_hz();
        let log_lo = f_lo.max(1.0).log2();
        let log_hi = f_hi.max(f_lo + 1.0).log2();
        let skirt_oct = 0.25_f32;
        let bin_hz = self.sample_rate / self.fft_size as f32;
        let bins = self.fft_size / 2 + 1;

        for k in 0..bins {
            let f = (k as f32 * bin_hz).max(1.0);
            let lf = f.log2();
            let weight = if lf < log_lo - skirt_oct || lf > log_hi + skirt_oct {
                0.0
            } else if lf < log_lo {
                let t = (lf - (log_lo - skirt_oct)) / skirt_oct;
                0.5 - 0.5 * (std::f32::consts::PI * t).cos()
            } else if lf > log_hi {
                let t = ((log_hi + skirt_oct) - lf) / skirt_oct;
                0.5 - 0.5 * (std::f32::consts::PI * t).cos()
            } else {
                1.0
            };
            self.band_mask[k] = weight;
        }

        let hop_rate = self.sample_rate / self.hop_size as f32;
        self.attack_coef = (-1.0 / ((self.config.attack_ms * 0.001).max(1e-4) * hop_rate)).exp();
        self.release_coef = (-1.0 / ((self.config.release_ms * 0.001).max(1e-4) * hop_rate)).exp();
    }

    #[inline(always)]
    fn soft_delta(&self, over: f32) -> f32 {
        let knee = self.config.knee_db;
        if knee <= 0.001 {
            over.max(0.0)
        } else {
            let half = 0.5 * knee;
            if over <= -half {
                0.0
            } else if over >= half {
                over
            } else {
                let t = over + half;
                (t * t) / (2.0 * knee)
            }
        }
    }

    #[inline(always)]
    fn target_gr_db(&self, level_db: f32) -> f32 {
        match self.config.mode {
            DynamicEqMode::Compress => {
                let slope = 1.0 - 1.0 / self.config.ratio.max(1.0);
                -(self.soft_delta(level_db - self.config.threshold_db) * slope)
                    .min(self.config.range_db)
            }
            DynamicEqMode::Expand => {
                let slope = (self.config.ratio - 1.0).clamp(0.0, 4.0);
                (self.soft_delta(level_db - self.config.threshold_db) * slope)
                    .min(self.config.range_db)
            }
            DynamicEqMode::UpwardCompress => {
                let slope = 1.0 - 1.0 / self.config.ratio.max(1.0);
                (self.soft_delta(self.config.threshold_db - level_db) * slope)
                    .min(self.config.range_db)
            }
            DynamicEqMode::DownwardExpand => {
                let slope = (self.config.ratio - 1.0).clamp(0.0, 4.0);
                -(self.soft_delta(self.config.threshold_db - level_db) * slope)
                    .min(self.config.range_db)
            }
        }
    }

    fn process_hop(&mut self) {
        let n = self.fft_size;
        let bins = n / 2 + 1;

        for i in 0..n {
            let idx = (self.in_write + i) % n;
            let w = self.window[i];
            self.fft_buf_l[i] = Complex::new(self.in_l[idx] * w, 0.0);
            self.fft_buf_r[i] = Complex::new(self.in_r[idx] * w, 0.0);
        }

        self.fft.forward(&mut self.fft_buf_l);
        self.fft.forward(&mut self.fft_buf_r);

        if self.config.enabled {
            // Hann coherent gain = 0.5; interior DFT bin amplitude scale = 2.0 / (0.5 * N) = 4.0 / N.
            // Convert peak sine amplitude to RMS by dividing by sqrt(2):
            // 4.0 / (N * sqrt(2)).
            let norm = 4.0 / (n as f32 * std::f32::consts::SQRT_2);
            let bin_hz = self.sample_rate / n as f32;
            let center = self.config.center_hz.max(20.0);
            let tilt = self.config.trigger_tilt_db_per_oct;
            let atk = self.attack_coef;
            let rel = self.release_coef;

            let mut band_power_sum = 0.0_f32;
            for k in 0..bins {
                let mask = self.band_mask[k];
                if mask <= 1e-4 {
                    self.bin_gr_db[k] = 0.0;
                    continue;
                }
                let ml = self.fft_buf_l[k].magnitude() * norm;
                let mr = self.fft_buf_r[k].magnitude() * norm;
                let bin_pow = 0.5 * (ml * ml + mr * mr);
                let rms = bin_pow.sqrt();
                let raw_db = if rms <= 1e-7 { -144.0 } else { linear_to_db_approx(rms) };
                let f_k = (k as f32 * bin_hz).max(1.0);
                let tilt_db = tilt * (f_k / center).log2();
                let tilted_db = raw_db + tilt_db;
                let target = self.target_gr_db(tilted_db) * mask;

                band_power_sum += bin_pow * mask * db_to_linear_approx(2.0 * tilt_db);

                let cur = self.bin_gr_db[k];
                let coef = if target.abs() > cur.abs() { atk } else { rel };
                self.bin_gr_db[k] = coef * cur + (1.0 - coef) * target;
            }

            // Whole-band envelope for (1.0 - selectivity) blend (Hann bin power sum / 1.5).
            let band_rms = (band_power_sum / 1.5).sqrt();
            let band_db = if band_rms <= 1e-7 { -144.0 } else { linear_to_db_approx(band_rms) };
            let band_target = self.target_gr_db(band_db);
            let band_coef = if band_target.abs() > self.band_gr_db.abs() { atk } else { rel };
            self.band_gr_db = band_coef * self.band_gr_db + (1.0 - band_coef) * band_target;

            // Selectivity controls per-bin vs whole-band blend.
            let sel = self.config.selectivity;
            if sel >= 0.995 {
                self.smooth_gr_db.copy_from_slice(&self.bin_gr_db);
            } else {
                let radius = ((1.0 - sel) * 8.0).round() as usize;
                for k in 0..bins {
                    let mask = self.band_mask[k];
                    if mask <= 1e-4 {
                        self.smooth_gr_db[k] = 0.0;
                        continue;
                    }
                    let lo = k.saturating_sub(radius);
                    let hi = (k + radius).min(bins - 1);
                    let mut sum = 0.0_f32;
                    let mut w_sum = 0.0_f32;
                    for j in lo..=hi {
                        let bm = self.band_mask[j];
                        if bm > 1e-4 {
                            sum += self.bin_gr_db[j] * bm;
                            w_sum += bm;
                        }
                    }
                    let local = if w_sum > 1e-4 { sum / w_sum } else { 0.0 };
                    self.smooth_gr_db[k] =
                        (sel * local + (1.0 - sel) * self.band_gr_db) * mask;
                }
            }

            // Apply real symmetric gain so phase remains strictly linear.
            for k in 0..bins {
                let g = db_to_linear_approx(self.smooth_gr_db[k]);
                self.fft_buf_l[k].re *= g;
                self.fft_buf_l[k].im *= g;
                self.fft_buf_r[k].re *= g;
                self.fft_buf_r[k].im *= g;
                if k > 0 && k < n / 2 {
                    let sym = n - k;
                    self.fft_buf_l[sym].re *= g;
                    self.fft_buf_l[sym].im *= g;
                    self.fft_buf_r[sym].re *= g;
                    self.fft_buf_r[sym].im *= g;
                }
            }
        } else {
            self.bin_gr_db.fill(0.0);
            self.smooth_gr_db.fill(0.0);
        }

        self.fft.inverse(&mut self.fft_buf_l);
        self.fft.inverse(&mut self.fft_buf_r);

        // 75% overlap Hann*Hann COLA normalization = 2 / 3.
        let ola_scale = 2.0_f32 / 3.0_f32;
        for i in 0..n {
            let idx = (self.out_pos + i) % n;
            let w = self.window[i] * ola_scale;
            self.out_l[idx] += self.fft_buf_l[i].re * w;
            self.out_r[idx] += self.fft_buf_r[i].re * w;
        }
    }

    /// Processes one stereo sample pair (strictly zero-allocation).
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let l_in = if left.is_finite() { left } else { 0.0 };
        let r_in = if right.is_finite() { right } else { 0.0 };

        self.in_l[self.in_write] = l_in;
        self.in_r[self.in_write] = r_in;

        let out_l = self.out_l[self.out_pos];
        let out_r = self.out_r[self.out_pos];
        self.out_l[self.out_pos] = 0.0;
        self.out_r[self.out_pos] = 0.0;

        self.in_write = (self.in_write + 1) % self.fft_size;
        self.out_pos = (self.out_pos + 1) % self.fft_size;
        self.hop_counter += 1;

        if self.hop_counter >= self.hop_size {
            self.hop_counter = 0;
            self.process_hop();
        }

        (out_l, out_r)
    }

    /// Processes a stereo block in place (strictly zero-allocation).
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_stereo(*l, *r);
            *l = ol;
            *r = or;
        }
    }
}
