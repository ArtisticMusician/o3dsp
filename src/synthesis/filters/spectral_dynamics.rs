//! Linear-phase frequency-selective (inside-band) dynamics processor.
//!
//! Uses a 75%-overlap Hann STFT overlap-add engine with symmetric real-valued
//! per-bin gain scaling, so processing is always linear-phase regardless of
//! any global EQ mode. Within a single wide band, a loud tone can be attenuated
//! at its own frequency while quieter neighboring tones remain untouched,
//! controlled by `selectivity` (`0.0..=1.0`) and `trigger_tilt_db_per_oct`.

use std::f32::consts::TAU;

use crate::synthesis::filters::{
    ChannelPlacement, DynamicEqMode, FilterShape, SampleRateChange, TriggerRange, TriggerSource,
};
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

/// Maximum number of bands supported by [`SpectralDynamicsBank`].
pub const MAX_SPECTRAL_BANDS: usize = 32;

/// Per-band configuration for [`SpectralDynamicsBank`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpectralBandConfig {
    pub enabled: bool,
    pub shape: FilterShape,
    pub frequency_hz: f32,
    pub q: f32,
    pub placement: ChannelPlacement,
    pub mode: DynamicEqMode,
    pub threshold_db: f32,
    pub ratio: f32,
    pub range_db: f32,
    pub knee_db: f32,
    pub attack_ms: f32,
    pub release_ms: f32,
    /// `0.0` = broader smoothed spectral response; `1.0` = sharp per-bin selectivity.
    pub density: f32,
    /// Detector sensitivity tilt in dB/oct around 1 kHz (Pro-Q 4 default `3.0`).
    pub tilt_db_per_oct: f32,
    pub trigger_source: TriggerSource,
    pub trigger_range: TriggerRange,
    pub auto_threshold: bool,
}

impl Default for SpectralBandConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            shape: FilterShape::Bell,
            frequency_hz: 1_000.0,
            q: 1.0,
            placement: ChannelPlacement::Stereo,
            mode: DynamicEqMode::Compress,
            threshold_db: -18.0,
            ratio: 3.0,
            range_db: 12.0,
            knee_db: 6.0,
            attack_ms: 10.0,
            release_ms: 100.0,
            density: 0.75,
            tilt_db_per_oct: 3.0,
            trigger_source: TriggerSource::Main,
            trigger_range: TriggerRange::Band,
            auto_threshold: false,
        }
    }
}

#[inline]
fn is_spectral_shape(shape: FilterShape) -> bool {
    matches!(
        shape,
        FilterShape::Bell
            | FilterShape::LowShelf
            | FilterShape::HighShelf
            | FilterShape::TiltShelf
            | FilterShape::FlatTilt
    )
}

#[inline(always)]
fn soft_knee_over(over: f32, knee_db: f32) -> f32 {
    if knee_db <= 0.001 {
        over.max(0.0)
    } else {
        let half = 0.5 * knee_db;
        if over <= -half {
            0.0
        } else if over >= half {
            over
        } else {
            let t = over + half;
            (t * t) / (2.0 * knee_db)
        }
    }
}

#[inline(always)]
fn compute_dynamic_delta_db(cfg: &SpectralBandConfig, level_db: f32, thr_override_db: f32) -> f32 {
    match cfg.mode {
        DynamicEqMode::Compress => {
            let slope = 1.0 - 1.0 / cfg.ratio.max(1.0);
            -(soft_knee_over(level_db - thr_override_db, cfg.knee_db) * slope).min(cfg.range_db)
        }
        DynamicEqMode::Expand => {
            let slope = (cfg.ratio - 1.0).clamp(0.0, 4.0);
            (soft_knee_over(level_db - thr_override_db, cfg.knee_db) * slope).min(cfg.range_db)
        }
        DynamicEqMode::UpwardCompress => {
            let slope = 1.0 - 1.0 / cfg.ratio.max(1.0);
            (soft_knee_over(thr_override_db - level_db, cfg.knee_db) * slope).min(cfg.range_db)
        }
        DynamicEqMode::DownwardExpand => {
            let slope = (cfg.ratio - 1.0).clamp(0.0, 4.0);
            -(soft_knee_over(thr_override_db - level_db, cfg.knee_db) * slope).min(cfg.range_db)
        }
    }
}

/// Shared linear-phase multi-band STFT spectral dynamics processor (zero audio-thread allocations).
///
/// Up to `MAX_SPECTRAL_BANDS` bands share a single 75%-overlap Hann STFT analysis/synthesis pass,
/// keeping CPU cost and latency constant (`fft_size` = 2048 samples) regardless of active band count.
#[derive(Debug, Clone)]
pub struct SpectralDynamicsBank {
    sample_rate: f32,
    fft_size: usize,
    hop_size: usize,
    bins: usize,
    band_count: usize,
    fft: Fft,
    window: Vec<f32>,
    in_l: Vec<f32>,
    in_r: Vec<f32>,
    sc_l: Vec<f32>,
    sc_r: Vec<f32>,
    out_l: Vec<f32>,
    out_r: Vec<f32>,
    in_write: usize,
    out_pos: usize,
    hop_counter: usize,
    fft_buf_l: Vec<Complex>,
    fft_buf_r: Vec<Complex>,
    fft_buf_sc_l: Vec<Complex>,
    fft_buf_sc_r: Vec<Complex>,
    configs: Vec<SpectralBandConfig>,
    masks: Vec<f32>,
    trig_masks: Vec<f32>,
    env_l_db: Vec<f32>,
    env_r_db: Vec<f32>,
    band_gr_l_db: Vec<f32>,
    band_gr_r_db: Vec<f32>,
    band_det_db: Vec<f32>,
    auto_thr_db: Vec<f32>,
    attack_coefs: Vec<f32>,
    release_coefs: Vec<f32>,
    active_count: usize,
    has_sidechain: bool,
    det_mag_l: Vec<f32>,
    det_mag_r: Vec<f32>,
    smooth_mag_l: Vec<f32>,
    smooth_mag_r: Vec<f32>,
    gain_l: Vec<f32>,
    gain_r: Vec<f32>,
    gain_m: Vec<f32>,
    gain_s: Vec<f32>,
}

impl SpectralDynamicsBank {
    /// Pre-allocates a shared STFT spectral dynamics bank for `band_count` bands at `sample_rate` Hz.
    pub fn new(sample_rate: f32, band_count: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 8_000.0, 768_000.0);
        let n = DEFAULT_SPECTRAL_FFT_SIZE;
        let hop = (n / 4).max(1);
        let bins = n / 2 + 1;
        let count = band_count.clamp(1, MAX_SPECTRAL_BANDS);
        let window: Vec<f32> = (0..n)
            .map(|i| 0.5 * (1.0 - (TAU * i as f32 / n as f32).cos()))
            .collect();

        Self {
            sample_rate: sr,
            fft_size: n,
            hop_size: hop,
            bins,
            band_count: count,
            fft: Fft::new(n),
            window,
            in_l: vec![0.0; n],
            in_r: vec![0.0; n],
            sc_l: vec![0.0; n],
            sc_r: vec![0.0; n],
            out_l: vec![0.0; n],
            out_r: vec![0.0; n],
            in_write: 0,
            out_pos: 0,
            hop_counter: 0,
            fft_buf_l: vec![Complex::zero(); n],
            fft_buf_r: vec![Complex::zero(); n],
            fft_buf_sc_l: vec![Complex::zero(); n],
            fft_buf_sc_r: vec![Complex::zero(); n],
            configs: vec![SpectralBandConfig::default(); count],
            masks: vec![0.0; count * bins],
            trig_masks: vec![1.0; count * bins],
            env_l_db: vec![0.0; count * bins],
            env_r_db: vec![0.0; count * bins],
            band_gr_l_db: vec![0.0; count],
            band_gr_r_db: vec![0.0; count],
            band_det_db: vec![-144.0; count],
            auto_thr_db: vec![-24.0; count],
            attack_coefs: vec![0.0; count],
            release_coefs: vec![0.0; count],
            active_count: 0,
            has_sidechain: false,
            det_mag_l: vec![0.0; bins],
            det_mag_r: vec![0.0; bins],
            smooth_mag_l: vec![0.0; bins],
            smooth_mag_r: vec![0.0; bins],
            gain_l: vec![1.0; bins],
            gain_r: vec![1.0; bins],
            gain_m: vec![1.0; bins],
            gain_s: vec![1.0; bins],
        }
    }

    #[inline]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    #[inline]
    pub fn band_count(&self) -> usize {
        self.band_count
    }

    #[inline]
    pub fn has_active_bands(&self) -> bool {
        self.active_count > 0
    }

    #[inline]
    pub fn has_sidechain_band(&self) -> bool {
        self.has_sidechain
    }

    /// Constant linear-phase STFT latency when any spectral band is active (`2048` samples), `0` otherwise.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        if self.active_count > 0 {
            self.fft_size
        } else {
            0
        }
    }

    #[inline]
    pub fn band_config(&self, index: usize) -> Option<&SpectralBandConfig> {
        self.configs.get(index)
    }

    #[inline]
    pub fn band_gain_reduction_db(&self, index: usize) -> (f32, f32) {
        if index < self.band_count {
            (self.band_gr_l_db[index], self.band_gr_r_db[index])
        } else {
            (0.0, 0.0)
        }
    }

    #[inline]
    pub fn band_detector_level_db(&self, index: usize) -> f32 {
        self.band_det_db.get(index).copied().unwrap_or(-144.0)
    }

    /// Updates sample rate in place, recomputing masks/coefficients and clearing delay buffers (zero-alloc).
    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sanitize(sample_rate, 48_000.0, 8_000.0, 768_000.0);
        for i in 0..self.band_count {
            let max_f = (self.sample_rate * 0.45).max(20.0);
            self.configs[i].frequency_hz = self.configs[i].frequency_hz.clamp(10.0, max_f);
            self.recompute_band_mask_and_coeffs(i);
        }
        self.reset();
    }

    /// Clears STFT ring buffers, envelopes, and metering without allocating.
    pub fn reset(&mut self) {
        self.in_l.fill(0.0);
        self.in_r.fill(0.0);
        self.sc_l.fill(0.0);
        self.sc_r.fill(0.0);
        self.out_l.fill(0.0);
        self.out_r.fill(0.0);
        self.in_write = 0;
        self.out_pos = 0;
        self.hop_counter = 0;
        self.env_l_db.fill(0.0);
        self.env_r_db.fill(0.0);
        self.band_gr_l_db.fill(0.0);
        self.band_gr_r_db.fill(0.0);
        self.band_det_db.fill(-144.0);
        self.auto_thr_db.fill(-24.0);
    }

    /// Updates a single band's configuration without allocating.
    pub fn set_band(&mut self, index: usize, mut config: SpectralBandConfig) {
        if index >= self.band_count {
            return;
        }
        let max_f = (self.sample_rate * 0.45).max(20.0);
        config.frequency_hz = sanitize(config.frequency_hz, 1_000.0, 10.0, max_f);
        config.q = sanitize(config.q, 1.0, 0.025, 40.0);
        config.threshold_db = sanitize(config.threshold_db, -18.0, -90.0, 24.0);
        config.ratio = sanitize(config.ratio, 3.0, 1.0, 20.0);
        config.range_db = sanitize(config.range_db, 12.0, 0.0, 30.0);
        config.knee_db = sanitize(config.knee_db, 6.0, 0.0, 24.0);
        config.attack_ms = sanitize(config.attack_ms, 10.0, 0.05, 1000.0);
        config.release_ms = sanitize(config.release_ms, 100.0, 0.5, 5000.0);
        config.density = sanitize(config.density, 0.75, 0.0, 1.0);
        config.tilt_db_per_oct = sanitize(config.tilt_db_per_oct, 3.0, -12.0, 12.0);
        config.enabled = config.enabled && is_spectral_shape(config.shape);

        let prev = self.configs[index];
        let mask_dirty = !prev.enabled && config.enabled
            || prev.shape != config.shape
            || prev.frequency_hz.to_bits() != config.frequency_hz.to_bits()
            || prev.q.to_bits() != config.q.to_bits()
            || prev.trigger_range != config.trigger_range;
        let coeff_dirty = !prev.enabled && config.enabled
            || prev.attack_ms.to_bits() != config.attack_ms.to_bits()
            || prev.release_ms.to_bits() != config.release_ms.to_bits();

        if !config.enabled && prev.enabled {
            let start = index * self.bins;
            let end = start + self.bins;
            self.env_l_db[start..end].fill(0.0);
            self.env_r_db[start..end].fill(0.0);
            self.band_gr_l_db[index] = 0.0;
            self.band_gr_r_db[index] = 0.0;
            self.band_det_db[index] = -144.0;
        }

        self.configs[index] = config;
        if mask_dirty || coeff_dirty {
            self.recompute_band_mask_and_coeffs(index);
        }

        self.active_count = self.configs.iter().filter(|c| c.enabled).count();
        self.has_sidechain = self
            .configs
            .iter()
            .any(|c| c.enabled && c.trigger_source == TriggerSource::Sidechain);
    }

    fn recompute_band_mask_and_coeffs(&mut self, index: usize) {
        let cfg = self.configs[index];
        let bins = self.bins;
        let start = index * bins;
        let bin_hz = self.sample_rate / self.fft_size as f32;
        let fc = cfg.frequency_hz.max(10.0);
        let q = cfg.q.clamp(0.025, 40.0);

        for k in 0..bins {
            let f = (k as f32 * bin_hz).max(1.0);
            let oct = (f / fc).log2();
            let m = if !cfg.enabled {
                0.0
            } else {
                match cfg.shape {
                    FilterShape::Bell => {
                        let bw_oct = (1.0 / q).clamp(0.08, 4.0);
                        let sigma = 0.5 * bw_oct;
                        let z = oct / sigma;
                        let w = (-0.5 * z * z).exp();
                        if w < 1e-4 { 0.0 } else { w }
                    }
                    FilterShape::LowShelf => {
                        let steep = (4.0 * q.clamp(0.2, 4.0)).clamp(1.5, 16.0);
                        1.0 / (1.0 + (steep * oct).clamp(-40.0, 40.0).exp())
                    }
                    FilterShape::HighShelf => {
                        let steep = (4.0 * q.clamp(0.2, 4.0)).clamp(1.5, 16.0);
                        1.0 / (1.0 + (-steep * oct).clamp(-40.0, 40.0).exp())
                    }
                    FilterShape::TiltShelf | FilterShape::FlatTilt => {
                        ((oct / 2.0).clamp(-1.0, 1.0) * 0.5 + 0.5).clamp(0.0, 1.0)
                    }
                    _ => 0.0,
                }
            };
            self.masks[start + k] = m;

            let tm = match cfg.trigger_range {
                TriggerRange::Band => 1.0,
                TriggerRange::Custom { low_hz, high_hz } => {
                    let lo = low_hz.clamp(10.0, self.sample_rate * 0.45);
                    let hi = high_hz.clamp(lo, self.sample_rate * 0.45);
                    if f < lo {
                        let dist = (lo / f).log2();
                        (1.0 / (1.0 + (dist * 6.0).exp())).max(0.0)
                    } else if f > hi {
                        let dist = (f / hi).log2();
                        (1.0 / (1.0 + (dist * 6.0).exp())).max(0.0)
                    } else {
                        1.0
                    }
                }
            };
            self.trig_masks[start + k] = tm;
        }

        let hop_rate = self.sample_rate / self.hop_size as f32;
        self.attack_coefs[index] =
            (-1.0 / ((cfg.attack_ms * 0.001).max(5e-5) * hop_rate)).exp();
        self.release_coefs[index] =
            (-1.0 / ((cfg.release_ms * 0.001).max(5e-4) * hop_rate)).exp();
    }

    fn process_hop(&mut self) {
        let n = self.fft_size;
        let bins = self.bins;

        for i in 0..n {
            let idx = (self.in_write + i) % n;
            let w = self.window[i];
            self.fft_buf_l[i] = Complex::new(self.in_l[idx] * w, 0.0);
            self.fft_buf_r[i] = Complex::new(self.in_r[idx] * w, 0.0);
        }
        self.fft.forward(&mut self.fft_buf_l);
        self.fft.forward(&mut self.fft_buf_r);

        if self.has_sidechain {
            for i in 0..n {
                let idx = (self.in_write + i) % n;
                let w = self.window[i];
                self.fft_buf_sc_l[i] = Complex::new(self.sc_l[idx] * w, 0.0);
                self.fft_buf_sc_r[i] = Complex::new(self.sc_r[idx] * w, 0.0);
            }
            self.fft.forward(&mut self.fft_buf_sc_l);
            self.fft.forward(&mut self.fft_buf_sc_r);
        }

        self.gain_l.fill(1.0);
        self.gain_r.fill(1.0);
        self.gain_m.fill(1.0);
        self.gain_s.fill(1.0);
        let mut any_ms = false;

        let norm = 4.0 / (n as f32 * std::f32::consts::SQRT_2);
        let bin_hz = self.sample_rate / n as f32;

        for b in 0..self.band_count {
            let cfg = self.configs[b];
            if !cfg.enabled {
                continue;
            }
            let start = b * bins;
            let use_sc = cfg.trigger_source == TriggerSource::Sidechain && self.has_sidechain;
            let (spec_l, spec_r) = if use_sc {
                (&self.fft_buf_sc_l, &self.fft_buf_sc_r)
            } else {
                (&self.fft_buf_l, &self.fft_buf_r)
            };

            let is_split = cfg.placement == ChannelPlacement::MidSideSplit;
            if matches!(
                cfg.placement,
                ChannelPlacement::Mid | ChannelPlacement::Side | ChannelPlacement::MidSideSplit
            ) {
                any_ms = true;
            }

            // 1. Extract detector bin magnitudes
            for k in 0..bins {
                let tm = self.trig_masks[start + k];
                let cl = spec_l[k];
                let cr = spec_r[k];
                match cfg.placement {
                    ChannelPlacement::Stereo => {
                        let ml = cl.magnitude() * norm;
                        let mr = cr.magnitude() * norm;
                        let v = (0.5 * (ml * ml + mr * mr)).sqrt() * tm;
                        self.det_mag_l[k] = v;
                        self.det_mag_r[k] = v;
                    }
                    ChannelPlacement::Left => {
                        self.det_mag_l[k] = cl.magnitude() * norm * tm;
                        self.det_mag_r[k] = 0.0;
                    }
                    ChannelPlacement::Right => {
                        self.det_mag_l[k] = 0.0;
                        self.det_mag_r[k] = cr.magnitude() * norm * tm;
                    }
                    ChannelPlacement::Mid => {
                        let m_re = 0.5 * (cl.re + cr.re);
                        let m_im = 0.5 * (cl.im + cr.im);
                        self.det_mag_l[k] = (m_re * m_re + m_im * m_im).sqrt() * norm * tm;
                        self.det_mag_r[k] = 0.0;
                    }
                    ChannelPlacement::Side => {
                        let s_re = 0.5 * (cl.re - cr.re);
                        let s_im = 0.5 * (cl.im - cr.im);
                        self.det_mag_l[k] = 0.0;
                        self.det_mag_r[k] = (s_re * s_re + s_im * s_im).sqrt() * norm * tm;
                    }
                    ChannelPlacement::MidSideSplit => {
                        let m_re = 0.5 * (cl.re + cr.re);
                        let m_im = 0.5 * (cl.im + cr.im);
                        let s_re = 0.5 * (cl.re - cr.re);
                        let s_im = 0.5 * (cl.im - cr.im);
                        self.det_mag_l[k] = (m_re * m_re + m_im * m_im).sqrt() * norm * tm;
                        self.det_mag_r[k] = (s_re * s_re + s_im * s_im).sqrt() * norm * tm;
                    }
                }
            }

            // 2. Apply density (0.0 = 9-bin smoothed spectral envelope, 1.0 = sharp per-bin)
            let density = cfg.density;
            if density >= 0.995 {
                self.smooth_mag_l.copy_from_slice(&self.det_mag_l);
                if is_split || cfg.placement == ChannelPlacement::Right || cfg.placement == ChannelPlacement::Side {
                    self.smooth_mag_r.copy_from_slice(&self.det_mag_r);
                }
            } else {
                let radius = ((1.0 - density) * 8.0).round().max(1.0) as usize;
                for k in 0..bins {
                    let lo = k.saturating_sub(radius);
                    let hi = (k + radius).min(bins - 1);
                    let cnt = (hi - lo + 1) as f32;
                    let mut sum_l = 0.0_f32;
                    let mut sum_r = 0.0_f32;
                    for j in lo..=hi {
                        sum_l += self.det_mag_l[j];
                        sum_r += self.det_mag_r[j];
                    }
                    let avg_l = sum_l / cnt;
                    let avg_r = sum_r / cnt;
                    self.smooth_mag_l[k] = density * self.det_mag_l[k] + (1.0 - density) * avg_l;
                    self.smooth_mag_r[k] = density * self.det_mag_r[k] + (1.0 - density) * avg_r;
                }
            }

            // 3. Per-bin tilt + threshold + envelope + real gain accumulation
            let atk = self.attack_coefs[b];
            let rel = self.release_coefs[b];
            let tilt = cfg.tilt_db_per_oct;
            let mut max_gr_l = 0.0_f32;
            let mut max_gr_r = 0.0_f32;
            let mut max_det = -144.0_f32;
            let eff_thr = if cfg.auto_threshold {
                (self.auto_thr_db[b] - 4.0).clamp(-90.0, 24.0)
            } else {
                cfg.threshold_db
            };

            for k in 0..bins {
                let mask = self.masks[start + k];
                if mask <= 1e-4 {
                    self.env_l_db[start + k] = 0.0;
                    self.env_r_db[start + k] = 0.0;
                    continue;
                }
                let f_k = (k as f32 * bin_hz).max(10.0);
                let tilt_db = tilt * (f_k / 1_000.0).log2();

                let process_ch_l = !matches!(cfg.placement, ChannelPlacement::Right | ChannelPlacement::Side);
                let process_ch_r = matches!(
                    cfg.placement,
                    ChannelPlacement::Right | ChannelPlacement::Side | ChannelPlacement::MidSideSplit
                );

                let mut gl_db = 0.0_f32;
                if process_ch_l {
                    let mag = self.smooth_mag_l[k];
                    let raw_db = if mag <= 1e-7 { -144.0 } else { linear_to_db_approx(mag) };
                    let det_db = raw_db + tilt_db;
                    if det_db > max_det {
                        max_det = det_db;
                    }
                    let target = compute_dynamic_delta_db(&cfg, det_db, eff_thr) * mask;
                    let cur = self.env_l_db[start + k];
                    let coef = if target.abs() > cur.abs() { atk } else { rel };
                    gl_db = coef * cur + (1.0 - coef) * target;
                    self.env_l_db[start + k] = gl_db;
                    if gl_db.abs() > max_gr_l.abs() {
                        max_gr_l = gl_db;
                    }
                }

                let mut gr_db = gl_db;
                if process_ch_r {
                    let mag = self.smooth_mag_r[k];
                    let raw_db = if mag <= 1e-7 { -144.0 } else { linear_to_db_approx(mag) };
                    let det_db = raw_db + tilt_db;
                    if det_db > max_det {
                        max_det = det_db;
                    }
                    let target = compute_dynamic_delta_db(&cfg, det_db, eff_thr) * mask;
                    let cur = self.env_r_db[start + k];
                    let coef = if target.abs() > cur.abs() { atk } else { rel };
                    gr_db = coef * cur + (1.0 - coef) * target;
                    self.env_r_db[start + k] = gr_db;
                    if gr_db.abs() > max_gr_r.abs() {
                        max_gr_r = gr_db;
                    }
                }

                match cfg.placement {
                    ChannelPlacement::Stereo => {
                        let g = db_to_linear_approx(gl_db);
                        self.gain_l[k] *= g;
                        self.gain_r[k] *= g;
                    }
                    ChannelPlacement::Left => {
                        self.gain_l[k] *= db_to_linear_approx(gl_db);
                    }
                    ChannelPlacement::Right => {
                        self.gain_r[k] *= db_to_linear_approx(gr_db);
                    }
                    ChannelPlacement::Mid => {
                        self.gain_m[k] *= db_to_linear_approx(gl_db);
                    }
                    ChannelPlacement::Side => {
                        self.gain_s[k] *= db_to_linear_approx(gr_db);
                    }
                    ChannelPlacement::MidSideSplit => {
                        self.gain_m[k] *= db_to_linear_approx(gl_db);
                        self.gain_s[k] *= db_to_linear_approx(gr_db);
                    }
                }
            }

            self.band_gr_l_db[b] = max_gr_l;
            self.band_gr_r_db[b] = if matches!(
                cfg.placement,
                ChannelPlacement::Right | ChannelPlacement::Side | ChannelPlacement::MidSideSplit
            ) {
                max_gr_r
            } else {
                max_gr_l
            };
            self.band_det_db[b] = max_det;
            if cfg.auto_threshold && max_det > -120.0 {
                self.auto_thr_db[b] = 0.96 * self.auto_thr_db[b] + 0.04 * max_det;
            }
        }

        // Apply real symmetric gains (preserves exact linear phase!)
        for k in 0..bins {
            let mut l_re = self.fft_buf_l[k].re * self.gain_l[k];
            let mut l_im = self.fft_buf_l[k].im * self.gain_l[k];
            let mut r_re = self.fft_buf_r[k].re * self.gain_r[k];
            let mut r_im = self.fft_buf_r[k].im * self.gain_r[k];
            if any_ms {
                let gm = self.gain_m[k];
                let gs = self.gain_s[k];
                let m_re = 0.5 * (l_re + r_re) * gm;
                let m_im = 0.5 * (l_im + r_im) * gm;
                let s_re = 0.5 * (l_re - r_re) * gs;
                let s_im = 0.5 * (l_im - r_im) * gs;
                l_re = m_re + s_re;
                l_im = m_im + s_im;
                r_re = m_re - s_re;
                r_im = m_im - s_im;
            }
            self.fft_buf_l[k].re = l_re;
            self.fft_buf_l[k].im = l_im;
            self.fft_buf_r[k].re = r_re;
            self.fft_buf_r[k].im = r_im;
            if k > 0 && k < n / 2 {
                let sym = n - k;
                self.fft_buf_l[sym].re = l_re;
                self.fft_buf_l[sym].im = -l_im;
                self.fft_buf_r[sym].re = r_re;
                self.fft_buf_r[sym].im = -r_im;
            }
        }

        self.fft.inverse(&mut self.fft_buf_l);
        self.fft.inverse(&mut self.fft_buf_r);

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
        self.process_stereo_with_sidechain(left, right, left, right)
    }

    /// Processes one stereo sample pair with explicit external sidechain key (strictly zero-allocation).
    #[inline]
    pub fn process_stereo_with_sidechain(
        &mut self,
        left: f32,
        right: f32,
        sc_left: f32,
        sc_right: f32,
    ) -> (f32, f32) {
        if self.active_count == 0 {
            return (left, right);
        }
        let l_in = if left.is_finite() { left } else { 0.0 };
        let r_in = if right.is_finite() { right } else { 0.0 };
        let sl_in = if sc_left.is_finite() { sc_left } else { 0.0 };
        let sr_in = if sc_right.is_finite() { sc_right } else { 0.0 };

        self.in_l[self.in_write] = l_in;
        self.in_r[self.in_write] = r_in;
        self.sc_l[self.in_write] = sl_in;
        self.sc_r[self.in_write] = sr_in;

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
        if self.active_count == 0 {
            return;
        }
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_stereo(*l, *r);
            *l = ol;
            *r = or;
        }
    }

    /// Processes a stereo block with an external sidechain key in place (strictly zero-allocation).
    pub fn process_block_with_sidechain(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        sc_left: &[f32],
        sc_right: &[f32],
    ) {
        if self.active_count == 0 {
            return;
        }
        for (((l, r), &sl), &sr) in left
            .iter_mut()
            .zip(right.iter_mut())
            .zip(sc_left.iter())
            .zip(sc_right.iter())
        {
            let (ol, or) = self.process_stereo_with_sidechain(*l, *r, sl, sr);
            *l = ol;
            *r = or;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms_of_tone(samples: &[f32], sr: f32, freq: f32) -> f32 {
        let n = samples.len();
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        let w = std::f64::consts::TAU * freq as f64 / sr as f64;
        for (i, &s) in samples.iter().enumerate() {
            let a = w * i as f64;
            re += s as f64 * a.cos();
            im -= s as f64 * a.sin();
        }
        ((re * re + im * im).sqrt() * 2.0 / n as f64) as f32
    }

    #[test]
    fn bank_passthrough_when_inactive() {
        let mut bank = SpectralDynamicsBank::new(48_000.0, 32);
        assert_eq!(bank.latency_samples(), 0);
        assert!(!bank.has_active_bands());
        let mut l = vec![0.25_f32; 512];
        let mut r = vec![-0.4_f32; 512];
        bank.process_block(&mut l, &mut r);
        assert!((l[0] - 0.25).abs() < 1e-7);
        assert!((r[0] + 0.4).abs() < 1e-7);
    }

    #[test]
    fn bank_bell_selectivity_spares_adjacent_tone() {
        let sr = 48_000.0;
        let mut bank = SpectralDynamicsBank::new(sr, 32);
        bank.set_band(
            0,
            SpectralBandConfig {
                enabled: true,
                shape: FilterShape::Bell,
                frequency_hz: 1_500.0,
                q: 0.7,
                threshold_db: -24.0,
                ratio: 8.0,
                range_db: 18.0,
                knee_db: 2.0,
                attack_ms: 2.0,
                release_ms: 40.0,
                density: 0.95,
                tilt_db_per_oct: 0.0,
                ..SpectralBandConfig::default()
            },
        );
        assert_eq!(bank.latency_samples(), DEFAULT_SPECTRAL_FFT_SIZE);

        // Loud 1000 Hz tone + quiet 2200 Hz tone inside the same wide Bell band
        let total = 24_000;
        let mut l = Vec::with_capacity(total);
        let mut r = Vec::with_capacity(total);
        for i in 0..total {
            let t = i as f32 / sr;
            let s = 0.5 * (TAU * 1_000.0 * t).sin() + 0.02 * (TAU * 2_200.0 * t).sin();
            l.push(s);
            r.push(s);
        }
        bank.process_block(&mut l, &mut r);

        let tail = &l[total - 8192..];
        let amp_1k = rms_of_tone(tail, sr, 1_000.0);
        let amp_2k2 = rms_of_tone(tail, sr, 2_200.0);
        let db_1k = 20.0 * (amp_1k / 0.5).log10();
        let db_2k2 = 20.0 * (amp_2k2 / 0.02).log10();
        assert!(db_1k < -4.0, "expected 1 kHz compressed >4 dB, got {db_1k} dB");
        assert!(db_2k2.abs() < 1.5, "expected quiet 2.2 kHz spared, got {db_2k2} dB");
    }

    #[test]
    fn bank_high_shelf_targets_high_frequencies() {
        let sr = 48_000.0;
        let mut bank = SpectralDynamicsBank::new(sr, 32);
        bank.set_band(
            0,
            SpectralBandConfig {
                enabled: true,
                shape: FilterShape::HighShelf,
                frequency_hz: 3_000.0,
                q: 1.0,
                threshold_db: -24.0,
                ratio: 8.0,
                range_db: 18.0,
                attack_ms: 2.0,
                release_ms: 40.0,
                density: 0.9,
                tilt_db_per_oct: 0.0,
                ..SpectralBandConfig::default()
            },
        );
        let total = 24_000;
        let mut l = Vec::with_capacity(total);
        let mut r = Vec::with_capacity(total);
        for i in 0..total {
            let t = i as f32 / sr;
            let s = 0.4 * (TAU * 250.0 * t).sin() + 0.4 * (TAU * 8_000.0 * t).sin();
            l.push(s);
            r.push(s);
        }
        bank.process_block(&mut l, &mut r);
        let tail = &l[total - 8192..];
        let db_low = 20.0 * (rms_of_tone(tail, sr, 250.0) / 0.4).log10();
        let db_hi = 20.0 * (rms_of_tone(tail, sr, 8_000.0) / 0.4).log10();
        assert!(db_hi < -4.0, "expected 8 kHz attenuated, got {db_hi}");
        assert!(db_low.abs() < 0.5, "expected 250 Hz untouched, got {db_low}");
    }

    #[test]
    fn bank_tilt_biases_high_frequency_triggering() {
        let sr = 48_000.0;
        let run = |tilt: f32| -> f32 {
            let mut bank = SpectralDynamicsBank::new(sr, 32);
            bank.set_band(
                0,
                SpectralBandConfig {
                    enabled: true,
                    shape: FilterShape::Bell,
                    frequency_hz: 4_000.0,
                    q: 0.5,
                    threshold_db: -21.0,
                    ratio: 6.0,
                    range_db: 18.0,
                    attack_ms: 2.0,
                    release_ms: 40.0,
                    density: 0.9,
                    tilt_db_per_oct: tilt,
                    ..SpectralBandConfig::default()
                },
            );
            let total = 16_384;
            let mut l: Vec<f32> = (0..total)
                .map(|i| 0.15 * (TAU * 4_000.0 * i as f32 / sr).sin())
                .collect();
            let mut r = l.clone();
            bank.process_block(&mut l, &mut r);
            bank.band_gain_reduction_db(0).0
        };
        let gr_flat = run(0.0);
        let gr_tilted = run(3.0);
        assert!(
            gr_tilted < gr_flat - 1.0,
            "3 dB/oct tilt should increase GR at 4 kHz: tilted={gr_tilted}, flat={gr_flat}"
        );
    }

    #[test]
    fn bank_mid_side_and_external_sidechain() {
        let sr = 48_000.0;
        let mut bank = SpectralDynamicsBank::new(sr, 32);
        bank.set_band(
            0,
            SpectralBandConfig {
                enabled: true,
                shape: FilterShape::Bell,
                frequency_hz: 1_000.0,
                q: 1.0,
                placement: ChannelPlacement::Mid,
                threshold_db: -24.0,
                ratio: 8.0,
                range_db: 18.0,
                attack_ms: 2.0,
                release_ms: 40.0,
                trigger_source: TriggerSource::Sidechain,
                ..SpectralBandConfig::default()
            },
        );
        assert!(bank.has_sidechain_band());
        let total = 20_000;
        let mut l = vec![0.0_f32; total];
        let mut r = vec![0.0_f32; total];
        let mut sc_l = vec![0.0_f32; total];
        let mut sc_r = vec![0.0_f32; total];
        for i in 0..total {
            let t = i as f32 / sr;
            let mid = 0.2 * (TAU * 1_000.0 * t).sin();
            let side = 0.2 * (TAU * 1_000.0 * t).sin();
            l[i] = mid + side;
            r[i] = mid - side;
            let key = 0.5 * (TAU * 1_000.0 * t).sin();
            sc_l[i] = key;
            sc_r[i] = key;
        }
        bank.process_block_with_sidechain(&mut l, &mut r, &sc_l, &sc_r);
        let tail_m: Vec<f32> = l[total - 8192..]
            .iter()
            .zip(&r[total - 8192..])
            .map(|(a, b)| 0.5 * (a + b))
            .collect();
        let tail_s: Vec<f32> = l[total - 8192..]
            .iter()
            .zip(&r[total - 8192..])
            .map(|(a, b)| 0.5 * (a - b))
            .collect();
        let db_m = 20.0 * (rms_of_tone(&tail_m, sr, 1_000.0) / 0.2).log10();
        let db_s = 20.0 * (rms_of_tone(&tail_s, sr, 1_000.0) / 0.2).log10();
        assert!(db_m < -4.0, "Mid should be compressed via SC, got {db_m}");
        assert!(db_s.abs() < 0.5, "Side should be untouched, got {db_s}");
    }

    #[test]
    fn bank_constant_linear_phase_latency_for_multiple_bands() {
        let mut bank = SpectralDynamicsBank::new(48_000.0, 32);
        for i in 0..6 {
            bank.set_band(
                i,
                SpectralBandConfig {
                    enabled: true,
                    frequency_hz: 200.0 * (i as f32 + 1.0),
                    ..SpectralBandConfig::default()
                },
            );
        }
        assert_eq!(bank.latency_samples(), DEFAULT_SPECTRAL_FFT_SIZE);
    }
}
