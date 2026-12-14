//! Analog Character coloration processor (`Clean`, `Subtle`, `Warm`).
//!
//! Zero-latency, zero-allocation, sample-rate independent stereo vintage
//! console / tube saturation with first-order antiderivative anti-aliasing
//! (ADAA1), program-dependent envelope drive modulation, frequency-dependent
//! pre/de-emphasis, and 5 Hz DC blocking.

use std::f64::consts::TAU;

use crate::synthesis::filters::DcBlocker;

/// Global analog character coloration mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CharacterMode {
    /// Bit-transparent bypass.
    #[default]
    Clean,
    /// Subtle program- and frequency-dependent vintage console/transformer coloration.
    Subtle,
    /// Richer tube-like saturation and low-mid warmth.
    Warm,
}

impl CharacterMode {
    pub const ALL: [CharacterMode; 3] = [
        CharacterMode::Clean,
        CharacterMode::Subtle,
        CharacterMode::Warm,
    ];

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Clean => "Clean",
            Self::Subtle => "Subtle",
            Self::Warm => "Warm",
        }
    }
}

#[inline(always)]
fn sanitize(x: f32) -> f64 {
    if x.is_finite() {
        (x as f64).clamp(-16.0, 16.0)
    } else {
        0.0
    }
}

/// First-order antiderivative (ADAA1) asymmetric `tanh` waveshaper.
#[derive(Debug, Clone, Copy)]
struct Adaa1AsymTanh {
    prev_x: f64,
    prev_f_antideriv: f64,
}

impl Adaa1AsymTanh {
    fn new() -> Self {
        Self {
            prev_x: 0.0,
            prev_f_antideriv: 0.0,
        }
    }

    fn reset(&mut self) {
        self.prev_x = 0.0;
        self.prev_f_antideriv = 0.0;
    }

    /// Antiderivative of `tanh(g * (x + bias)) - tanh(g * bias)`.
    #[inline(always)]
    fn antideriv(x: f64, g: f64, bias: f64, tanh_gb: f64) -> f64 {
        let u = g * (x + bias);
        let au = u.abs();
        let ln_cosh = au + (-2.0 * au).exp().ln_1p() - std::f64::consts::LN_2;
        ln_cosh / g - x * tanh_gb
    }

    #[inline(always)]
    fn shaper(x: f64, g: f64, bias: f64, tanh_gb: f64) -> f64 {
        (g * (x + bias)).tanh() - tanh_gb
    }

    #[inline(always)]
    fn process(&mut self, x: f64, drive: f64, bias: f64) -> f64 {
        let g = drive.max(0.05);
        let gb = g * bias;
        let tanh_gb = gb.tanh();
        let sech_gb = 1.0 / gb.cosh();
        let norm = 1.0 / (g * sech_gb * sech_gb).max(1e-6);

        let f_cur = Self::antideriv(x, g, bias, tanh_gb);
        let dx = x - self.prev_x;
        let y = if dx.abs() < 1e-6 {
            let mid = 0.5 * (x + self.prev_x);
            Self::shaper(mid, g, bias, tanh_gb)
        } else {
            (f_cur - self.prev_f_antideriv) / dx
        };

        self.prev_x = x;
        self.prev_f_antideriv = f_cur;
        y * norm
    }
}

/// Zero-latency, zero-allocation stereo Character processor.
#[derive(Debug, Clone)]
pub struct CharacterProcessor {
    sample_rate: f32,
    mode: CharacterMode,
    env_l: f64,
    env_r: f64,
    atk_coef: f64,
    rel_coef: f64,
    pre_lp_l: f64,
    pre_lp_r: f64,
    pre_lp_coef: f64,
    silk_lp_l: f64,
    silk_lp_r: f64,
    silk_lp_coef: f64,
    adaa_l: Adaa1AsymTanh,
    adaa_r: Adaa1AsymTanh,
    dc_l: DcBlocker,
    dc_r: DcBlocker,
}

impl CharacterProcessor {
    pub fn new(sample_rate: f32) -> Self {
        let sr = if sample_rate.is_finite() {
            sample_rate.clamp(8_000.0, 768_000.0)
        } else {
            48_000.0
        };
        let mut proc = Self {
            sample_rate: sr,
            mode: CharacterMode::Clean,
            env_l: 0.0,
            env_r: 0.0,
            atk_coef: 0.0,
            rel_coef: 0.0,
            pre_lp_l: 0.0,
            pre_lp_r: 0.0,
            pre_lp_coef: 0.0,
            silk_lp_l: 0.0,
            silk_lp_r: 0.0,
            silk_lp_coef: 0.0,
            adaa_l: Adaa1AsymTanh::new(),
            adaa_r: Adaa1AsymTanh::new(),
            dc_l: DcBlocker::new(sr, 5.0),
            dc_r: DcBlocker::new(sr, 5.0),
        };
        proc.update_coeffs();
        proc
    }

    fn update_coeffs(&mut self) {
        let sr = self.sample_rate as f64;
        self.atk_coef = (-1.0 / (0.005 * sr)).exp();
        self.rel_coef = (-1.0 / (0.080 * sr)).exp();
        self.pre_lp_coef = (-TAU * 320.0 / sr).exp();
        self.silk_lp_coef = (-TAU * 14_000.0 / sr).exp();
        self.dc_l = DcBlocker::new(self.sample_rate, 5.0);
        self.dc_r = DcBlocker::new(self.sample_rate, 5.0);
    }

    #[inline]
    pub fn mode(&self) -> CharacterMode {
        self.mode
    }

    pub fn set_mode(&mut self, mode: CharacterMode) {
        if self.mode != mode {
            self.mode = mode;
            self.reset();
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = if sample_rate.is_finite() {
            sample_rate.clamp(8_000.0, 768_000.0)
        } else {
            48_000.0
        };
        if (sr - self.sample_rate).abs() > 0.5 {
            self.sample_rate = sr;
            self.update_coeffs();
            self.reset();
        }
    }

    pub fn reset(&mut self) {
        self.env_l = 0.0;
        self.env_r = 0.0;
        self.pre_lp_l = 0.0;
        self.pre_lp_r = 0.0;
        self.silk_lp_l = 0.0;
        self.silk_lp_r = 0.0;
        self.adaa_l.reset();
        self.adaa_r.reset();
        self.dc_l.reset();
        self.dc_r.reset();
    }

    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        if self.mode == CharacterMode::Clean {
            return (left, right);
        }

        let xl = sanitize(left);
        let xr = sanitize(right);

        // Program-dependent RMS-like envelope for subtle drive breathing
        let al = xl.abs();
        let ar = xr.abs();
        let cl = if al > self.env_l { self.atk_coef } else { self.rel_coef };
        let cr = if ar > self.env_r { self.atk_coef } else { self.rel_coef };
        self.env_l = cl * self.env_l + (1.0 - cl) * al;
        self.env_r = cr * self.env_r + (1.0 - cr) * ar;

        // Low-mid pre-emphasis (sample-rate independent 1-pole shelf)
        self.pre_lp_l = self.pre_lp_coef * self.pre_lp_l + (1.0 - self.pre_lp_coef) * xl;
        self.pre_lp_r = self.pre_lp_coef * self.pre_lp_r + (1.0 - self.pre_lp_coef) * xr;

        let (base_drive, dyn_drive, bias, pre_amt, wet, use_silk) = match self.mode {
            CharacterMode::Clean => unreachable!(),
            CharacterMode::Subtle => (0.28, 0.22, 0.06, 0.14, 0.65, false),
            CharacterMode::Warm => (0.62, 0.45, 0.14, 0.26, 0.85, true),
        };

        let em_l = xl + pre_amt * self.pre_lp_l;
        let em_r = xr + pre_amt * self.pre_lp_r;
        let drv_l = base_drive + dyn_drive * self.env_l.min(1.5);
        let drv_r = base_drive + dyn_drive * self.env_r.min(1.5);

        let sat_l = self.adaa_l.process(em_l, drv_l, bias) - pre_amt * 0.5 * self.pre_lp_l;
        let sat_r = self.adaa_r.process(em_r, drv_r, bias) - pre_amt * 0.5 * self.pre_lp_r;

        let (shaped_l, shaped_r) = if use_silk {
            self.silk_lp_l = self.silk_lp_coef * self.silk_lp_l + (1.0 - self.silk_lp_coef) * sat_l;
            self.silk_lp_r = self.silk_lp_coef * self.silk_lp_r + (1.0 - self.silk_lp_coef) * sat_r;
            (0.78 * sat_l + 0.22 * self.silk_lp_l, 0.78 * sat_r + 0.22 * self.silk_lp_r)
        } else {
            (sat_l, sat_r)
        };

        let mix_l = xl + wet * (shaped_l - xl);
        let mix_r = xr + wet * (shaped_r - xr);

        let out_l = self.dc_l.process(mix_l as f32);
        let out_r = self.dc_r.process(mix_r as f32);
        (out_l, out_r)
    }

    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        if self.mode == CharacterMode::Clean {
            return;
        }
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            (*l, *r) = self.process_stereo(*l, *r);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dft_harmonic(samples: &[f32], sr: f32, freq: f32) -> f64 {
        let n = samples.len();
        let w = std::f64::consts::TAU * freq as f64 / sr as f64;
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (i, &s) in samples.iter().enumerate() {
            let a = w * i as f64;
            re += s as f64 * a.cos();
            im -= s as f64 * a.sin();
        }
        (re * re + im * im).sqrt() * 2.0 / n as f64
    }

    fn measure_thd(mode: CharacterMode, sr: f32) -> (f64, f64) {
        let mut proc = CharacterProcessor::new(sr);
        proc.set_mode(mode);
        let total = (sr as usize) / 2;
        let mut l = Vec::with_capacity(total);
        let mut r = Vec::with_capacity(total);
        let w = std::f64::consts::TAU * 1_000.0 / sr as f64;
        for i in 0..total {
            let s = (0.5 * (w * i as f64).sin()) as f32;
            l.push(s);
            r.push(s);
        }
        proc.process_block(&mut l, &mut r);
        let tail = &l[total - (sr as usize / 10)..];
        let h1 = dft_harmonic(tail, sr, 1_000.0).max(1e-12);
        let h2 = dft_harmonic(tail, sr, 2_000.0);
        let h3 = dft_harmonic(tail, sr, 3_000.0);
        let thd = (h2 * h2 + h3 * h3).sqrt() / h1;
        (thd, h2 / h1)
    }

    #[test]
    fn clean_is_bit_identical() {
        let mut proc = CharacterProcessor::new(48_000.0);
        assert_eq!(proc.mode(), CharacterMode::Clean);
        let src_l = [0.0_f32, 0.12345, -0.6789, 0.9999];
        let src_r = [-0.5_f32, 0.42, -0.001, 0.333];
        let mut l = src_l;
        let mut r = src_r;
        proc.process_block(&mut l, &mut r);
        for i in 0..src_l.len() {
            assert_eq!(l[i].to_bits(), src_l[i].to_bits());
            assert_eq!(r[i].to_bits(), src_r[i].to_bits());
        }
    }

    #[test]
    fn subtle_and_warm_generate_ordered_harmonics() {
        let (thd_clean, _) = measure_thd(CharacterMode::Clean, 48_000.0);
        let (thd_subtle, h2_subtle) = measure_thd(CharacterMode::Subtle, 48_000.0);
        let (thd_warm, h2_warm) = measure_thd(CharacterMode::Warm, 48_000.0);

        assert!(thd_clean < 1e-5, "Clean THD should be ~0, got {thd_clean}");
        assert!(
            thd_subtle > 0.0004 && thd_subtle < 0.02,
            "Subtle THD out of range: {thd_subtle}"
        );
        assert!(
            thd_warm > thd_subtle * 2.0,
            "Warm THD ({thd_warm}) should be >2x Subtle ({thd_subtle})"
        );
        assert!(h2_subtle > 1e-4 && h2_warm > h2_subtle * 2.0);
    }

    #[test]
    fn dc_offset_is_blocked() {
        let mut proc = CharacterProcessor::new(48_000.0);
        proc.set_mode(CharacterMode::Warm);
        let mut l = vec![0.4_f32; 48_000];
        let mut r = vec![0.4_f32; 48_000];
        proc.process_block(&mut l, &mut r);
        let tail_avg = l[44_000..].iter().map(|&v| v as f64).sum::<f64>() / 4_000.0;
        assert!(tail_avg.abs() < 1e-3, "DC offset not blocked: {tail_avg}");
    }

    #[test]
    fn sample_rate_consistency_44k_48k_96k() {
        let (t44, _) = measure_thd(CharacterMode::Warm, 44_100.0);
        let (t48, _) = measure_thd(CharacterMode::Warm, 48_000.0);
        let (t96, _) = measure_thd(CharacterMode::Warm, 96_000.0);
        assert!((t44 - t48).abs() / t48 < 0.15, "44.1k={t44} vs 48k={t48}");
        assert!((t96 - t48).abs() / t48 < 0.15, "96k={t96} vs 48k={t48}");
    }

    #[test]
    fn handles_extreme_and_non_finite_inputs() {
        let mut proc = CharacterProcessor::new(48_000.0);
        proc.set_mode(CharacterMode::Warm);
        let (ol, or) = proc.process_stereo(f32::NAN, f32::INFINITY);
        assert!(ol.is_finite() && or.is_finite());
        let (ol2, or2) = proc.process_stereo(10.0, -10.0);
        assert!(ol2.is_finite() && or2.is_finite());
    }
}
