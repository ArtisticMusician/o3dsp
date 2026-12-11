//! One-pole shelving tilt filter.
//!
//! Splits the input into a low and a high band with a one-pole low-pass at a pivot
//! frequency, scales each band, then recombines them. A positive tilt raises the high
//! band and lowers the low band; a negative tilt does the opposite.
//!
//! This is the single implementation of the one-pole tilt in the crate. Callers keep
//! their own wrapper types and set their own pivot and band gains; they do not repeat
//! the split-and-recombine math.

use crate::synthesis::math_utils::{db_to_linear_approx, PI};
use crate::synthesis::utils::Processor;

/// Pivot used when a caller does not supply one.
pub const DEFAULT_PIVOT_HZ: f32 = 1000.0;

#[inline(always)]
fn sanitize(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.max(lo).min(hi)
    } else {
        fallback
    }
}

#[inline(always)]
fn flush_denormal(x: f32) -> f32 {
    if x.abs() < 1e-20 {
        0.0
    } else {
        x
    }
}

/// One-pole shelving tilt built from a low/high split at `pivot_hz`.
#[derive(Debug, Clone, Copy)]
pub struct Tilt {
    sample_rate: f32,
    pivot_hz: f32,
    lp_state: f32,
    g: f32,
    low_gain: f32,
    high_gain: f32,
}

impl Tilt {
    /// Flat tilt — unity gain on both bands — at [`DEFAULT_PIVOT_HZ`].
    pub fn new(sample_rate: f32) -> Self {
        let mut tilt = Self {
            sample_rate: sanitize(sample_rate, 48_000.0, 1.0, 768_000.0),
            pivot_hz: DEFAULT_PIVOT_HZ,
            lp_state: 0.0,
            g: 0.0,
            low_gain: 1.0,
            high_gain: 1.0,
        };
        tilt.set_pivot(DEFAULT_PIVOT_HZ);
        tilt
    }

    /// Move the pivot frequency, leaving the band gains alone.
    pub fn set_pivot(&mut self, pivot_hz: f32) {
        let upper = (self.sample_rate * 0.45).max(200.0);
        let freq = sanitize(pivot_hz, DEFAULT_PIVOT_HZ, 100.0, upper);
        self.pivot_hz = freq;
        let omega = (2.0 * PI * freq / self.sample_rate).min(2.5);
        self.g = omega / (1.0 + omega);
    }

    /// Set both band gains directly from an existing linear pair.
    pub fn set_gains(&mut self, low_gain: f32, high_gain: f32) {
        self.low_gain = sanitize(low_gain, 1.0, 0.0, 16.0);
        self.high_gain = sanitize(high_gain, 1.0, 0.0, 16.0);
    }

    /// Set the pivot and a symmetric dB tilt: low at `-db/2`, high at `+db/2`.
    pub fn set_tilt_db(&mut self, pivot_hz: f32, tilt_db: f32) {
        let db = sanitize(tilt_db, 0.0, -12.0, 12.0);
        self.set_pivot(pivot_hz);
        self.high_gain = db_to_linear_approx(db * 0.5);
        self.low_gain = db_to_linear_approx(-db * 0.5);
    }

    /// Set the pivot and both band gains in one call.
    pub fn set_tilt_gains(&mut self, pivot_hz: f32, low_gain: f32, high_gain: f32) {
        self.set_pivot(pivot_hz);
        self.set_gains(low_gain, high_gain);
    }

    /// Clear the filter state.
    pub fn reset(&mut self) {
        self.lp_state = 0.0;
    }

    /// Current pivot frequency in Hz.
    pub fn pivot_hz(&self) -> f32 {
        self.pivot_hz
    }

    /// Returns normalized 1st-order biquad coefficients `(b0, b1, b2, a1, a2)` matching
    /// [`process`](Self::process) (`a0 = 1`).
    #[inline]
    pub fn biquad_coefficients(&self) -> (f32, f32, f32, f32, f32) {
        let one_minus_g = 1.0 - self.g;
        let b0 = self.low_gain * self.g + self.high_gain * one_minus_g;
        let b1 = -self.high_gain * one_minus_g;
        let a1 = -one_minus_g;
        (b0, b1, 0.0, a1, 0.0)
    }

    /// Process one sample: one-pole split at the pivot, scale, recombine.
    #[inline(always)]
    pub fn process(&mut self, x: f32) -> f32 {
        self.lp_state = flush_denormal(self.lp_state + self.g * (x - self.lp_state));
        let low = self.lp_state;
        let high = x - low;
        low * self.low_gain + high * self.high_gain
    }
}

impl Processor for Tilt {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.process(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The one-pole spec, written out independently so the test is not reading the
    /// implementation's own coefficient back.
    fn spec_pole(pivot_hz: f32, sample_rate: f32) -> f32 {
        let omega = (2.0 * std::f32::consts::PI * pivot_hz / sample_rate).min(2.5);
        omega / (1.0 + omega)
    }

    /// DC: the one-pole settles to the input, the high band goes to zero, so the output
    /// is exactly the low gain.
    #[test]
    fn dc_input_settles_to_low_gain() {
        let mut tilt = Tilt::new(48_000.0);
        tilt.set_tilt_db(1_000.0, 12.0);

        let low_gain = db_to_linear_approx(-6.0);
        let mut y = 0.0;
        for _ in 0..48_000 {
            y = tilt.process(1.0);
        }

        assert!(
            (y - low_gain).abs() < 1e-4,
            "DC output {y} should equal the low gain {low_gain}"
        );
    }

    /// Nyquist: the low-pass gain is `g / (2 - g)`, so the response is exactly
    /// `low_lp * low_gain + (1 - low_lp) * high_gain`. Both real, no phase to argue about.
    #[test]
    fn nyquist_alternation_matches_the_analytic_response() {
        let sr = 48_000.0;
        let mut tilt = Tilt::new(sr);
        tilt.set_tilt_db(1_000.0, 12.0);

        let g = spec_pole(1_000.0, sr);
        let lp_gain = g / (2.0 - g);
        let expected = lp_gain * db_to_linear_approx(-6.0)
            + (1.0 - lp_gain) * db_to_linear_approx(6.0);

        // Alternate +1 / -1 and take the settled peak.
        let mut peak = 0.0_f32;
        for n in 0..10_000 {
            let x = if n % 2 == 0 { 1.0 } else { -1.0 };
            let y = tilt.process(x);
            if n > 5_000 {
                peak = peak.max(y.abs());
            }
        }

        assert!(
            (peak - expected).abs() < 1e-3,
            "nyquist peak {peak} should be {expected}"
        );
    }

    /// The pivot is a frequency, so the same pivot gives a smaller pole at a higher rate.
    #[test]
    fn pivot_is_sample_rate_aware() {
        let mut a = Tilt::new(48_000.0);
        a.set_pivot(1_000.0);
        let mut b = Tilt::new(96_000.0);
        b.set_pivot(1_000.0);

        assert!(a.g > b.g, "48k pole {} should exceed 96k pole {}", a.g, b.g);
        assert_eq!(a.pivot_hz(), 1_000.0);
        assert_eq!(b.pivot_hz(), 1_000.0);
        assert!((a.g - spec_pole(1_000.0, 48_000.0)).abs() < 1e-6);
        assert!((b.g - spec_pole(1_000.0, 96_000.0)).abs() < 1e-6);
    }

    /// Zero tilt is identity: low and high both at unity recombine to the input.
    #[test]
    fn flat_tilt_passes_the_signal_through() {
        let mut tilt = Tilt::new(48_000.0);
        tilt.set_tilt_db(1_000.0, 0.0);

        for n in 0..256 {
            let x = (n as f32 * 0.37).sin();
            let y = tilt.process(x);
            assert!((x - y).abs() < 1e-6, "flat tilt changed the signal at {n}");
        }
    }

    /// The linear-gain path is what the cellular automata modulator uses.
    #[test]
    fn linear_gains_are_used_directly() {
        let mut tilt = Tilt::new(48_000.0);
        tilt.set_tilt_gains(1_000.0, 0.5, 2.0);

        let mut y = 0.0;
        for _ in 0..48_000 {
            y = tilt.process(1.0);
        }
        assert!((y - 0.5).abs() < 1e-4, "DC output {y} should be the low gain 0.5");
    }
}
