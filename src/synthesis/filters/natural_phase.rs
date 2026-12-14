//! Natural Phase EQ processing mode.
//!
//! Matches both the magnitude and phase response of theoretical analog filters
//! across the entire audio band (including near Nyquist and at low frequencies
//! with high Q) by running a `f64`-precision [`FilterChain`] at an adaptive
//! oversampled rate (4x for base rates `<= 50 kHz`, 2x for `<= 100 kHz`, 1x
//! above `100 kHz`) inside a zero-allocation, Kaiser-windowed polyphase
//! halfband FIR resampler with exact integer group delay.

use std::f64::consts::PI;

use crate::synthesis::filters::{FilterBand, FilterChain};

/// Global EQ processing mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProcessingMode {
    /// Minimum-phase IIR filtering at the host sample rate (0 samples latency).
    #[default]
    ZeroLatency,
    /// Oversampled `f64` IIR filtering with Kaiser polyphase halfband resampling
    /// to match theoretical analog magnitude and phase response.
    NaturalPhase,
    /// Symmetric FIR linear-phase filtering with zero phase distortion.
    LinearPhase,
}

impl ProcessingMode {
    /// All three processing modes in UI order.
    pub const ALL: [ProcessingMode; 3] = [
        ProcessingMode::ZeroLatency,
        ProcessingMode::NaturalPhase,
        ProcessingMode::LinearPhase,
    ];

    /// Human-readable label for UI and diagnostics.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ZeroLatency => "Zero Latency",
            Self::NaturalPhase => "Natural Phase",
            Self::LinearPhase => "Linear Phase",
        }
    }
}

/// Evaluates the modified Bessel function of the first kind `I0(x)` via power series.
fn bessel_i0(x: f64) -> f64 {
    let half_x = 0.5 * x;
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    for k in 1..=25 {
        let ratio = half_x / k as f64;
        term *= ratio * ratio;
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

/// Computes `M` positive odd-indexed halfband FIR coefficients (`k = 1, 3, ..., 2M - 1`)
/// using a Kaiser window (`beta = 9.0`), normalized so their sum is exactly `0.5`.
fn compute_kaiser_halfband_coeffs<const M: usize>(beta: f64) -> [f64; M] {
    let mut coeffs = [0.0_f64; M];
    let mut sum = 0.0_f64;
    let half_len = (2 * M) as f64;
    let denom_i0 = bessel_i0(beta);

    for (i, c) in coeffs.iter_mut().enumerate() {
        let k = (2 * i + 1) as f64;
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        let ideal = sign / (PI * k);
        let r = (k / half_len).clamp(0.0, 1.0);
        let arg = beta * (1.0 - r * r).max(0.0).sqrt();
        let win = bessel_i0(arg) / denom_i0;
        let val = ideal * win;
        *c = val;
        sum += val;
    }

    let scale = 0.5 / sum;
    for c in &mut coeffs {
        *c *= scale;
    }
    coeffs
}

#[inline(always)]
fn sanitize_f64(x: f32) -> f64 {
    if x.is_finite() { x as f64 } else { 0.0 }
}

/// Zero-allocation `f64` polyphase halfband upsample/downsample stage.
///
/// `M` = number of positive odd taps, `H = 2 * M`, `O = M + 1`.
/// Group delay of a matched upsample + downsample pair is `2 * M - 1` base samples.
#[derive(Debug, Clone, Copy)]
struct HalfbandStage64<const M: usize, const H: usize, const O: usize> {
    coeffs: [f64; M],
    up_hist: [f64; H],
    down_even: [f64; H],
    down_odd: [f64; O],
}

impl<const M: usize, const H: usize, const O: usize> HalfbandStage64<M, H, O> {
    fn new(beta: f64) -> Self {
        debug_assert_eq!(H, 2 * M);
        debug_assert_eq!(O, M + 1);
        Self {
            coeffs: compute_kaiser_halfband_coeffs::<M>(beta),
            up_hist: [0.0; H],
            down_even: [0.0; H],
            down_odd: [0.0; O],
        }
    }

    fn reset(&mut self) {
        self.up_hist = [0.0; H];
        self.down_even = [0.0; H];
        self.down_odd = [0.0; O];
    }

    /// Upsamples one sample into `(even, odd)` at 2x rate.
    /// `even` is at `n - (M - 0.5)` and `odd` is at `n - (M - 1)`.
    #[inline(always)]
    fn upsample(&mut self, x: f64) -> (f64, f64) {
        for i in (1..H).rev() {
            self.up_hist[i] = self.up_hist[i - 1];
        }
        self.up_hist[0] = x;

        let mut even = 0.0_f64;
        for i in 0..M {
            even += self.coeffs[i] * (self.up_hist[M - 1 - i] + self.up_hist[M + i]);
        }
        let odd = self.up_hist[M - 1];
        (even, odd)
    }

    /// Downsamples an `(even, odd)` 2x pair back to 1x, where `even` precedes `odd` by 0.5 base sample.
    #[inline(always)]
    fn downsample(&mut self, even: f64, odd: f64) -> f64 {
        for i in (1..H).rev() {
            self.down_even[i] = self.down_even[i - 1];
        }
        self.down_even[0] = even;

        for i in (1..O).rev() {
            self.down_odd[i] = self.down_odd[i - 1];
        }
        self.down_odd[0] = odd;

        let mut acc = 0.0_f64;
        for i in 0..M {
            acc += self.coeffs[i] * (self.down_even[M - 1 - i] + self.down_even[M + i]);
        }
        0.5 * self.down_odd[M] + 0.5 * acc
    }
}

/// Determines the adaptive oversampling factor for Natural Phase mode.
#[inline]
pub fn oversampling_factor_for_rate(sample_rate: f32) -> usize {
    if !sample_rate.is_finite() || sample_rate <= 50_000.0 {
        4
    } else if sample_rate <= 100_000.0 {
        2
    } else {
        1
    }
}

/// Oversampled analog-matched EQ processor for Natural Phase mode.
///
/// Wraps a [`FilterChain`] running at `base_sample_rate * oversampling_factor`
/// inside a zero-allocation `f64` Kaiser-windowed polyphase halfband resampler.
#[derive(Debug, Clone)]
pub struct NaturalPhaseFilterChain {
    base_sample_rate: f32,
    oversampling_factor: usize,
    chain: FilterChain,
    stage1_l: HalfbandStage64<36, 72, 37>,
    stage1_r: HalfbandStage64<36, 72, 37>,
    stage2_l: HalfbandStage64<8, 16, 9>,
    stage2_r: HalfbandStage64<8, 16, 9>,
    align_2x_l: f64,
    align_2x_r: f64,
    sc_stage1_l: HalfbandStage64<36, 72, 37>,
    sc_stage1_r: HalfbandStage64<36, 72, 37>,
    sc_stage2_l: HalfbandStage64<8, 16, 9>,
    sc_stage2_r: HalfbandStage64<8, 16, 9>,
}

impl NaturalPhaseFilterChain {
    /// Allocates a `NaturalPhaseFilterChain` with `band_count` bands at `sample_rate` Hz.
    pub fn new(sample_rate: f32, band_count: usize) -> Self {
        let base_sr = if sample_rate.is_finite() {
            sample_rate.clamp(8_000.0, 768_000.0)
        } else {
            48_000.0
        };
        let factor = oversampling_factor_for_rate(base_sr);
        let chain = FilterChain::new(base_sr * factor as f32, band_count);
        Self {
            base_sample_rate: base_sr,
            oversampling_factor: factor,
            chain,
            stage1_l: HalfbandStage64::new(9.0),
            stage1_r: HalfbandStage64::new(9.0),
            stage2_l: HalfbandStage64::new(9.0),
            stage2_r: HalfbandStage64::new(9.0),
            align_2x_l: 0.0,
            align_2x_r: 0.0,
            sc_stage1_l: HalfbandStage64::new(9.0),
            sc_stage1_r: HalfbandStage64::new(9.0),
            sc_stage2_l: HalfbandStage64::new(9.0),
            sc_stage2_r: HalfbandStage64::new(9.0),
        }
    }

    #[inline]
    pub fn base_sample_rate(&self) -> f32 {
        self.base_sample_rate
    }

    #[inline]
    pub fn internal_sample_rate(&self) -> f32 {
        self.base_sample_rate * self.oversampling_factor as f32
    }

    #[inline]
    pub fn oversampling_factor(&self) -> usize {
        self.oversampling_factor
    }

    /// Exact integer group delay of the oversampler in base-rate samples:
    /// `79` at `4x`, `71` at `2x`, `0` at `1x`.
    #[inline]
    pub fn oversampler_latency_samples(&self) -> usize {
        match self.oversampling_factor {
            4 => 79,
            2 => 71,
            _ => 0,
        }
    }

    /// Total processing latency in base-rate samples.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        let chain_lat_os = self.chain.latency_samples();
        let chain_lat_base = if self.oversampling_factor > 1 {
            (chain_lat_os + self.oversampling_factor / 2) / self.oversampling_factor
        } else {
            chain_lat_os
        };
        self.oversampler_latency_samples() + chain_lat_base
    }

    #[inline]
    pub fn chain(&self) -> &FilterChain {
        &self.chain
    }

    #[inline]
    pub fn chain_mut(&mut self) -> &mut FilterChain {
        &mut self.chain
    }

    #[inline]
    pub fn band(&self, index: usize) -> Option<&FilterBand> {
        self.chain.band(index)
    }

    #[inline]
    pub fn band_mut(&mut self, index: usize) -> Option<&mut FilterBand> {
        self.chain.band_mut(index)
    }

    #[inline]
    pub fn bands(&self) -> &[FilterBand] {
        self.chain.bands()
    }

    #[inline]
    pub fn bands_mut(&mut self) -> &mut [FilterBand] {
        self.chain.bands_mut()
    }

    /// Rebuilds the internal oversampled chain for a new host sample rate.
    pub fn rebuild_for_sample_rate(&mut self, sample_rate: f32) {
        let base_sr = if sample_rate.is_finite() {
            sample_rate.clamp(8_000.0, 768_000.0)
        } else {
            48_000.0
        };
        let factor = oversampling_factor_for_rate(base_sr);
        self.base_sample_rate = base_sr;
        self.oversampling_factor = factor;
        let _ = self.chain.rebuild_for_sample_rate(base_sr * factor as f32);
        self.reset();
    }

    /// Clears all resampler delay lines and filter states.
    pub fn reset(&mut self) {
        self.chain.reset();
        self.stage1_l.reset();
        self.stage1_r.reset();
        self.stage2_l.reset();
        self.stage2_r.reset();
        self.align_2x_l = 0.0;
        self.align_2x_r = 0.0;
        self.sc_stage1_l.reset();
        self.sc_stage1_r.reset();
        self.sc_stage2_l.reset();
        self.sc_stage2_r.reset();
    }

    /// Evaluates the analytic complex response at `freq_hz` on the oversampled grid.
    #[inline]
    pub fn response_at(&self, freq_hz: f64) -> (f64, f64) {
        self.chain.response_at(freq_hz)
    }

    /// Evaluates the analytic magnitude in dB at `freq_hz`.
    #[inline]
    pub fn magnitude_db_at(&self, freq_hz: f64) -> f64 {
        self.chain.magnitude_db_at(freq_hz)
    }

    /// Evaluates analytic magnitude in dB across `freqs_hz` into `out_db` (zero-alloc).
    pub fn evaluate_magnitude_db(&self, freqs_hz: &[f64], out_db: &mut [f64]) {
        self.chain.evaluate_magnitude_db(freqs_hz, out_db);
    }

    #[inline]
    pub fn has_solo(&self) -> bool {
        self.chain.has_solo()
    }

    #[inline]
    pub fn has_audition(&self) -> bool {
        self.chain.has_audition()
    }

    pub fn set_gain_q_interaction(&mut self, enabled: bool) {
        self.chain.set_gain_q_interaction(enabled);
    }

    /// Processes one stereo sample pair (zero-alloc).
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let l = sanitize_f64(left);
        let r = sanitize_f64(right);
        match self.oversampling_factor {
            1 => self.chain.process_stereo(l as f32, r as f32),
            2 => {
                let (e_l, o_l) = self.stage1_l.upsample(l);
                let (e_r, o_r) = self.stage1_r.upsample(r);
                let (pe_l, pe_r) = self.chain.process_stereo(e_l as f32, e_r as f32);
                let (po_l, po_r) = self.chain.process_stereo(o_l as f32, o_r as f32);
                let out_l = self.stage1_l.downsample(pe_l as f64, po_l as f64);
                let out_r = self.stage1_r.downsample(pe_r as f64, po_r as f64);
                (out_l as f32, out_r as f32)
            }
            _ => {
                let (e2_l, o2_l) = self.stage1_l.upsample(l);
                let (e2_r, o2_r) = self.stage1_r.upsample(r);

                let (e4_0_l, o4_0_l) = self.stage2_l.upsample(e2_l);
                let (e4_1_l, o4_1_l) = self.stage2_l.upsample(o2_l);
                let (e4_0_r, o4_0_r) = self.stage2_r.upsample(e2_r);
                let (e4_1_r, o4_1_r) = self.stage2_r.upsample(o2_r);

                let (p0_l, p0_r) = self.chain.process_stereo(e4_0_l as f32, e4_0_r as f32);
                let (p1_l, p1_r) = self.chain.process_stereo(o4_0_l as f32, o4_0_r as f32);
                let (p2_l, p2_r) = self.chain.process_stereo(e4_1_l as f32, e4_1_r as f32);
                let (p3_l, p3_r) = self.chain.process_stereo(o4_1_l as f32, o4_1_r as f32);

                let pe2_l = self.stage2_l.downsample(p0_l as f64, p1_l as f64);
                let po2_l = self.stage2_l.downsample(p2_l as f64, p3_l as f64);
                let pe2_r = self.stage2_r.downsample(p0_r as f64, p1_r as f64);
                let po2_r = self.stage2_r.downsample(p2_r as f64, p3_r as f64);

                let d_e2_l = self.align_2x_l;
                self.align_2x_l = po2_l;
                let d_e2_r = self.align_2x_r;
                self.align_2x_r = po2_r;

                let out_l = self.stage1_l.downsample(d_e2_l, pe2_l);
                let out_r = self.stage1_r.downsample(d_e2_r, pe2_r);
                (out_l as f32, out_r as f32)
            }
        }
    }

    /// Processes one stereo sample pair with an explicit external sidechain key (zero-alloc).
    #[inline]
    pub fn process_stereo_with_sidechain(
        &mut self,
        left: f32,
        right: f32,
        sc_left: f32,
        sc_right: f32,
    ) -> (f32, f32) {
        let l = sanitize_f64(left);
        let r = sanitize_f64(right);
        let sl = sanitize_f64(sc_left);
        let sr = sanitize_f64(sc_right);
        match self.oversampling_factor {
            1 => self
                .chain
                .process_stereo_with_sidechain(l as f32, r as f32, sl as f32, sr as f32),
            2 => {
                let (e_l, o_l) = self.stage1_l.upsample(l);
                let (e_r, o_r) = self.stage1_r.upsample(r);
                let (se_l, so_l) = self.sc_stage1_l.upsample(sl);
                let (se_r, so_r) = self.sc_stage1_r.upsample(sr);

                let (pe_l, pe_r) = self.chain.process_stereo_with_sidechain(
                    e_l as f32,
                    e_r as f32,
                    se_l as f32,
                    se_r as f32,
                );
                let (po_l, po_r) = self.chain.process_stereo_with_sidechain(
                    o_l as f32,
                    o_r as f32,
                    so_l as f32,
                    so_r as f32,
                );

                let out_l = self.stage1_l.downsample(pe_l as f64, po_l as f64);
                let out_r = self.stage1_r.downsample(pe_r as f64, po_r as f64);
                (out_l as f32, out_r as f32)
            }
            _ => {
                let (e2_l, o2_l) = self.stage1_l.upsample(l);
                let (e2_r, o2_r) = self.stage1_r.upsample(r);
                let (se2_l, so2_l) = self.sc_stage1_l.upsample(sl);
                let (se2_r, so2_r) = self.sc_stage1_r.upsample(sr);

                let (e4_0_l, o4_0_l) = self.stage2_l.upsample(e2_l);
                let (e4_1_l, o4_1_l) = self.stage2_l.upsample(o2_l);
                let (e4_0_r, o4_0_r) = self.stage2_r.upsample(e2_r);
                let (e4_1_r, o4_1_r) = self.stage2_r.upsample(o2_r);

                let (se4_0_l, so4_0_l) = self.sc_stage2_l.upsample(se2_l);
                let (se4_1_l, so4_1_l) = self.sc_stage2_l.upsample(so2_l);
                let (se4_0_r, so4_0_r) = self.sc_stage2_r.upsample(se2_r);
                let (se4_1_r, so4_1_r) = self.sc_stage2_r.upsample(so2_r);

                let (p0_l, p0_r) = self.chain.process_stereo_with_sidechain(
                    e4_0_l as f32,
                    e4_0_r as f32,
                    se4_0_l as f32,
                    se4_0_r as f32,
                );
                let (p1_l, p1_r) = self.chain.process_stereo_with_sidechain(
                    o4_0_l as f32,
                    o4_0_r as f32,
                    so4_0_l as f32,
                    so4_0_r as f32,
                );
                let (p2_l, p2_r) = self.chain.process_stereo_with_sidechain(
                    e4_1_l as f32,
                    e4_1_r as f32,
                    se4_1_l as f32,
                    se4_1_r as f32,
                );
                let (p3_l, p3_r) = self.chain.process_stereo_with_sidechain(
                    o4_1_l as f32,
                    o4_1_r as f32,
                    so4_1_l as f32,
                    so4_1_r as f32,
                );

                let pe2_l = self.stage2_l.downsample(p0_l as f64, p1_l as f64);
                let po2_l = self.stage2_l.downsample(p2_l as f64, p3_l as f64);
                let pe2_r = self.stage2_r.downsample(p0_r as f64, p1_r as f64);
                let po2_r = self.stage2_r.downsample(p2_r as f64, p3_r as f64);

                let d_e2_l = self.align_2x_l;
                self.align_2x_l = po2_l;
                let d_e2_r = self.align_2x_r;
                self.align_2x_r = po2_r;

                let out_l = self.stage1_l.downsample(d_e2_l, pe2_l);
                let out_r = self.stage1_r.downsample(d_e2_r, pe2_r);
                (out_l as f32, out_r as f32)
            }
        }
    }

    /// Processes a stereo block in place (zero-alloc).
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            (*l, *r) = self.process_stereo(*l, *r);
        }
    }

    /// Processes a stereo block with an external sidechain key in place (zero-alloc).
    pub fn process_block_with_sidechain(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        sc_left: &[f32],
        sc_right: &[f32],
    ) {
        for (((l, r), &sl), &sr) in left
            .iter_mut()
            .zip(right.iter_mut())
            .zip(sc_left.iter())
            .zip(sc_right.iter())
        {
            (*l, *r) = self.process_stereo_with_sidechain(*l, *r, sl, sr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthesis::filters::dynamic_eq::DynamicEqMode;
    use crate::synthesis::filters::{BandDynamics, ChannelPlacement, FilterShape, TriggerSource};
    use std::f64::consts::TAU;

    /// Closed-form continuous-time analog peaking EQ H_a(j * w) with RBJ parameters:
    /// H(s) = (s^2 + s*(w0*A/Q) + w0^2) / (s^2 + s*(w0/(A*Q)) + w0^2).
    fn analog_peaking_response(f_hz: f64, f0_hz: f64, q: f64, gain_db: f64) -> (f64, f64) {
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w = TAU * f_hz;
        let w0 = TAU * f0_hz;
        let d = w0 * w0 - w * w;
        let num_re = d;
        let num_im = w * (w0 * a / q);
        let den_re = d;
        let den_im = w * (w0 / (a * q));
        let den_mag_sq = (den_re * den_re + den_im * den_im).max(1e-30);
        let re = (num_re * den_re + num_im * den_im) / den_mag_sq;
        let im = (num_im * den_re - num_re * den_im) / den_mag_sq;
        ((re * re + im * im).sqrt(), im.atan2(re))
    }

    fn wrap_phase(mut p: f64) -> f64 {
        while p > PI {
            p -= TAU;
        }
        while p < -PI {
            p += TAU;
        }
        p
    }

    fn measure_steady_response_with_settle(
        np: &mut NaturalPhaseFilterChain,
        freq_hz: f64,
        sr: f64,
        settle: usize,
        window: usize,
    ) -> (f64, f64) {
        np.reset();
        let w = TAU * freq_hz / sr;
        let lat = np.latency_samples();

        let mut idx = 0usize;
        for _ in 0..settle {
            let x = (w * idx as f64).sin() as f32;
            let _ = np.process_stereo(x, x);
            idx += 1;
        }

        // Use an integer number of cycles so low-frequency DFT has zero spectral leakage.
        let cycles = ((window as f64 * freq_hz / sr).round()).max(1.0);
        let win_len = ((cycles * sr / freq_hz).round() as usize).max(16);

        let mut sum_sin = 0.0_f64;
        let mut sum_cos = 0.0_f64;
        for _ in 0..win_len {
            let x = (w * idx as f64).sin() as f32;
            let (y, _) = np.process_stereo(x, x);
            // Reference phase aligned to input delayed by exact integer `lat` samples
            let angle = w * (idx as f64 - lat as f64);
            sum_sin += (y as f64) * angle.sin();
            sum_cos += (y as f64) * angle.cos();
            idx += 1;
        }
        let re = 2.0 * sum_sin / win_len as f64;
        let im = 2.0 * sum_cos / win_len as f64;
        let mag = (re * re + im * im).sqrt();
        let phase = im.atan2(re);
        (mag, phase)
    }

    fn measure_steady_response(
        np: &mut NaturalPhaseFilterChain,
        freq_hz: f64,
        sr: f64,
    ) -> (f64, f64) {
        measure_steady_response_with_settle(np, freq_hz, sr, 4096, 4096)
    }

    #[test]
    fn exact_integer_impulse_latency_all_rates() {
        for &(sr, expected_lat) in &[
            (44_100.0_f32, 79usize),
            (48_000.0_f32, 79usize),
            (96_000.0_f32, 71usize),
            (192_000.0_f32, 0usize),
        ] {
            let mut np = NaturalPhaseFilterChain::new(sr, 2);
            for b in np.bands_mut() {
                b.set_enabled(false);
                b.snap_ramp();
            }
            assert_eq!(np.latency_samples(), expected_lat);

            let mut out = Vec::with_capacity(256);
            for i in 0..256 {
                let x = if i == 0 { 1.0 } else { 0.0 };
                let (l, _) = np.process_stereo(x, x);
                out.push(l);
            }
            let (peak_idx, &peak_val) = out
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap();
            assert_eq!(peak_idx, expected_lat, "sr={sr}: peak_idx {peak_idx} != {expected_lat}");
            assert!(
                peak_val > 0.97 && peak_val <= 1.001,
                "sr={sr}: unexpected impulse peak {peak_val}"
            );

            // Passband flatness check 20 Hz..20 kHz
            for &f in &[20.0, 1_000.0, 10_000.0, 20_000.0] {
                let (mag, _) = measure_steady_response(&mut np, f, sr as f64);
                let db = 20.0 * mag.max(1e-12).log10();
                assert!(db.abs() < 0.05, "sr={sr} f={f}: passband error {db:.4} dB");
            }
        }
    }

    #[test]
    fn bell_15khz_24db_matches_theoretical_analog_magnitude_and_phase_at_44k1() {
        let sr = 44_100.0_f32;
        let f0 = 15_000.0_f32;
        let gain_db = 24.0_f32;
        let q = 1.0_f32;

        let mut np = NaturalPhaseFilterChain::new(sr, 1);
        np.band_mut(0).unwrap().configure(FilterShape::Bell, f0, gain_db, q);
        np.band_mut(0).unwrap().snap_ramp();

        let mut blt_1x = FilterChain::new(sr, 1);
        blt_1x.band_mut(0).unwrap().configure(FilterShape::Bell, f0, gain_db, q);
        blt_1x.band_mut(0).unwrap().snap_ramp();

        for &f in &[3_000.0, 8_000.0, 12_000.0, 15_000.0, 18_000.0, 20_000.0] {
            let (a_mag, a_phs) = analog_peaking_response(f, f0 as f64, q as f64, gain_db as f64);
            let a_db = 20.0 * a_mag.log10();

            let (np_mag, np_phs) = measure_steady_response(&mut np, f, sr as f64);
            let np_db = 20.0 * np_mag.max(1e-12).log10();

            let db_err = (np_db - a_db).abs();
            let phs_err = wrap_phase(np_phs - a_phs).abs();
            assert!(
                db_err < 0.6,
                "f={f}: NaturalPhase mag {np_db:.3} dB vs analog {a_db:.3} dB (err {db_err:.3} dB)"
            );
            assert!(
                phs_err < 0.05,
                "f={f}: NaturalPhase phase {np_phs:.4} rad vs analog {a_phs:.4} rad (err {phs_err:.4} rad)"
            );
        }

        // At 20 kHz, Natural Phase must beat 1x BLT by > 8 dB
        let (a_mag_20k, _) = analog_peaking_response(20_000.0, f0 as f64, q as f64, gain_db as f64);
        let a_db_20k = 20.0 * a_mag_20k.log10();
        let blt_db_20k = blt_1x.magnitude_db_at(20_000.0);
        let (np_mag_20k, _) = measure_steady_response(&mut np, 20_000.0, sr as f64);
        let np_db_20k = 20.0 * np_mag_20k.max(1e-12).log10();
        assert!(
            (blt_db_20k - a_db_20k).abs() - (np_db_20k - a_db_20k).abs() > 8.0,
            "expected > 8 dB improvement over 1x BLT at 20 kHz: blt={blt_db_20k:.2}, np={np_db_20k:.2}, analog={a_db_20k:.2}"
        );
    }

    #[test]
    fn low_freq_high_q_accuracy_and_stability() {
        for &sr in &[44_100.0_f32, 48_000.0_f32] {
            let mut np = NaturalPhaseFilterChain::new(sr, 1);
            np.band_mut(0).unwrap().configure(FilterShape::Bell, 25.0, 12.0, 20.0);
            np.band_mut(0).unwrap().snap_ramp();

            let (mag, _) = measure_steady_response_with_settle(&mut np, 25.0, sr as f64, 96_000, 8_192);
            let db = 20.0 * mag.max(1e-12).log10();
            assert!((db - 12.0).abs() < 0.25, "sr={sr}: 25 Hz Q=20 peak {db:.3} dB");

            let mut np_cut = NaturalPhaseFilterChain::new(sr, 1);
            let b = np_cut.band_mut(0).unwrap();
            b.set_shape(FilterShape::LowCut);
            b.set_frequency_hz(30.0);
            b.set_q(8.0);
            let _ = b.set_slope_db_per_oct(24.0);
            b.snap_ramp();
            for i in 0..4096 {
                let x = (TAU * 30.0 * i as f64 / sr as f64).sin() as f32;
                let (l, r) = np_cut.process_stereo(x, x);
                assert!(l.is_finite() && r.is_finite());
            }
        }
    }

    #[test]
    fn no_audio_band_pre_ringing() {
        let sr = 48_000.0_f32;
        let mut np = NaturalPhaseFilterChain::new(sr, 1);
        let b = np.band_mut(0).unwrap();
        b.set_shape(FilterShape::LowCut);
        b.set_frequency_hz(500.0);
        let _ = b.set_slope_db_per_oct(24.0);
        b.snap_ramp();

        let lat = np.latency_samples();
        // Feed a smooth Hann-ramped 1 kHz tone starting at sample 100 (zero before 100).
        // Output must remain virtually silent before `100 + lat - 2` (no audio-band pre-ringing).
        let mut pre_energy = 0.0_f64;
        for i in 0..256 {
            let x = if i >= 100 {
                let k = (i - 100) as f64;
                let ramp = if k < 32.0 {
                    0.5 * (1.0 - (PI * k / 32.0).cos())
                } else {
                    1.0
                };
                (ramp * (TAU * 1_000.0 * k / sr as f64).sin()) as f32
            } else {
                0.0
            };
            let (l, _) = np.process_stereo(x, x);
            if i + 2 < 100 + lat {
                pre_energy += (l as f64) * (l as f64);
            }
        }
        assert!(
            pre_energy < 1e-6,
            "unexpected audio-band pre-ringing before onset+latency: {pre_energy}"
        );
    }

    #[test]
    fn stereo_mid_side_and_sidechain_dynamics() {
        let sr = 48_000.0_f32;
        let mut np = NaturalPhaseFilterChain::new(sr, 2);
        {
            let b0 = np.band_mut(0).unwrap();
            b0.configure(FilterShape::Bell, 1_000.0, 0.0, 1.0);
            b0.set_placement(ChannelPlacement::Mid);
            b0.snap_ramp();

            let b1 = np.band_mut(1).unwrap();
            b1.configure(FilterShape::Bell, 1_000.0, 0.0, 1.0);
            b1.set_placement(ChannelPlacement::Stereo);
            let _ = b1.set_dynamics(BandDynamics {
                enabled: true,
                mode: DynamicEqMode::Compress,
                threshold_db: -24.0,
                ratio: 8.0,
                range_db: 12.0,
                knee_db: 0.0,
                attack_ms: 1.0,
                release_ms: 50.0,
                trigger_source: TriggerSource::Sidechain,
                ..BandDynamics::default()
            });
            b1.snap_ramp();
        }

        let w = TAU * 1_000.0 / sr as f64;
        let mut max_out = 0.0_f32;
        for i in 0..8192 {
            let m = 0.02 * (w * i as f64).sin() as f32;
            let sc = 0.5 * (w * i as f64).sin() as f32;
            let (l, r) = np.process_stereo_with_sidechain(m, m, sc, sc);
            assert!(l.is_finite() && r.is_finite());
            if i > 6000 {
                max_out = max_out.max(l.abs());
            }
        }
        assert!(
            max_out < 0.01,
            "expected strong sidechain compression in Natural Phase, max_out={max_out}"
        );
    }

    #[test]
    fn free_trigger_range_and_audition_in_natural_phase_and_filter_chain() {
        use crate::synthesis::filters::TriggerRange;

        let sr = 48_000.0_f32;
        let setup_band = |band: &mut FilterBand| {
            band.configure(FilterShape::Bell, 250.0, 0.0, 1.2);
            let _ = band.set_dynamics(BandDynamics {
                enabled: true,
                mode: DynamicEqMode::Compress,
                threshold_db: -24.0,
                ratio: 8.0,
                range_db: 12.0,
                knee_db: 0.0,
                attack_ms: 1.0,
                release_ms: 40.0,
                trigger_range: TriggerRange::Custom {
                    low_hz: 2_000.0,
                    high_hz: 6_000.0,
                },
                ..BandDynamics::default()
            });
            band.snap_ramp();
        };

        // 1. FilterChain custom trigger range + audition
        let mut fc = FilterChain::new(sr, 2);
        setup_band(fc.band_mut(0).unwrap());

        let mut fc_low_key_max = 0.0_f32;
        for i in 0..4096 {
            let s = 0.5 * (TAU * 250.0 * i as f64 / sr as f64).sin() as f32;
            let _ = fc.process_stereo(s, s);
            if i > 3000 {
                fc_low_key_max = fc_low_key_max.max(fc.band(0).unwrap().gain_reduction_db().abs());
            }
        }
        assert!(fc_low_key_max < 0.5, "250 Hz should not trigger 2-6 kHz SC filter: {fc_low_key_max}");

        let mut fc_hi_key_gr = 0.0_f32;
        for i in 0..4096 {
            let s = (0.1 * (TAU * 250.0 * i as f64 / sr as f64).sin()
                + 0.5 * (TAU * 3_000.0 * i as f64 / sr as f64).sin()) as f32;
            let _ = fc.process_stereo(s, s);
            if i > 3000 {
                fc_hi_key_gr = fc_hi_key_gr.max(fc.band(0).unwrap().gain_reduction_db().abs());
            }
        }
        assert!(fc_hi_key_gr > 4.0, "3 kHz should trigger 2-6 kHz SC filter: {fc_hi_key_gr}");

        // Audition passes 3 kHz and attenuates 250 Hz by >15 dB
        fc.band_mut(0).unwrap().set_audition_trigger(true);
        assert!(fc.has_audition());
        let mut rms_250 = 0.0_f64;
        let mut rms_3k = 0.0_f64;
        for i in 0..4096 {
            let s250 = (0.5 * (TAU * 250.0 * i as f64 / sr as f64).sin()) as f32;
            let (ol, _) = fc.process_stereo(s250, s250);
            if i > 2048 {
                rms_250 += (ol as f64) * (ol as f64);
            }
        }
        fc.reset();
        for i in 0..4096 {
            let s3k = (0.5 * (TAU * 3_000.0 * i as f64 / sr as f64).sin()) as f32;
            let (ol, _) = fc.process_stereo(s3k, s3k);
            if i > 2048 {
                rms_3k += (ol as f64) * (ol as f64);
            }
        }
        let db_diff = 10.0 * (rms_3k / rms_250.max(1e-18)).log10();
        assert!(db_diff > 15.0, "Audition should pass 3k vs 250Hz by >15dB, got {db_diff}");

        // 2. NaturalPhaseFilterChain audition
        let mut np = NaturalPhaseFilterChain::new(sr, 2);
        setup_band(np.band_mut(0).unwrap());
        np.band_mut(0).unwrap().set_audition_trigger(true);
        assert!(np.has_audition());
        let mut np_rms_250 = 0.0_f64;
        let mut np_rms_3k = 0.0_f64;
        for i in 0..4096 {
            let s250 = (0.5 * (TAU * 250.0 * i as f64 / sr as f64).sin()) as f32;
            let (ol, _) = np.process_stereo(s250, s250);
            if i > 2048 {
                np_rms_250 += (ol as f64) * (ol as f64);
            }
        }
        np.reset();
        for i in 0..4096 {
            let s3k = (0.5 * (TAU * 3_000.0 * i as f64 / sr as f64).sin()) as f32;
            let (ol, _) = np.process_stereo(s3k, s3k);
            if i > 2048 {
                np_rms_3k += (ol as f64) * (ol as f64);
            }
        }
        let np_db_diff = 10.0 * (np_rms_3k / np_rms_250.max(1e-18)).log10();
        assert!(np_db_diff > 15.0, "NaturalPhase Audition diff={np_db_diff}");
    }

    #[test]
    fn gain_q_interaction_and_auto_threshold_work() {
        let sr = 48_000.0_f32;
        let mut band = FilterBand::new(sr);
        band.configure(FilterShape::Bell, 1_000.0, 12.0, 1.0);
        let off_skirt = band.magnitude_db_at(2_000.0);
        band.set_gain_q_interaction(true);
        let on_skirt = band.magnitude_db_at(2_000.0);
        assert!(
            on_skirt < off_skirt - 0.5,
            "Gain-Q should narrow Bell at +12dB: off={off_skirt}, on={on_skirt}"
        );

        let mut dyn_band = FilterBand::new(sr);
        dyn_band.configure(FilterShape::Bell, 1_000.0, 0.0, 1.0);
        let _ = dyn_band.set_dynamics(BandDynamics {
            enabled: true,
            mode: DynamicEqMode::Compress,
            threshold_db: 0.0, // ignored when auto_threshold = true
            ratio: 6.0,
            range_db: 12.0,
            knee_db: 2.0,
            attack_ms: 2.0,
            release_ms: 40.0,
            auto_threshold: true,
            ..BandDynamics::default()
        });
        dyn_band.snap_ramp();
        for i in 0..48_000 {
            let s = (0.03 * (TAU * 1_000.0 * i as f64 / sr as f64).sin()) as f32;
            let _ = dyn_band.process_stereo(s, s);
        }
        assert!(
            dyn_band.gain_reduction_db() < -1.0,
            "Auto threshold should engage on -30 dBFS input: gr={}",
            dyn_band.gain_reduction_db()
        );
    }
}
