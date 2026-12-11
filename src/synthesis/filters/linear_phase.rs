//! Linear-phase EQ mode backed by symmetric FIR design and [`PartitionedConvolver`].
//!
//! Designs an odd-length, exact-symmetry FIR impulse response from a [`FilterChain`]'s
//! analytic magnitude response at a selectable [`LinearPhaseResolution`], convolves
//! stereo audio via [`PartitionedConvolver`] with zero audio-thread allocations, and
//! reports exact latency (`convolver.latency_samples() + half_len + dynamic_latency`).
//!
//! Dynamic bands continue operating up to [`MAX_DYNAMIC_LINEAR_PHASE_RESOLUTION`];
//! requesting a higher resolution while dynamic bands are enabled returns an explicit
//! [`LinearPhaseError::DynamicBandsUnsupportedAtResolution`].

use std::f64::consts::TAU;
use std::fmt;

use crate::synthesis::effects::convolution::PartitionedConvolver;
use crate::synthesis::filters::{
    ChannelPlacement, FilterBand, FilterChain, FilterShape, SampleRateChange,
};
use crate::synthesis::spectral::{Complex64, Fft64};

/// Maximum linear-phase resolution at which dynamic bands remain supported.
pub const MAX_DYNAMIC_LINEAR_PHASE_RESOLUTION: LinearPhaseResolution = LinearPhaseResolution::High;

/// Selectable FIR tap / partition resolution for [`LinearPhaseFilterChain`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LinearPhaseResolution {
    /// 513 taps (128-sample partition block).
    Low,
    /// 1025 taps (256-sample partition block).
    Medium,
    /// 2049 taps (256-sample partition block). Highest resolution supporting dynamic bands.
    High,
    /// 4097 taps (512-sample partition block). Static EQ only.
    VeryHigh,
    /// 8193 taps (512-sample partition block). Static EQ only.
    Maximum,
}

impl Default for LinearPhaseResolution {
    fn default() -> Self {
        Self::Medium
    }
}

impl LinearPhaseResolution {
    /// Odd FIR impulse response length in samples.
    #[inline]
    pub const fn ir_len(self) -> usize {
        match self {
            Self::Low => 513,
            Self::Medium => 1025,
            Self::High => 2049,
            Self::VeryHigh => 4097,
            Self::Maximum => 8193,
        }
    }

    /// Center-tap delay `(ir_len - 1) / 2` in samples.
    #[inline]
    pub const fn half_len(self) -> usize {
        (self.ir_len() - 1) / 2
    }

    /// Partitioned convolver block size in samples.
    #[inline]
    pub const fn block_size(self) -> usize {
        match self {
            Self::Low => 128,
            Self::Medium | Self::High => 256,
            Self::VeryHigh | Self::Maximum => 512,
        }
    }

    /// Frequency-sampling FFT length used during FIR design.
    #[inline]
    pub const fn design_fft_size(self) -> usize {
        match self {
            Self::Low => 2048,
            Self::Medium => 4096,
            Self::High => 8192,
            Self::VeryHigh | Self::Maximum => 16_384,
        }
    }

    /// Whether dynamic bands are allowed at this resolution.
    #[inline]
    pub const fn supports_dynamic_bands(self) -> bool {
        matches!(self, Self::Low | Self::Medium | Self::High)
    }

    /// Human-readable label for diagnostics and UI.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Low => "Low (513 taps)",
            Self::Medium => "Medium (1025 taps)",
            Self::High => "High (2049 taps)",
            Self::VeryHigh => "VeryHigh (4097 taps)",
            Self::Maximum => "Maximum (8193 taps)",
        }
    }
}

/// Errors returned by [`LinearPhaseFilterChain`] configuration changes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinearPhaseError {
    /// Dynamic bands are active and the requested resolution exceeds [`MAX_DYNAMIC_LINEAR_PHASE_RESOLUTION`].
    DynamicBandsUnsupportedAtResolution {
        requested: LinearPhaseResolution,
        max_supported: LinearPhaseResolution,
    },
}

impl fmt::Display for LinearPhaseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DynamicBandsUnsupportedAtResolution {
                requested,
                max_supported,
            } => write!(
                f,
                "linear-phase resolution {} exceeds the maximum {} supported while dynamic bands are enabled",
                requested.label(),
                max_supported.label()
            ),
        }
    }
}

impl std::error::Error for LinearPhaseError {}

fn build_symmetric_blackman_harris(ir_len: usize) -> Vec<f64> {
    if ir_len <= 1 {
        return vec![1.0; ir_len];
    }
    let denom = (ir_len - 1) as f64;
    let mut win: Vec<f64> = (0..ir_len)
        .map(|i| {
            let a = TAU * i as f64 / denom;
            0.35875 - 0.48829 * a.cos() + 0.14128 * (2.0 * a).cos() - 0.01168 * (3.0 * a).cos()
        })
        .collect();
    // Enforce exact floating-point symmetry around the center tap.
    let mid = ir_len / 2;
    for i in 0..mid {
        let s = 0.5 * (win[i] + win[ir_len - 1 - i]);
        win[i] = s;
        win[ir_len - 1 - i] = s;
    }
    win[mid] = 1.0;
    win
}

#[allow(clippy::too_many_arguments)]
fn design_fir_into(
    sample_rate: f32,
    ir_len: usize,
    fft: &Fft64,
    spec: &mut [Complex64],
    window: &[f64],
    mut mag_linear_at: impl FnMut(f64) -> f64,
    out_ir: &mut [f32],
) {
    let n_fft = fft.size();
    let half_fft = n_fft / 2;
    let sr = if sample_rate.is_finite() {
        sample_rate.clamp(8_000.0, 768_000.0) as f64
    } else {
        48_000.0
    };

    spec.fill(Complex64::zero());
    let dc = mag_linear_at(0.0);
    spec[0] = Complex64::new(if dc.is_finite() { dc.max(0.0) } else { 1.0 }, 0.0);
    for k in 1..half_fft {
        let f_hz = (k as f64) * sr / (n_fft as f64);
        let m = mag_linear_at(f_hz);
        let mag = if m.is_finite() { m.max(0.0) } else { 1.0 };
        let c = Complex64::new(mag, 0.0);
        spec[k] = c;
        spec[n_fft - k] = c;
    }
    let nyq = mag_linear_at(0.5 * sr);
    spec[half_fft] = Complex64::new(if nyq.is_finite() { nyq.max(0.0) } else { 1.0 }, 0.0);

    fft.inverse(spec);

    let len = ir_len.min(out_ir.len());
    if len == 0 {
        return;
    }
    let half = (len - 1) / 2;
    for i in 0..len {
        let offset = i as isize - half as isize;
        let idx = offset.rem_euclid(n_fft as isize) as usize;
        let w = window.get(i).copied().unwrap_or(1.0);
        out_ir[i] = (spec[idx].re * w) as f32;
    }
    // Enforce exact sample-level symmetry h[k] == h[len - 1 - k].
    for i in 0..half {
        let sym = 0.5 * (out_ir[i] + out_ir[len - 1 - i]);
        out_ir[i] = sym;
        out_ir[len - 1 - i] = sym;
    }
}

/// Designs a symmetric linear-phase FIR from an arbitrary linear magnitude function `mag_linear_at(freq_hz)`.
pub fn design_linear_phase_fir(
    sample_rate: f32,
    resolution: LinearPhaseResolution,
    mag_linear_at: impl FnMut(f64) -> f64,
    out_ir: &mut [f32],
) {
    let ir_len = resolution.ir_len();
    let fft = Fft64::new(resolution.design_fft_size());
    let mut spec = vec![Complex64::zero(); fft.size()];
    let window = build_symmetric_blackman_harris(ir_len);
    design_fir_into(sample_rate, ir_len, &fft, &mut spec, &window, mag_linear_at, out_ir);
}

/// Designs a symmetric linear-phase FIR matching a [`FilterChain`]'s overall magnitude response.
pub fn design_linear_phase_fir_from_chain(
    chain: &FilterChain,
    resolution: LinearPhaseResolution,
    out_ir: &mut [f32],
) {
    design_linear_phase_fir(
        chain.sample_rate(),
        resolution,
        |f_hz| {
            let db = chain.magnitude_db_at(f_hz);
            10.0_f64.powf(db / 20.0)
        },
        out_ir,
    );
}

fn channel_band_magnitude_linear(chain: &FilterChain, freq_hz: f64, is_left: bool) -> f64 {
    let mut mag = 1.0_f64;
    for band in chain.bands() {
        if !band.is_enabled() {
            continue;
        }
        let applies = match band.placement() {
            ChannelPlacement::Stereo | ChannelPlacement::Mid | ChannelPlacement::Side | ChannelPlacement::MidSideSplit => true,
            ChannelPlacement::Left => is_left,
            ChannelPlacement::Right => !is_left,
        };
        if applies {
            let (m, _) = band.response_at(freq_hz);
            mag *= m;
        }
    }
    mag
}

/// Stereo linear-phase EQ processor using [`PartitionedConvolver`] and pre-allocated FIR buffers.
#[derive(Debug, Clone)]
pub struct LinearPhaseFilterChain {
    sample_rate: f32,
    resolution: LinearPhaseResolution,
    fft: Fft64,
    spec_scratch: Vec<Complex64>,
    window: Vec<f64>,
    ir_l: Vec<f32>,
    ir_r: Vec<f32>,
    conv_l: PartitionedConvolver,
    conv_r: PartitionedConvolver,
    dynamic_bands: Vec<FilterBand>,
    dynamic_latency_samples: usize,
    last_reported_latency: usize,
}

impl LinearPhaseFilterChain {
    /// Creates a new linear-phase processor with an initial unity-gain impulse response.
    pub fn new(sample_rate: f32, resolution: LinearPhaseResolution) -> Self {
        let sr = if sample_rate.is_finite() {
            sample_rate.clamp(8_000.0, 768_000.0)
        } else {
            48_000.0
        };
        let ir_len = resolution.ir_len();
        let half = resolution.half_len();
        let block_size = resolution.block_size();
        let mut unity = vec![0.0_f32; ir_len];
        unity[half] = 1.0;

        let conv_l = PartitionedConvolver::new(&unity, block_size);
        let conv_r = PartitionedConvolver::new(&unity, block_size);
        let fft = Fft64::new(resolution.design_fft_size());
        let spec_scratch = vec![Complex64::zero(); fft.size()];
        let window = build_symmetric_blackman_harris(ir_len);

        let mut inst = Self {
            sample_rate: sr,
            resolution,
            fft,
            spec_scratch,
            window,
            ir_l: unity.clone(),
            ir_r: unity,
            conv_l,
            conv_r,
            dynamic_bands: Vec::with_capacity(32),
            dynamic_latency_samples: 0,
            last_reported_latency: 0,
        };
        inst.last_reported_latency = inst.latency_samples();
        inst
    }

    #[inline]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    #[inline]
    pub fn resolution(&self) -> LinearPhaseResolution {
        self.resolution
    }

    /// Total delay in samples from input to output (convolver partition delay + FIR center tap + dynamic lookahead).
    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.conv_l.latency_samples() + self.resolution.half_len() + self.dynamic_latency_samples
    }

    #[inline]
    pub fn impulse_response_left(&self) -> &[f32] {
        &self.ir_l
    }

    #[inline]
    pub fn impulse_response_right(&self) -> &[f32] {
        &self.ir_r
    }

    #[inline]
    pub fn dynamic_bands(&self) -> &[FilterBand] {
        &self.dynamic_bands
    }

    /// Updates FIRs and dynamic bands from `chain` in place without reallocating convolvers.
    ///
    /// Returns [`LinearPhaseError::DynamicBandsUnsupportedAtResolution`] if any enabled band
    /// has dynamics enabled and `self.resolution` exceeds [`MAX_DYNAMIC_LINEAR_PHASE_RESOLUTION`].
    pub fn sync_from_chain(&mut self, chain: &FilterChain) -> Result<(), LinearPhaseError> {
        let has_dynamic = chain
            .bands()
            .iter()
            .any(|b| b.is_enabled() && b.dynamics().enabled);
        if has_dynamic && !self.resolution.supports_dynamic_bands() {
            return Err(LinearPhaseError::DynamicBandsUnsupportedAtResolution {
                requested: self.resolution,
                max_supported: MAX_DYNAMIC_LINEAR_PHASE_RESOLUTION,
            });
        }

        if (chain.sample_rate() - self.sample_rate).abs() > 1e-3 {
            self.sample_rate = chain.sample_rate();
        }

        let ir_len = self.resolution.ir_len();
        design_fir_into(
            self.sample_rate,
            ir_len,
            &self.fft,
            &mut self.spec_scratch,
            &self.window,
            |f_hz| channel_band_magnitude_linear(chain, f_hz, true),
            &mut self.ir_l,
        );
        design_fir_into(
            self.sample_rate,
            ir_len,
            &self.fft,
            &mut self.spec_scratch,
            &self.window,
            |f_hz| channel_band_magnitude_linear(chain, f_hz, false),
            &mut self.ir_r,
        );

        let _ = self.conv_l.set_ir(&self.ir_l);
        let _ = self.conv_r.set_ir(&self.ir_r);

        self.dynamic_bands.clear();
        let mut dyn_lat = 0usize;
        for band in chain.bands() {
            if band.is_enabled() && band.dynamics().enabled {
                let mut dyn_band = *band;
                // Static gain is already baked into the linear-phase FIR; keep only dynamic modulation.
                if matches!(
                    dyn_band.shape(),
                    FilterShape::Bell | FilterShape::LowShelf | FilterShape::HighShelf
                ) {
                    dyn_band.set_gain_db(0.0);
                }
                dyn_band.set_sample_rate(self.sample_rate);
                dyn_lat += dyn_band.latency_samples();
                self.dynamic_bands.push(dyn_band);
            }
        }
        self.dynamic_latency_samples = dyn_lat;
        Ok(())
    }

    /// Changes FIR resolution, refusing if dynamic bands are active above [`MAX_DYNAMIC_LINEAR_PHASE_RESOLUTION`].
    ///
    /// Returns `Ok(true)` if [`Self::latency_samples`] changed.
    pub fn set_resolution(
        &mut self,
        resolution: LinearPhaseResolution,
        has_dynamic_bands: bool,
    ) -> Result<bool, LinearPhaseError> {
        if has_dynamic_bands && !resolution.supports_dynamic_bands() {
            return Err(LinearPhaseError::DynamicBandsUnsupportedAtResolution {
                requested: resolution,
                max_supported: MAX_DYNAMIC_LINEAR_PHASE_RESOLUTION,
            });
        }
        let old_lat = self.latency_samples();
        if resolution != self.resolution {
            self.resolution = resolution;
            let ir_len = resolution.ir_len();
            let half = resolution.half_len();
            let block_size = resolution.block_size();
            self.ir_l = vec![0.0; ir_len];
            self.ir_l[half] = 1.0;
            self.ir_r = self.ir_l.clone();
            self.conv_l = PartitionedConvolver::new(&self.ir_l, block_size);
            self.conv_r = PartitionedConvolver::new(&self.ir_r, block_size);
            self.fft = Fft64::new(resolution.design_fft_size());
            self.spec_scratch = vec![Complex64::zero(); self.fft.size()];
            self.window = build_symmetric_blackman_harris(ir_len);
        }
        let new_lat = self.latency_samples();
        self.last_reported_latency = new_lat;
        Ok(new_lat != old_lat)
    }

    /// Updates the sample rate in place, returning a [`SampleRateChange`] descriptor.
    pub fn set_sample_rate(&mut self, sample_rate: f32) -> SampleRateChange {
        let old_latency = self.latency_samples();
        self.sample_rate = if sample_rate.is_finite() {
            sample_rate.clamp(8_000.0, 768_000.0)
        } else {
            48_000.0
        };
        let mut dyn_lat = 0usize;
        for band in &mut self.dynamic_bands {
            band.set_sample_rate(self.sample_rate);
            dyn_lat += band.latency_samples();
        }
        self.dynamic_latency_samples = dyn_lat;
        self.reset();
        let new_latency = self.latency_samples();
        self.last_reported_latency = new_latency;
        SampleRateChange {
            old_latency_samples: old_latency,
            new_latency_samples: new_latency,
            latency_changed: new_latency != old_latency,
        }
    }

    /// Resets convolution and dynamic filter states without changing IRs.
    pub fn reset(&mut self) {
        self.conv_l.reset();
        self.conv_r.reset();
        for band in &mut self.dynamic_bands {
            band.reset();
        }
    }

    /// Processes one stereo sample pair (strictly zero-allocation).
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        self.process_stereo_with_sidechain(left, right, left, right)
    }

    /// Processes one stereo sample pair with an external sidechain key (strictly zero-allocation).
    #[inline]
    pub fn process_stereo_with_sidechain(
        &mut self,
        left: f32,
        right: f32,
        sc_left: f32,
        sc_right: f32,
    ) -> (f32, f32) {
        let l_in = if left.is_finite() { left } else { 0.0 };
        let r_in = if right.is_finite() { right } else { 0.0 };
        let mut l = self.conv_l.process_sample(l_in);
        let mut r = self.conv_r.process_sample(r_in);
        for band in &mut self.dynamic_bands {
            (l, r) = band.process_stereo_with_sidechain(l, r, sc_left, sc_right);
        }
        (l, r)
    }

    /// Processes a stereo block in place (strictly zero-allocation).
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_stereo(*l, *r);
            *l = ol;
            *r = or;
        }
    }

    /// Processes a stereo block in place with an external sidechain key (strictly zero-allocation).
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
            let (ol, or) = self.process_stereo_with_sidechain(*l, *r, sl, sr);
            *l = ol;
            *r = or;
        }
    }
}
