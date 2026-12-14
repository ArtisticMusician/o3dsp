//! General-purpose multi-shape filter band (`FilterBand`) and runtime-sized
//! series chain (`FilterChain`).
//!
//! Each `FilterBand` owns its shape, frequency, gain, Q/bandwidth, slope,
//! channel placement, and dynamic settings, and reuses the crate's biquad,
//! shelf, and one-pole tilt primitives where they apply.

use std::f64::consts::{LN_2, PI, TAU};

use crate::synthesis::filters::biquad::BiquadCoefficients;
use crate::synthesis::filters::dynamic_eq::DynamicEqMode;
use crate::synthesis::filters::shelf::ShelfMode;
use crate::synthesis::filters::tilt::Tilt;
use crate::synthesis::math_utils::linear_to_db_approx;
use crate::synthesis::utils::Processor;

/// Maximum number of second-order sections stored inline per bank of [`FilterBand`].
pub const MAX_BAND_SECTIONS: usize = 16;

/// Maximum per-band lookahead buffer length in samples (zero-alloc inline ring).
pub const MAX_LOOKAHEAD_SAMPLES: usize = 1024;

/// Pole count used for a brickwall cut (`192 dB/oct`).
pub const BRICKWALL_POLES: usize = 32;

/// Lowest slope that can be requested for each shape, in dB/oct.
const MIN_SLOPE_CUTS: f32 = 0.0;
const MIN_SLOPE_SHELVES: f32 = 6.0;
const MIN_SLOPE_BELL: f32 = 12.0;

/// Highest slope any shape accepts, in dB/oct.
pub const MAX_SLOPE_DB_PER_OCT: f32 = 96.0;

/// Errors returned when configuring an unsupported parameter on [`FilterBand`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FilterBandError {
    /// The requested slope is not yet implemented for this filter shape.
    UnsupportedSlope {
        shape: FilterShape,
        slope_db_per_oct: f32,
    },
    /// Dynamic processing is not yet implemented on [`FilterBand`].
    DynamicsNotImplemented,
    /// A brickwall setting was requested for a shape that has no brickwall.
    BrickwallUnsupported { shape: FilterShape },
}

impl std::fmt::Display for FilterBandError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedSlope {
                shape,
                slope_db_per_oct,
            } => write!(
                f,
                "slope {slope_db_per_oct} dB/oct is not implemented for {shape:?}"
            ),
            Self::DynamicsNotImplemented => {
                write!(f, "per-band dynamics are not yet implemented on FilterBand")
            }
            Self::BrickwallUnsupported { shape } => {
                write!(f, "{shape:?} has no brickwall setting")
            }
        }
    }
}

impl std::error::Error for FilterBandError {}

/// All supported filter shapes for [`FilterBand`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FilterShape {
    /// Parametric peaking bell filter.
    #[default]
    Bell,
    /// Low-shelving filter.
    LowShelf,
    /// High-shelving filter.
    HighShelf,
    /// High-pass (low-cut) filter.
    LowCut,
    /// Low-pass (high-cut) filter.
    HighCut,
    /// Constant-depth notch filter.
    Notch,
    /// Constant-skirt-gain band-pass filter.
    BandPass,
    /// Symmetric shelving tilt around the pivot frequency.
    TiltShelf,
    /// Constant dB-per-decade straight-line tilt pivoting at 0 dB.
    FlatTilt,
    /// Constant-magnitude second-order all-pass phase shifter.
    AllPass,
}

impl FilterShape {
    /// All ten shapes in declaration order.
    pub const ALL: [FilterShape; 10] = [
        FilterShape::Bell,
        FilterShape::LowShelf,
        FilterShape::HighShelf,
        FilterShape::LowCut,
        FilterShape::HighCut,
        FilterShape::Notch,
        FilterShape::BandPass,
        FilterShape::TiltShelf,
        FilterShape::FlatTilt,
        FilterShape::AllPass,
    ];

    /// Shallowest slope this shape accepts, in dB per octave.
    pub fn min_slope_db_per_oct(self) -> f32 {
        match self {
            FilterShape::LowCut | FilterShape::HighCut | FilterShape::BandPass => MIN_SLOPE_CUTS,
            FilterShape::LowShelf
            | FilterShape::HighShelf
            | FilterShape::TiltShelf
            | FilterShape::FlatTilt => MIN_SLOPE_SHELVES,
            FilterShape::Bell | FilterShape::Notch | FilterShape::AllPass => MIN_SLOPE_BELL,
        }
    }

    /// Steepest slope this shape accepts, in dB per octave.
    pub fn max_slope_db_per_oct(self) -> f32 {
        MAX_SLOPE_DB_PER_OCT
    }

    /// Whether this shape has a brickwall setting (cut shapes only).
    pub fn supports_brickwall(self) -> bool {
        matches!(self, FilterShape::LowCut | FilterShape::HighCut)
    }

    /// Flat tilt takes its steepness from the gain, not from a slope setting.
    pub fn slope_is_fixed(self) -> bool {
        self == FilterShape::FlatTilt
    }

    /// Slopes this shape can build exactly, ascending.
    ///
    /// An empty slice means any value between
    /// [`min_slope_db_per_oct`](Self::min_slope_db_per_oct) and
    /// [`max_slope_db_per_oct`](Self::max_slope_db_per_oct) is snapped to the
    /// nearest order the cascade can build. A non-empty slice is exhaustive:
    /// anything else is rejected.
    pub fn buildable_slopes(self) -> &'static [f32] {
        match self {
            FilterShape::FlatTilt => &[12.0],
            _ => &[],
        }
    }
}

/// Stereo / Mid-Side channel placement for a [`FilterBand`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChannelPlacement {
    #[default]
    Stereo,
    Left,
    Right,
    Mid,
    Side,
    MidSideSplit,
}

/// Trigger key source for a dynamic [`FilterBand`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TriggerSource {
    #[default]
    Main,
    Sidechain,
}

/// Level detector topology for a dynamic [`FilterBand`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DetectorTopology {
    #[default]
    Rms,
    Peak,
}

/// Frequency range limiting the trigger detector of a dynamic [`FilterBand`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum TriggerRange {
    #[default]
    Band,
    Custom {
        low_hz: f32,
        high_hz: f32,
    },
}

/// Per-band dynamic EQ parameters owned by a [`FilterBand`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandDynamics {
    pub enabled: bool,
    pub mode: DynamicEqMode,
    pub threshold_db: f32,
    pub ratio: f32,
    pub range_db: f32,
    pub knee_db: f32,
    pub floor_db: f32,
    pub attack_ms: f32,
    pub release_ms: f32,
    pub trigger_source: TriggerSource,
    pub detector: DetectorTopology,
    pub rms_window_ms: f32,
    pub lookahead_ms: f32,
    pub trigger_range: TriggerRange,
    pub auto_threshold: bool,
}

impl Default for BandDynamics {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: DynamicEqMode::Compress,
            threshold_db: -18.0,
            ratio: 3.0,
            range_db: 12.0,
            knee_db: 6.0,
            floor_db: -60.0,
            attack_ms: 10.0,
            release_ms: 100.0,
            trigger_source: TriggerSource::Main,
            detector: DetectorTopology::Rms,
            rms_window_ms: 10.0,
            lookahead_ms: 0.0,
            trigger_range: TriggerRange::Band,
            auto_threshold: false,
        }
    }
}

/// Normalized second-order section coefficients (`a0 = 1.0`):
/// `H(z) = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SosCoeffs {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl SosCoeffs {
    /// Unity passthrough section.
    pub const IDENTITY: Self = Self {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1: 0.0,
        a2: 0.0,
    };

    /// Converts [`BiquadCoefficients`] (whose `a*`/`b*` field names are inverted)
    /// into standard `(b0, b1, b2, a1, a2)` notation.
    #[inline]
    pub fn from_biquad_coefficients(c: BiquadCoefficients) -> Self {
        Self {
            b0: c.a0 as f64,
            b1: c.a1 as f64,
            b2: c.a2 as f64,
            a1: c.b1 as f64,
            a2: c.b2 as f64,
        }
    }

    /// Converts a `(b0, b1, b2, a1, a2)` tuple from [`ShelfFilter::coefficients`]
    /// or [`Tilt::biquad_coefficients`].
    #[inline]
    pub fn from_tuple(t: (f32, f32, f32, f32, f32)) -> Self {
        Self {
            b0: t.0 as f64,
            b1: t.1 as f64,
            b2: t.2 as f64,
            a1: t.3 as f64,
            a2: t.4 as f64,
        }
    }

    /// Evaluates the complex frequency response `H(e^{j w})` at `freq_hz`,
    /// returning `(magnitude_linear, phase_rad)`.
    #[inline]
    pub fn response_at(&self, freq_hz: f64, sample_rate: f64) -> (f64, f64) {
        let sr = sample_rate.max(1.0);
        let f = if freq_hz.is_finite() {
            freq_hz.clamp(0.0, 0.5 * sr)
        } else {
            0.0
        };
        let w = TAU * f / sr;
        let cw = w.cos();
        let sw = w.sin();
        let c2w = (2.0 * w).cos();
        let s2w = (2.0 * w).sin();

        let num_re = self.b0 + self.b1 * cw + self.b2 * c2w;
        let num_im = -self.b1 * sw - self.b2 * s2w;
        let den_re = 1.0 + self.a1 * cw + self.a2 * c2w;
        let den_im = -self.a1 * sw - self.a2 * s2w;

        let den_mag_sq = (den_re * den_re + den_im * den_im).max(1e-30);
        let re = (num_re * den_re + num_im * den_im) / den_mag_sq;
        let im = (num_im * den_re - num_re * den_im) / den_mag_sq;
        ((re * re + im * im).sqrt(), im.atan2(re))
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct SosState {
    w1: f64,
    w2: f64,
}

impl SosState {
    #[inline]
    fn reset(&mut self) {
        self.w1 = 0.0;
        self.w2 = 0.0;
    }

    #[inline(always)]
    fn process(&mut self, x: f64, c: &SosCoeffs) -> f64 {
        let out = c.b0 * x + self.w1;
        let nw1 = c.b1 * x - c.a1 * out + self.w2;
        let nw2 = c.b2 * x - c.a2 * out;
        self.w1 = if nw1.abs() < 1e-20 { 0.0 } else { nw1 };
        self.w2 = if nw2.abs() < 1e-20 { 0.0 } else { nw2 };
        out
    }
}

const RAMP_CHUNK_SAMPLES: usize = 32;
const PARAM_RAMP_SECONDS: f64 = 0.010;
const FADE_RAMP_SECONDS: f64 = 0.005;

#[derive(Debug, Clone, Copy, PartialEq)]
struct BandParams {
    shape: FilterShape,
    frequency_hz: f32,
    gain_db: f32,
    q: f32,
    slope_db_per_oct: f32,
    brickwall: bool,
}

impl BandParams {
    #[inline]
    fn eq_bits(&self, other: &Self) -> bool {
        self.shape == other.shape
            && self.brickwall == other.brickwall
            && self.frequency_hz.to_bits() == other.frequency_hz.to_bits()
            && self.gain_db.to_bits() == other.gain_db.to_bits()
            && self.q.to_bits() == other.q.to_bits()
            && self.slope_db_per_oct.to_bits() == other.slope_db_per_oct.to_bits()
    }
}

#[inline]
fn param_ramp_len(sample_rate: f32) -> usize {
    ((sample_rate as f64 * PARAM_RAMP_SECONDS).round() as usize).max(RAMP_CHUNK_SAMPLES)
}

#[inline]
fn fade_step_for_sr(sample_rate: f32) -> f32 {
    let n = ((sample_rate as f64 * FADE_RAMP_SECONDS).round() as usize).max(1);
    (1.0_f64 / n as f64) as f32
}

#[inline(always)]
fn lerp_sos(a: &SosCoeffs, b: &SosCoeffs, t: f64) -> SosCoeffs {
    SosCoeffs {
        b0: a.b0 + (b.b0 - a.b0) * t,
        b1: a.b1 + (b.b1 - a.b1) * t,
        b2: a.b2 + (b.b2 - a.b2) * t,
        a1: a.a1 + (b.a1 - a.a1) * t,
        a2: a.a2 + (b.a2 - a.a2) * t,
    }
}

#[inline]
fn interpolate_params(start: BandParams, target: BandParams, t: f64) -> BandParams {
    let t = t.clamp(0.0, 1.0);
    if t <= 0.0 {
        return start;
    }
    if t >= 1.0 {
        return target;
    }
    let frequency_hz = if start.frequency_hz.to_bits() == target.frequency_hz.to_bits() {
        target.frequency_hz
    } else {
        let f_start = (start.frequency_hz as f64).max(1.0);
        let f_target = (target.frequency_hz as f64).max(1.0);
        (f_start * (f_target / f_start).powf(t)) as f32
    };
    let gain_db = (start.gain_db as f64 + (target.gain_db as f64 - start.gain_db as f64) * t) as f32;
    let q = (start.q as f64 + (target.q as f64 - start.q as f64) * t) as f32;
    let slope_db_per_oct = if target.shape.slope_is_fixed() {
        target.slope_db_per_oct
    } else {
        let s = (start.slope_db_per_oct as f64
            + (target.slope_db_per_oct as f64 - start.slope_db_per_oct as f64) * t)
            as f32;
        s.clamp(
            target.shape.min_slope_db_per_oct(),
            target.shape.max_slope_db_per_oct(),
        )
    };
    BandParams {
        shape: target.shape,
        frequency_hz,
        gain_db,
        q,
        slope_db_per_oct,
        brickwall: target.brickwall,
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

#[inline(always)]
fn sanitize_sample(x: f32) -> f64 {
    if x.is_finite() { x as f64 } else { 0.0 }
}

/// Shapes whose total gain must stay put when the slope adds stages.
#[inline]
fn uses_gain(shape: FilterShape) -> bool {
    matches!(
        shape,
        FilterShape::Bell
            | FilterShape::LowShelf
            | FilterShape::HighShelf
            | FilterShape::TiltShelf
    )
}

/// First-order cut section, `-3 dB` at `f0`.
fn first_order_cut(is_low_cut: bool, f0: f32, sr: f32) -> SosCoeffs {
    let w = (PI * f0 as f64 / sr.max(1.0) as f64).tan();
    let d = 1.0 + w;
    if is_low_cut {
        SosCoeffs {
            b0: 1.0 / d,
            b1: -1.0 / d,
            b2: 0.0,
            a1: (w - 1.0) / d,
            a2: 0.0,
        }
    } else {
        SosCoeffs {
            b0: w / d,
            b1: w / d,
            b2: 0.0,
            a1: (w - 1.0) / d,
            a2: 0.0,
        }
    }
}

/// First-order shelving section (`6 dB/oct`).
fn first_order_shelf(mode: ShelfMode, f0: f32, gain_db: f32, sr: f32) -> SosCoeffs {
    let g = 10.0_f64.powf(gain_db as f64 / 20.0);
    let w = (PI * f0 as f64 / sr.max(1.0) as f64).tan();
    let d = 1.0 + w;
    match mode {
        ShelfMode::LowShelf => SosCoeffs {
            b0: (1.0 + w * g) / d,
            b1: (w * g - 1.0) / d,
            b2: 0.0,
            a1: (w - 1.0) / d,
            a2: 0.0,
        },
        ShelfMode::HighShelf => SosCoeffs {
            b0: (g + w) / d,
            b1: (w - g) / d,
            b2: 0.0,
            a1: (w - 1.0) / d,
            a2: 0.0,
        },
    }
}

/// Second-order Butterworth / resonant cut section computed in `f64` for stability at
/// high pole counts, oversampled rates, and low cutoff frequencies.
fn biquad_cut_f64(is_low_cut: bool, f0: f64, q: f64, sr: f64) -> SosCoeffs {
    let omega = TAU * f0 / sr.max(1.0);
    let alpha = omega.sin() / (2.0 * q.max(0.025));
    let cosw = omega.cos();
    let half_s = (0.5 * omega).sin();
    let half_c = (0.5 * omega).cos();
    let one_minus_cosw = 2.0 * half_s * half_s;
    let one_plus_cosw = 2.0 * half_c * half_c;
    let a0 = 1.0 + alpha;
    let (b0, b1, b2) = if is_low_cut {
        let b = one_plus_cosw * 0.5;
        (b, -one_plus_cosw, b)
    } else {
        let b = one_minus_cosw * 0.5;
        (b, one_minus_cosw, b)
    };
    SosCoeffs {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: (-2.0 * cosw) / a0,
        a2: (1.0 - alpha) / a0,
    }
}

/// Second-order peaking bell section computed in `f64`.
fn biquad_peaking_f64(f0: f64, q: f64, gain_db: f64, sr: f64) -> SosCoeffs {
    let omega = TAU * f0 / sr.max(1.0);
    let alpha = omega.sin() / (2.0 * q.max(0.025));
    let cosw = omega.cos();
    let a = 10.0_f64.powf(gain_db / 40.0);

    let b0 = 1.0 + alpha * a;
    let b1 = -2.0 * cosw;
    let b2 = 1.0 - alpha * a;
    let a0 = 1.0 + alpha / a;
    let a1 = -2.0 * cosw;
    let a2 = 1.0 - alpha / a;

    SosCoeffs {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
    }
}

/// Second-order shelf section computed in `f64` (matching `ShelfFilter::coefficients`).
fn biquad_shelf_f64(mode: ShelfMode, f0: f64, gain_db: f64, q: f64, sr: f64) -> SosCoeffs {
    let omega = TAU * f0.clamp(10.0, sr * 0.45) / sr.max(1.0);
    let sinw = omega.sin();
    let cosw = omega.cos();
    let a = 10.0_f64.powf(gain_db / 40.0);
    let sqrt_a = a.sqrt();
    let alpha = sinw / (2.0 * q.clamp(0.1, 10.0));
    let two_sqrt_a_alpha = 2.0 * sqrt_a * alpha;

    let (b0, b1, b2, a0, a1, a2) = match mode {
        ShelfMode::LowShelf => (
            a * ((a + 1.0) - (a - 1.0) * cosw + two_sqrt_a_alpha),
            2.0 * a * ((a - 1.0) - (a + 1.0) * cosw),
            a * ((a + 1.0) - (a - 1.0) * cosw - two_sqrt_a_alpha),
            (a + 1.0) + (a - 1.0) * cosw + two_sqrt_a_alpha,
            -2.0 * ((a - 1.0) + (a + 1.0) * cosw),
            (a + 1.0) + (a - 1.0) * cosw - two_sqrt_a_alpha,
        ),
        ShelfMode::HighShelf => (
            a * ((a + 1.0) + (a - 1.0) * cosw + two_sqrt_a_alpha),
            -2.0 * a * ((a - 1.0) + (a + 1.0) * cosw),
            a * ((a + 1.0) + (a - 1.0) * cosw - two_sqrt_a_alpha),
            (a + 1.0) - (a - 1.0) * cosw + two_sqrt_a_alpha,
            2.0 * ((a - 1.0) - (a + 1.0) * cosw),
            (a + 1.0) - (a - 1.0) * cosw - two_sqrt_a_alpha,
        ),
    };

    SosCoeffs {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
    }
}

/// Second-order notch section computed in `f64`.
fn biquad_notch_f64(f0: f64, q: f64, sr: f64) -> SosCoeffs {
    let omega = TAU * f0 / sr.max(1.0);
    let alpha = omega.sin() / (2.0 * q.max(0.025));
    let cosw = omega.cos();
    let a0 = 1.0 + alpha;
    SosCoeffs {
        b0: 1.0 / a0,
        b1: (-2.0 * cosw) / a0,
        b2: 1.0 / a0,
        a1: (-2.0 * cosw) / a0,
        a2: (1.0 - alpha) / a0,
    }
}

/// Second-order constant-skirt-gain bandpass section computed in `f64`.
fn biquad_bandpass_f64(f0: f64, q: f64, sr: f64) -> SosCoeffs {
    let omega = TAU * f0 / sr.max(1.0);
    let alpha = omega.sin() / (2.0 * q.max(0.025));
    let cosw = omega.cos();
    let a0 = 1.0 + alpha;
    SosCoeffs {
        b0: alpha / a0,
        b1: 0.0,
        b2: -alpha / a0,
        a1: (-2.0 * cosw) / a0,
        a2: (1.0 - alpha) / a0,
    }
}

/// Second-order all-pass section computed in `f64`.
fn biquad_allpass_f64(f0: f64, q: f64, sr: f64) -> SosCoeffs {
    let omega = TAU * f0 / sr.max(1.0);
    let alpha = omega.sin() / (2.0 * q.max(0.025));
    let cosw = omega.cos();
    let a0 = 1.0 + alpha;
    SosCoeffs {
        b0: (1.0 - alpha) / a0,
        b1: (-2.0 * cosw) / a0,
        b2: (1.0 + alpha) / a0,
        a1: (-2.0 * cosw) / a0,
        a2: (1.0 - alpha) / a0,
    }
}

/// First-order all-pass section `H(z) = (a + z^-1) / (1 + a z^-1)`, unity magnitude everywhere.
fn first_order_allpass(f0: f64, sr: f64) -> SosCoeffs {
    let t = (PI * f0 / sr.max(1.0)).tan();
    let a = (t - 1.0) / (t + 1.0);
    SosCoeffs {
        b0: a,
        b1: 1.0,
        b2: 0.0,
        a1: a,
        a2: 0.0,
    }
}

/// Appends an Oustaloup/Charef fractional-order pole-zero cascade of `M = 2 * num_biquads`
/// first-order sections paired into `num_biquads` biquads, returning sections written.
fn fractional_cut_cascade(
    is_low_cut: bool,
    frac: f64,
    f0: f64,
    sr: f64,
    has_integer_poles: bool,
    num_biquads: usize,
    out: &mut [SosCoeffs],
) -> usize {
    const MAX_M: usize = 12;
    let pairs = num_biquads.min(MAX_M / 2).min(out.len());
    if pairs == 0 || frac <= 1e-4 || frac >= 1.0 - 1e-4 {
        return 0;
    }
    let m = pairs * 2;
    let sr64 = sr.max(1.0);
    let (f_lo, f_hi) = if is_low_cut {
        let f_hi = if has_integer_poles {
            (f0 * 0.85).max(10.0)
        } else {
            (f0 * 2.0_f64.powf(0.5 / frac)).min(sr64 * 0.45)
        };
        let f_lo = (f0 / 64.0).clamp(2.0, f_hi * 0.25);
        (f_lo, f_hi)
    } else {
        let f_lo = if has_integer_poles {
            (f0 / 0.85).min(sr64 * 0.44)
        } else {
            (f0 / 2.0_f64.powf(0.5 / frac)).max(10.0)
        };
        let f_hi = (f0 * 64.0).min(sr64 * 0.48);
        (f_lo, f_hi)
    };
    if f_hi <= f_lo * 1.1 {
        return 0;
    }

    let w_lo = (PI * f_lo / sr64).tan();
    let w_hi = (PI * f_hi / sr64).tan();
    let r = (w_hi / w_lo).powf(1.0 / (m as f64));

    let mut c0 = [0.0_f64; MAX_M];
    let mut c1 = [0.0_f64; MAX_M];
    let mut d1 = [0.0_f64; MAX_M];

    for k in 0..m {
        let wk = w_lo * r.powf(k as f64 + 0.5);
        if is_low_cut {
            let zk = wk * r.powf(-0.5 * frac);
            let pk = wk * r.powf(0.5 * frac);
            let den = 1.0 + pk;
            c0[k] = (1.0 + zk) / den;
            c1[k] = (zk - 1.0) / den;
            d1[k] = (pk - 1.0) / den;
        } else {
            let zk = wk * r.powf(0.5 * frac);
            let pk = wk * r.powf(-0.5 * frac);
            let scale = pk / zk;
            let den = 1.0 + pk;
            c0[k] = scale * (1.0 + zk) / den;
            c1[k] = scale * (zk - 1.0) / den;
            d1[k] = (pk - 1.0) / den;
        }
    }

    let mut written = 0usize;
    for i in 0..pairs {
        let a = 2 * i;
        let b = a + 1;
        let sec = SosCoeffs {
            b0: c0[a] * c0[b],
            b1: c0[a] * c1[b] + c1[a] * c0[b],
            b2: c1[a] * c1[b],
            a1: d1[a] + d1[b],
            a2: d1[a] * d1[b],
        };
        if sec.b0.is_finite()
            && sec.b1.is_finite()
            && sec.b2.is_finite()
            && sec.a1.is_finite()
            && sec.a2.is_finite()
        {
            out[written] = sec;
            written += 1;
        }
    }
    written
}

/// Butterworth cascade of `poles` poles for a cut shape, `-3 dB` at `f0`.
///
/// Poles are placed on the unit-gain circle at the Butterworth angles, so the
/// passband stays flat and the corner sits at `f0` regardless of order. The
/// user's `Q` scales the most resonant section; at two poles that section is the
/// whole filter, so `Q = 0.7071` reproduces a plain second-order cut exactly.
fn butterworth_cut(
    shape: FilterShape,
    poles: usize,
    f0: f32,
    sr: f32,
    q_user: f32,
    out: &mut [SosCoeffs; MAX_BAND_SECTIONS],
) -> usize {
    let n = poles.clamp(1, BRICKWALL_POLES);
    let is_low_cut = shape == FilterShape::LowCut;

    let mut qs = [0.0_f32; MAX_BAND_SECTIONS];
    let mut q_count = 0usize;
    let mut real_pole = false;
    for k in 0..n {
        let theta = PI * (2.0 * k as f64 + n as f64 + 1.0) / (2.0 * n as f64);
        if (theta - PI).abs() < 1e-9 {
            real_pole = true;
            continue;
        }
        // Keep only the upper-half-plane poles: a conjugate pair shares one Q.
        if theta <= PI / 2.0 || theta >= PI {
            continue;
        }
        let c = theta.cos();
        if q_count < MAX_BAND_SECTIONS {
            qs[q_count] = (1.0 / (-2.0 * c)) as f32;
            q_count += 1;
        }
    }

    if q_count > 0 {
        let mut idx = 0usize;
        for i in 1..q_count {
            if qs[i] > qs[idx] {
                idx = i;
            }
        }
        qs[idx] = (qs[idx] * (q_user / std::f32::consts::FRAC_1_SQRT_2)).clamp(0.05, 40.0);
    }

    let mut written = 0usize;
    if real_pole && written < MAX_BAND_SECTIONS {
        out[written] = first_order_cut(is_low_cut, f0, sr);
        written += 1;
    }
    for k in 0..q_count {
        if written >= MAX_BAND_SECTIONS {
            break;
        }
        out[written] = biquad_cut_f64(is_low_cut, f0 as f64, qs[k] as f64, sr as f64);
        written += 1;
    }
    written
}

fn solve_cholesky_17(a: &[[f64; 17]; 17], b: &[f64; 17]) -> [f64; 17] {
    const N: usize = 17;
    let mut l = [[0.0_f64; N]; N];
    for i in 0..N {
        for j in 0..=i {
            let mut s = 0.0_f64;
            for k in 0..j {
                s += l[i][k] * l[j][k];
            }
            if i == j {
                l[i][j] = (a[i][i] - s).max(1e-18).sqrt();
            } else {
                l[i][j] = (a[i][j] - s) / l[j][j];
            }
        }
    }
    let mut y = [0.0_f64; N];
    for i in 0..N {
        let mut s = 0.0_f64;
        for k in 0..i {
            s += l[i][k] * y[k];
        }
        y[i] = (b[i] - s) / l[i][i];
    }
    let mut x = [0.0_f64; N];
    for i in (0..N).rev() {
        let mut s = 0.0_f64;
        for k in (i + 1)..N {
            s += l[k][i] * x[k];
        }
        x[i] = (y[i] - s) / l[i][i];
    }
    x
}

/// Designs second-order sections for `params` at `sr` Hz into `out`, returning the active count.
fn design_sections_for(
    sr: f32,
    params: BandParams,
    out: &mut [SosCoeffs; MAX_BAND_SECTIONS],
) -> usize {
    *out = [SosCoeffs::IDENTITY; MAX_BAND_SECTIONS];

    let f0 = params.frequency_hz.clamp(10.0, (sr * 0.45).max(20.0));
    let q = params.q.clamp(0.025, 40.0);
    let gain = params.gain_db.clamp(-30.0, 30.0);
    let slope = params.slope_db_per_oct;
    let shape = params.shape;

    if shape == FilterShape::FlatTilt {
        return build_base_into(sr, shape, f0, q, gain, slope, out);
    }

    if shape.supports_brickwall() {
        if params.brickwall {
            return butterworth_cut(shape, BRICKWALL_POLES, f0, sr, q, out);
        }
        let poles_f = (slope as f64 / 6.0).clamp(0.0, 16.0);
        if poles_f < 1e-6 {
            return 0;
        }
        let n = poles_f.floor() as usize;
        let frac = poles_f - n as f64;
        if frac < 1e-4 {
            return butterworth_cut(shape, n, f0, sr, q, out);
        } else if frac > 1.0 - 1e-4 {
            return butterworth_cut(shape, n + 1, f0, sr, q, out);
        } else {
            let is_low_cut = shape == FilterShape::LowCut;
            let mut written = if n >= 1 {
                butterworth_cut(shape, n, f0, sr, q, out)
            } else {
                0
            };
            written += fractional_cut_cascade(
                is_low_cut,
                frac,
                f0 as f64,
                sr as f64,
                n >= 1,
                6,
                &mut out[written..],
            );
            return written.min(MAX_BAND_SECTIONS);
        }
    }

    // A zero slope means no filtering at all.
    if slope <= 1e-6 {
        return 0;
    }

    // Shelves and tilts: 6 dB/oct uses 1st-order, 6..12 blends 1st and 2nd order,
    // >= 12 dB/oct repeats 2nd-order stages with continuous gain split.
    if matches!(
        shape,
        FilterShape::LowShelf | FilterShape::HighShelf | FilterShape::TiltShelf
    ) {
        if slope <= 6.0 + 1e-4 {
            if shape == FilterShape::TiltShelf {
                return build_base_into(sr, shape, f0, q, gain, 6.0, out);
            } else {
                let mode = if shape == FilterShape::LowShelf {
                    ShelfMode::LowShelf
                } else {
                    ShelfMode::HighShelf
                };
                out[0] = first_order_shelf(mode, f0, gain, sr);
                return 1;
            }
        }
        if slope < 12.0 - 1e-4 {
            let t = ((slope - 6.0) / 6.0).clamp(0.0, 1.0);
            let g1 = gain * (1.0 - t);
            let g2 = gain * t;
            let first = if shape == FilterShape::TiltShelf {
                let mut tilt = Tilt::new(sr);
                tilt.set_tilt_gains(f0, 10.0_f32.powf(-g1 / 40.0), 10.0_f32.powf(g1 / 40.0));
                SosCoeffs::from_tuple(tilt.biquad_coefficients())
            } else {
                let mode = if shape == FilterShape::LowShelf {
                    ShelfMode::LowShelf
                } else {
                    ShelfMode::HighShelf
                };
                first_order_shelf(mode, f0, g1, sr)
            };
            let _ = build_base_into(sr, shape, f0, q, g2, 12.0, out);
            let second = out[0];
            out[0] = first;
            out[1] = second;
            return 2;
        }
    }

    if shape == FilterShape::Notch {
        let k_floor = ((slope / 12.0).floor().max(1.0) as usize).min(MAX_BAND_SECTIONS);
        let frac = (slope / 12.0 - k_floor as f32).clamp(0.0, 1.0);
        let _ = build_base_into(sr, shape, f0, q, 0.0, 12.0, out);
        let proto = out[0];
        for i in 0..k_floor {
            out[i] = proto;
        }
        let mut count = k_floor;
        if frac > 1e-4 && count < MAX_BAND_SECTIONS {
            out[count] = biquad_peaking_f64(f0 as f64, q as f64, (-24.0 * frac) as f64, sr as f64);
            count += 1;
        }
        return count;
    }

    if shape == FilterShape::AllPass {
        let k_floor = ((slope / 12.0).floor().max(1.0) as usize).min(MAX_BAND_SECTIONS);
        let frac = (slope / 12.0 - k_floor as f32).clamp(0.0, 1.0);
        let _ = build_base_into(sr, shape, f0, q, 0.0, 12.0, out);
        let proto = out[0];
        for i in 0..k_floor {
            out[i] = proto;
        }
        let mut count = k_floor;
        if frac >= 0.5 && count < MAX_BAND_SECTIONS {
            out[count] = first_order_allpass(f0 as f64, sr as f64);
            count += 1;
        }
        return count;
    }

    if shape == FilterShape::BandPass {
        if (slope - 12.0).abs() <= 1e-4 {
            return build_base_into(sr, shape, f0, q, gain, 12.0, out);
        }
        let k_f = (slope / 12.0).clamp(0.0, 8.0);
        let k_floor = k_f.floor() as usize;
        let frac = (k_f - k_floor as f32).clamp(0.0, 1.0);
        let mut count = 0usize;
        if k_floor >= 1 {
            let _ = build_base_into(sr, shape, f0, q, gain, 12.0, out);
            let proto = out[0];
            for _ in 0..k_floor.min(MAX_BAND_SECTIONS) {
                out[count] = proto;
                count += 1;
            }
        }
        if frac > 1e-4 && count + 4 <= MAX_BAND_SECTIONS {
            let start = count;
            count += fractional_cut_cascade(
                true,
                frac as f64,
                f0 as f64,
                sr as f64,
                k_floor >= 1,
                2,
                &mut out[count..],
            );
            count += fractional_cut_cascade(
                false,
                frac as f64,
                f0 as f64,
                sr as f64,
                k_floor >= 1,
                2,
                &mut out[count..],
            );
            let mut mag_f0 = 1.0_f64;
            for sec in &out[start..count] {
                let (m, _) = sec.response_at(f0 as f64, sr as f64);
                mag_f0 *= m;
            }
            if mag_f0 > 1e-12 && count > start {
                out[start].b0 /= mag_f0;
                out[start].b1 /= mag_f0;
                out[start].b2 /= mag_f0;
            }
        }
        return count;
    }

    // Bell and shelves/tilts at or above 12 dB/oct: continuous stage count + gain split.
    let k_f = (slope / 12.0).clamp(1.0, 8.0);
    let k_floor = k_f.floor() as usize;
    let frac = k_f - k_floor as f32;
    if frac < 1e-4 {
        let per_stage = gain / k_floor as f32;
        build_repeated_into(sr, shape, f0, q, k_floor, per_stage, k_f, slope, out)
    } else {
        let per_stage = gain / k_f;
        let count = build_repeated_into(sr, shape, f0, q, k_floor, per_stage, k_f, slope, out);
        if count < MAX_BAND_SECTIONS {
            let q_eff = (q * k_f.sqrt()).clamp(0.025, 40.0);
            let mut extra_buf = [SosCoeffs::IDENTITY; MAX_BAND_SECTIONS];
            let _ = build_base_into(sr, shape, f0, q_eff, per_stage * frac, slope, &mut extra_buf);
            out[count] = extra_buf[0];
            count + 1
        } else {
            count
        }
    }
}

fn build_repeated_into(
    sr: f32,
    shape: FilterShape,
    f0: f32,
    q: f32,
    k: usize,
    gain_db_in: f32,
    k_eff: f32,
    slope_hint: f32,
    out: &mut [SosCoeffs; MAX_BAND_SECTIONS],
) -> usize {
    let q_eff = if uses_gain(shape) && k_eff > 1.0 {
        (q * k_eff.sqrt()).clamp(0.025, 40.0)
    } else {
        q
    };
    let active = build_base_into(sr, shape, f0, q_eff, gain_db_in, slope_hint, out);
    let reps = k.min(MAX_BAND_SECTIONS);
    if active == 1 {
        let proto = out[0];
        for i in 0..reps {
            out[i] = proto;
        }
        reps
    } else {
        active
    }
}

fn build_base_into(
    sr: f32,
    shape: FilterShape,
    f0: f32,
    q: f32,
    gain_db_in: f32,
    slope_hint: f32,
    out: &mut [SosCoeffs; MAX_BAND_SECTIONS],
) -> usize {
    let f0 = f0.clamp(10.0, (sr * 0.45).max(20.0));
    let q = q.clamp(0.025, 40.0);
    let gain_db = gain_db_in.clamp(-30.0, 30.0);

    match shape {
        FilterShape::Bell => {
            out[0] = biquad_peaking_f64(f0 as f64, q as f64, gain_db as f64, sr as f64);
            1
        }
        FilterShape::LowShelf => {
            out[0] = biquad_shelf_f64(ShelfMode::LowShelf, f0 as f64, gain_db as f64, q as f64, sr as f64);
            1
        }
        FilterShape::HighShelf => {
            out[0] = biquad_shelf_f64(ShelfMode::HighShelf, f0 as f64, gain_db as f64, q as f64, sr as f64);
            1
        }
        FilterShape::LowCut => {
            out[0] = biquad_cut_f64(true, f0 as f64, q as f64, sr as f64);
            1
        }
        FilterShape::HighCut => {
            out[0] = biquad_cut_f64(false, f0 as f64, q as f64, sr as f64);
            1
        }
        FilterShape::Notch => {
            out[0] = biquad_notch_f64(f0 as f64, q as f64, sr as f64);
            1
        }
        FilterShape::BandPass => {
            out[0] = biquad_bandpass_f64(f0 as f64, q as f64, sr as f64);
            1
        }
        FilterShape::AllPass => {
            out[0] = biquad_allpass_f64(f0 as f64, q as f64, sr as f64);
            1
        }
        FilterShape::TiltShelf => {
            if slope_hint <= 6.0 {
                let mut tilt = Tilt::new(sr);
                let g_lin = 10.0_f32.powf(gain_db / 40.0);
                let low_lin = 10.0_f32.powf(-gain_db / 40.0);
                tilt.set_tilt_gains(f0, low_lin, g_lin);
                out[0] = SosCoeffs::from_tuple(tilt.biquad_coefficients());
            } else {
                let mut sec = biquad_shelf_f64(
                    ShelfMode::HighShelf,
                    f0 as f64,
                    gain_db as f64,
                    q as f64,
                    sr as f64,
                );
                // Shift HighShelf by -gain_db/2 so DC = -gain_db/2, pivot = 0 dB, Nyquist = +gain_db/2.
                let shift = 10.0_f64.powf(-(gain_db as f64) / 40.0);
                sec.b0 *= shift;
                sec.b1 *= shift;
                sec.b2 *= shift;
                out[0] = sec;
            }
            1
        }
        FilterShape::FlatTilt => {
            if gain_db.abs() < 1e-6 {
                out[0] = SosCoeffs::IDENTITY;
                return 1;
            }
            // Zero-allocation Gauss-Newton bilinear-dewarped 16-section (8 biquads)
            // first-order cascade matching gain_db * log10(f / f0) across 20 Hz..20 kHz.
            const ORDER_M: usize = 16;
            const NUM_BIQUADS: usize = 8;
            const GRID_N: usize = 48;
            const P: usize = ORDER_M + 1;

            let sr64 = sr as f64;
            let alpha = (gain_db as f64 / 20.0).clamp(-1.5, 1.5);
            let f_lo = 15.0_f64.min(0.02 * sr64);
            let f_hi = (20_000.0_f64.min(0.45 * sr64)).max(f_lo * 2.0);
            let w_lo = (PI * 5.0_f64.min(0.01 * sr64) / sr64).tan();
            let w_hi = (PI * 0.475).tan();
            let r = (w_hi / w_lo).powf(1.0 / (ORDER_M as f64));

            let mut wk = [0.0_f64; ORDER_M];
            for k in 0..ORDER_M {
                wk[k] = w_lo * r.powf(k as f64 + 0.5);
            }

            let mut ws = [0.0_f64; GRID_N];
            let mut target = [0.0_f64; GRID_N];
            let f0_64 = (f0 as f64).max(1.0);
            for i in 0..GRID_N {
                let f = f_lo * (f_hi / f_lo).powf(i as f64 / ((GRID_N - 1) as f64));
                ws[i] = (PI * f / sr64).tan();
                target[i] = alpha * (f / f0_64).ln();
            }

            let mut g = [(alpha * r.ln()).clamp(-2.5, 2.5); ORDER_M];
            let mut c = 0.0_f64;

            for _ in 0..4 {
                let mut a = [[0.0_f64; P]; P];
                let mut rhs = [0.0_f64; P];
                for j in 0..ORDER_M {
                    a[j][j] = 1e-4;
                }
                a[ORDER_M][ORDER_M] = 1e-9;

                for i in 0..GRID_N {
                    let w2 = ws[i] * ws[i];
                    let mut val = c;
                    let mut jac = [0.0_f64; P];
                    jac[ORDER_M] = 1.0;

                    for k in 0..ORDER_M {
                        let ek = g[k].exp();
                        let wk2 = wk[k] * wk[k];
                        let tz2 = wk2 / ek;
                        let tp2 = wk2 * ek;
                        val += 0.5 * ((tz2 + w2) / (tp2 + w2)).ln() + g[k];
                        jac[k] = 0.5 * (w2 / (tz2 + w2) + w2 / (tp2 + w2));
                    }

                    let res = target[i] - val;
                    for row in 0..P {
                        rhs[row] += jac[row] * res;
                        for col in row..P {
                            a[row][col] += jac[row] * jac[col];
                        }
                    }
                }

                for row in 0..P {
                    for col in 0..row {
                        a[row][col] = a[col][row];
                    }
                }

                let lam = 2e-3_f64;
                for k in 0..(ORDER_M - 1) {
                    a[k][k] += lam;
                    a[k + 1][k + 1] += lam;
                    a[k][k + 1] -= lam;
                    a[k + 1][k] -= lam;
                    let diff = g[k] - g[k + 1];
                    rhs[k] -= lam * diff;
                    rhs[k + 1] += lam * diff;
                }

                let step = solve_cholesky_17(&a, &rhs);
                for k in 0..ORDER_M {
                    g[k] = (g[k] + step[k]).clamp(-2.5, 2.5);
                }
                c += step[ORDER_M];
            }

            let mut c0 = [0.0_f64; ORDER_M];
            let mut c1 = [0.0_f64; ORDER_M];
            let mut d1 = [0.0_f64; ORDER_M];

            for k in 0..ORDER_M {
                let tz = wk[k] * (-0.5 * g[k]).exp();
                let tp = wk[k] * (0.5 * g[k]).exp();
                let norm = tp / (tz * (tp + 1.0));
                c0[k] = norm * (tz + 1.0);
                c1[k] = norm * (tz - 1.0);
                d1[k] = (tp - 1.0) / (tp + 1.0);
            }

            let mut mag_at_f0 = 1.0_f64;
            for i in 0..NUM_BIQUADS {
                let a = 2 * i;
                let b = a + 1;
                let sec = SosCoeffs {
                    b0: c0[a] * c0[b],
                    b1: c0[a] * c1[b] + c1[a] * c0[b],
                    b2: c1[a] * c1[b],
                    a1: d1[a] + d1[b],
                    a2: d1[a] * d1[b],
                };
                let (m, _) = sec.response_at(f0 as f64, sr64);
                mag_at_f0 *= m;
                out[i] = sec;
            }
            if mag_at_f0 > 1e-12 {
                out[0].b0 /= mag_at_f0;
                out[0].b1 /= mag_at_f0;
                out[0].b2 /= mag_at_f0;
            }
            NUM_BIQUADS
        }
    }
}

/// Result of rebuilding a [`FilterChain`] in place for a new sample rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampleRateChange {
    pub old_latency_samples: usize,
    pub new_latency_samples: usize,
    pub latency_changed: bool,
}

/// One configurable filter band supporting all 10 [`FilterShape`]s.
#[derive(Debug, Clone, Copy)]
pub struct FilterBand {
    enabled: bool,
    sample_rate: f32,
    shape: FilterShape,
    frequency_hz: f32,
    gain_db: f32,
    q: f32,
    slope_db_per_oct: f32,
    brickwall: bool,
    gain_q_interaction: bool,
    placement: ChannelPlacement,
    dynamics: BandDynamics,
    auto_thr_db: f32,
    auto_thr_coef: f32,
    sections: [SosCoeffs; MAX_BAND_SECTIONS],
    active_sections: usize,
    state_l: [SosState; MAX_BAND_SECTIONS],
    state_r: [SosState; MAX_BAND_SECTIONS],
    coeff_updates: u64,
    // Phase 5: per-band dynamics, lookahead, solo & audition
    det_sections: [SosCoeffs; 4],
    det_active: usize,
    det_state_l: [SosState; 4],
    det_state_r: [SosState; 4],
    solo_sections: [SosCoeffs; 2],
    solo_active: usize,
    solo_state_l: [SosState; 2],
    solo_state_r: [SosState; 2],
    rms_coef: f32,
    attack_coef: f32,
    release_coef: f32,
    knee_half_db: f32,
    knee_inv: f32,
    rms_state_l: f32,
    rms_state_r: f32,
    peak_env_l: f32,
    peak_env_r: f32,
    dyn_gain_l_db: f32,
    dyn_gain_r_db: f32,
    det_level_db: f32,
    tpt_g_base: f32,
    dyn_svf_l: [f32; 2],
    dyn_svf_r: [f32; 2],
    lookahead_samples: usize,
    la_buf_l: [f32; MAX_LOOKAHEAD_SAMPLES],
    la_buf_r: [f32; MAX_LOOKAHEAD_SAMPLES],
    la_write: usize,
    solo: bool,
    audition_trigger: bool,
    has_processed: bool,
    fade: f32,
    fade_target: f32,
    fade_step: f32,
    ramp_start: BandParams,
    ramp_target: BandParams,
    ramp_pos: usize,
    ramp_len: usize,
    chunk_start: [SosCoeffs; MAX_BAND_SECTIONS],
    chunk_end: [SosCoeffs; MAX_BAND_SECTIONS],
    chunk_active: usize,
    chunk_end_active: usize,
    chunk_start_pos: usize,
    chunk_end_pos: usize,
    ramp_coeffs: [SosCoeffs; MAX_BAND_SECTIONS],
}

impl Default for FilterBand {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl FilterBand {
    /// Creates an enabled [`FilterShape::Bell`] band at `1000 Hz`, `0 dB`, `Q = 0.70710678`.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let initial_params = BandParams {
            shape: FilterShape::Bell,
            frequency_hz: 1_000.0,
            gain_db: 0.0,
            q: std::f32::consts::FRAC_1_SQRT_2,
            slope_db_per_oct: 12.0,
            brickwall: false,
        };
        let mut band = Self {
            enabled: true,
            sample_rate: sr,
            shape: FilterShape::Bell,
            frequency_hz: 1_000.0,
            gain_db: 0.0,
            q: std::f32::consts::FRAC_1_SQRT_2,
            slope_db_per_oct: 12.0,
            brickwall: false,
            gain_q_interaction: false,
            placement: ChannelPlacement::Stereo,
            dynamics: BandDynamics::default(),
            auto_thr_db: -24.0,
            auto_thr_coef: (-1.0 / (0.8 * sr)).exp(),
            sections: [SosCoeffs::IDENTITY; MAX_BAND_SECTIONS],
            active_sections: 1,
            state_l: [SosState::default(); MAX_BAND_SECTIONS],
            state_r: [SosState::default(); MAX_BAND_SECTIONS],
            coeff_updates: 0,
            det_sections: [SosCoeffs::IDENTITY; 4],
            det_active: 0,
            det_state_l: [SosState::default(); 4],
            det_state_r: [SosState::default(); 4],
            solo_sections: [SosCoeffs::IDENTITY; 2],
            solo_active: 0,
            solo_state_l: [SosState::default(); 2],
            solo_state_r: [SosState::default(); 2],
            rms_coef: 0.0,
            attack_coef: 0.0,
            release_coef: 0.0,
            knee_half_db: 0.0,
            knee_inv: 0.0,
            rms_state_l: 0.0,
            rms_state_r: 0.0,
            peak_env_l: 0.0,
            peak_env_r: 0.0,
            dyn_gain_l_db: 0.0,
            dyn_gain_r_db: 0.0,
            det_level_db: -144.0,
            tpt_g_base: 0.0,
            dyn_svf_l: [0.0; 2],
            dyn_svf_r: [0.0; 2],
            lookahead_samples: 0,
            la_buf_l: [0.0; MAX_LOOKAHEAD_SAMPLES],
            la_buf_r: [0.0; MAX_LOOKAHEAD_SAMPLES],
            la_write: 0,
            solo: false,
            audition_trigger: false,
            has_processed: false,
            fade: 1.0,
            fade_target: 1.0,
            fade_step: fade_step_for_sr(sr),
            ramp_start: initial_params,
            ramp_target: initial_params,
            ramp_pos: 0,
            ramp_len: 0,
            chunk_start: [SosCoeffs::IDENTITY; MAX_BAND_SECTIONS],
            chunk_end: [SosCoeffs::IDENTITY; MAX_BAND_SECTIONS],
            chunk_active: 1,
            chunk_end_active: 1,
            chunk_start_pos: 0,
            chunk_end_pos: 0,
            ramp_coeffs: [SosCoeffs::IDENTITY; MAX_BAND_SECTIONS],
        };
        band.update_coefficients();
        band.snap_ramp();
        band
    }

    /// Number of times this band's coefficients were prepared/rebuilt.
    #[inline]
    pub fn coeff_updates(&self) -> u64 {
        self.coeff_updates
    }

    /// Rebuilds the cached coefficients from the current parameters.
    #[inline]
    pub fn prepare_coefficients(&mut self) {
        self.update_coefficients();
    }

    /// Updates shape, frequency, gain and Q in one call, rebuilding coefficients once.
    pub fn configure(&mut self, shape: FilterShape, frequency_hz: f32, gain_db: f32, q: f32) {
        let max_f = (self.sample_rate * 0.45).max(20.0);
        let new_f = sanitize(frequency_hz, 1_000.0, 10.0, max_f);
        let new_g = sanitize(gain_db, 0.0, -30.0, 30.0);
        let new_q = sanitize(q, std::f32::consts::FRAC_1_SQRT_2, 0.025, 40.0);
        let mut changed = self.shape != shape
            || self.frequency_hz.to_bits() != new_f.to_bits()
            || self.gain_db.to_bits() != new_g.to_bits()
            || self.q.to_bits() != new_q.to_bits();

        if self.shape != shape {
            self.shape = shape;
            let lo = shape.min_slope_db_per_oct();
            let hi = shape.max_slope_db_per_oct();
            let mut slope = self.slope_db_per_oct.clamp(lo, hi);
            let buildable = shape.buildable_slopes();
            if !buildable.is_empty() && !buildable.iter().any(|&s| (s - slope).abs() <= 1e-6) {
                slope = 12.0_f32.clamp(lo, hi);
            }
            self.slope_db_per_oct = slope;
            if !shape.supports_brickwall() {
                self.brickwall = false;
            }
            changed = true;
        }
        self.frequency_hz = new_f;
        self.gain_db = new_g;
        self.q = new_q;
        if changed {
            self.update_coefficients();
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        self.fade_target = if enabled { 1.0 } else { 0.0 };
        if !self.has_processed {
            self.fade = self.fade_target;
        }
    }

    /// Current enable/disable crossfade level in `0.0..=1.0`.
    #[inline]
    pub fn fade(&self) -> f32 {
        self.fade
    }

    /// Immediately finishes any active parameter ramp and snaps fade to its target.
    pub fn snap_ramp(&mut self) {
        let target = self.current_params();
        self.ramp_start = target;
        self.ramp_target = target;
        self.ramp_pos = 0;
        self.ramp_len = 0;
        self.chunk_start = self.sections;
        self.chunk_end = self.sections;
        self.chunk_active = self.active_sections;
        self.chunk_end_active = self.active_sections;
        self.chunk_start_pos = 0;
        self.chunk_end_pos = 0;
        self.ramp_coeffs = self.sections;
        self.fade = self.fade_target;
    }

    #[inline]
    pub fn shape(&self) -> FilterShape {
        self.shape
    }

    pub fn set_shape(&mut self, shape: FilterShape) {
        if self.shape != shape {
            self.shape = shape;
            let lo = shape.min_slope_db_per_oct();
            let hi = shape.max_slope_db_per_oct();
            let mut slope = self.slope_db_per_oct.clamp(lo, hi);
            // A slope the new shape cannot build falls back to the 12 dB/oct default.
            let buildable = shape.buildable_slopes();
            if !buildable.is_empty() && !buildable.iter().any(|&s| (s - slope).abs() <= 1e-6) {
                slope = 12.0_f32.clamp(lo, hi);
            }
            self.slope_db_per_oct = slope;
            if !shape.supports_brickwall() {
                self.brickwall = false;
            }
            self.update_coefficients();
        }
    }

    #[inline]
    pub fn frequency_hz(&self) -> f32 {
        self.frequency_hz
    }

    pub fn set_frequency_hz(&mut self, hz: f32) {
        let max_f = (self.sample_rate * 0.45).max(20.0);
        let next = sanitize(hz, 1_000.0, 10.0, max_f);
        if next.to_bits() != self.frequency_hz.to_bits() {
            self.frequency_hz = next;
            self.update_coefficients();
        }
    }

    #[inline]
    pub fn gain_db(&self) -> f32 {
        self.gain_db
    }

    pub fn set_gain_db(&mut self, gain_db: f32) {
        let next = sanitize(gain_db, 0.0, -30.0, 30.0);
        if next.to_bits() != self.gain_db.to_bits() {
            self.gain_db = next;
            self.update_coefficients();
        }
    }

    #[inline]
    pub fn q(&self) -> f32 {
        self.q
    }

    pub fn set_q(&mut self, q: f32) {
        let next = sanitize(q, std::f32::consts::FRAC_1_SQRT_2, 0.025, 40.0);
        if next.to_bits() != self.q.to_bits() {
            self.q = next;
            self.update_coefficients();
        }
    }

    /// Sets `Q` from bandwidth in octaves (`Q = 1 / (2 * sinh(ln(2)/2 * BW))`).
    pub fn set_bandwidth_octaves(&mut self, bw_oct: f32) {
        let bw = sanitize(bw_oct, 1.0, 0.05, 8.0) as f64;
        let q = 1.0 / (2.0 * (0.5 * LN_2 * bw).sinh());
        self.set_q(q as f32);
    }

    /// Current bandwidth in octaves derived from `Q`.
    pub fn bandwidth_octaves(&self) -> f32 {
        let q = (self.q as f64).max(0.025);
        ((2.0 / LN_2) * (1.0 / (2.0 * q)).asinh()) as f32
    }

    #[inline]
    pub fn slope_db_per_oct(&self) -> f32 {
        self.slope_db_per_oct
    }

    /// Sets the filter slope in dB/oct.
    ///
    /// Accepted range is the shape's minimum (0 for cuts and band pass, 6 for
    /// shelves and tilts, 12 for bell, notch and all pass) up to
    /// [`MAX_SLOPE_DB_PER_OCT`]. Shapes with a fixed slope set
    /// ([`buildable_slopes`](FilterShape::buildable_slopes)) reject anything
    /// outside that set.
    ///
    /// The requested value is quantised to the nearest order the cascade can
    /// actually build — 6 dB steps for cuts, 12 dB steps for repeated shapes —
    /// and [`slope_db_per_oct`](Self::slope_db_per_oct) reports the value that
    /// was applied, never the one that was asked for.
    ///
    /// Out-of-range and fixed-slope requests are rejected without mutating
    /// state, and the error reports the value that was asked for.
    pub fn set_slope_db_per_oct(&mut self, slope: f32) -> Result<(), FilterBandError> {
        let unsupported = FilterBandError::UnsupportedSlope {
            shape: self.shape,
            slope_db_per_oct: slope,
        };
        if !slope.is_finite() {
            return Err(unsupported);
        }
        let lo = self.shape.min_slope_db_per_oct();
        let hi = self.shape.max_slope_db_per_oct();
        if slope < lo - 1e-4 || slope > hi + 1e-4 {
            return Err(unsupported);
        }
        let buildable = self.shape.buildable_slopes();
        if !buildable.is_empty() && !buildable.iter().any(|&s| (s - slope).abs() <= 1e-6) {
            return Err(unsupported);
        }
        let next_slope = slope.clamp(lo, hi);
        if next_slope.to_bits() != self.slope_db_per_oct.to_bits() {
            self.slope_db_per_oct = next_slope;
            self.update_coefficients();
        }
        Ok(())
    }

    /// Whether the brickwall setting is on (cut shapes only).
    #[inline]
    pub fn brickwall(&self) -> bool {
        self.brickwall
    }

    /// Turns the brickwall setting on or off.
    ///
    /// Brickwall overrides the slope with [`BRICKWALL_POLES`] poles. Only
    /// [`FilterShape::LowCut`] and [`FilterShape::HighCut`] accept it.
    pub fn set_brickwall(&mut self, on: bool) -> Result<(), FilterBandError> {
        if on && !self.shape.supports_brickwall() {
            return Err(FilterBandError::BrickwallUnsupported { shape: self.shape });
        }
        if self.brickwall != on {
            self.brickwall = on;
            self.update_coefficients();
        }
        Ok(())
    }

    #[inline]
    pub fn placement(&self) -> ChannelPlacement {
        self.placement
    }

    pub fn set_placement(&mut self, placement: ChannelPlacement) {
        self.placement = placement;
    }

    #[inline]
    pub fn gain_q_interaction(&self) -> bool {
        self.gain_q_interaction
    }

    pub fn set_gain_q_interaction(&mut self, enabled: bool) {
        if self.gain_q_interaction != enabled {
            self.gain_q_interaction = enabled;
            self.update_coefficients();
        }
    }

    #[inline]
    pub fn dynamics(&self) -> &BandDynamics {
        &self.dynamics
    }

    /// Configures per-band dynamics (real-time safe once constructed).
    pub fn set_dynamics(&mut self, mut dynamics: BandDynamics) -> Result<(), FilterBandError> {
        dynamics.threshold_db = sanitize(dynamics.threshold_db, -18.0, -90.0, 24.0);
        dynamics.ratio = sanitize(dynamics.ratio, 3.0, 1.0, 20.0);
        dynamics.range_db = sanitize(dynamics.range_db, 12.0, 0.0, 30.0);
        dynamics.knee_db = sanitize(dynamics.knee_db, 6.0, 0.0, 24.0);
        dynamics.floor_db = sanitize(dynamics.floor_db, -60.0, -120.0, 0.0);
        dynamics.attack_ms = sanitize(dynamics.attack_ms, 10.0, 0.05, 1000.0);
        dynamics.release_ms = sanitize(dynamics.release_ms, 100.0, 0.5, 5000.0);
        dynamics.rms_window_ms = sanitize(dynamics.rms_window_ms, 10.0, 0.1, 500.0);
        dynamics.lookahead_ms = sanitize(dynamics.lookahead_ms, 0.0, 0.0, 50.0);
        if let TriggerRange::Custom { low_hz, high_hz } = dynamics.trigger_range {
            let max_f = (self.sample_rate * 0.45).max(20.0);
            let lo = sanitize(low_hz, 20.0, 10.0, max_f);
            let hi = sanitize(high_hz, max_f, lo.max(10.0), max_f);
            dynamics.trigger_range = TriggerRange::Custom {
                low_hz: lo,
                high_hz: hi,
            };
        }
        self.dynamics = dynamics;
        self.update_dynamics_state();
        Ok(())
    }

    pub fn set_trigger_source(&mut self, source: TriggerSource) {
        self.dynamics.trigger_source = source;
    }

    pub fn set_detector_topology(&mut self, topology: DetectorTopology) {
        self.dynamics.detector = topology;
    }

    pub fn set_rms_window_ms(&mut self, ms: f32) {
        self.dynamics.rms_window_ms = sanitize(ms, 10.0, 0.1, 500.0);
        self.update_dynamics_state();
    }

    pub fn set_lookahead_ms(&mut self, ms: f32) {
        self.dynamics.lookahead_ms = sanitize(ms, 0.0, 0.0, 50.0);
        self.update_dynamics_state();
    }

    pub fn set_trigger_range(&mut self, range: TriggerRange) {
        self.dynamics.trigger_range = match range {
            TriggerRange::Band => TriggerRange::Band,
            TriggerRange::Custom { low_hz, high_hz } => {
                let max_f = (self.sample_rate * 0.45).max(20.0);
                let lo = sanitize(low_hz, 20.0, 10.0, max_f);
                let hi = sanitize(high_hz, max_f, lo.max(10.0), max_f);
                TriggerRange::Custom {
                    low_hz: lo,
                    high_hz: hi,
                }
            }
        };
        self.update_dynamics_state();
    }

    #[inline]
    pub fn is_solo(&self) -> bool {
        self.solo
    }

    pub fn set_solo(&mut self, solo: bool) {
        self.solo = solo;
    }

    #[inline]
    pub fn is_audition_trigger(&self) -> bool {
        self.audition_trigger
    }

    pub fn set_audition_trigger(&mut self, audition: bool) {
        self.audition_trigger = audition;
    }

    /// Current dynamic gain change in dB (left / main / mid channel).
    #[inline]
    pub fn gain_reduction_db(&self) -> f32 {
        self.dyn_gain_l_db
    }

    /// Current dynamic gain change in dB for the side channel in [`ChannelPlacement::MidSideSplit`].
    #[inline]
    pub fn gain_reduction_right_db(&self) -> f32 {
        self.dyn_gain_r_db
    }

    /// Current detector key level in dBFS.
    #[inline]
    pub fn detector_level_db(&self) -> f32 {
        self.det_level_db
    }

    #[inline]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let max_f = (sr * 0.45).max(20.0);
        let clamped_f = self.frequency_hz.clamp(10.0, max_f);
        if sr.to_bits() != self.sample_rate.to_bits()
            || clamped_f.to_bits() != self.frequency_hz.to_bits()
        {
            self.sample_rate = sr;
            self.frequency_hz = clamped_f;
            self.fade_step = fade_step_for_sr(sr);
            self.update_coefficients();
            self.snap_ramp();
        }
    }

    /// Prepared second-order sections currently active for this band.
    #[inline]
    pub fn active_sections(&self) -> &[SosCoeffs] {
        &self.sections[..self.active_sections]
    }

    /// Processing latency in samples (lookahead when dynamics are enabled, else `0`).
    #[inline]
    pub fn latency_samples(&self) -> usize {
        if self.enabled && self.dynamics.enabled {
            self.lookahead_samples
        } else {
            0
        }
    }

    /// Clears all internal filter, detector, envelope and lookahead state.
    pub fn reset(&mut self) {
        for s in &mut self.state_l {
            s.reset();
        }
        for s in &mut self.state_r {
            s.reset();
        }
        for s in &mut self.det_state_l {
            s.reset();
        }
        for s in &mut self.det_state_r {
            s.reset();
        }
        for s in &mut self.solo_state_l {
            s.reset();
        }
        for s in &mut self.solo_state_r {
            s.reset();
        }
        self.rms_state_l = 0.0;
        self.rms_state_r = 0.0;
        self.peak_env_l = 0.0;
        self.peak_env_r = 0.0;
        self.dyn_gain_l_db = 0.0;
        self.dyn_gain_r_db = 0.0;
        self.det_level_db = -144.0;
        self.dyn_svf_l = [0.0; 2];
        self.dyn_svf_r = [0.0; 2];
        self.la_buf_l.fill(0.0);
        self.la_buf_r.fill(0.0);
        self.la_write = 0;
        self.snap_ramp();
    }

    /// Evaluates the analytic complex frequency response of this band at `freq_hz`,
    /// returning `(magnitude_linear, phase_rad)`.
    pub fn response_at(&self, freq_hz: f64) -> (f64, f64) {
        if !self.enabled {
            return (1.0, 0.0);
        }
        let sr = self.sample_rate as f64;
        let mut mag = 1.0_f64;
        let mut phase = 0.0_f64;
        for sec in self.active_sections() {
            let (m, p) = sec.response_at(freq_hz, sr);
            mag *= m;
            phase += p;
        }
        (mag, phase)
    }

    /// Evaluates the analytic magnitude in dB at `freq_hz`.
    pub fn magnitude_db_at(&self, freq_hz: f64) -> f64 {
        let (mag, _) = self.response_at(freq_hz);
        20.0 * mag.max(1e-12).log10()
    }

    /// Evaluates analytic magnitude in dB across `freqs_hz` into `out_db` (zero-alloc).
    pub fn evaluate_magnitude_db(&self, freqs_hz: &[f64], out_db: &mut [f64]) {
        for (&f, dst) in freqs_hz.iter().zip(out_db.iter_mut()) {
            *dst = self.magnitude_db_at(f);
        }
    }

    /// Evaluates analytic `(magnitude_linear, phase_rad)` across `freqs_hz` (zero-alloc).
    pub fn evaluate_response(
        &self,
        freqs_hz: &[f64],
        out_mag: &mut [f64],
        out_phase_rad: &mut [f64],
    ) {
        for ((&f, dm), dp) in freqs_hz
            .iter()
            .zip(out_mag.iter_mut())
            .zip(out_phase_rad.iter_mut())
        {
            let (m, p) = self.response_at(f);
            *dm = m;
            *dp = p;
        }
    }

    #[inline]
    fn current_params(&self) -> BandParams {
        let eff_q = if self.gain_q_interaction && self.shape == FilterShape::Bell {
            (self.q * (1.0 + 0.045 * self.gain_db.abs())).clamp(0.025, 40.0)
        } else {
            self.q
        };
        BandParams {
            shape: self.shape,
            frequency_hz: self.frequency_hz,
            gain_db: self.gain_db,
            q: eff_q,
            slope_db_per_oct: self.slope_db_per_oct,
            brickwall: self.brickwall,
        }
    }

    #[inline]
    fn is_ramping(&self) -> bool {
        self.ramp_len > 0 && self.ramp_pos < self.ramp_len
    }

    fn active_interpolated_params(&self) -> BandParams {
        if !self.is_ramping() {
            return self.ramp_target;
        }
        interpolate_params(
            self.ramp_start,
            self.ramp_target,
            self.ramp_pos as f64 / self.ramp_len as f64,
        )
    }

    fn active_interpolated_coeffs(&self) -> ([SosCoeffs; MAX_BAND_SECTIONS], usize) {
        if !self.is_ramping() {
            return (self.sections, self.active_sections);
        }
        if self.ramp_pos <= self.chunk_start_pos || self.chunk_end_pos <= self.chunk_start_pos {
            return (self.chunk_start, self.chunk_active);
        }
        let frac = ((self.ramp_pos - self.chunk_start_pos) as f64
            / (self.chunk_end_pos - self.chunk_start_pos) as f64)
            .clamp(0.0, 1.0);
        let mut cur = [SosCoeffs::IDENTITY; MAX_BAND_SECTIONS];
        for (dst, (a, b)) in cur
            .iter_mut()
            .zip(self.chunk_start.iter().zip(self.chunk_end.iter()))
            .take(self.chunk_active)
        {
            *dst = lerp_sos(a, b, frac);
        }
        (cur, self.chunk_active)
    }

    /// Rebuilds every coefficient for the current shape, slope and brickwall setting.
    fn update_coefficients(&mut self) {
        let new_target = self.current_params();
        let start_params = if self.has_processed {
            self.active_interpolated_params()
        } else {
            new_target
        };
        let (start_coeffs, start_active) = if self.has_processed {
            self.active_interpolated_coeffs()
        } else {
            (self.sections, self.active_sections)
        };

        let mut target_sec = [SosCoeffs::IDENTITY; MAX_BAND_SECTIONS];
        let target_active = design_sections_for(self.sample_rate, new_target, &mut target_sec);
        self.coeff_updates = self.coeff_updates.wrapping_add(1);
        self.sections = target_sec;
        self.active_sections = target_active;

        let sr = self.sample_rate as f64;
        let f0 = (self.frequency_hz as f64).clamp(10.0, (sr * 0.45).max(20.0));
        self.tpt_g_base = (PI * f0 / sr).tan() as f32;
        self.update_dynamics_state();

        // A silent band has nothing to glide into: never processed, or faded out. Apply
        // the target at once so a disabled slot costs no design work while its values
        // move; the fade covers the moment it becomes audible again.
        let audible = self.has_processed && self.fade > 0.0;
        if !audible || start_params.eq_bits(&new_target) {
            self.ramp_start = new_target;
            self.ramp_target = new_target;
            self.ramp_pos = 0;
            self.ramp_len = 0;
            self.chunk_start = target_sec;
            self.chunk_end = target_sec;
            self.chunk_active = target_active;
            self.chunk_end_active = target_active;
            self.chunk_start_pos = 0;
            self.chunk_end_pos = 0;
            self.ramp_coeffs = target_sec;
        } else if start_params.shape != new_target.shape
            || start_params.brickwall != new_target.brickwall
        {
            // A shape or brickwall switch has no parameter meaning between the two ends,
            // so the in-between designs are not interpolations of anything. Hold both
            // designs and lerp between them across the whole ramp: the switch then takes
            // 10 ms instead of one 32-sample chunk, and no redesigns run.
            self.ramp_start = start_params;
            self.ramp_target = new_target;
            self.ramp_pos = 0;
            self.ramp_len = param_ramp_len(self.sample_rate);
            self.chunk_start = start_coeffs;
            self.chunk_end = target_sec;
            self.chunk_active = start_active.max(target_active);
            self.chunk_end_active = target_active;
            self.chunk_start_pos = 0;
            self.chunk_end_pos = self.ramp_len;
            self.ramp_coeffs = start_coeffs;
        } else {
            self.ramp_start = start_params;
            self.ramp_target = new_target;
            self.ramp_pos = 0;
            self.ramp_len = param_ramp_len(self.sample_rate);
            self.chunk_start = start_coeffs;
            self.chunk_end = start_coeffs;
            self.chunk_active = start_active;
            self.chunk_end_active = start_active;
            self.chunk_start_pos = 0;
            self.chunk_end_pos = 0;
            self.ramp_coeffs = start_coeffs;
        }
    }

    fn update_dynamics_state(&mut self) {
        let sr = self.sample_rate.max(1.0);
        let f0 = self.frequency_hz.clamp(10.0, (sr * 0.45).max(20.0));
        let q = self.q.clamp(0.025, 40.0);

        let rms_t = (self.dynamics.rms_window_ms * 0.001).max(1e-5);
        self.rms_coef = (-1.0 / (rms_t * sr)).exp();
        let atk_t = (self.dynamics.attack_ms * 0.001).max(1e-5);
        self.attack_coef = (-1.0 / (atk_t * sr)).exp();
        let rel_t = (self.dynamics.release_ms * 0.001).max(1e-5);
        self.release_coef = (-1.0 / (rel_t * sr)).exp();

        let width = self.dynamics.knee_db.clamp(0.0, 24.0);
        if width < 1e-5 {
            self.knee_half_db = 0.0;
            self.knee_inv = 0.0;
        } else {
            self.knee_half_db = width * 0.5;
            self.knee_inv = 1.0 / (2.0 * width);
        }

        let la = (self.dynamics.lookahead_ms as f64 * 0.001 * sr as f64).round() as usize;
        self.lookahead_samples = la.min(MAX_LOOKAHEAD_SAMPLES);

        // Detector filter sections
        self.det_sections = [SosCoeffs::IDENTITY; 4];
        self.det_active = 0;
        match self.dynamics.trigger_range {
            TriggerRange::Band => {
                self.det_sections[0] = match self.shape {
                    FilterShape::LowShelf | FilterShape::LowCut => {
                        biquad_cut_f64(false, f0 as f64, 0.7071, sr as f64)
                    }
                    FilterShape::HighShelf
                    | FilterShape::HighCut
                    | FilterShape::TiltShelf
                    | FilterShape::FlatTilt => biquad_cut_f64(true, f0 as f64, 0.7071, sr as f64),
                    FilterShape::Bell
                    | FilterShape::Notch
                    | FilterShape::BandPass
                    | FilterShape::AllPass => {
                        biquad_bandpass_f64(f0 as f64, q as f64, sr as f64)
                    }
                };
                self.det_active = 1;
            }
            TriggerRange::Custom { low_hz, high_hz } => {
                let mut count = 0usize;
                if low_hz > 10.0 {
                    let hp = biquad_cut_f64(true, low_hz as f64, 0.7071, sr as f64);
                    self.det_sections[count] = hp;
                    self.det_sections[count + 1] = hp;
                    count += 2;
                }
                if high_hz < sr * 0.45 && high_hz > low_hz.max(10.0) {
                    let lp = biquad_cut_f64(false, high_hz as f64, 0.7071, sr as f64);
                    self.det_sections[count] = lp;
                    self.det_sections[count + 1] = lp;
                    count += 2;
                }
                self.det_active = count;
            }
        }

        // Solo isolation filter sections
        let solo_sec = match self.shape {
            FilterShape::LowShelf | FilterShape::LowCut => {
                biquad_cut_f64(false, f0 as f64, 0.7071, sr as f64)
            }
            FilterShape::HighShelf
            | FilterShape::HighCut
            | FilterShape::TiltShelf
            | FilterShape::FlatTilt => biquad_cut_f64(true, f0 as f64, 0.7071, sr as f64),
            FilterShape::Bell
            | FilterShape::Notch
            | FilterShape::BandPass
            | FilterShape::AllPass => biquad_bandpass_f64(f0 as f64, q.max(0.7071) as f64, sr as f64),
        };
        self.solo_sections = [solo_sec, solo_sec];
        self.solo_active = 2;
    }

    #[inline]
    fn advance_ramp(&mut self) {
        if !self.is_ramping() {
            return;
        }
        if self.ramp_pos >= self.chunk_end_pos {
            self.chunk_start = self.chunk_end;
            let prev_active = self.chunk_end_active;
            self.chunk_start_pos = self.ramp_pos;
            let next_end = (self.ramp_pos + RAMP_CHUNK_SAMPLES).min(self.ramp_len);
            self.chunk_end_pos = next_end;
            if next_end >= self.ramp_len {
                self.chunk_end = self.sections;
                self.chunk_end_active = self.active_sections;
                self.chunk_active = prev_active.max(self.active_sections);
            } else {
                let t = next_end as f64 / self.ramp_len as f64;
                let interp = interpolate_params(self.ramp_start, self.ramp_target, t);
                let mut end_sec = [SosCoeffs::IDENTITY; MAX_BAND_SECTIONS];
                let end_active = design_sections_for(self.sample_rate, interp, &mut end_sec);
                self.coeff_updates = self.coeff_updates.wrapping_add(1);
                self.chunk_end = end_sec;
                self.chunk_end_active = end_active;
                self.chunk_active = prev_active.max(end_active);
            }
        }
        self.ramp_pos += 1;
        let span = (self.chunk_end_pos - self.chunk_start_pos).max(1) as f64;
        let frac = ((self.ramp_pos - self.chunk_start_pos) as f64 / span).clamp(0.0, 1.0);
        for i in 0..self.chunk_active {
            self.ramp_coeffs[i] = lerp_sos(&self.chunk_start[i], &self.chunk_end[i], frac);
        }
        if self.ramp_pos >= self.ramp_len {
            self.ramp_start = self.ramp_target;
            self.ramp_pos = 0;
            self.ramp_len = 0;
            self.chunk_start = self.sections;
            self.chunk_end = self.sections;
            self.chunk_active = self.active_sections;
            self.chunk_end_active = self.active_sections;
            self.chunk_start_pos = 0;
            self.chunk_end_pos = 0;
            self.ramp_coeffs = self.sections;
            for i in self.active_sections..MAX_BAND_SECTIONS {
                self.state_l[i].reset();
                self.state_r[i].reset();
            }
        }
    }

    #[inline(always)]
    fn advance_fade(&mut self) -> f32 {
        if self.fade != self.fade_target {
            let step = self.fade_step;
            let diff = self.fade_target - self.fade;
            if diff.abs() <= step * 1.5 && (diff.abs() - step).abs() < step * 0.5 {
                self.fade = self.fade_target;
            } else if diff > 0.0 {
                let next = self.fade + step;
                self.fade = if self.fade_target - next <= step * 0.5 {
                    self.fade_target
                } else {
                    next.min(self.fade_target)
                };
            } else {
                let next = self.fade - step;
                self.fade = if next - self.fade_target <= step * 0.5 {
                    self.fade_target
                } else {
                    next.max(self.fade_target)
                };
            }
            if self.fade == 0.0 {
                for s in &mut self.state_l {
                    s.reset();
                }
                for s in &mut self.state_r {
                    s.reset();
                }
                self.dyn_svf_l = [0.0; 2];
                self.dyn_svf_r = [0.0; 2];
                // Silent now: finish any ramp at once so no design work runs for audio
                // nobody hears. `update_coefficients` snaps while faded out, so the band
                // stays snappable until it is audible again.
                self.snap_ramp();
            }
        }
        self.fade
    }

    #[inline(always)]
    fn process_channel_l(&mut self, mut x: f64) -> f64 {
        if self.is_ramping() {
            for i in 0..self.chunk_active {
                x = self.state_l[i].process(x, &self.ramp_coeffs[i]);
            }
        } else {
            for i in 0..self.active_sections {
                x = self.state_l[i].process(x, &self.sections[i]);
            }
        }
        x
    }

    #[inline(always)]
    fn process_channel_r(&mut self, mut x: f64) -> f64 {
        if self.is_ramping() {
            for i in 0..self.chunk_active {
                x = self.state_r[i].process(x, &self.ramp_coeffs[i]);
            }
        } else {
            for i in 0..self.active_sections {
                x = self.state_r[i].process(x, &self.sections[i]);
            }
        }
        x
    }

    #[inline(always)]
    fn filter_detector_l(&mut self, mut x: f64) -> f32 {
        for i in 0..self.det_active {
            x = self.det_state_l[i].process(x, &self.det_sections[i]);
        }
        x as f32
    }

    #[inline(always)]
    fn filter_detector_r(&mut self, mut x: f64) -> f32 {
        for i in 0..self.det_active {
            x = self.det_state_r[i].process(x, &self.det_sections[i]);
        }
        x as f32
    }

    #[inline(always)]
    fn soft_delta(&self, delta: f32) -> f32 {
        if self.knee_half_db > 0.0 {
            if delta >= self.knee_half_db {
                delta
            } else if delta > -self.knee_half_db {
                let x = delta + self.knee_half_db;
                x * x * self.knee_inv
            } else {
                0.0
            }
        } else {
            delta.max(0.0)
        }
    }

    #[inline(always)]
    fn effective_threshold_db(&mut self, level_db: f32) -> f32 {
        if self.dynamics.auto_threshold {
            if level_db.is_finite() && level_db > -120.0 {
                self.auto_thr_db =
                    self.auto_thr_coef * self.auto_thr_db + (1.0 - self.auto_thr_coef) * level_db;
            }
            (self.auto_thr_db - 4.0).clamp(-90.0, 24.0)
        } else {
            self.dynamics.threshold_db
        }
    }

    #[inline(always)]
    fn compute_target_dyn_db(&mut self, level_db: f32) -> f32 {
        let thr_db = self.effective_threshold_db(level_db);
        match self.dynamics.mode {
            DynamicEqMode::Compress => {
                let slope = 1.0 - 1.0 / self.dynamics.ratio.max(1.0);
                let over = level_db - thr_db;
                -(self.soft_delta(over) * slope).min(self.dynamics.range_db)
            }
            DynamicEqMode::Expand => {
                let slope = (self.dynamics.ratio - 1.0).clamp(0.0, 4.0);
                let over = level_db - thr_db;
                (self.soft_delta(over) * slope).min(self.dynamics.range_db)
            }
            DynamicEqMode::UpwardCompress => {
                let slope = 1.0 - 1.0 / self.dynamics.ratio.max(1.0);
                let below = thr_db - level_db;
                let raw = (self.soft_delta(below) * slope).min(self.dynamics.range_db);
                let floor_range = 12.0;
                let taper = if level_db >= self.dynamics.floor_db {
                    1.0
                } else if level_db > self.dynamics.floor_db - floor_range {
                    (level_db - (self.dynamics.floor_db - floor_range)) / floor_range
                } else {
                    0.0
                };
                raw * taper
            }
            DynamicEqMode::DownwardExpand => {
                let slope = (self.dynamics.ratio - 1.0).clamp(0.0, 4.0);
                let below = thr_db - level_db;
                -(self.soft_delta(below) * slope).min(self.dynamics.range_db)
            }
        }
    }

    #[inline(always)]
    fn update_envelope(
        target: f32,
        current: &mut f32,
        attack_coef: f32,
        release_coef: f32,
    ) -> f32 {
        let coef = if target.abs() > current.abs() {
            attack_coef
        } else {
            release_coef
        };
        let next = coef * *current + (1.0 - coef) * target;
        *current = if !next.is_finite() || next.abs() < 1e-20 {
            0.0
        } else {
            next
        };
        *current
    }

    #[inline(always)]
    fn process_tpt_svf(
        state: &mut [f32; 2],
        v0: f32,
        g_base: f32,
        q: f32,
        total_gain_db: f32,
        shape: FilterShape,
    ) -> f32 {
        let amp = 10.0_f32.powf(total_gain_db.clamp(-30.0, 30.0) * 0.025);
        let (g, k, m0, m1, m2) = match shape {
            FilterShape::LowShelf => (g_base / amp.sqrt(), 1.0 / q, 1.0, (amp - 1.0) / q, amp * amp - 1.0),
            FilterShape::HighShelf => (
                g_base * amp.sqrt(),
                1.0 / q,
                amp * amp,
                (1.0 - amp) * amp / q,
                1.0 - amp * amp,
            ),
            _ => {
                let k = 1.0 / (q * amp);
                (g_base, k, 1.0, k * (amp * amp - 1.0), 0.0)
            }
        };
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = v0 - state[1];
        let v1 = a1 * state[0] + a2 * v3;
        let v2 = state[1] + a2 * state[0] + a3 * v3;
        let n1 = 2.0 * v1 - state[0];
        let n2 = 2.0 * v2 - state[1];
        state[0] = if !n1.is_finite() || n1.abs() < 1e-20 { 0.0 } else { n1 };
        state[1] = if !n2.is_finite() || n2.abs() < 1e-20 { 0.0 } else { n2 };
        m0 * v0 + m1 * v1 + m2 * v2
    }

    #[inline(always)]
    fn apply_dynamic_channel_l(&mut self, x: f64, dyn_gain_db: f32) -> f64 {
        let single_tpt = !self.brickwall
            && (self.slope_db_per_oct - 12.0).abs() <= 1e-4
            && matches!(
                self.shape,
                FilterShape::Bell | FilterShape::LowShelf | FilterShape::HighShelf
            );
        if single_tpt {
            let total = (self.gain_db + dyn_gain_db).clamp(-30.0, 30.0);
            Self::process_tpt_svf(&mut self.dyn_svf_l, x as f32, self.tpt_g_base, self.q, total, self.shape) as f64
        } else {
            let static_out = self.process_channel_l(x);
            if dyn_gain_db.abs() < 1e-4 && self.dyn_svf_l[0] == 0.0 && self.dyn_svf_l[1] == 0.0 {
                static_out
            } else {
                Self::process_tpt_svf(
                    &mut self.dyn_svf_l,
                    static_out as f32,
                    self.tpt_g_base,
                    self.q,
                    dyn_gain_db,
                    FilterShape::Bell,
                ) as f64
            }
        }
    }

    #[inline(always)]
    fn apply_dynamic_channel_r(&mut self, x: f64, dyn_gain_db: f32) -> f64 {
        let single_tpt = !self.brickwall
            && (self.slope_db_per_oct - 12.0).abs() <= 1e-4
            && matches!(
                self.shape,
                FilterShape::Bell | FilterShape::LowShelf | FilterShape::HighShelf
            );
        if single_tpt {
            let total = (self.gain_db + dyn_gain_db).clamp(-30.0, 30.0);
            Self::process_tpt_svf(&mut self.dyn_svf_r, x as f32, self.tpt_g_base, self.q, total, self.shape) as f64
        } else {
            let static_out = self.process_channel_r(x);
            if dyn_gain_db.abs() < 1e-4 && self.dyn_svf_r[0] == 0.0 && self.dyn_svf_r[1] == 0.0 {
                static_out
            } else {
                Self::process_tpt_svf(
                    &mut self.dyn_svf_r,
                    static_out as f32,
                    self.tpt_g_base,
                    self.q,
                    dyn_gain_db,
                    FilterShape::Bell,
                ) as f64
            }
        }
    }

    #[inline(always)]
    fn push_lookahead(&mut self, left: f32, right: f32) -> (f32, f32) {
        let n = self.lookahead_samples;
        if n == 0 {
            return (left, right);
        }
        let idx = self.la_write;
        let out_l = self.la_buf_l[idx];
        let out_r = self.la_buf_r[idx];
        self.la_buf_l[idx] = left;
        self.la_buf_r[idx] = right;
        self.la_write = if idx + 1 >= n { 0 } else { idx + 1 };
        (out_l, out_r)
    }

    /// Processes a stereo sample pair through this band according to [`ChannelPlacement`].
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        self.process_stereo_with_sidechain(left, right, left, right)
    }

    /// Processes a stereo sample pair with an explicit external sidechain key pair.
    #[inline]
    pub fn process_stereo_with_sidechain(
        &mut self,
        left: f32,
        right: f32,
        sc_left: f32,
        sc_right: f32,
    ) -> (f32, f32) {
        self.has_processed = true;
        let fade = self.advance_fade();
        if fade == 0.0 {
            if self.is_ramping() {
                self.advance_ramp();
            }
            return (left, right);
        }
        self.advance_ramp();

        let (dry_l, dry_r, wet_l, wet_r) = if !self.dynamics.enabled {
            let (wl, wr) = match self.placement {
                ChannelPlacement::Stereo => {
                    let l = self.process_channel_l(sanitize_sample(left)) as f32;
                    let r = self.process_channel_r(sanitize_sample(right)) as f32;
                    (l, r)
                }
                ChannelPlacement::Left => {
                    let l = self.process_channel_l(sanitize_sample(left)) as f32;
                    (l, right)
                }
                ChannelPlacement::Right => {
                    let r = self.process_channel_r(sanitize_sample(right)) as f32;
                    (left, r)
                }
                ChannelPlacement::Mid => {
                    let l = sanitize_sample(left);
                    let r = sanitize_sample(right);
                    let m = self.process_channel_l(0.5 * (l + r));
                    if l == -r && m == 0.0 {
                        (left, right)
                    } else {
                        let s = 0.5 * (l - r);
                        ((m + s) as f32, (m - s) as f32)
                    }
                }
                ChannelPlacement::Side => {
                    let l = sanitize_sample(left);
                    let r = sanitize_sample(right);
                    let m = 0.5 * (l + r);
                    let s = self.process_channel_r(0.5 * (l - r));
                    if l == r && s == 0.0 {
                        (left, right)
                    } else {
                        ((m + s) as f32, (m - s) as f32)
                    }
                }
                ChannelPlacement::MidSideSplit => {
                    let l = sanitize_sample(left);
                    let r = sanitize_sample(right);
                    let m = self.process_channel_l(0.5 * (l + r));
                    let s = self.process_channel_r(0.5 * (l - r));
                    ((m + s) as f32, (m - s) as f32)
                }
            };
            (left, right, wl, wr)
        } else {
            // Dynamic path: detector reads undelayed key, audio path uses lookahead delay.
            let (kl_raw, kr_raw) = match self.dynamics.trigger_source {
                TriggerSource::Main => (sanitize_sample(left), sanitize_sample(right)),
                TriggerSource::Sidechain => (sanitize_sample(sc_left), sanitize_sample(sc_right)),
            };
            let (aud_l, aud_r) = self.push_lookahead(left, right);

            let rms_c = self.rms_coef;
            let atk_c = self.attack_coef;
            let rel_c = self.release_coef;
            let is_peak = self.dynamics.detector == DetectorTopology::Peak;

            let (wl, wr) = match self.placement {
                ChannelPlacement::Stereo => {
                    let dl = self.filter_detector_l(kl_raw);
                    let dr = self.filter_detector_r(kr_raw);
                    let level_lin = if is_peak {
                        let p = dl.abs().max(dr.abs());
                        self.peak_env_l = if p >= self.peak_env_l {
                            p
                        } else {
                            (self.peak_env_l * rel_c).max(0.0)
                        };
                        self.peak_env_l
                    } else {
                        let power = 0.5 * (dl * dl + dr * dr);
                        let next = rms_c * self.rms_state_l + (1.0 - rms_c) * power;
                        self.rms_state_l = if !next.is_finite() || next < 1e-20 { 0.0 } else { next };
                        self.rms_state_l.sqrt()
                    };
                    let level_db = if level_lin <= 1e-7 { -144.0 } else { linear_to_db_approx(level_lin) };
                    self.det_level_db = level_db;
                    let target = self.compute_target_dyn_db(level_db);
                    let g = Self::update_envelope(target, &mut self.dyn_gain_l_db, atk_c, rel_c);
                    self.dyn_gain_r_db = g;
                    let ol = self.apply_dynamic_channel_l(sanitize_sample(aud_l), g) as f32;
                    let or = self.apply_dynamic_channel_r(sanitize_sample(aud_r), g) as f32;
                    (ol, or)
                }
                ChannelPlacement::Left => {
                    let dl = self.filter_detector_l(kl_raw);
                    let level_lin = if is_peak {
                        let p = dl.abs();
                        self.peak_env_l = if p >= self.peak_env_l { p } else { (self.peak_env_l * rel_c).max(0.0) };
                        self.peak_env_l
                    } else {
                        let next = rms_c * self.rms_state_l + (1.0 - rms_c) * (dl * dl);
                        self.rms_state_l = if !next.is_finite() || next < 1e-20 { 0.0 } else { next };
                        self.rms_state_l.sqrt()
                    };
                    let level_db = if level_lin <= 1e-7 { -144.0 } else { linear_to_db_approx(level_lin) };
                    self.det_level_db = level_db;
                    let target = self.compute_target_dyn_db(level_db);
                    let g = Self::update_envelope(target, &mut self.dyn_gain_l_db, atk_c, rel_c);
                    self.dyn_gain_r_db = 0.0;
                    let ol = self.apply_dynamic_channel_l(sanitize_sample(aud_l), g) as f32;
                    (ol, aud_r)
                }
                ChannelPlacement::Right => {
                    let dr = self.filter_detector_r(kr_raw);
                    let level_lin = if is_peak {
                        let p = dr.abs();
                        self.peak_env_r = if p >= self.peak_env_r { p } else { (self.peak_env_r * rel_c).max(0.0) };
                        self.peak_env_r
                    } else {
                        let next = rms_c * self.rms_state_r + (1.0 - rms_c) * (dr * dr);
                        self.rms_state_r = if !next.is_finite() || next < 1e-20 { 0.0 } else { next };
                        self.rms_state_r.sqrt()
                    };
                    let level_db = if level_lin <= 1e-7 { -144.0 } else { linear_to_db_approx(level_lin) };
                    self.det_level_db = level_db;
                    let target = self.compute_target_dyn_db(level_db);
                    let g = Self::update_envelope(target, &mut self.dyn_gain_r_db, atk_c, rel_c);
                    self.dyn_gain_l_db = g;
                    let or = self.apply_dynamic_channel_r(sanitize_sample(aud_r), g) as f32;
                    (aud_l, or)
                }
                ChannelPlacement::Mid => {
                    let dm = self.filter_detector_l(0.5 * (kl_raw + kr_raw));
                    let level_lin = if is_peak {
                        let p = dm.abs();
                        self.peak_env_l = if p >= self.peak_env_l { p } else { (self.peak_env_l * rel_c).max(0.0) };
                        self.peak_env_l
                    } else {
                        let next = rms_c * self.rms_state_l + (1.0 - rms_c) * (dm * dm);
                        self.rms_state_l = if !next.is_finite() || next < 1e-20 { 0.0 } else { next };
                        self.rms_state_l.sqrt()
                    };
                    let level_db = if level_lin <= 1e-7 { -144.0 } else { linear_to_db_approx(level_lin) };
                    self.det_level_db = level_db;
                    let target = self.compute_target_dyn_db(level_db);
                    let g = Self::update_envelope(target, &mut self.dyn_gain_l_db, atk_c, rel_c);
                    self.dyn_gain_r_db = 0.0;
                    let al = sanitize_sample(aud_l);
                    let ar = sanitize_sample(aud_r);
                    let m = self.apply_dynamic_channel_l(0.5 * (al + ar), g);
                    if al == -ar && m == 0.0 {
                        (aud_l, aud_r)
                    } else {
                        let s = 0.5 * (al - ar);
                        ((m + s) as f32, (m - s) as f32)
                    }
                }
                ChannelPlacement::Side => {
                    let ds = self.filter_detector_r(0.5 * (kl_raw - kr_raw));
                    let level_lin = if is_peak {
                        let p = ds.abs();
                        self.peak_env_r = if p >= self.peak_env_r { p } else { (self.peak_env_r * rel_c).max(0.0) };
                        self.peak_env_r
                    } else {
                        let next = rms_c * self.rms_state_r + (1.0 - rms_c) * (ds * ds);
                        self.rms_state_r = if !next.is_finite() || next < 1e-20 { 0.0 } else { next };
                        self.rms_state_r.sqrt()
                    };
                    let level_db = if level_lin <= 1e-7 { -144.0 } else { linear_to_db_approx(level_lin) };
                    self.det_level_db = level_db;
                    let target = self.compute_target_dyn_db(level_db);
                    let g = Self::update_envelope(target, &mut self.dyn_gain_r_db, atk_c, rel_c);
                    self.dyn_gain_l_db = 0.0;
                    let al = sanitize_sample(aud_l);
                    let ar = sanitize_sample(aud_r);
                    let m = 0.5 * (al + ar);
                    let s = self.apply_dynamic_channel_r(0.5 * (al - ar), g);
                    if al == ar && s == 0.0 {
                        (aud_l, aud_r)
                    } else {
                        ((m + s) as f32, (m - s) as f32)
                    }
                }
                ChannelPlacement::MidSideSplit => {
                    let dm = self.filter_detector_l(0.5 * (kl_raw + kr_raw));
                    let ds = self.filter_detector_r(0.5 * (kl_raw - kr_raw));
                    let lm = if is_peak {
                        let p = dm.abs();
                        self.peak_env_l = if p >= self.peak_env_l { p } else { (self.peak_env_l * rel_c).max(0.0) };
                        self.peak_env_l
                    } else {
                        let next = rms_c * self.rms_state_l + (1.0 - rms_c) * (dm * dm);
                        self.rms_state_l = if !next.is_finite() || next < 1e-20 { 0.0 } else { next };
                        self.rms_state_l.sqrt()
                    };
                    let ls = if is_peak {
                        let p = ds.abs();
                        self.peak_env_r = if p >= self.peak_env_r { p } else { (self.peak_env_r * rel_c).max(0.0) };
                        self.peak_env_r
                    } else {
                        let next = rms_c * self.rms_state_r + (1.0 - rms_c) * (ds * ds);
                        self.rms_state_r = if !next.is_finite() || next < 1e-20 { 0.0 } else { next };
                        self.rms_state_r.sqrt()
                    };
                    let ldb_m = if lm <= 1e-7 { -144.0 } else { linear_to_db_approx(lm) };
                    let ldb_s = if ls <= 1e-7 { -144.0 } else { linear_to_db_approx(ls) };
                    self.det_level_db = ldb_m.max(ldb_s);
                    let tm = self.compute_target_dyn_db(ldb_m);
                    let ts = self.compute_target_dyn_db(ldb_s);
                    let gm = Self::update_envelope(tm, &mut self.dyn_gain_l_db, atk_c, rel_c);
                    let gs = Self::update_envelope(ts, &mut self.dyn_gain_r_db, atk_c, rel_c);
                    let al = sanitize_sample(aud_l);
                    let ar = sanitize_sample(aud_r);
                    let m = self.apply_dynamic_channel_l(0.5 * (al + ar), gm);
                    let s = self.apply_dynamic_channel_r(0.5 * (al - ar), gs);
                    ((m + s) as f32, (m - s) as f32)
                }
            };
            (aud_l, aud_r, wl, wr)
        };

        if fade >= 1.0 {
            (wet_l, wet_r)
        } else {
            let dry = 1.0 - fade;
            (dry_l * dry + wet_l * fade, dry_r * dry + wet_r * fade)
        }
    }

    /// Processes a stereo pair through this band's solo isolation filter (honoring placement).
    pub fn process_solo_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let l_in = sanitize_sample(left);
        let r_in = sanitize_sample(right);
        let mut fl = |x: f64| -> f64 {
            let mut v = x;
            for i in 0..self.solo_active {
                v = self.solo_state_l[i].process(v, &self.solo_sections[i]);
            }
            v
        };
        let mut fr = |x: f64| -> f64 {
            let mut v = x;
            for i in 0..self.solo_active {
                v = self.solo_state_r[i].process(v, &self.solo_sections[i]);
            }
            v
        };
        match self.placement {
            ChannelPlacement::Stereo | ChannelPlacement::MidSideSplit => (fl(l_in) as f32, fr(r_in) as f32),
            ChannelPlacement::Left => (fl(l_in) as f32, 0.0),
            ChannelPlacement::Right => (0.0, fr(r_in) as f32),
            ChannelPlacement::Mid => {
                let m = fl(0.5 * (l_in + r_in)) as f32;
                (m, m)
            }
            ChannelPlacement::Side => {
                let s = fr(0.5 * (l_in - r_in)) as f32;
                (s, -s)
            }
        }
    }

    /// Processes a stereo pair through this band's trigger detector filter for auditioning.
    pub fn process_audition_trigger_stereo(
        &mut self,
        left: f32,
        right: f32,
        sc_left: f32,
        sc_right: f32,
    ) -> (f32, f32) {
        let (kl, kr) = match self.dynamics.trigger_source {
            TriggerSource::Main => (sanitize_sample(left), sanitize_sample(right)),
            TriggerSource::Sidechain => (sanitize_sample(sc_left), sanitize_sample(sc_right)),
        };
        match self.placement {
            ChannelPlacement::Stereo | ChannelPlacement::MidSideSplit => {
                (self.filter_detector_l(kl), self.filter_detector_r(kr))
            }
            ChannelPlacement::Left => (self.filter_detector_l(kl), 0.0),
            ChannelPlacement::Right => (0.0, self.filter_detector_r(kr)),
            ChannelPlacement::Mid => {
                let m = self.filter_detector_l(0.5 * (kl + kr));
                (m, m)
            }
            ChannelPlacement::Side => {
                let s = self.filter_detector_r(0.5 * (kl - kr));
                (s, -s)
            }
        }
    }

    /// Processes a stereo block in place (strictly zero-alloc).
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_stereo(*l, *r);
            *l = ol;
            *r = or;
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
            let (ol, or) = self.process_stereo_with_sidechain(*l, *r, sl, sr);
            *l = ol;
            *r = or;
        }
    }
}

impl Processor for FilterBand {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        self.has_processed = true;
        let fade = self.advance_fade();
        if fade == 0.0 {
            if self.is_ramping() {
                self.advance_ramp();
            }
            return sample;
        }
        self.advance_ramp();
        let wet = self.process_channel_l(sanitize_sample(sample)) as f32;
        if fade >= 1.0 {
            wet
        } else {
            sample * (1.0 - fade) + wet * fade
        }
    }
}

/// Runtime-sized series chain of [`FilterBand`]s with zero audio-thread allocations.
#[derive(Debug, Clone)]
pub struct FilterChain {
    sample_rate: f32,
    bands: Vec<FilterBand>,
    delay_ms: f32,
    delay_samples: usize,
    delay_buf_l: Vec<f32>,
    delay_buf_r: Vec<f32>,
    delay_write: usize,
    last_latency_samples: usize,
    latency_changed: bool,
}

impl FilterChain {
    /// Pre-allocates `band_count` enabled bands at `sample_rate` Hz.
    pub fn new(sample_rate: f32, band_count: usize) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let mut bands = Vec::with_capacity(band_count);
        for _ in 0..band_count {
            bands.push(FilterBand::new(sr));
        }
        Self {
            sample_rate: sr,
            bands,
            delay_ms: 0.0,
            delay_samples: 0,
            delay_buf_l: Vec::new(),
            delay_buf_r: Vec::new(),
            delay_write: 0,
            last_latency_samples: 0,
            latency_changed: false,
        }
    }

    /// Creates an empty chain with pre-allocated capacity for `capacity` bands.
    pub fn with_capacity(sample_rate: f32, capacity: usize) -> Self {
        Self {
            sample_rate: sanitize(sample_rate, 48_000.0, 1.0, 768_000.0),
            bands: Vec::with_capacity(capacity),
            delay_ms: 0.0,
            delay_samples: 0,
            delay_buf_l: Vec::new(),
            delay_buf_r: Vec::new(),
            delay_write: 0,
            last_latency_samples: 0,
            latency_changed: false,
        }
    }

    #[inline]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    #[inline]
    pub fn band_count(&self) -> usize {
        self.bands.len()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.bands.capacity()
    }

    #[inline]
    pub fn band(&self, index: usize) -> Option<&FilterBand> {
        self.bands.get(index)
    }

    #[inline]
    pub fn band_mut(&mut self, index: usize) -> Option<&mut FilterBand> {
        self.bands.get_mut(index)
    }

    #[inline]
    pub fn bands(&self) -> &[FilterBand] {
        &self.bands
    }

    #[inline]
    pub fn bands_mut(&mut self) -> &mut [FilterBand] {
        &mut self.bands
    }

    /// Appends a band (non-real-time setup) and returns its index.
    pub fn add_band(&mut self, mut band: FilterBand) -> usize {
        band.set_sample_rate(self.sample_rate);
        let idx = self.bands.len();
        self.bands.push(band);
        idx
    }

    /// Configures an optional chain-level delay (e.g. lookahead) in milliseconds (`0.0..=100.0`).
    ///
    /// Pre-allocates the delay ring buffers on the non-real-time setup path and
    /// updates the reported [`latency_samples`](Self::latency_samples). Returns `true`
    /// if the total reported latency changed.
    pub fn set_delay_ms(&mut self, delay_ms: f32) -> bool {
        let old = self.latency_samples();
        self.delay_ms = sanitize(delay_ms, 0.0, 0.0, 100.0);
        self.sync_delay_buffer();
        let new = self.latency_samples();
        self.last_latency_samples = new;
        let changed = new != old;
        self.latency_changed |= changed;
        changed
    }

    /// Configured chain-level delay in milliseconds.
    #[inline]
    pub fn delay_ms(&self) -> f32 {
        self.delay_ms
    }

    fn sync_delay_buffer(&mut self) {
        let samples = (self.delay_ms as f64 * 0.001 * self.sample_rate as f64)
            .round()
            .max(0.0) as usize;
        self.delay_samples = samples;
        if samples == 0 {
            self.delay_buf_l.clear();
            self.delay_buf_r.clear();
            self.delay_write = 0;
        } else {
            if self.delay_buf_l.len() != samples {
                self.delay_buf_l.resize(samples, 0.0);
                self.delay_buf_r.resize(samples, 0.0);
            }
            self.delay_buf_l.fill(0.0);
            self.delay_buf_r.fill(0.0);
            self.delay_write = 0;
        }
    }

    /// Rebuilds all bands in place for `sample_rate` Hz.
    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let _ = self.rebuild_for_sample_rate(sample_rate);
    }

    /// Rebuilds all bands in place for `sample_rate` Hz and reports whether the
    /// chain's total latency changed.
    pub fn rebuild_for_sample_rate(&mut self, sample_rate: f32) -> SampleRateChange {
        let old_latency = self.latency_samples();
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        self.sample_rate = sr;
        for band in &mut self.bands {
            band.set_sample_rate(sr);
        }
        if self.delay_ms > 0.0 {
            self.sync_delay_buffer();
        } else {
            self.delay_samples = 0;
        }
        let new_latency = self.latency_samples();
        let latency_changed = new_latency != old_latency;
        self.last_latency_samples = new_latency;
        self.latency_changed |= latency_changed;
        SampleRateChange {
            old_latency_samples: old_latency,
            new_latency_samples: new_latency,
            latency_changed,
        }
    }

    /// Returns and clears whether latency changed since the previous check.
    #[inline]
    pub fn take_latency_changed(&mut self) -> bool {
        let changed = self.latency_changed;
        self.latency_changed = false;
        changed
    }

    /// Total processing latency in samples across the chain delay and all enabled bands.
    pub fn latency_samples(&self) -> usize {
        let band_latency: usize = self
            .bands
            .iter()
            .filter(|b| b.is_enabled())
            .map(|b| b.latency_samples())
            .sum();
        self.delay_samples + band_latency
    }

    /// Resets filter and delay states across all bands.
    pub fn reset(&mut self) {
        for band in &mut self.bands {
            band.reset();
        }
        self.delay_buf_l.fill(0.0);
        self.delay_buf_r.fill(0.0);
        self.delay_write = 0;
    }

    /// Analytic complex frequency response `(magnitude_linear, phase_rad)` at `freq_hz`.
    pub fn response_at(&self, freq_hz: f64) -> (f64, f64) {
        let mut mag = 1.0_f64;
        let mut phase = 0.0_f64;
        for band in &self.bands {
            let (m, p) = band.response_at(freq_hz);
            mag *= m;
            phase += p;
        }
        (mag, phase)
    }

    /// Analytic magnitude in dB at `freq_hz`.
    pub fn magnitude_db_at(&self, freq_hz: f64) -> f64 {
        let (mag, _) = self.response_at(freq_hz);
        20.0 * mag.max(1e-12).log10()
    }

    /// Evaluates analytic magnitude in dB across `freqs_hz` into `out_db` (zero-alloc).
    pub fn evaluate_magnitude_db(&self, freqs_hz: &[f64], out_db: &mut [f64]) {
        for (&f, dst) in freqs_hz.iter().zip(out_db.iter_mut()) {
            *dst = self.magnitude_db_at(f);
        }
    }

    /// Evaluates analytic `(magnitude_linear, phase_rad)` across `freqs_hz` (zero-alloc).
    pub fn evaluate_response(
        &self,
        freqs_hz: &[f64],
        out_mag: &mut [f64],
        out_phase_rad: &mut [f64],
    ) {
        for ((&f, dm), dp) in freqs_hz
            .iter()
            .zip(out_mag.iter_mut())
            .zip(out_phase_rad.iter_mut())
        {
            let (m, p) = self.response_at(f);
            *dm = m;
            *dp = p;
        }
    }

    #[inline(always)]
    fn push_delay_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        let n = self.delay_samples;
        if n == 0 || self.delay_buf_l.len() < n || self.delay_buf_r.len() < n {
            return (left, right);
        }
        let idx = self.delay_write;
        let out_l = self.delay_buf_l[idx];
        let out_r = self.delay_buf_r[idx];
        self.delay_buf_l[idx] = left;
        self.delay_buf_r[idx] = right;
        self.delay_write = if idx + 1 >= n { 0 } else { idx + 1 };
        (out_l, out_r)
    }

    /// Sets Gain-Q interaction across all bands.
    pub fn set_gain_q_interaction(&mut self, enabled: bool) {
        for b in &mut self.bands {
            b.set_gain_q_interaction(enabled);
        }
    }

    /// Returns `true` if any band is soloed.
    #[inline]
    pub fn has_solo(&self) -> bool {
        self.bands.iter().any(|b| b.is_enabled() && b.is_solo())
    }

    /// Returns `true` if any band has trigger audition enabled.
    #[inline]
    pub fn has_audition(&self) -> bool {
        self.bands
            .iter()
            .any(|b| b.is_enabled() && b.is_audition_trigger())
    }

    /// Processes one stereo sample pair in series across all bands (zero-alloc).
    #[inline]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        self.process_stereo_with_sidechain(left, right, left, right)
    }

    /// Processes one stereo sample pair with an explicit external sidechain key (zero-alloc).
    #[inline]
    pub fn process_stereo_with_sidechain(
        &mut self,
        mut left: f32,
        mut right: f32,
        sc_left: f32,
        sc_right: f32,
    ) -> (f32, f32) {
        if self.delay_samples > 0 {
            (left, right) = self.push_delay_stereo(left, right);
        }
        if self.has_audition() {
            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;
            for band in &mut self.bands {
                if band.is_enabled() && band.is_audition_trigger() {
                    let (al, ar) = band.process_audition_trigger_stereo(left, right, sc_left, sc_right);
                    sum_l += al;
                    sum_r += ar;
                }
            }
            return (sum_l, sum_r);
        }
        if self.has_solo() {
            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;
            for band in &mut self.bands {
                if band.is_enabled() && band.is_solo() {
                    let (sl, sr) = band.process_solo_stereo(left, right);
                    sum_l += sl;
                    sum_r += sr;
                }
            }
            return (sum_l, sum_r);
        }
        for band in &mut self.bands {
            (left, right) = band.process_stereo_with_sidechain(left, right, sc_left, sc_right);
        }
        (left, right)
    }

    /// Processes a stereo block in place (zero-alloc).
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        if self.has_audition() || self.has_solo() {
            for (l, r) in left.iter_mut().zip(right.iter_mut()) {
                (*l, *r) = self.process_stereo_with_sidechain(*l, *r, *l, *r);
            }
            return;
        }
        if self.delay_samples > 0 {
            for (l, r) in left.iter_mut().zip(right.iter_mut()) {
                (*l, *r) = self.push_delay_stereo(*l, *r);
            }
        }
        for band in &mut self.bands {
            band.process_block(left, right);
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
        if self.has_audition() || self.has_solo() {
            for (((l, r), &sl), &sr) in left
                .iter_mut()
                .zip(right.iter_mut())
                .zip(sc_left.iter())
                .zip(sc_right.iter())
            {
                (*l, *r) = self.process_stereo_with_sidechain(*l, *r, sl, sr);
            }
            return;
        }
        if self.delay_samples > 0 {
            for (l, r) in left.iter_mut().zip(right.iter_mut()) {
                (*l, *r) = self.push_delay_stereo(*l, *r);
            }
        }
        for band in &mut self.bands {
            band.process_block_with_sidechain(left, right, sc_left, sc_right);
        }
    }

    /// Processes a mono block in place (zero-alloc).
    pub fn process_mono_block(&mut self, samples: &mut [f32]) {
        if self.delay_samples > 0 {
            let n = self.delay_samples;
            if self.delay_buf_l.len() >= n {
                for s in samples.iter_mut() {
                    let idx = self.delay_write;
                    let out = self.delay_buf_l[idx];
                    self.delay_buf_l[idx] = *s;
                    self.delay_write = if idx + 1 >= n { 0 } else { idx + 1 };
                    *s = out;
                }
            }
        }
        for band in &mut self.bands {
            // Every band is processed, disabled ones included: a band that is fading out
            // still has to be heard, and returning the input untouched is what the fade
            // reaches. Skipping it here instead would cut the audio in one sample.
            for s in samples.iter_mut() {
                *s = band.process_sample(*s);
            }
        }
    }
}
