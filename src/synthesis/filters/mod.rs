//! Filter primitives, banks, and multi-band equalisers.
//!
//! Where to find the multi-shape filter chain:
//! - [`FilterChain`] and [`FilterBand`] are defined in [`filter_band`].
//! - [`FilterShape`] selects the band shape (`Bell`, `LowShelf`, `HighShelf`,
//!   `LowCut`, `HighCut`, `Notch`, `BandPass`, `TiltShelf`, `FlatTilt`, `AllPass`).
//! - Analytic frequency response without running audio is computed by
//!   [`FilterChain::response_at`], [`FilterChain::magnitude_db_at`], and
//!   [`FilterChain::evaluate_magnitude_db`] (and on individual [`FilterBand`]s).

pub mod allpass;
pub mod biquad;
pub mod character;
pub mod comb;
pub mod dc_blocker;
pub mod filter_band;
pub mod filter_bank;
pub mod fir;
pub mod ladder_filter;
pub mod ladder_filter_impl;
pub mod linear_phase;
pub mod moog_ladder;
pub mod natural_phase;
pub mod one_pole;
pub mod parametric_eq;
pub mod sallen_key;
pub mod shelf;
pub mod spectral_dynamics;
pub mod linkwitz_riley;
pub mod formant;
pub mod state_variable;
pub mod surround;
pub mod biquad_bank;
pub mod diode_ladder;
pub mod dynamic_eq;
pub mod eq_match;
pub mod constant_q_graphic_eq;
pub mod curve_fit;
pub mod dynamic_adaptive_filter;
pub mod morphing_svf_bank;
pub mod tilt;

pub use allpass::AllpassFilter;
pub use biquad::{BiquadFilter, BiquadType};
pub use character::{CharacterMode, CharacterProcessor};
pub use comb::CombFilter;
pub use dc_blocker::DcBlocker;
pub use filter_band::{
    BRICKWALL_POLES, BandDynamics, ChannelPlacement, DetectorTopology, FilterBand, FilterBandError,
    FilterChain, FilterShape, MAX_BAND_SECTIONS, MAX_LOOKAHEAD_SAMPLES, MAX_SLOPE_DB_PER_OCT,
    SampleRateChange, SosCoeffs, TriggerRange, TriggerSource,
};
pub use filter_bank::{AllpassBank, BankMode, CombBank};
pub use fir::FirFilter;
pub use ladder_filter::LadderFilter;
pub use ladder_filter_impl::LadderFilterProcessor;
pub use linear_phase::{
    LinearPhaseError, LinearPhaseFilterChain, LinearPhaseResolution,
    MAX_DYNAMIC_LINEAR_PHASE_RESOLUTION, design_linear_phase_fir, design_linear_phase_fir_from_chain,
};
pub use moog_ladder::MoogLadderFilter;
pub use natural_phase::{NaturalPhaseFilterChain, ProcessingMode};
pub use one_pole::OnePoleFilter;
pub use parametric_eq::ParametricEq;
pub use sallen_key::{SallenKeyFilter, SallenKeyMode};
pub use shelf::{ShelfFilter, ShelfMode};
pub use spectral_dynamics::{
    DEFAULT_SPECTRAL_FFT_SIZE, MAX_SPECTRAL_BANDS, SpectralBandConfig, SpectralDynamicsBand,
    SpectralDynamicsBank, SpectralDynamicsConfig,
};
pub use linkwitz_riley::{LinkwitzRileyCrossover, CrossoverOrder};
pub use formant::FormantFilter;
pub use state_variable::{StateVariableFilter, SvfMode};
pub use surround::{MAX_SURROUND_CHANNELS, SpeakerLayout, SpeakerMask, SurroundFilterProcessor};
pub use biquad_bank::{BiquadBank, GraphicEq};
pub use diode_ladder::DiodeLadderFilter;
pub use dynamic_eq::{DynamicEq, DynamicEqBandKind, DynamicEqMode};
pub use eq_match::{
    EqMatchResult, SpectrumAccumulator, analyze_audio_buffer_spectrum, compute_eq_match,
};
pub use constant_q_graphic_eq::{
    ConstantQGraphicEq, GraphicEqLayout, GraphicEqTopology, ISO_10_BAND_FREQS, ISO_31_BAND_FREQS,
    MAX_GRAPHIC_EQ_BANDS,
};
pub use curve_fit::{
    DetectedPeak, FitResult, FittedBand, SketchBand, apply_fitted_bands, detect_spectrum_peak,
    evaluate_curve_distance, fit_eq_sketch, fit_filter_chain, fit_freehand_curve, peak_to_filter,
};
pub use dynamic_adaptive_filter::{
    AdaptiveFilterMode, AdaptiveModSource, AdaptiveTarget, DynamicAdaptiveFilter,
};
pub use morphing_svf_bank::{MorphingSvfBank, SvfBankRouting, MAX_SVF_BANK_BANDS};
pub use tilt::Tilt;

use crate::synthesis::utils::Processor;

/// One active topology. For N combs / N allpasses use `CombBank` / `AllpassBank`
/// (or `SchroederReverb`), not this enum.
#[derive(Debug, Clone)]
pub enum FilterModule {
    OnePole(OnePoleFilter),
    Ladder(LadderFilterProcessor),
    Biquad(BiquadFilter),
    StateVariable(StateVariableFilter),
    MoogLadder(MoogLadderFilter),
    DcBlocker(DcBlocker),
    Comb(CombFilter),
    Allpass(AllpassFilter),
    CombBank(CombBank),
    AllpassBank(AllpassBank),
    SallenKey(SallenKeyFilter),
    Shelf(ShelfFilter),
    LinkwitzRiley(LinkwitzRileyCrossover),
    Formant(FormantFilter),
}

impl Processor for FilterModule {
    #[inline(always)]
    fn process_sample(&mut self, sample: f32) -> f32 {
        match self {
            FilterModule::OnePole(flt) => flt.process(sample),
            FilterModule::Ladder(flt) => flt.process_sample(sample),
            FilterModule::Biquad(flt) => flt.process_sample(sample),
            FilterModule::StateVariable(flt) => flt.process_sample(sample),
            FilterModule::MoogLadder(flt) => flt.process_sample(sample),
            FilterModule::DcBlocker(flt) => flt.process(sample),
            FilterModule::Comb(flt) => flt.process(sample),
            FilterModule::Allpass(flt) => flt.process(sample),
            FilterModule::CombBank(flt) => flt.process(sample),
            FilterModule::AllpassBank(flt) => flt.process(sample),
            FilterModule::SallenKey(flt) => flt.process_sample(sample),
            FilterModule::Shelf(flt) => flt.process_sample(sample),
            FilterModule::LinkwitzRiley(flt) => flt.process_sample(sample),
            FilterModule::Formant(flt) => flt.process_sample(sample),
        }
    }
}
pub mod low_pass_gate;
pub mod adaptive_coeff_filter;
