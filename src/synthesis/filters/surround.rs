//! Multichannel Surround / Immersive EQ processor (up to 7.1.4 / 9.1.6 / 16 channels).
//!
//! Pre-allocates per-channel [`FilterChain`]s at construction time so
//! multichannel processing and per-band speaker mask updates remain strictly
//! zero-allocation on the audio thread.

use crate::synthesis::filters::{FilterChain, FilterShape};

/// Maximum number of surround / immersive channels supported.
pub const MAX_SURROUND_CHANNELS: usize = 16;

/// Standard surround and immersive speaker layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpeakerLayout {
    #[default]
    Stereo,
    Lcr,
    Quad,
    FivePointOne,
    SevenPointOne,
    SevenPointOneTwo,
    SevenPointOneFour,
    NinePointOneSix,
}

impl SpeakerLayout {
    #[inline]
    pub const fn channel_count(self) -> usize {
        match self {
            Self::Stereo => 2,
            Self::Lcr => 3,
            Self::Quad => 4,
            Self::FivePointOne => 6,
            Self::SevenPointOne => 8,
            Self::SevenPointOneTwo => 10,
            Self::SevenPointOneFour => 12,
            Self::NinePointOneSix => 16,
        }
    }

    #[inline]
    pub const fn channel_labels(self) -> &'static [&'static str] {
        match self {
            Self::Stereo => &["L", "R"],
            Self::Lcr => &["L", "R", "C"],
            Self::Quad => &["L", "R", "Ls", "Rs"],
            Self::FivePointOne => &["L", "R", "C", "LFE", "Ls", "Rs"],
            Self::SevenPointOne => &["L", "R", "C", "LFE", "Ls", "Rs", "Lrs", "Rrs"],
            Self::SevenPointOneTwo => &["L", "R", "C", "LFE", "Ls", "Rs", "Lrs", "Rrs", "Ltm", "Rtm"],
            Self::SevenPointOneFour => &[
                "L", "R", "C", "LFE", "Ls", "Rs", "Lrs", "Rrs", "Ltf", "Rtf", "Ltr", "Rtr",
            ],
            Self::NinePointOneSix => &[
                "L", "R", "C", "LFE", "Ls", "Rs", "Lrs", "Rrs", "Lw", "Rw", "Ltf", "Rtf", "Ltm",
                "Rtm", "Ltr", "Rtr",
            ],
        }
    }
}

/// Bitmask selecting which surround speakers a band affects (bits `0..16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeakerMask(pub u16);

impl Default for SpeakerMask {
    fn default() -> Self {
        Self::ALL
    }
}

impl SpeakerMask {
    pub const L: u16 = 1 << 0;
    pub const R: u16 = 1 << 1;
    pub const C: u16 = 1 << 2;
    pub const LFE: u16 = 1 << 3;
    pub const LS: u16 = 1 << 4;
    pub const RS: u16 = 1 << 5;
    pub const LRS: u16 = 1 << 6;
    pub const RRS: u16 = 1 << 7;
    pub const LTF: u16 = 1 << 8;
    pub const RTF: u16 = 1 << 9;
    pub const LTR: u16 = 1 << 10;
    pub const RTR: u16 = 1 << 11;
    pub const ALL: Self = Self(u16::MAX);

    #[inline]
    pub const fn contains_channel(self, ch: usize) -> bool {
        ch < MAX_SURROUND_CHANNELS && ((self.0 >> ch) & 1) != 0
    }

    #[inline]
    pub fn set_channel(&mut self, ch: usize, active: bool) {
        if ch < MAX_SURROUND_CHANNELS {
            if active {
                self.0 |= 1 << ch;
            } else {
                self.0 &= !(1 << ch);
            }
        }
    }

    #[inline]
    pub fn toggle_channel(&mut self, ch: usize) {
        if ch < MAX_SURROUND_CHANNELS {
            self.0 ^= 1 << ch;
        }
    }
}

/// Zero-allocation multichannel surround EQ processor (up to 16 channels).
#[derive(Debug, Clone)]
pub struct SurroundFilterProcessor {
    chains: Vec<FilterChain>,
    band_count: usize,
    masks: Vec<SpeakerMask>,
    band_enabled: Vec<bool>,
}

impl SurroundFilterProcessor {
    pub fn new(sample_rate: f32, band_count: usize) -> Self {
        let count = band_count.max(1);
        let chains = (0..MAX_SURROUND_CHANNELS)
            .map(|_| {
                let mut c = FilterChain::new(sample_rate, count);
                for b in c.bands_mut() {
                    b.set_enabled(false);
                    b.snap_ramp();
                }
                c
            })
            .collect();
        Self {
            chains,
            band_count: count,
            masks: vec![SpeakerMask::ALL; count],
            band_enabled: vec![false; count],
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        for c in &mut self.chains {
            let _ = c.rebuild_for_sample_rate(sample_rate);
        }
    }

    pub fn reset(&mut self) {
        for c in &mut self.chains {
            c.reset();
        }
    }

    /// Configures a single band across all surround channels according to `mask` (zero-alloc).
    pub fn set_band(
        &mut self,
        band_idx: usize,
        enabled: bool,
        shape: FilterShape,
        frequency_hz: f32,
        gain_db: f32,
        q: f32,
        slope_db_per_oct: f32,
        brickwall: bool,
        mask: SpeakerMask,
    ) {
        if band_idx >= self.band_count {
            return;
        }
        self.masks[band_idx] = mask;
        self.band_enabled[band_idx] = enabled;
        for (ch, chain) in self.chains.iter_mut().enumerate() {
            if let Some(band) = chain.band_mut(band_idx) {
                let ch_en = enabled && mask.contains_channel(ch);
                band.set_enabled(ch_en);
                band.set_shape(shape);
                band.set_frequency_hz(frequency_hz);
                band.set_gain_db(gain_db);
                band.set_q(q);
                let _ = band.set_slope_db_per_oct(slope_db_per_oct);
                let _ = band.set_brickwall(brickwall);
            }
        }
    }

    /// Processes an arbitrary slice of channel buffers (up to 16 channels) in place (zero-alloc).
    pub fn process_multichannel(&mut self, channels: &mut [&mut [f32]]) {
        let count = channels.len().min(MAX_SURROUND_CHANNELS);
        for (ch, buf) in channels.iter_mut().take(count).enumerate() {
            self.chains[ch].process_mono_block(buf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn surround_5_1_speaker_matrix_isolates_lfe_and_center() {
        let sr = 48_000.0;
        let mut proc = SurroundFilterProcessor::new(sr, 4);

        // Band 0: LFE-only (bit 3) LowCut at 200 Hz
        proc.set_band(
            0,
            true,
            FilterShape::LowCut,
            200.0,
            0.0,
            0.707,
            24.0,
            false,
            SpeakerMask(SpeakerMask::LFE),
        );
        // Band 1: Center-only (bit 2) Bell +6 dB at 1 kHz
        proc.set_band(
            1,
            true,
            FilterShape::Bell,
            1_000.0,
            6.0,
            1.0,
            12.0,
            false,
            SpeakerMask(SpeakerMask::C),
        );

        let n = 4096;
        let mut chs: Vec<Vec<f32>> = (0..6)
            .map(|_| {
                (0..n)
                    .map(|i| (0.2 * (TAU * 1_000.0 * i as f64 / sr as f64).sin()) as f32)
                    .collect()
            })
            .collect();
        // Put 80 Hz in LFE (ch 3)
        for i in 0..n {
            chs[3][i] = (0.4 * (TAU * 80.0 * i as f64 / sr as f64).sin()) as f32;
        }
        let mut slices: Vec<&mut [f32]> = chs.iter_mut().map(|v| v.as_mut_slice()).collect();
        proc.process_multichannel(&mut slices);

        let rms = |s: &[f32]| -> f64 {
            (s[2048..].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (s.len() - 2048) as f64)
                .sqrt()
        };
        let rms_l = rms(&chs[0]);
        let rms_c = rms(&chs[2]);
        let rms_lfe = rms(&chs[3]);
        assert!(rms_c > rms_l * 1.8, "Center should be +6 dB over L: C={rms_c}, L={rms_l}");
        assert!(rms_lfe < 0.05, "LFE 80 Hz should be cut by 200 Hz HPF: {rms_lfe}");
    }
}
