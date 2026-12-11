//! Per-channel peak, RMS, and peak-hold metering with channel names.

use crate::synthesis::math_utils::linear_to_db_approx;
use crate::synthesis::metering::{PeakMeter, RmsMeter};

const SILENCE_DB: f32 = -144.0;

#[inline(always)]
fn sanitize(v: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

/// Snapshot of one channel's current meter readings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChannelMeterReading<'a> {
    pub name: &'a str,
    pub peak_db: f32,
    pub rms_db: f32,
    pub peak_hold_db: f32,
}

#[derive(Debug, Clone)]
struct ChannelSlot {
    name: String,
    peak: PeakMeter,
    rms: RmsMeter,
    hold_linear: f32,
    hold_remaining: usize,
}

impl ChannelSlot {
    fn new(sample_rate: f32, name: String) -> Self {
        Self {
            name,
            peak: PeakMeter::new(sample_rate),
            rms: RmsMeter::new(sample_rate),
            hold_linear: 0.0,
            hold_remaining: 0,
        }
    }

    fn reset(&mut self) {
        self.peak.reset();
        self.rms.reset();
        self.hold_linear = 0.0;
        self.hold_remaining = 0;
    }

    #[inline(always)]
    fn process_sample(&mut self, sample: f32, hold_samples: usize, decay_factor: f32) {
        let clean = if sample.is_finite() { sample } else { 0.0 };
        self.peak.process_sample(clean);
        self.rms.process_sample(clean);

        let abs_s = clean.abs();
        if abs_s >= self.hold_linear {
            self.hold_linear = abs_s;
            self.hold_remaining = hold_samples;
        } else if self.hold_remaining > 0 {
            self.hold_remaining -= 1;
        } else {
            self.hold_linear *= decay_factor;
            if self.hold_linear < 1e-6 {
                self.hold_linear = 0.0;
            }
        }
    }

    #[inline]
    fn peak_hold_db(&self) -> f32 {
        if self.hold_linear <= 1e-6 {
            SILENCE_DB
        } else {
            linear_to_db_approx(self.hold_linear)
        }
    }
}

/// Real-time, zero-allocation per-channel meter with a name per channel.
#[derive(Debug, Clone)]
pub struct MultiChannelMeter {
    sample_rate: f32,
    decay_db_per_sec: f32,
    rms_window_ms: f32,
    hold_ms: f32,
    hold_samples: usize,
    decay_factor: f32,
    channels: Vec<ChannelSlot>,
}

impl MultiChannelMeter {
    /// Creates a meter with one named slot per entry in `channel_names`.
    pub fn new(sample_rate: f32, channel_names: &[&str]) -> Self {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        let decay_db_per_sec = 20.0_f32;
        let rms_window_ms = 300.0_f32;
        let hold_ms = 1_500.0_f32;
        let hold_samples = (hold_ms * 0.001 * sr).round() as usize;
        let decay_factor = 10.0_f32.powf(-decay_db_per_sec / (20.0 * sr));

        let mut channels = Vec::with_capacity(channel_names.len());
        for &name in channel_names {
            let mut slot = ChannelSlot::new(sr, name.to_string());
            slot.peak.set_decay_rate(decay_db_per_sec);
            slot.rms.set_window_ms(rms_window_ms);
            channels.push(slot);
        }

        Self {
            sample_rate: sr,
            decay_db_per_sec,
            rms_window_ms,
            hold_ms,
            hold_samples,
            decay_factor,
            channels,
        }
    }

    /// Single-channel meter (`["M"]`).
    pub fn mono(sample_rate: f32) -> Self {
        Self::new(sample_rate, &["M"])
    }

    /// Stereo meter (`["L", "R"]`).
    pub fn stereo(sample_rate: f32) -> Self {
        Self::new(sample_rate, &["L", "R"])
    }

    /// Mid/Side meter (`["M", "S"]`).
    pub fn mid_side(sample_rate: f32) -> Self {
        Self::new(sample_rate, &["M", "S"])
    }

    /// 5.1 surround meter (`["L", "R", "C", "LFE", "Ls", "Rs"]`).
    pub fn surround_5_1(sample_rate: f32) -> Self {
        Self::new(sample_rate, &["L", "R", "C", "LFE", "Ls", "Rs"])
    }

    #[inline]
    pub fn channel_count(&self) -> usize {
        self.channels.len()
    }

    #[inline]
    pub fn channel_name(&self, channel: usize) -> Option<&str> {
        self.channels.get(channel).map(|c| c.name.as_str())
    }

    /// Rebuilds all channels for a new sample rate (non-real-time).
    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sanitize(sample_rate, 48_000.0, 1.0, 768_000.0);
        self.sample_rate = sr;
        self.hold_samples = (self.hold_ms * 0.001 * sr).round() as usize;
        self.decay_factor = 10.0_f32.powf(-self.decay_db_per_sec / (20.0 * sr));
        for ch in &mut self.channels {
            ch.peak.set_sample_rate(sr);
            ch.rms.set_sample_rate(sr);
            ch.hold_linear = 0.0;
            ch.hold_remaining = 0;
        }
    }

    pub fn set_decay_rate(&mut self, db_per_sec: f32) {
        self.decay_db_per_sec = sanitize(db_per_sec, 20.0, 0.0, 120.0);
        self.decay_factor = 10.0_f32.powf(-self.decay_db_per_sec / (20.0 * self.sample_rate));
        for ch in &mut self.channels {
            ch.peak.set_decay_rate(self.decay_db_per_sec);
        }
    }

    /// Configures the RMS integration window in milliseconds (`1.0..=1000.0`, non-RT).
    pub fn set_rms_window_ms(&mut self, ms: f32) {
        self.rms_window_ms = sanitize(ms, 300.0, 1.0, 1000.0);
        for ch in &mut self.channels {
            ch.rms.set_window_ms(self.rms_window_ms);
        }
    }

    pub fn set_peak_hold_ms(&mut self, ms: f32) {
        self.hold_ms = sanitize(ms, 1_500.0, 0.0, 10_000.0);
        self.hold_samples = (self.hold_ms * 0.001 * self.sample_rate).round() as usize;
    }

    pub fn reset(&mut self) {
        for ch in &mut self.channels {
            ch.reset();
        }
    }

    /// Processes a single sample for `channel` (zero-alloc; out-of-range channels ignored).
    #[inline(always)]
    pub fn process_sample(&mut self, channel: usize, sample: f32) {
        if let Some(slot) = self.channels.get_mut(channel) {
            slot.process_sample(sample, self.hold_samples, self.decay_factor);
        }
    }

    /// Processes one multi-channel frame (zero-alloc).
    #[inline]
    pub fn process_frame(&mut self, frame: &[f32]) {
        let hold = self.hold_samples;
        let decay = self.decay_factor;
        for (slot, &sample) in self.channels.iter_mut().zip(frame.iter()) {
            slot.process_sample(sample, hold, decay);
        }
    }

    /// Processes a stereo sample pair into channels 0 and 1 (zero-alloc).
    #[inline(always)]
    pub fn process_stereo(&mut self, left: f32, right: f32) {
        let hold = self.hold_samples;
        let decay = self.decay_factor;
        if let Some(l) = self.channels.get_mut(0) {
            l.process_sample(left, hold, decay);
        }
        if let Some(r) = self.channels.get_mut(1) {
            r.process_sample(right, hold, decay);
        }
    }

    /// Processes a block of channel slices (zero-alloc).
    pub fn process_block(&mut self, channels: &[&[f32]]) {
        let hold = self.hold_samples;
        let decay = self.decay_factor;
        for (slot, &samples) in self.channels.iter_mut().zip(channels.iter()) {
            for &s in samples {
                slot.process_sample(s, hold, decay);
            }
        }
    }

    /// Processes a stereo block into channels 0 and 1 (zero-alloc).
    pub fn process_stereo_block(&mut self, left: &[f32], right: &[f32]) {
        for (&l, &r) in left.iter().zip(right.iter()) {
            self.process_stereo(l, r);
        }
    }

    #[inline]
    pub fn peak_db(&self, channel: usize) -> f32 {
        self.channels
            .get(channel)
            .map_or(SILENCE_DB, |c| c.peak.get_peak_db())
    }

    #[inline]
    pub fn rms_db(&self, channel: usize) -> f32 {
        self.channels
            .get(channel)
            .map_or(SILENCE_DB, |c| c.rms.get_rms_db())
    }

    #[inline]
    pub fn peak_hold_db(&self, channel: usize) -> f32 {
        self.channels
            .get(channel)
            .map_or(SILENCE_DB, ChannelSlot::peak_hold_db)
    }

    pub fn peak_db_by_name(&self, name: &str) -> Option<f32> {
        self.channels
            .iter()
            .find(|c| c.name == name)
            .map(|c| c.peak.get_peak_db())
    }

    pub fn rms_db_by_name(&self, name: &str) -> Option<f32> {
        self.channels
            .iter()
            .find(|c| c.name == name)
            .map(|c| c.rms.get_rms_db())
    }

    pub fn reading(&self, channel: usize) -> Option<ChannelMeterReading<'_>> {
        self.channels.get(channel).map(|c| ChannelMeterReading {
            name: c.name.as_str(),
            peak_db: c.peak.get_peak_db(),
            rms_db: c.rms.get_rms_db(),
            peak_hold_db: c.peak_hold_db(),
        })
    }

    /// Iterates over all channels with their names and readings (zero-alloc).
    pub fn readings(&self) -> impl Iterator<Item = ChannelMeterReading<'_>> {
        self.channels.iter().map(|c| ChannelMeterReading {
            name: c.name.as_str(),
            peak_db: c.peak.get_peak_db(),
            rms_db: c.rms.get_rms_db(),
            peak_hold_db: c.peak_hold_db(),
        })
    }
}
