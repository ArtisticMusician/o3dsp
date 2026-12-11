use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::f64::consts::TAU;
use std::sync::atomic::{AtomicUsize, Ordering};

use o3dsp::synthesis::filters::{
    DynamicEqMode, SpectralDynamicsBand, SpectralDynamicsConfig,
};

struct CountingAlloc;
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING.with(|c| {
            if c.get() {
                ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            }
        });
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn tone_db(samples: &[f32], freq_hz: f64, sr: f64) -> f64 {
    let n = samples.len();
    let w = TAU * freq_hz / sr;
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    for (i, &s) in samples.iter().enumerate() {
        let ang = w * i as f64;
        re += s as f64 * ang.cos();
        im -= s as f64 * ang.sin();
    }
    let peak_amp = 2.0 * re.hypot(im) / n as f64;
    let rms = peak_amp / std::f64::consts::SQRT_2;
    20.0 * rms.max(1e-12).log10()
}

fn db_to_amp_rms(db: f64) -> f64 {
    10.0_f64.powf(db / 20.0) * std::f64::consts::SQRT_2
}

#[test]
fn p10_1_two_tones_inside_one_wide_band_only_loud_one_reduced() {
    let sr = 48_000.0_f32;
    let mut cfg = SpectralDynamicsConfig::from_frequency_range(400.0, 4_000.0);
    cfg.enabled = true;
    cfg.selectivity = 0.98;
    cfg.threshold_db = -20.0;
    cfg.ratio = 6.0;
    cfg.range_db = 18.0;
    cfg.knee_db = 2.0;
    cfg.attack_ms = 2.0;
    cfg.release_ms = 40.0;
    cfg.mode = DynamicEqMode::Compress;

    let mut band = SpectralDynamicsBand::new(sr);
    assert!(band.is_linear_phase());
    band.set_config(cfg);

    let total = 24_000;
    let amp_loud = db_to_amp_rms(-6.0);
    let amp_quiet = db_to_amp_rms(-32.0);
    let mut out_l = Vec::with_capacity(total);
    for i in 0..total {
        let t = i as f64 / sr as f64;
        let x = (amp_loud * (TAU * 1_000.0 * t).sin() + amp_quiet * (TAU * 2_500.0 * t).sin()) as f32;
        let (l, _) = band.process_stereo(x, x);
        out_l.push(l);
    }

    let tail = &out_l[12_000..];
    let loud_out_db = tone_db(tail, 1_000.0, sr as f64);
    let quiet_out_db = tone_db(tail, 2_500.0, sr as f64);
    let loud_delta = loud_out_db - (-6.0);
    let quiet_delta = quiet_out_db - (-32.0);

    println!(
        "P10_1_SELECTIVE loud_1k={:.2}dBFS (delta={:+.2}dB) quiet_2k5={:.2}dBFS (delta={:+.2}dB)",
        loud_out_db, loud_delta, quiet_out_db, quiet_delta
    );
    assert!(loud_delta < -6.0, "expected >6 dB reduction at 1 kHz, got {loud_delta}");
    assert!(quiet_delta.abs() < 0.5, "expected 2.5 kHz untouched, got {quiet_delta} dB");

    // Now lower selectivity to 0.0 (whole-band dynamics): 2.5 kHz inside the same band gets reduced too.
    cfg.selectivity = 0.0;
    band.reset();
    band.set_config(cfg);
    out_l.clear();
    for i in 0..total {
        let t = i as f64 / sr as f64;
        let x = (amp_loud * (TAU * 1_000.0 * t).sin() + amp_quiet * (TAU * 2_500.0 * t).sin()) as f32;
        let (l, _) = band.process_stereo(x, x);
        out_l.push(l);
    }
    let wide_quiet_delta = tone_db(&out_l[12_000..], 2_500.0, sr as f64) - (-32.0);
    println!("P10_1_WIDE_MODE quiet_2k5_delta={:+.2}dB", wide_quiet_delta);
    assert!(wide_quiet_delta < -2.0, "expected wide mode to reduce 2.5 kHz, got {wide_quiet_delta}");
}

#[test]
fn p10_1_trigger_tilt_and_linear_phase_latency() {
    let sr = 48_000.0_f32;
    let mut band = SpectralDynamicsBand::new(sr);
    let lat = band.latency_samples();

    // Linear-phase unity pass-through impulse test
    let mut imp_out = Vec::with_capacity(lat + 256);
    for i in 0..(lat + 256) {
        let x = if i == 0 { 1.0 } else { 0.0 };
        let (l, _) = band.process_stereo(x, x);
        imp_out.push(l);
    }
    let (peak_idx, &peak_val) = imp_out
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .unwrap();
    assert_eq!(peak_idx, lat);
    assert!((peak_val - 1.0).abs() < 1e-4, "unity STFT peak={peak_val}");

    // Trigger tilt test: +6 dB/oct boosts trigger sensitivity at 2 kHz vs 500 Hz
    let mut cfg = SpectralDynamicsConfig::from_frequency_range(300.0, 4_000.0);
    cfg.enabled = true;
    cfg.selectivity = 0.95;
    cfg.threshold_db = -18.0;
    cfg.ratio = 4.0;
    cfg.range_db = 18.0;
    cfg.attack_ms = 2.0;
    cfg.trigger_tilt_db_per_oct = 6.0;

    band.reset();
    band.set_config(cfg);
    let amp = db_to_amp_rms(-14.0);
    let mut out_pos = Vec::with_capacity(16_000);
    for i in 0..16_000 {
        let t = i as f64 / sr as f64;
        let x = (amp * (TAU * 500.0 * t).sin() + amp * (TAU * 2_000.0 * t).sin()) as f32;
        let (l, _) = band.process_stereo(x, x);
        out_pos.push(l);
    }
    let g_500 = tone_db(&out_pos[8_000..], 500.0, sr as f64) - (-14.0);
    let g_2k = tone_db(&out_pos[8_000..], 2_000.0, sr as f64) - (-14.0);
    println!(
        "P10_1_TILT_AND_LAT latency={} peak_val={:.6} tilt_+6_500Hz={:+.2}dB tilt_+6_2kHz={:+.2}dB",
        lat, peak_val, g_500, g_2k
    );
    assert!(g_2k < g_500 - 2.0, "expected +6 dB/oct tilt to compress 2 kHz more than 500 Hz");
}

#[test]
fn p10_1_zero_audio_thread_allocations() {
    let sr = 48_000.0_f32;
    let mut band = SpectralDynamicsBand::new(sr);
    let mut cfg = SpectralDynamicsConfig::from_frequency_range(400.0, 4_000.0);
    cfg.enabled = true;
    band.set_config(cfg);

    let mut l = vec![0.25_f32; 2_048];
    let mut r = vec![-0.25_f32; 2_048];
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNTING.with(|c| c.set(true));
    band.process_block(&mut l, &mut r);
    COUNTING.with(|c| c.set(false));
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    println!("P10_1_ALLOCS allocs={allocs}");
    assert_eq!(allocs, 0);
}
