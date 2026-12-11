//! Phase 5 proofs:
//! - P5.1 Channel placement (Stereo, Left, Right, Mid, Side, MidSideSplit) + detection follows placement
//! - P5.2 Trigger source per band (Main vs Sidechain)
//! - P5.3 Detector (RMS window, Peak, Lookahead, Band vs Custom trigger range)
//! - P5.4 Solo and Trigger Audition

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::f64::consts::TAU;

use o3dsp::synthesis::filters::dynamic_eq::DynamicEqMode;
use o3dsp::synthesis::filters::{
    BandDynamics, ChannelPlacement, DetectorTopology, FilterBand, FilterChain, FilterShape,
    TriggerRange, TriggerSource,
};

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations_during<T>(body: impl FnOnce() -> T) -> (T, usize) {
    ALLOCATIONS.with(|c| c.set(0));
    let value = body();
    (value, ALLOCATIONS.with(|c| c.get()))
}

fn dft_mag_db(samples: &[f32], freq_hz: f64, sr: f64) -> f64 {
    let n = samples.len() as f64;
    let w = TAU * freq_hz / sr;
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    for (i, &x) in samples.iter().enumerate() {
        let a = w * i as f64;
        re += (x as f64) * a.cos();
        im -= (x as f64) * a.sin();
    }
    let mag = (2.0 * (re * re + im * im).sqrt()) / n.max(1.0);
    20.0 * mag.max(1e-12).log10()
}

#[test]
fn p5_1_placement_bit_identical_and_detection_follows_placement() {
    const SR: f32 = 48_000.0;
    const N: usize = 2048;

    // 1. Left-only band leaves Right channel bit-identical (both static and dynamic)
    let mut left_band = FilterBand::new(SR);
    left_band.configure(FilterShape::Bell, 1_000.0, 6.0, 1.0);
    left_band.set_placement(ChannelPlacement::Left);
    let mut dyn_cfg = BandDynamics::default();
    dyn_cfg.enabled = true;
    dyn_cfg.threshold_db = -24.0;
    dyn_cfg.ratio = 4.0;
    dyn_cfg.range_db = 12.0;
    left_band.set_dynamics(dyn_cfg).unwrap();

    let mut left_diff = 0.0_f32;
    let ((), allocs1) = allocations_during(|| {
        for n in 0..N {
            let l_in = 0.5 * ((TAU as f32) * 1_000.0 * (n as f32) / SR).sin();
            let r_in = 0.4 * ((TAU as f32) * 440.0 * (n as f32) / SR).cos();
            let (l_out, r_out) = left_band.process_stereo(l_in, r_in);
            assert_eq!(r_out.to_bits(), r_in.to_bits(), "Right channel must be bit-identical at {n}");
            left_diff = left_diff.max((l_out - l_in).abs());
        }
    });
    assert_eq!(allocs1, 0);
    assert!(left_diff > 0.05, "Left channel should be processed");

    // 2. Mid-only band leaves pure Side signal bit-identical and detector does not trigger
    let mut mid_band = FilterBand::new(SR);
    mid_band.configure(FilterShape::Bell, 1_000.0, 6.0, 1.0);
    mid_band.set_placement(ChannelPlacement::Mid);
    mid_band.set_dynamics(dyn_cfg).unwrap();

    let mut max_mid_gr = 0.0_f32;
    for n in 0..N {
        let s = 0.6 * ((TAU as f32) * 1_000.0 * (n as f32) / SR).sin();
        let (l_out, r_out) = mid_band.process_stereo(s, -s);
        assert_eq!(l_out.to_bits(), s.to_bits(), "Pure side L must be bit-identical at {n}");
        assert_eq!(r_out.to_bits(), (-s).to_bits(), "Pure side R must be bit-identical at {n}");
        max_mid_gr = max_mid_gr.max(mid_band.gain_reduction_db().abs());
    }
    assert_eq!(max_mid_gr, 0.0, "Mid detector must not trigger on pure Side");

    // 3. MidSideSplit: loud Mid compresses while silent Side stays at 0 dB GR
    let mut ms_band = FilterBand::new(SR);
    ms_band.configure(FilterShape::Bell, 1_000.0, 0.0, 1.0);
    ms_band.set_placement(ChannelPlacement::MidSideSplit);
    ms_band.set_dynamics(dyn_cfg).unwrap();
    for n in 0..4096 {
        let m = 0.6 * ((TAU as f32) * 1_000.0 * (n as f32) / SR).sin();
        let _ = ms_band.process_stereo(m, m);
    }
    assert!(ms_band.gain_reduction_db() < -3.0, "Mid should compress: {}", ms_band.gain_reduction_db());
    assert_eq!(ms_band.gain_reduction_right_db(), 0.0, "Side should have 0 dB GR");
    println!(
        "P5_1_PLACEMENT left_only_right_bit_identical=true mid_only_side_bit_identical=true ms_split_mid_gr={:.2}dB ms_split_side_gr={:.2}dB",
        ms_band.gain_reduction_db(),
        ms_band.gain_reduction_right_db()
    );
}

#[test]
fn p5_2_trigger_source_main_vs_sidechain() {
    const SR: f32 = 48_000.0;
    let mut chain = FilterChain::new(SR, 2);

    let mut cfg_main = BandDynamics::default();
    cfg_main.enabled = true;
    cfg_main.mode = DynamicEqMode::Compress;
    cfg_main.threshold_db = -20.0;
    cfg_main.ratio = 4.0;
    cfg_main.range_db = 12.0;
    cfg_main.attack_ms = 2.0;
    cfg_main.trigger_source = TriggerSource::Main;

    let mut cfg_sc = cfg_main;
    cfg_sc.trigger_source = TriggerSource::Sidechain;

    chain.band_mut(0).unwrap().configure(FilterShape::Bell, 1_000.0, 0.0, 1.0);
    chain.band_mut(0).unwrap().set_dynamics(cfg_main).unwrap();

    chain.band_mut(1).unwrap().configure(FilterShape::Bell, 2_000.0, 0.0, 1.0);
    chain.band_mut(1).unwrap().set_dynamics(cfg_sc).unwrap();

    // Feed quiet main (-45 dBFS) + loud sidechain (-6 dBFS @ 2 kHz)
    let mut main_l = vec![0.0_f32; 4096];
    let mut main_r = vec![0.0_f32; 4096];
    let mut sc_l = vec![0.0_f32; 4096];
    let mut sc_r = vec![0.0_f32; 4096];
    for n in 0..4096 {
        let t = n as f32 / SR;
        main_l[n] = 0.005 * ((TAU as f32) * 1_000.0 * t).sin();
        main_r[n] = main_l[n];
        sc_l[n] = 0.5 * ((TAU as f32) * 2_000.0 * t).sin();
        sc_r[n] = sc_l[n];
    }

    let ((), allocs) = allocations_during(|| {
        chain.process_block_with_sidechain(&mut main_l, &mut main_r, &sc_l, &sc_r);
    });
    assert_eq!(allocs, 0);

    let gr_main = chain.band(0).unwrap().gain_reduction_db();
    let gr_sc = chain.band(1).unwrap().gain_reduction_db();
    println!("P5_2_TRIGGER_SOURCE main_band_gr={gr_main:.2}dB sc_band_gr={gr_sc:.2}dB");
    assert!(gr_main.abs() < 0.01, "Main-triggered band should not move: {gr_main}");
    assert!(gr_sc < -3.0, "Sidechain-triggered band should compress: {gr_sc}");
}

#[test]
fn p5_3_detector_range_rms_peak_and_lookahead() {
    const SR: f32 = 48_000.0;

    // 1. Custom trigger range [800 Hz, 1200 Hz]
    let mut band = FilterBand::new(SR);
    band.configure(FilterShape::Bell, 1_000.0, 0.0, 1.0);
    let mut cfg = BandDynamics::default();
    cfg.enabled = true;
    cfg.threshold_db = -24.0;
    cfg.ratio = 4.0;
    cfg.range_db = 12.0;
    cfg.attack_ms = 5.0;
    cfg.release_ms = 80.0;
    cfg.rms_window_ms = 10.0;
    cfg.detector = DetectorTopology::Rms;
    cfg.trigger_range = TriggerRange::Custom {
        low_hz: 800.0,
        high_hz: 1_200.0,
    };
    band.set_dynamics(cfg).unwrap();

    // Outside tone: 120 Hz at -6 dBFS
    for n in 0..4096 {
        let s = 0.5 * ((TAU as f32) * 120.0 * (n as f32) / SR).sin();
        let _ = band.process_stereo(s, s);
    }
    let outside_gr = band.gain_reduction_db();
    assert!(outside_gr.abs() < 0.1, "Outside tone should not trigger: {outside_gr}");

    // Inside tone: 1000 Hz at -6 dBFS; measure attack time to 63% of steady-state GR
    band.reset();
    let mut gr_trace = Vec::with_capacity(8192);
    for n in 0..8192 {
        let s = 0.5 * ((TAU as f32) * 1_000.0 * (n as f32) / SR).sin();
        let _ = band.process_stereo(s, s);
        gr_trace.push(band.gain_reduction_db());
    }
    let inside_gr = *gr_trace.last().unwrap();
    assert!(inside_gr < -3.0, "Inside tone should trigger: {inside_gr}");
    let target_63 = inside_gr * 0.63;
    let attack_samples = gr_trace
        .iter()
        .position(|&g| g <= target_63)
        .unwrap_or(gr_trace.len());
    let measured_attack_ms = attack_samples as f32 * 1000.0 / SR;

    // 2. Peak topology
    band.reset();
    band.set_detector_topology(DetectorTopology::Peak);
    for n in 0..2048 {
        let s = 0.5 * ((TAU as f32) * 1_000.0 * (n as f32) / SR).sin();
        let _ = band.process_stereo(s, s);
    }
    let peak_gr = band.gain_reduction_db();
    assert!(peak_gr < -3.0, "Peak detector should trigger: {peak_gr}");

    // 3. Lookahead: 5.0 ms at 48 kHz = 240 samples reported and measured
    band.reset();
    band.set_lookahead_ms(5.0);
    let reported_lat = band.latency_samples();
    assert_eq!(reported_lat, 240);
    let mut impulse_idx = None;
    for n in 0..512 {
        let x = if n == 0 { 1.0_f32 } else { 0.0 };
        let (y, _) = band.process_stereo(x, x);
        if y.abs() > 0.25 && impulse_idx.is_none() {
            impulse_idx = Some(n);
        }
    }
    assert_eq!(impulse_idx, Some(reported_lat));

    println!(
        "P5_3_DETECTOR outside_gr={outside_gr:.3}dB inside_gr={inside_gr:.2}dB \
         measured_attack_ms={measured_attack_ms:.2} peak_gr={peak_gr:.2}dB lookahead_samples={reported_lat}"
    );
}

#[test]
fn p5_4_solo_and_audition() {
    const SR: f64 = 48_000.0;
    const N: usize = 8192;

    let mut chain = FilterChain::new(SR as f32, 2);
    chain.band_mut(0).unwrap().configure(FilterShape::Bell, 200.0, 0.0, 2.0);
    chain.band_mut(1).unwrap().configure(FilterShape::Bell, 4_000.0, 0.0, 2.0);
    chain.band_mut(1).unwrap().set_solo(true);

    let mut out = Vec::with_capacity(N);
    for n in 0..N {
        let t = n as f64 / SR;
        let x = (0.4 * (TAU * 200.0 * t).sin() + 0.4 * (TAU * 4_000.0 * t).sin()) as f32;
        let (y, _) = chain.process_stereo(x, x);
        out.push(y);
    }
    let e_200 = dft_mag_db(&out[2048..], 200.0, SR);
    let e_4000 = dft_mag_db(&out[2048..], 4_000.0, SR);
    assert!(e_4000 - e_200 > 25.0, "Solo 4kHz={e_4000:.2} dB vs 200Hz={e_200:.2} dB");

    // Audition trigger on sidechain with custom range [800, 1200] Hz
    chain.band_mut(1).unwrap().set_solo(false);
    let mut cfg = BandDynamics::default();
    cfg.enabled = true;
    cfg.trigger_source = TriggerSource::Sidechain;
    cfg.trigger_range = TriggerRange::Custom {
        low_hz: 800.0,
        high_hz: 1_200.0,
    };
    chain.band_mut(1).unwrap().set_dynamics(cfg).unwrap();
    chain.band_mut(1).unwrap().set_audition_trigger(true);
    chain.reset();

    let mut aud_out = Vec::with_capacity(N);
    for n in 0..N {
        let t = n as f64 / SR;
        let sc = (0.4 * (TAU * 200.0 * t).sin() + 0.4 * (TAU * 1_000.0 * t).sin()) as f32;
        let (y, _) = chain.process_stereo_with_sidechain(0.0, 0.0, sc, sc);
        aud_out.push(y);
    }
    let a_200 = dft_mag_db(&aud_out[2048..], 200.0, SR);
    let a_1000 = dft_mag_db(&aud_out[2048..], 1_000.0, SR);
    assert!(a_1000 - a_200 > 20.0, "Audition 1kHz={a_1000:.2} dB vs 200Hz={a_200:.2} dB");

    println!(
        "P5_4_SOLO_AUDITION solo_4k={e_4000:.2}dB solo_200={e_200:.2}dB aud_1k={a_1000:.2}dB aud_200={a_200:.2}dB"
    );
}
