//! Phase 3 proofs:
//! - P3.1 Cached coefficients (bit-identical output + 32-instance timing savings)
//! - P3.2 Analytic response vs measured transfer function at 100 log-spaced frequencies
//! - P3.3 Sample-rate change in place + latency change reporting
//! - P3.4 Per-channel metering with channel names

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::f64::consts::TAU;
use std::time::Instant;

use o3dsp::synthesis::filters::{
    BiquadFilter, BiquadType, FilterChain, FilterShape,
};
use o3dsp::synthesis::metering::MultiChannelMeter;
use o3dsp::synthesis::spectral::fft_f64::{StftAnalyzer64, WindowType};
use o3dsp::synthesis::utils::Processor;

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

fn build_32_band_chain(sr: f32) -> FilterChain {
    let mut chain = FilterChain::new(sr, 32);
    for i in 0..32 {
        let shape = FilterShape::ALL[i % FilterShape::ALL.len()];
        let freq = 40.0 * 2.0_f32.powf((i as f32) * 8.0 / 32.0);
        let gain = if i % 2 == 0 { 1.5 } else { -1.5 };
        chain.band_mut(i).unwrap().configure(shape, freq, gain, 1.2);
    }
    chain
}

fn measure_sine_db(chain: &mut FilterChain, freq_hz: f64, sr: f64) -> f64 {
    chain.reset();
    let settle = ((sr * 0.25) as usize).max(8_192);
    let window = 16_384usize;
    let w = TAU * freq_hz / sr;
    for n in 0..settle {
        let x = (w * n as f64).sin() as f32;
        let _ = chain.process_stereo(x, x);
    }
    let mut sum_sin = 0.0_f64;
    let mut sum_cos = 0.0_f64;
    for k in 0..window {
        let n = settle + k;
        let angle = w * n as f64;
        let x = angle.sin() as f32;
        let (y, _) = chain.process_stereo(x, x);
        sum_sin += (y as f64) * angle.sin();
        sum_cos += (y as f64) * angle.cos();
    }
    let re = 2.0 * sum_sin / (window as f64);
    let im = 2.0 * sum_cos / (window as f64);
    let mag = (re * re + im * im).sqrt();
    20.0 * mag.max(1e-12).log10()
}

#[test]
fn p3_1_cached_coefficients_equivalence_and_speedup() {
    const SR: f32 = 48_000.0;
    const BLOCK: usize = 512;
    const BANDS: usize = 32;

    let mut chain_cached = build_32_band_chain(SR);
    let mut chain_uncached = build_32_band_chain(SR);

    let mut base_l = vec![0.0_f32; BLOCK];
    let mut base_r = vec![0.0_f32; BLOCK];
    for i in 0..BLOCK {
        let t = i as f64 / SR as f64;
        let s = (0.35 * (TAU * 220.0 * t).sin() + 0.25 * (TAU * 2_400.0 * t).sin()) as f32;
        base_l[i] = s;
        base_r[i] = s * 0.85;
    }

    let updates_before: Vec<u64> = (0..BANDS)
        .map(|i| chain_cached.band(i).unwrap().coeff_updates())
        .collect();

    let mut cached_l = base_l.clone();
    let mut cached_r = base_r.clone();
    let ((), allocs) = allocations_during(|| {
        chain_cached.process_block(&mut cached_l, &mut cached_r);
    });
    assert_eq!(allocs, 0, "cached audio path must not allocate");

    for (i, &before) in updates_before.iter().enumerate() {
        assert_eq!(
            chain_cached.band(i).unwrap().coeff_updates(),
            before,
            "band {i} recomputed coefficients during audio block"
        );
    }

    // Per-sample recomputation path on identical chain
    let mut uncached_l = base_l.clone();
    let mut uncached_r = base_r.clone();
    for i in 0..BLOCK {
        let mut l = uncached_l[i];
        let mut r = uncached_r[i];
        for b in chain_uncached.bands_mut() {
            b.prepare_coefficients();
            (l, r) = b.process_stereo(l, r);
        }
        uncached_l[i] = l;
        uncached_r[i] = r;
    }

    let max_diff = cached_l
        .iter()
        .zip(uncached_l.iter())
        .chain(cached_r.iter().zip(uncached_r.iter()))
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert_eq!(max_diff, 0.0, "cached vs per-sample output differed by {max_diff}");

    // Timing comparison across 50 blocks of 512 samples (32 instances)
    const ITERS: usize = 50;
    let mut work_l = base_l.clone();
    let mut work_r = base_r.clone();

    let t0 = Instant::now();
    for _ in 0..ITERS {
        work_l.copy_from_slice(&base_l);
        work_r.copy_from_slice(&base_r);
        chain_cached.process_block(&mut work_l, &mut work_r);
    }
    let cached_us = t0.elapsed().as_nanos() as f64 / 1_000.0 / ITERS as f64;

    let t1 = Instant::now();
    for _ in 0..ITERS {
        work_l.copy_from_slice(&base_l);
        work_r.copy_from_slice(&base_r);
        for s in 0..BLOCK {
            let mut l = work_l[s];
            let mut r = work_r[s];
            for b in chain_uncached.bands_mut() {
                b.prepare_coefficients();
                (l, r) = b.process_stereo(l, r);
            }
            work_l[s] = l;
            work_r[s] = r;
        }
    }
    let per_sample_us = t1.elapsed().as_nanos() as f64 / 1_000.0 / ITERS as f64;
    let saved_us = per_sample_us - cached_us;
    let saved_pct = if per_sample_us > 0.0 {
        (saved_us / per_sample_us) * 100.0
    } else {
        0.0
    };
    let speedup = if cached_us > 0.0 {
        per_sample_us / cached_us
    } else {
        1.0
    };
    println!(
        "P3_1_FILTER_CHAIN instances={BANDS} block={BLOCK} cached_us={cached_us:.2} per_sample_us={per_sample_us:.2} saved_us={saved_us:.2} saved_pct={saved_pct:.2}% speedup={speedup:.2}x max_diff={max_diff}"
    );
    assert!(
        cached_us < per_sample_us,
        "cached path ({cached_us:.2} us) should be faster than per-sample ({per_sample_us:.2} us)"
    );

    // Also verify 32 settled BiquadFilter instances: cached vs uncached bit-identical + timing
    let mut bq_cached = vec![BiquadFilter::new(SR, BiquadType::Peaking); BANDS];
    let mut bq_uncached = vec![BiquadFilter::new(SR, BiquadType::Peaking); BANDS];
    for i in 0..BANDS {
        let f = 100.0 + i as f32 * 250.0;
        bq_cached[i].set_parameters(f, 1.1, 3.0);
        bq_uncached[i].set_parameters(f, 1.1, 3.0);
        // Settle smoothers (15 ms => ~720 samples; run 4096)
        for _ in 0..4096 {
            let _ = bq_cached[i].process_sample(0.0);
            let _ = bq_uncached[i].process_sample_uncached(0.0);
        }
    }
    let mut bq_diff = 0.0_f32;
    for &x in &base_l {
        let mut yc = x;
        let mut yu = x;
        for i in 0..BANDS {
            yc = bq_cached[i].process_sample(yc);
            yu = bq_uncached[i].process_sample_uncached(yu);
        }
        bq_diff = bq_diff.max((yc - yu).abs());
    }
    assert_eq!(bq_diff, 0.0, "settled BiquadFilter cached vs uncached differed by {bq_diff}");

    let tb0 = Instant::now();
    for _ in 0..ITERS {
        for &x in &base_l {
            let mut y = x;
            for b in &mut bq_cached {
                y = b.process_sample(y);
            }
            std::hint::black_box(y);
        }
    }
    let bq_cached_us = tb0.elapsed().as_nanos() as f64 / 1_000.0 / ITERS as f64;

    let tb1 = Instant::now();
    for _ in 0..ITERS {
        for &x in &base_l {
            let mut y = x;
            for b in &mut bq_uncached {
                y = b.process_sample_uncached(y);
            }
            std::hint::black_box(y);
        }
    }
    let bq_uncached_us = tb1.elapsed().as_nanos() as f64 / 1_000.0 / ITERS as f64;
    println!(
        "P3_1_BIQUAD instances={BANDS} block={BLOCK} cached_us={bq_cached_us:.2} per_sample_us={bq_uncached_us:.2} saved_us={:.2} max_diff={bq_diff}",
        bq_uncached_us - bq_cached_us
    );
    assert!(bq_cached_us < bq_uncached_us);
}

#[test]
fn p3_2_analytic_response_vs_measured_transfer_function() {
    const SR: f64 = 48_000.0;
    const FFT_SIZE: usize = 65_536;
    const HOP: usize = 16_384;
    const WARMUP: usize = 16_384;
    const TOTAL_LEN: usize = WARMUP + FFT_SIZE + HOP * 2;
    const NUM_POINTS: usize = 100;

    let mut chain = FilterChain::new(SR as f32, 8);
    chain.band_mut(0).unwrap().configure(FilterShape::LowCut, 45.0, 0.0, 0.7071);
    chain.band_mut(1).unwrap().configure(FilterShape::LowShelf, 140.0, 3.5, 0.8);
    chain.band_mut(2).unwrap().configure(FilterShape::Bell, 420.0, -4.5, 2.2);
    chain.band_mut(3).unwrap().configure(FilterShape::Bell, 1_300.0, 5.0, 1.6);
    chain.band_mut(4).unwrap().configure(FilterShape::HighShelf, 4_500.0, -2.5, 0.75);
    chain.band_mut(5).unwrap().configure(FilterShape::TiltShelf, 1_000.0, 2.0, 0.7071);
    chain.band_mut(6).unwrap().configure(FilterShape::AllPass, 2_200.0, 0.0, 1.4);
    chain.band_mut(7).unwrap().configure(FilterShape::FlatTilt, 1_000.0, -1.5, 0.7071);

    // 100 log-spaced frequencies snapped to distinct FFT bins (no spectral leakage).
    let f_min = 30.0_f64;
    let f_max = 18_000.0_f64;
    let mut bins = Vec::with_capacity(NUM_POINTS);
    let mut freqs = Vec::with_capacity(NUM_POINTS);
    let mut last_bin = 0usize;
    for i in 0..NUM_POINTS {
        let f_target = f_min * (f_max / f_min).powf(i as f64 / (NUM_POINTS - 1) as f64);
        let mut bin = (f_target * FFT_SIZE as f64 / SR).round() as usize;
        if bin <= last_bin {
            bin = last_bin + 1;
        }
        last_bin = bin;
        bins.push(bin);
        freqs.push(bin as f64 * SR / FFT_SIZE as f64);
    }

    // Build deterministic multi-sine excitation at those exact bin frequencies.
    let mut input = vec![0.0_f32; TOTAL_LEN];
    let mut output = vec![0.0_f32; TOTAL_LEN];
    let scale = 0.05_f64;
    for (n, dst) in input.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for (idx, &bin) in bins.iter().enumerate() {
            let phase = (idx as f64 * 1.618_033_9) % TAU;
            acc += (TAU * (bin as f64) * (n as f64) / (FFT_SIZE as f64) + phase).sin();
        }
        *dst = (acc * scale) as f32;
    }

    for i in 0..TOTAL_LEN {
        let (y, _) = chain.process_stereo(input[i], input[i]);
        output[i] = y;
    }

    let in_f64: Vec<f64> = input[WARMUP..].iter().map(|&s| s as f64).collect();
    let out_f64: Vec<f64> = output[WARMUP..].iter().map(|&s| s as f64).collect();
    let mut stft = StftAnalyzer64::new(FFT_SIZE, HOP, WindowType::Hann);
    stft.accumulate_signals(&in_f64, &out_f64);
    let (meas_mag_db, _) = stft.transfer_function();

    let mut analytic_db = vec![0.0_f64; NUM_POINTS];
    let ((), eval_allocs) = allocations_during(|| {
        chain.evaluate_magnitude_db(&freqs, &mut analytic_db);
    });
    assert_eq!(eval_allocs, 0, "analytic evaluation must be zero-alloc");

    let mut worst_err = 0.0_f64;
    let mut worst_freq = 0.0_f64;
    let mut worst_analytic = 0.0_f64;
    let mut worst_measured = 0.0_f64;

    for i in 0..NUM_POINTS {
        let a = analytic_db[i];
        let m = meas_mag_db[bins[i]];
        let err = (a - m).abs();
        if err > worst_err {
            worst_err = err;
            worst_freq = freqs[i];
            worst_analytic = a;
            worst_measured = m;
        }
        assert!(
            err <= 0.5,
            "at {:.2} Hz: analytic={a:.3} dB, measured={m:.3} dB, err={err:.3} dB (> 0.5 dB)",
            freqs[i]
        );
    }

    println!(
        "P3_2_ANALYTIC points={NUM_POINTS} worst_error_db={worst_err:.5} worst_freq_hz={worst_freq:.2} analytic_db={worst_analytic:.3} measured_db={worst_measured:.3}"
    );
}

#[test]
fn p3_3_sample_rate_change_in_place_and_latency_report() {
    // 1. Zero-delay chain: rebuild in place at 48k -> 96k -> 44.1k with zero allocations
    let mut chain = FilterChain::new(48_000.0, 3);
    chain.band_mut(0).unwrap().configure(FilterShape::Bell, 1_000.0, 6.0, 1.2);
    chain.band_mut(1).unwrap().configure(FilterShape::LowShelf, 250.0, 3.0, 0.7071);
    chain.band_mut(2).unwrap().configure(FilterShape::HighCut, 8_000.0, 0.0, 0.7071);

    let r48 = measure_sine_db(&mut chain, 1_000.0, 48_000.0);
    let (chg1, allocs1) = allocations_during(|| chain.rebuild_for_sample_rate(96_000.0));
    assert_eq!(allocs1, 0);
    assert!(!chg1.latency_changed);
    let r96 = measure_sine_db(&mut chain, 1_000.0, 96_000.0);

    let (chg2, allocs2) = allocations_during(|| chain.rebuild_for_sample_rate(44_100.0));
    assert_eq!(allocs2, 0);
    assert!(!chg2.latency_changed);
    let r44 = measure_sine_db(&mut chain, 1_000.0, 44_100.0);

    assert!((r48 - r96).abs() < 0.15, "48k={r48:.3} dB vs 96k={r96:.3} dB");
    assert!((r48 - r44).abs() < 0.15, "48k={r48:.3} dB vs 44.1k={r44:.3} dB");

    // 2. Delayed chain (2 ms): latency changes across rate transitions and matches measured impulse delay
    let mut delayed = FilterChain::new(48_000.0, 1);
    delayed.band_mut(0).unwrap().configure(FilterShape::Bell, 1_000.0, 0.0, 1.0);
    assert!(delayed.set_delay_ms(2.0));
    assert!(delayed.take_latency_changed());
    assert!(!delayed.take_latency_changed());

    let mut report = Vec::new();
    for (idx, &sr) in [48_000.0_f32, 96_000.0, 44_100.0].iter().enumerate() {
        if idx > 0 {
            let chg = delayed.rebuild_for_sample_rate(sr);
            assert!(chg.latency_changed, "expected latency change at {sr} Hz");
            assert!(delayed.take_latency_changed());
        }
        delayed.reset();
        let reported = delayed.latency_samples();
        let mut impulse_idx = None;
        for n in 0..512 {
            let x = if n == 0 { 1.0_f32 } else { 0.0 };
            let (y, _) = delayed.process_stereo(x, x);
            if y.abs() > 0.5 && impulse_idx.is_none() {
                impulse_idx = Some(n);
            }
        }
        let measured_delay = impulse_idx.expect("impulse should arrive");
        assert_eq!(measured_delay, reported, "sr={sr}: measured {measured_delay} != reported {reported}");
        report.push(format!("{sr:.0}Hz:lat={reported}"));
    }

    println!(
        "P3_3_RATE_CHANGE resp_1khz_48k={r48:.4}dB resp_1khz_96k={r96:.4}dB resp_1khz_44k1={r44:.4}dB delays=[{}]",
        report.join(", ")
    );
}

#[test]
fn p3_4_per_channel_metering() {
    const SR: f32 = 48_000.0;
    let mut meter = MultiChannelMeter::stereo(SR);
    assert_eq!(meter.channel_count(), 2);
    assert_eq!(meter.channel_name(0), Some("L"));
    assert_eq!(meter.channel_name(1), Some("R"));
    meter.set_rms_window_ms(50.0);

    // Feed 1 kHz -6 dBFS sine on Left only; Right is silence (0.0).
    let amp = 10.0_f32.powf(-6.0 / 20.0);
    let mut left_buf = Vec::with_capacity(8192);
    let right_buf = vec![0.0_f32; 8192];
    for n in 0..8192 {
        let s = amp * ((TAU as f32) * 1_000.0 * (n as f32) / SR).sin();
        left_buf.push(s);
    }

    let ((), allocs) = allocations_during(|| {
        meter.process_stereo_block(&left_buf, &right_buf);
    });
    assert_eq!(allocs, 0, "metering must be zero-alloc");

    let l = meter.reading(0).unwrap();
    let r = meter.reading(1).unwrap();
    assert_eq!(l.name, "L");
    assert_eq!(r.name, "R");
    assert!((l.peak_db - (-6.0)).abs() < 0.15, "left peak={}", l.peak_db);
    assert!((l.rms_db - (-9.01)).abs() < 0.2, "left rms={}", l.rms_db);
    assert!((l.peak_hold_db - (-6.0)).abs() < 0.15, "left hold={}", l.peak_hold_db);
    assert_eq!(r.peak_db, -144.0);
    assert_eq!(r.rms_db, -144.0);
    assert_eq!(r.peak_hold_db, -144.0);

    // Verify 5.1 surround named channels: feed only "C" (channel 2)
    let mut sur = MultiChannelMeter::surround_5_1(SR);
    for &s in &left_buf[..256] {
        sur.process_frame(&[0.0, 0.0, s, 0.0, 0.0, 0.0]);
    }
    assert!(sur.peak_db_by_name("C").unwrap() > -10.0);
    for quiet in ["L", "R", "LFE", "Ls", "Rs"] {
        assert_eq!(sur.peak_db_by_name(quiet).unwrap(), -144.0);
    }

    println!(
        "P3_4_METER L(peak={:.2}dB,rms={:.2}dB,hold={:.2}dB) R(peak={:.2}dB,rms={:.2}dB,hold={:.2}dB)",
        l.peak_db, l.rms_db, l.peak_hold_db, r.peak_db, r.rms_db, r.peak_hold_db
    );
}
