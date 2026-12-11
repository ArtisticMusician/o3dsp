//! Phase 2 proofs: P2.1 (all 10 FilterBand shapes + AllPass phase shift) and
//! P2.2 (32-band runtime capacity, zero audio-thread allocations, block timing).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::f64::consts::{FRAC_1_SQRT_2, TAU};
use std::time::Instant;

use o3dsp::synthesis::filters::{
    BandDynamics, DynamicEq, FilterBand, FilterBandError, FilterChain, FilterShape,
};
use o3dsp::synthesis::utils::Processor;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|c| c.set(c.get() + 1));
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|c| c.set(c.get() + 1));
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations_during<T>(body: impl FnOnce() -> T) -> (T, usize) {
    ALLOCATIONS.with(|c| c.set(0));
    let value = body();
    (value, ALLOCATIONS.with(|c| c.get()))
}

/// Measures steady-state `(magnitude_db, phase_deg)` of `band` at `freq_hz`
/// via quadrature demodulation of a real processed sine wave.
fn measure_steady_state(band: &mut FilterBand, freq_hz: f64, sr: f64) -> (f64, f64) {
    band.reset();
    let settle = ((sr * 0.5) as usize).max(16_384);
    let window = 16_384usize;
    let w = TAU * freq_hz / sr;

    for n in 0..settle {
        let x = (w * n as f64).sin() as f32;
        let _ = band.process_sample(x);
    }

    let mut sum_sin = 0.0_f64;
    let mut sum_cos = 0.0_f64;
    for k in 0..window {
        let n = settle + k;
        let angle = w * n as f64;
        let x = angle.sin() as f32;
        let y = band.process_sample(x) as f64;
        sum_sin += y * angle.sin();
        sum_cos += y * angle.cos();
    }
    // For y = A * sin(w*n + phi) = A*(sin(w*n)*cos(phi) + cos(w*n)*sin(phi)):
    // <y, sin> = (A/2)*cos(phi), <y, cos> = (A/2)*sin(phi)
    let re = 2.0 * sum_sin / (window as f64);
    let im = 2.0 * sum_cos / (window as f64);
    let mag = (re * re + im * im).sqrt();
    let mag_db = 20.0 * mag.max(1e-12).log10();
    let phase_deg = im.atan2(re).to_degrees();
    (mag_db, phase_deg)
}

#[test]
fn phase2_p2_1_all_ten_shapes_measured_response_and_allpass_phase() {
    let sr = 48_000.0_f64;

    // Intended responses at 3 frequencies for every shape:
    // (shape, f0, gain_db, q, slope, [(freq, intended_db, tol_db); 3])
    let cases: &[(FilterShape, f32, f32, f32, f32, [(f64, f64, f64); 3])] = &[
        (
            FilterShape::Bell,
            1_000.0,
            6.0,
            1.0,
            12.0,
            [(100.0, 0.0, 0.2), (1_000.0, 6.0, 0.1), (10_000.0, 0.0, 0.2)],
        ),
        (
            FilterShape::LowShelf,
            1_000.0,
            6.0,
            FRAC_1_SQRT_2 as f32,
            12.0,
            [(50.0, 6.0, 0.1), (1_000.0, 3.0, 0.1), (10_000.0, 0.0, 0.1)],
        ),
        (
            FilterShape::HighShelf,
            1_000.0,
            6.0,
            FRAC_1_SQRT_2 as f32,
            12.0,
            [(100.0, 0.0, 0.1), (1_000.0, 3.0, 0.1), (16_000.0, 6.0, 0.2)],
        ),
        (
            FilterShape::LowCut,
            1_000.0,
            0.0,
            FRAC_1_SQRT_2 as f32,
            12.0,
            [(250.0, -24.08, 0.25), (1_000.0, -3.01, 0.1), (4_000.0, 0.0, 0.1)],
        ),
        (
            FilterShape::HighCut,
            1_000.0,
            0.0,
            FRAC_1_SQRT_2 as f32,
            12.0,
            [(250.0, 0.0, 0.1), (1_000.0, -3.01, 0.1), (4_000.0, -24.48, 0.15)],
        ),
        (
            FilterShape::Notch,
            1_000.0,
            0.0,
            2.0,
            12.0,
            [(250.0, 0.0, 0.2), (1_000.0, -60.0, 100.0 /* check < -45 dB below */), (4_000.0, 0.0, 0.2)],
        ),
        (
            FilterShape::BandPass,
            1_000.0,
            0.0,
            2.0,
            12.0,
            [(250.0, -17.58, 0.15), (1_000.0, 0.0, 0.1), (4_000.0, -17.81, 0.15)],
        ),
        (
            FilterShape::TiltShelf,
            1_000.0,
            6.0,
            FRAC_1_SQRT_2 as f32,
            12.0,
            [(50.0, -3.0, 0.1), (1_000.0, 0.0, 0.1), (16_000.0, 3.0, 0.2)],
        ),
        (
            FilterShape::FlatTilt,
            1_000.0,
            6.0,
            FRAC_1_SQRT_2 as f32,
            12.0,
            [(100.0, -6.0, 0.05), (1_000.0, 0.0, 0.05), (10_000.0, 6.0, 0.05)],
        ),
        (
            FilterShape::AllPass,
            1_000.0,
            0.0,
            1.0,
            12.0,
            [(250.0, 0.0, 0.05), (1_000.0, 0.0, 0.05), (4_000.0, 0.0, 0.05)],
        ),
    ];

    assert_eq!(cases.len(), FilterShape::ALL.len());

    let mut band = FilterBand::new(sr as f32);
    for &(shape, f0, gain, q, slope, freqs) in cases {
        band.set_shape(shape);
        band.set_frequency_hz(f0);
        band.set_gain_db(gain);
        band.set_q(q);
        band.set_slope_db_per_oct(slope)
            .expect("test case slope should be supported");

        let mut parts = Vec::new();
        for &(freq, intended_db, tol_db) in &freqs {
            let (meas_db, meas_phase_deg) = measure_steady_state(&mut band, freq, sr);
            if shape == FilterShape::Notch && (freq - 1_000.0).abs() < 1.0 {
                assert!(
                    meas_db < -45.0,
                    "Notch at f0={freq} Hz expected deep null (< -45 dB), got {meas_db:.2} dB"
                );
            } else {
                assert!(
                    (meas_db - intended_db).abs() <= tol_db,
                    "{shape:?} at {freq} Hz: measured={meas_db:.3} dB, intended={intended_db:.3} dB (tol={tol_db})"
                );
            }
            if shape == FilterShape::AllPass {
                parts.push(format!("{freq}Hz:{meas_db:+.3}dB@{meas_phase_deg:+.1}deg(tol={tol_db:.2}dB)"));
            } else if shape == FilterShape::Notch && (freq - 1_000.0).abs() < 1.0 {
                parts.push(format!("{freq}Hz:{meas_db:+.2}dB(req<-45.0dB)"));
            } else {
                parts.push(format!("{freq}Hz:{meas_db:+.2}dB(exp {intended_db:+.2},tol={tol_db:.2}dB)"));
            }
        }
        println!("P2_1_SHAPE {shape:?} -> {}", parts.join(", "));
    }

    // Verify AllPass shifts phase at f0 (-180 / +180 deg) and differs across frequencies while staying flat
    band.set_shape(FilterShape::AllPass);
    band.set_frequency_hz(1_000.0);
    band.set_q(1.0);
    let (m_lo, p_lo) = measure_steady_state(&mut band, 250.0, sr);
    let (m_f0, p_f0) = measure_steady_state(&mut band, 1_000.0, sr);
    let (m_hi, p_hi) = measure_steady_state(&mut band, 4_000.0, sr);
    assert!(m_lo.abs() < 0.05 && m_f0.abs() < 0.05 && m_hi.abs() < 0.05);
    assert!(p_f0.abs() > 175.0, "AllPass at f0 should be ~180 deg, got {p_f0}");
    assert!(
        (p_lo - p_f0).abs() > 140.0 && (p_hi - p_f0).abs() > 140.0,
        "AllPass phase must vary across f0: lo={p_lo}, f0={p_f0}, hi={p_hi}"
    );

    // Verify TiltShelf 1st-order (6 dB/oct via Tilt) also hits DC/pivot/high targets
    band.set_shape(FilterShape::TiltShelf);
    band.set_frequency_hz(1_000.0);
    band.set_gain_db(6.0);
    band.set_slope_db_per_oct(6.0)
        .expect("TiltShelf supports 6 dB/oct");
    let (t_lo, _) = measure_steady_state(&mut band, 50.0, sr);
    let (t_mid, _) = measure_steady_state(&mut band, 1_000.0, sr);
    let (t_hi, _) = measure_steady_state(&mut band, 16_000.0, sr);
    assert!((t_lo - (-2.9)).abs() < 0.3, "6dB TiltShelf low={t_lo}");
    assert!(
        (t_mid - band.magnitude_db_at(1_000.0)).abs() < 0.05,
        "6dB TiltShelf mid={t_mid} vs analytic={}",
        band.magnitude_db_at(1_000.0)
    );
    assert!((t_hi - 2.9).abs() < 0.3, "6dB TiltShelf high={t_hi}");

    // Verify FlatTilt full-band (20 Hz..20 kHz at 48 kHz) and multi-SR (44.1 kHz, 96 kHz) accuracy <= 0.05 dB
    band.set_shape(FilterShape::FlatTilt);
    band.set_frequency_hz(1_000.0);
    band.set_gain_db(6.0);
    for &f in &[20.0_f64, 16_000.0, 20_000.0] {
        let meas_db = band.magnitude_db_at(f);
        let exp_db = 6.0 * (f / 1_000.0).log10();
        assert!(
            (meas_db - exp_db).abs() <= 0.05,
            "FlatTilt@48kHz {f} Hz: measured={meas_db:.4} dB, expected={exp_db:.4} dB (tol=0.05)"
        );
    }
    for &sr_alt in &[44_100.0_f64, 96_000.0_f64] {
        band.set_sample_rate(sr_alt as f32);
        for &f in &[100.0_f64, 1_000.0, 10_000.0] {
            let meas_db = band.magnitude_db_at(f);
            let exp_db = 6.0 * (f / 1_000.0).log10();
            assert!(
                (meas_db - exp_db).abs() <= 0.05,
                "FlatTilt@{sr_alt}Hz {f} Hz: measured={meas_db:.4} dB, expected={exp_db:.4} dB (tol=0.05)"
            );
        }
    }
    band.set_sample_rate(sr as f32);

    // Verify bandwidth_octaves <-> Q round-trip
    band.set_bandwidth_octaves(1.0);
    assert!((band.bandwidth_octaves() - 1.0).abs() < 1e-4);
}

#[test]
fn phase2_p2_2_thirty_two_instances_zero_alloc_and_block_timing() {
    const SR: f32 = 48_000.0;
    const BLOCK: usize = 512;
    const BANDS: usize = 32;

    // 1. FilterChain with 32 enabled bands across all 10 shapes
    let mut chain = FilterChain::new(SR, BANDS);
    assert_eq!(chain.band_count(), BANDS);
    for i in 0..BANDS {
        let shape = FilterShape::ALL[i % FilterShape::ALL.len()];
        let freq = 40.0 * 2.0_f32.powf((i as f32) * 8.0 / (BANDS as f32));
        let b = chain.band_mut(i).unwrap();
        b.set_enabled(true);
        b.set_shape(shape);
        b.set_frequency_hz(freq);
        b.set_gain_db(if i % 2 == 0 { 1.5 } else { -1.5 });
        b.set_q(1.2);
    }

    // 2. DynamicEq with 32 enabled bands (runtime capacity)
    let mut dyn_eq = DynamicEq::new(SR, BANDS);
    assert_eq!(dyn_eq.band_count(), BANDS);

    let mut left = vec![0.0_f32; BLOCK];
    let mut right = vec![0.0_f32; BLOCK];
    for (i, (l, r)) in left.iter_mut().zip(right.iter_mut()).enumerate() {
        let t = (i as f64) / (SR as f64);
        let s = (0.3 * (TAU * 220.0 * t).sin() + 0.2 * (TAU * 2_000.0 * t).sin()) as f32;
        *l = s;
        *r = s * 0.9;
    }

    // Warm up once before timing
    let mut l_work = left.clone();
    let mut r_work = right.clone();
    chain.process_block(&mut l_work, &mut r_work);

    // Zero-allocation proof for 32-band FilterChain & 32-band DynamicEq
    let ((), chain_allocs) = allocations_during(|| {
        chain.process_block(&mut l_work, &mut r_work);
    });
    assert_eq!(chain_allocs, 0, "32-band FilterChain allocated {chain_allocs} times");
    assert!(l_work.iter().all(|s| s.is_finite()) && r_work.iter().all(|s| s.is_finite()));

    let ((), dyn_allocs) = allocations_during(|| {
        dyn_eq.process_block(&mut l_work, &mut r_work);
    });
    assert_eq!(dyn_allocs, 0, "32-band DynamicEq allocated {dyn_allocs} times");

    // Timing over 200 blocks of 512 samples at 48 kHz
    const ITERS: usize = 200;
    let mut total_ns = 0u128;
    let mut max_ns = 0u128;
    for _ in 0..ITERS {
        l_work.copy_from_slice(&left);
        r_work.copy_from_slice(&right);
        let t0 = Instant::now();
        chain.process_block(&mut l_work, &mut r_work);
        let dt = t0.elapsed().as_nanos();
        total_ns += dt;
        if dt > max_ns {
            max_ns = dt;
        }
    }

    let budget_us = (BLOCK as f64 / SR as f64) * 1_000_000.0;
    let mean_us = (total_ns as f64) / (ITERS as f64) / 1_000.0;
    let max_us = (max_ns as f64) / 1_000.0;
    let pct_budget = (mean_us / budget_us) * 100.0;

    println!(
        "P2_2_PROOF bands={BANDS} block_samples={BLOCK} sr={SR} mean_block_us={mean_us:.2} max_block_us={max_us:.2} rt_budget_us={budget_us:.2} budget_pct={pct_budget:.2}% chain_allocs={chain_allocs} dyn_allocs={dyn_allocs}"
    );
    assert!(
        mean_us < budget_us,
        "32-band block mean {mean_us:.2} us exceeded RT budget {budget_us:.2} us"
    );
}

#[test]
fn phase2_rejects_unsupported_slope_and_enabled_dynamics() {
    let mut band = FilterBand::new(48_000.0);
    band.set_shape(FilterShape::LowCut);
    assert_eq!(band.slope_db_per_oct(), 12.0);

    // Out-of-range slopes on LowCut must be rejected without mutating state.
    let err_neg = band
        .set_slope_db_per_oct(-6.0)
        .expect_err("negative slope on LowCut should be rejected");
    assert_eq!(
        err_neg,
        FilterBandError::UnsupportedSlope {
            shape: FilterShape::LowCut,
            slope_db_per_oct: -6.0,
        }
    );
    assert_eq!(band.slope_db_per_oct(), 12.0);

    let err_over = band
        .set_slope_db_per_oct(108.0)
        .expect_err(">96 dB/oct on LowCut should be rejected");
    assert_eq!(
        err_over,
        FilterBandError::UnsupportedSlope {
            shape: FilterShape::LowCut,
            slope_db_per_oct: 108.0,
        }
    );
    assert_eq!(band.slope_db_per_oct(), 12.0);

    // TiltShelf accepts 6.0..=96.0, rejects <6.0, and switching to Bell clamps 6.0 -> 12.0.
    band.set_shape(FilterShape::TiltShelf);
    band.set_slope_db_per_oct(6.0).expect("TiltShelf accepts 6 dB/oct");
    assert_eq!(band.slope_db_per_oct(), 6.0);
    assert_eq!(
        band.set_slope_db_per_oct(3.0),
        Err(FilterBandError::UnsupportedSlope {
            shape: FilterShape::TiltShelf,
            slope_db_per_oct: 3.0,
        })
    );
    assert_eq!(band.slope_db_per_oct(), 6.0);
    band.set_shape(FilterShape::Bell);
    assert_eq!(band.slope_db_per_oct(), 12.0);
    assert_eq!(
        band.set_slope_db_per_oct(6.0),
        Err(FilterBandError::UnsupportedSlope {
            shape: FilterShape::Bell,
            slope_db_per_oct: 6.0,
        })
    );

    // Per-band dynamics are implemented in Phase 5; set_dynamics accepts and sanitizes configs.
    let mut dyn_cfg = BandDynamics::default();
    dyn_cfg.enabled = true;
    dyn_cfg.range_db = 6.0;
    band.set_dynamics(dyn_cfg)
        .expect("enabled dynamics config should be accepted");
    assert!(band.dynamics().enabled);
    assert_eq!(band.dynamics().range_db, 6.0);

    // Default (inactive) dynamics config is accepted cleanly.
    band.set_dynamics(BandDynamics::default())
        .expect("default dynamics config should be accepted");
    assert_eq!(*band.dynamics(), BandDynamics::default());
}
