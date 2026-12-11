//! Phase 4 proofs: P4.1 steep shapes.
//!
//! Measures the real transition of a low cut from its impulse response at 12,
//! 24 and 48 dB/oct and in brickwall mode, reports measured dB per octave
//! against the requested value, and reports latency and ringing for each.

use std::f64::consts::TAU;

use o3dsp::synthesis::filters::filter_band::BRICKWALL_POLES;
use o3dsp::synthesis::filters::{FilterBand, FilterBandError, FilterShape};
use o3dsp::synthesis::utils::Processor;

const SR: f32 = 48_000.0;
const F0: f32 = 1_000.0;
const N: usize = 4096;
const GRID: usize = 700;

fn impulse_response(band: &mut FilterBand) -> Vec<f64> {
    band.reset();
    let mut h = Vec::with_capacity(N);
    for n in 0..N {
        let x = if n == 0 { 1.0_f32 } else { 0.0 };
        h.push(band.process_sample(x) as f64);
    }
    h
}

fn step_response(band: &mut FilterBand, len: usize) -> Vec<f64> {
    band.reset();
    let mut y = Vec::with_capacity(len);
    for _ in 0..len {
        y.push(band.process_sample(1.0) as f64);
    }
    y
}

fn magnitude_at(h: &[f64], freq: f64, sr: f64) -> f64 {
    let w = TAU * freq / sr;
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    for (n, &x) in h.iter().enumerate() {
        let p = w * n as f64;
        re += x * p.cos();
        im -= x * p.sin();
    }
    (re * re + im * im).sqrt()
}

fn db(m: f64) -> f64 {
    20.0 * m.max(1e-300).log10()
}

/// Measured steepness between the -30 dB and -60 dB points of the stopband.
///
/// Returns `(dB_per_oct, f_low_db_point, f_high_db_point, level_low, level_high)`.
fn measure_transition(h: &[f64]) -> (f64, f64, f64, f64, f64) {
    let f_lo = F0 as f64 / 32.0;
    let f_hi = F0 as f64 * 0.99;
    let ratio = f_hi / f_lo;
    let mut best_30 = (f64::INFINITY, 0.0_f64, 0.0_f64);
    let mut best_60 = (f64::INFINITY, 0.0_f64, 0.0_f64);
    for i in 0..GRID {
        let f = f_lo * ratio.powf(i as f64 / (GRID - 1) as f64);
        let level = db(magnitude_at(h, f, SR as f64));
        let e30 = (level + 30.0).abs();
        if e30 < best_30.0 {
            best_30 = (e30, f, level);
        }
        let e60 = (level + 60.0).abs();
        if e60 < best_60.0 {
            best_60 = (e60, f, level);
        }
    }
    let octaves = (best_30.1 / best_60.1).log2().abs();
    let slope = if octaves > 1e-9 {
        (best_30.2 - best_60.2) / octaves
    } else {
        f64::NAN
    };
    (slope, best_30.1, best_60.1, best_30.2, best_60.2)
}

/// Steepest point of the measured curve in dB per octave, scanned over `lo..hi`.
fn peak_steepness(h: &[f64], lo: f64, hi: f64) -> f64 {
    let n = 400;
    let mut best = 0.0_f64;
    let mut prev: Option<(f64, f64)> = None;
    for i in 0..n {
        let f = lo * (hi / lo).powf(i as f64 / (n - 1) as f64);
        let level = db(magnitude_at(h, f, SR as f64));
        if let Some((pf, pl)) = prev {
            let octaves = (f / pf).log2();
            if octaves > 0.0 {
                best = best.max(((level - pl) / octaves).abs());
            }
        }
        prev = Some((f, level));
    }
    best
}

/// Frequency where the passband first reaches -3 dB, scanning upwards.
fn minus_three_db_point(h: &[f64]) -> f64 {
    let mut f = 1.0_f64;
    while f < SR as f64 * 0.49 {
        if db(magnitude_at(h, f, SR as f64)) >= -3.0 {
            return f;
        }
        f *= 1.001;
    }
    f64::NAN
}

fn low_cut() -> FilterBand {
    let mut band = FilterBand::new(SR);
    band.set_shape(FilterShape::LowCut);
    band.set_frequency_hz(F0);
    band.set_q(std::f32::consts::FRAC_1_SQRT_2);
    band
}

#[test]
fn p4_1_low_cut_slopes() {
    println!("P4_1 requested vs measured low-cut transition (f0 = {F0} Hz, sr = {SR} Hz, Q = 0.7071)");

    for &requested in &[12.0_f32, 24.0, 48.0] {
        let mut band = low_cut();
        band.set_slope_db_per_oct(requested).unwrap();
        band.set_brickwall(false).unwrap();
        let sections = band.active_sections().len();
        let h = impulse_response(&mut band);
        let (measured, f_a, f_b, la, lb) = measure_transition(&h);
        let corner = minus_three_db_point(&h);
        println!(
            "P4_1_SLOPE requested={requested:5.1} measured={measured:6.2} sections={sections} \
             probe={f_a:7.1}Hz@{la:7.2}dB..{f_b:7.1}Hz@{lb:7.2}dB corner={corner:7.1}Hz \
             latency={}",
            band.latency_samples()
        );
        assert!(
            (measured - requested as f64).abs() < requested as f64 * 0.06,
            "requested {requested} dB/oct, measured {measured:.2}"
        );
        assert!(
            (corner - F0 as f64).abs() < F0 as f64 * 0.10,
            "corner moved to {corner:.1} Hz at {requested} dB/oct"
        );
    }

    // Brickwall: 32 poles = 192 dB/oct.
    let mut band = low_cut();
    band.set_brickwall(true).unwrap();
    assert!(band.brickwall());
    let expected = (BRICKWALL_POLES as f64) * 6.0;
    let sections = band.active_sections().len();
    let h = impulse_response(&mut band);
    let (measured, f_a, f_b, la, lb) = measure_transition(&h);
    let corner = minus_three_db_point(&h);
    println!(
        "P4_1_SLOPE requested={:5.1} measured={measured:6.2} sections={sections} \
         probe={f_a:7.1}Hz@{la:7.2}dB..{f_b:7.1}Hz@{lb:7.2}dB corner={corner:7.1}Hz latency={}",
        expected,
        band.latency_samples()
    );
    assert!(
        (measured - expected).abs() < expected * 0.06,
        "brickwall measured {measured:.2} dB/oct, expected {expected:.2}"
    );
    assert!(
        (corner - F0 as f64).abs() < F0 as f64 * 0.10,
        "brickwall corner moved to {corner:.1} Hz"
    );
    assert_eq!(sections, BRICKWALL_POLES / 2);
}

#[test]
fn p4_1_slope_quantisation() {
    println!("P4_1_FRACTIONAL (requested, applied, measured)");

    // Cuts apply exact fractional slopes in 0..=96 dB/oct.
    for &requested in &[12.0_f32, 15.0, 18.0, 21.0, 33.0, 45.0, 96.0] {
        let mut band = low_cut();
        band.set_slope_db_per_oct(requested).unwrap();
        let applied = band.slope_db_per_oct();
        let h = impulse_response(&mut band);
        let (measured, _, _, _, _) = measure_transition(&h);
        println!(
            "P4_1_FRAC requested={requested:5.1} applied={applied:5.1} measured={measured:6.2} \
             sections={}",
            band.active_sections().len()
        );
        assert!(
            (applied - requested).abs() < 1e-4,
            "requested {requested} should apply {requested}, got {applied}"
        );
        assert!(
            (measured - applied as f64).abs() < applied as f64 * 0.06,
            "applied {applied} dB/oct, measured {measured:.2}"
        );
    }

    // Bell accepts fractional slopes and keeps peak gain intact.
    let mut bell = FilterBand::new(SR);
    bell.set_shape(FilterShape::Bell);
    bell.set_frequency_hz(F0);
    bell.set_gain_db(6.0);
    bell.set_slope_db_per_oct(15.0).unwrap();
    assert!((bell.slope_db_per_oct() - 15.0).abs() < 1e-4);
    assert!((bell.magnitude_db_at(F0 as f64) - 6.0).abs() < 0.25);
    bell.set_slope_db_per_oct(20.0).unwrap();
    assert!((bell.slope_db_per_oct() - 20.0).abs() < 1e-4);
    assert!((bell.magnitude_db_at(F0 as f64) - 6.0).abs() < 0.25);
}

#[test]
fn p4_1_repeated_shapes_keep_gain_and_steepen() {
    println!("P4_1_REPEAT (shelf and bell across slopes)");

    let mut shelf_steepness = Vec::new();
    for &slope in &[6.0_f32, 12.0, 24.0, 48.0] {
        let mut shelf = FilterBand::new(SR);
        shelf.set_shape(FilterShape::HighShelf);
        shelf.set_frequency_hz(F0);
        shelf.set_gain_db(6.0);
        shelf.set_slope_db_per_oct(slope).unwrap();
        let applied = shelf.slope_db_per_oct();
        let h = impulse_response(&mut shelf);
        let dc = db(magnitude_at(&h, 20.0, SR as f64));
        let top = db(magnitude_at(&h, 20_000.0, SR as f64));
        let steep = peak_steepness(&h, (F0 as f64) / 16.0, (F0 as f64) * 16.0);
        println!(
            "P4_1_SHELF applied={applied:5.1} dc={dc:6.2}dB top={top:6.2}dB \
             steepest={steep:6.2}dB/oct stages={}",
            shelf.active_sections().len()
        );
        assert!((top - 6.0).abs() < 0.6, "shelf top gain moved to {top:.2} dB");
        assert!(dc.abs() < 0.6, "shelf DC moved to {dc:.2} dB");
        shelf_steepness.push((applied, steep));
    }
    for w in shelf_steepness.windows(2) {
        assert!(
            w[1].1 >= w[0].1 - 0.5,
            "shelf at {} dB/oct is not steeper than at {}",
            w[1].0,
            w[0].0
        );
    }

    let mut bell_steepness = Vec::new();
    for &slope in &[12.0_f32, 24.0, 48.0] {
        let mut bell = FilterBand::new(SR);
        bell.set_shape(FilterShape::Bell);
        bell.set_frequency_hz(F0);
        bell.set_gain_db(6.0);
        bell.set_slope_db_per_oct(slope).unwrap();
        let applied = bell.slope_db_per_oct();
        let h = impulse_response(&mut bell);
        let peak = db(magnitude_at(&h, F0 as f64, SR as f64));
        let steep = peak_steepness(&h, (F0 as f64) * 1.2, (F0 as f64) * 16.0);
        println!(
            "P4_1_BELL applied={applied:5.1} peak={peak:6.2}dB steepest={steep:6.2}dB/oct stages={}",
            bell.active_sections().len()
        );
        assert!((peak - 6.0).abs() < 0.6, "bell peak moved to {peak:.2} dB");
        bell_steepness.push((applied, steep));
    }
    for w in bell_steepness.windows(2) {
        assert!(
            w[1].1 >= w[0].1 - 0.5,
            "bell at {} dB/oct is not steeper than at {}",
            w[1].0,
            w[0].0
        );
    }
}

#[test]
fn p4_1_shape_minimums() {
    let mut band = FilterBand::new(SR);

    // Cuts and band pass reach 0 dB/oct.
    for shape in [FilterShape::LowCut, FilterShape::HighCut, FilterShape::BandPass] {
        band.set_shape(shape);
        assert!(
            band.set_slope_db_per_oct(0.0).is_ok(),
            "{shape:?} should accept 0 dB/oct"
        );
        assert_eq!(band.active_sections().len(), 0, "{shape:?} at 0 dB/oct must pass through");
        assert!(band.set_slope_db_per_oct(96.0).is_ok());
        assert!(band.set_slope_db_per_oct(97.0).is_err());
    }

    // Shelves and tilts start at 6.
    for shape in [
        FilterShape::LowShelf,
        FilterShape::HighShelf,
        FilterShape::TiltShelf,
    ] {
        band.set_shape(shape);
        assert!(band.set_slope_db_per_oct(6.0).is_ok(), "{shape:?} should accept 6");
        assert!(
            band.set_slope_db_per_oct(5.0).is_err(),
            "{shape:?} should reject 5"
        );
        assert!(band.set_slope_db_per_oct(96.0).is_ok());
    }

    // Bell and notch start at 12.
    for shape in [FilterShape::Bell, FilterShape::Notch, FilterShape::AllPass] {
        band.set_shape(shape);
        assert!(band.set_slope_db_per_oct(12.0).is_ok());
        assert!(
            band.set_slope_db_per_oct(6.0).is_err(),
            "{shape:?} should reject 6"
        );
        assert!(band.set_slope_db_per_oct(96.0).is_ok());
    }

    // Brickwall is cut-only.
    band.set_shape(FilterShape::Bell);
    assert_eq!(
        band.set_brickwall(true),
        Err(FilterBandError::BrickwallUnsupported {
            shape: FilterShape::Bell
        })
    );
    band.set_shape(FilterShape::HighCut);
    assert!(band.set_brickwall(true).is_ok());

    // Flat tilt takes its steepness from the gain.
    band.set_shape(FilterShape::FlatTilt);
    assert!(band.set_slope_db_per_oct(24.0).is_err());
    assert!(band.set_slope_db_per_oct(12.0).is_ok());
    println!("P4_1_MINIMUMS ok");
}

#[test]
fn p4_1_stability_and_ringing() {
    println!("P4_1_RINGING (step overshoot and impulse decay)");

    let configs: &[(&str, f32, f32, bool)] = &[
        ("12dB@1k@48k", SR, F0, false),
        ("24dB@1k@48k", SR, F0, false),
        ("48dB@1k@48k", SR, F0, false),
        ("brickwall@1k@48k", SR, F0, true),
        ("brickwall@20Hz@48k", SR, 20.0, true),
        ("brickwall@20Hz@192k", 192_000.0, 20.0, true),
    ];

    for &(label, sr, f0, bw) in configs {
        let mut band = FilterBand::new(sr);
        band.set_shape(FilterShape::LowCut);
        band.set_frequency_hz(f0);
        band.set_q(std::f32::consts::FRAC_1_SQRT_2);
        if bw {
            band.set_brickwall(true).unwrap();
        } else {
            let slope = if label.starts_with("12") {
                12.0
            } else if label.starts_with("24") {
                24.0
            } else {
                48.0
            };
            band.set_slope_db_per_oct(slope).unwrap();
        }

        // Finite, bounded output over a second of program material.
        band.reset();
        let mut peak = 0.0_f64;
        for n in 0..(sr as usize) {
            let t = n as f32 / sr;
            let x = (TAU as f32 * 110.0 * t).sin() * 0.5 + (TAU as f32 * 3_000.0 * t).sin() * 0.2;
            let y = band.process_sample(x) as f64;
            assert!(y.is_finite(), "non-finite output at {label}, sample {n}");
            peak = peak.max(y.abs());
        }
        assert!(peak < 4.0, "output peak {peak:.3} at {label}");

        let step_len = (sr as usize).max(N);
        let step = step_response(&mut band, step_len);
        let peak_step = step.iter().cloned().fold(0.0_f64, f64::max);
        let tail = step[step_len * 3 / 4..].iter().cloned().fold(0.0_f64, f64::max);
        let tail_ratio = if peak_step > 0.0 { tail / peak_step } else { 0.0 };

        let h = impulse_response(&mut band);
        let peak_h = h.iter().cloned().fold(0.0_f64, f64::max);
        let decay = h
            .iter()
            .rposition(|&v| v.abs() > peak_h * 1e-4)
            .unwrap_or(0);

        println!(
            "P4_1_RING config={label} step_peak={peak_step:6.3} \
             settled_tail={:7.2}dB impulse_decay_samples={decay} ir_peak={peak_h:8.5}",
            if tail_ratio > 0.0 {
                20.0 * tail_ratio.log10()
            } else {
                -300.0
            }
        );
        assert!(
            tail_ratio < 0.01,
            "step response still at {:.1}% of peak after the transient at {label}",
            tail_ratio * 100.0
        );
    }

    // HighCut symmetry check at 12, 24, 48 and brickwall
    for &slope in &[12.0_f32, 24.0, 48.0] {
        let mut hc = FilterBand::new(SR);
        hc.set_shape(FilterShape::HighCut);
        hc.set_frequency_hz(F0);
        hc.set_slope_db_per_oct(slope).unwrap();
        assert!((hc.magnitude_db_at(F0 as f64) - (-3.01)).abs() < 0.2);
        assert!(hc.magnitude_db_at(4_000.0) < -(slope as f64) * 1.5);
    }
    let mut hc_bw = FilterBand::new(SR);
    hc_bw.set_shape(FilterShape::HighCut);
    hc_bw.set_frequency_hz(F0);
    hc_bw.set_brickwall(true).unwrap();
    assert!((hc_bw.magnitude_db_at(F0 as f64) - (-3.01)).abs() < 0.25);
    assert!(hc_bw.magnitude_db_at(2_000.0) < -100.0);
}
