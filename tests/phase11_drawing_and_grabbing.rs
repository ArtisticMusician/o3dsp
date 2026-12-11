use std::f64::consts::LN_2;

use o3dsp::synthesis::filters::{
    FilterChain, FilterShape, apply_fitted_bands, detect_spectrum_peak, evaluate_curve_distance,
    fit_freehand_curve, peak_to_filter,
};

#[test]
fn p11_1_free_curve_to_parameters_reuses_phase7_fitter() {
    let sr = 48_000.0_f32;

    // Ground-truth curve built from 3 distinct parametric bands
    let mut truth = FilterChain::new(sr, 3);
    truth.band_mut(0).unwrap().configure(FilterShape::Bell, 180.0, 5.5, 1.4);
    truth.band_mut(1).unwrap().configure(FilterShape::Bell, 950.0, -7.0, 2.2);
    truth.band_mut(2).unwrap().configure(FilterShape::Bell, 4_200.0, 6.0, 1.8);

    // Sample irregular "freehand" pointer coordinates (non-uniform frequency spacing)
    let mut drawn = Vec::with_capacity(90);
    for i in 0..90 {
        let t = i as f64 / 89.0;
        let wobble = 0.008 * (i as f64 * 1.7).sin();
        let f = 25.0_f64 * (18_000.0_f64 / 25.0_f64).powf((t + wobble).clamp(0.0, 1.0));
        let db = truth.magnitude_db_at(f) as f32;
        drawn.push((f, db));
    }

    let fit = fit_freehand_curve(&drawn, sr, 6);
    assert!(!fit.bands.is_empty());

    let mut fitted_chain = FilterChain::new(sr, fit.bands.len());
    apply_fitted_bands(&mut fitted_chain, &fit.bands);

    let (rms_db, max_db) = evaluate_curve_distance(&drawn, &fitted_chain);
    println!(
        "P11_1_FREE_CURVE bands={} rms_err_db={:.5} max_err_db={:.5}",
        fit.bands.len(),
        rms_db,
        max_db
    );
    assert!(rms_db < 0.25, "RMS distance too high: {rms_db} dB");
    assert!(max_db < 0.60, "Max distance too high: {max_db} dB");
}

#[test]
fn p11_2_peak_to_filter_extracts_frequency_and_q_from_width() {
    let n = 256usize;
    let target_f = 2_400.0_f64;
    let target_q = 4.0_f64;
    // Exact -3 dB bandwidth in octaves for Q = 4.0:
    // Q = 1 / (2 * sinh(ln(2)/2 * bw_oct)) => bw_oct = 2 / ln(2) * asinh(1 / (2 * Q))
    let target_bw_oct = (2.0 / LN_2) * (1.0 / (2.0 * target_q)).asinh();

    let mut freqs = Vec::with_capacity(n);
    let mut mags_db = Vec::with_capacity(n);
    for i in 0..n {
        let f = 20.0_f64 * (20_000.0_f64 / 20.0_f64).powf(i as f64 / (n - 1) as f64);
        let oct_dist = (f / target_f).log2();
        let half_bw = 0.5 * target_bw_oct;
        // Lorentzian power resonance peaking at -6 dBFS over a -36 dBFS floor (-3 dB at ±half_bw)
        let peak_lin = 1.0 / (1.0 + (oct_dist / half_bw).powi(2));
        let mag_db = -36.0 + 30.0 * peak_lin;
        // Wait: at ±half_bw, peak_lin = 0.5, so to make the -3 dB width exact we use Gaussian/Lorentzian in dB:
        let _ = mag_db;
        // Exact -3 dB drop at ±half_bw: 10 * log10(floor_p + peak_p / (1 + (d / half_bw)^2))
        let power = 10.0_f64.powf(-4.0) + 10.0_f64.powf(-0.6) / (1.0 + (oct_dist / half_bw).powi(2));
        freqs.push(f);
        mags_db.push((10.0 * power.log10()) as f32);
    }

    let peak = detect_spectrum_peak(&freqs, &mags_db, 2_320.0, 0.35).unwrap();
    let band = peak_to_filter(&freqs, &mags_db, 2_320.0, -6.5).unwrap();

    println!(
        "P11_2_PEAK_TO_FILTER target_f={:.1}Hz detected_f={:.2}Hz target_Q={:.2} bw_oct={:.4} derived_Q={:.3} gain={:.1}dB",
        target_f, band.frequency_hz, target_q, peak.bandwidth_oct, band.q, band.gain_db
    );
    assert_eq!(band.shape, FilterShape::Bell);
    assert!((band.frequency_hz as f64 - target_f).abs() < 25.0);
    assert!((band.q as f64 - target_q).abs() < 0.35);
    assert!((band.gain_db - (-6.5)).abs() < 1e-4);
}
