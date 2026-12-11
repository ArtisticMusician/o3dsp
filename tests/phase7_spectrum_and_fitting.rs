//! Phase 7 proofs (o3dsp):
//! - P7.1 Log-spaced spectrum analyzer + wait-free SpectrumFeed (zero audio-thread allocs)
//! - P7.2 Fitting a filter chain to a target curve built from three known resonances

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::f64::consts::TAU;

use o3dsp::synthesis::filters::{
    FilterChain, FilterShape, apply_fitted_bands, fit_filter_chain,
};
use o3dsp::synthesis::spectral::{LogSpectrumAnalyzer, SpectrumFeed};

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

#[test]
fn p7_1_spectrum_feed_single_tone_peak_and_zero_alloc() {
    const SR: f32 = 48_000.0;
    const FFT_SIZE: usize = 4096;
    const BINS: usize = 128;

    let mut analyzer = LogSpectrumAnalyzer::new(SR, FFT_SIZE, BINS, 20.0, 20_000.0);
    let feed = SpectrumFeed::new(BINS, 20.0, 20_000.0);

    let block: Vec<f32> = (0..FFT_SIZE)
        .map(|n| ((TAU as f32) * 1_000.0 * (n as f32) / SR).sin())
        .collect();

    let ((), allocs) = allocations_during(|| {
        if analyzer.push_block(&block) {
            feed.publish(analyzer.magnitudes_db());
        }
    });
    assert_eq!(allocs, 0, "spectrum analysis + feed publish must not allocate");

    let mut ui_bins = vec![-144.0_f32; BINS];
    let seq = feed.read_into(&mut ui_bins);
    assert!(seq >= 1);

    let (peak_idx, &peak_db) = ui_bins
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let peak_freq = analyzer.bin_freqs_hz()[peak_idx];
    let rel_err = ((peak_freq - 1_000.0) / 1_000.0).abs();
    assert!(rel_err < 0.05, "peak at {peak_freq:.1} Hz (expected ~1000 Hz)");
    assert!(peak_db > -6.0, "peak_db={peak_db:.2} dB");

    // Far-off low/high bins stay quiet
    assert!(ui_bins[0] < -45.0, "20 Hz bin={:.2}", ui_bins[0]);
    assert!(ui_bins[BINS - 1] < -45.0, "20 kHz bin={:.2}", ui_bins[BINS - 1]);

    println!(
        "P7_1_SPECTRUM_FEED bins={BINS} peak_bin={peak_idx} peak_freq={peak_freq:.2}Hz peak_db={peak_db:.2}dB allocs={allocs}"
    );
}

#[test]
fn p7_2_fit_three_known_resonances() {
    const SR: f32 = 48_000.0;
    const N: usize = 128;

    let orig = [
        (220.0_f32, 6.0_f32, 2.0_f32),
        (1_100.0_f32, -5.5_f32, 3.0_f32),
        (4_800.0_f32, 4.5_f32, 1.8_f32),
    ];
    let mut ref_chain = FilterChain::new(SR, orig.len());
    for (i, &(f, g, q)) in orig.iter().enumerate() {
        ref_chain.band_mut(i).unwrap().configure(FilterShape::Bell, f, g, q);
    }

    let freqs: Vec<f64> = (0..N)
        .map(|i| 30.0 * (16_000.0 / 30.0_f64).powf(i as f64 / (N - 1) as f64))
        .collect();
    let mut target_db = vec![0.0_f64; N];
    ref_chain.evaluate_magnitude_db(&freqs, &mut target_db);

    let fit = fit_filter_chain(&freqs, &target_db, SR, 3);
    assert_eq!(fit.bands.len(), 3, "expected 3 fitted bands");

    let mut fitted_chain = FilterChain::new(SR, 3);
    apply_fitted_bands(&mut fitted_chain, &fit.bands);
    let mut fitted_db = vec![0.0_f64; N];
    fitted_chain.evaluate_magnitude_db(&freqs, &mut fitted_db);

    let worst_err = target_db
        .iter()
        .zip(fitted_db.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    for (i, (&(of, og, oq), fb)) in orig.iter().zip(fit.bands.iter()).enumerate() {
        let df_pct = ((fb.frequency_hz - of) / of).abs() * 100.0;
        let dg = (fb.gain_db - og).abs();
        let dq = (fb.q - oq).abs();
        println!(
            "P7_2_BAND_{i} orig=({of:.1}Hz,{og:+.2}dB,Q={oq:.2}) fitted=({:.1}Hz,{:+.2}dB,Q={:.2}) dist=(df={df_pct:.2}%,dg={dg:.3}dB,dq={dq:.3})",
            fb.frequency_hz, fb.gain_db, fb.q
        );
        assert!(df_pct < 3.0, "band {i} freq error {df_pct:.2}%");
        assert!(dg < 0.25, "band {i} gain error {dg:.3} dB");
        assert!(dq < 0.25, "band {i} Q error {dq:.3}");
    }
    println!(
        "P7_2_FIT worst_error_db={worst_err:.5} rms_error_db={:.5}",
        fit.rms_error_db
    );
    assert!(worst_err < 0.25, "worst response error {worst_err:.4} dB");
}
