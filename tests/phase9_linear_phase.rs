use std::alloc::{GlobalAlloc, Layout, System};
use std::f64::consts::TAU;
use std::sync::atomic::{AtomicUsize, Ordering};

use o3dsp::synthesis::filters::{
    BandDynamics, FilterChain, FilterShape, LinearPhaseError, LinearPhaseFilterChain,
    LinearPhaseResolution, MAX_DYNAMIC_LINEAR_PHASE_RESOLUTION,
};
use o3dsp::synthesis::spectral::{Complex64, Fft64};

struct CountingAlloc;
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn p9_1_fir_symmetry_and_magnitude_match() {
    let sr = 48_000.0_f32;
    let mut chain = FilterChain::new(sr, 3);
    chain.band_mut(0).unwrap().configure(FilterShape::LowShelf, 140.0, 4.5, 0.707);
    chain.band_mut(1).unwrap().configure(FilterShape::Bell, 1_200.0, -6.0, 1.8);
    chain.band_mut(2).unwrap().configure(FilterShape::HighShelf, 6_500.0, 3.5, 0.707);

    let mut lp = LinearPhaseFilterChain::new(sr, LinearPhaseResolution::High);
    lp.sync_from_chain(&chain).unwrap();

    // 1. Exact impulse response symmetry h[k] == h[N - 1 - k]
    let ir = lp.impulse_response_left();
    let n = ir.len();
    let mut max_asym = 0.0_f32;
    for k in 0..(n / 2) {
        max_asym = max_asym.max((ir[k] - ir[n - 1 - k]).abs());
    }
    assert!(max_asym < 1e-6, "FIR asymmetry {max_asym}");

    // 2. Magnitude match against analytic FilterChain across 100 log-spaced frequencies (100 Hz..16 kHz)
    let fft_len = 16_384usize;
    let fft = Fft64::new(fft_len);
    let mut buf = vec![Complex64::zero(); fft_len];
    for (i, &v) in ir.iter().enumerate() {
        buf[i] = Complex64::new(v as f64, 0.0);
    }
    fft.forward(&mut buf);

    let mut worst_err_db = 0.0_f64;
    let mut worst_freq_hz = 0.0_f64;
    for i in 0..100 {
        let f = 100.0_f64 * (16_000.0_f64 / 100.0_f64).powf(i as f64 / 99.0);
        // Evaluate DTFT at exact frequency f for precision between FFT bins
        let w = TAU * f / sr as f64;
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (k, &h) in ir.iter().enumerate() {
            let ang = w * k as f64;
            re += h as f64 * ang.cos();
            im -= h as f64 * ang.sin();
        }
        let fir_db = 20.0 * re.hypot(im).max(1e-12).log10();
        let analytic_db = chain.magnitude_db_at(f);
        let err = (fir_db - analytic_db).abs();
        if err > worst_err_db {
            worst_err_db = err;
            worst_freq_hz = f;
        }
    }

    println!(
        "P9_1_MAGNITUDE ir_len={} max_asym={:.2e} worst_err_db={:.5} at {:.2}Hz",
        n, max_asym, worst_err_db, worst_freq_hz
    );
    assert!(
        worst_err_db < 0.5,
        "worst linear-phase magnitude error {worst_err_db} dB at {worst_freq_hz} Hz"
    );
}

#[test]
fn p9_1_reported_latency_equals_measured_delay() {
    let sr = 48_000.0_f32;
    for res in [
        LinearPhaseResolution::Low,
        LinearPhaseResolution::Medium,
        LinearPhaseResolution::High,
        LinearPhaseResolution::VeryHigh,
    ] {
        let mut lp = LinearPhaseFilterChain::new(sr, res);
        let reported = lp.latency_samples();
        let total = reported + 1024;
        let mut out = Vec::with_capacity(total);
        for i in 0..total {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let (l, _) = lp.process_stereo(x, x);
            out.push(l);
        }
        let (peak_idx, &peak_val) = out
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap();
        println!(
            "P9_1_LATENCY res={:?} reported={} measured_peak_idx={} peak_val={:.6}",
            res, reported, peak_idx, peak_val
        );
        assert_eq!(peak_idx, reported, "latency mismatch for {res:?}");
        assert!((peak_val - 1.0).abs() < 1e-5, "unity impulse peak {peak_val}");
    }
}

#[test]
fn p9_1_dynamic_bands_supported_up_to_limit_and_refused_above() {
    let sr = 48_000.0_f32;
    let mut chain = FilterChain::new(sr, 1);
    let band = chain.band_mut(0).unwrap();
    band.configure(FilterShape::Bell, 1_000.0, 0.0, 1.5);
    let mut dyn_cfg = BandDynamics::default();
    dyn_cfg.enabled = true;
    dyn_cfg.threshold_db = -24.0;
    dyn_cfg.ratio = 4.0;
    dyn_cfg.range_db = 12.0;
    dyn_cfg.attack_ms = 2.0;
    dyn_cfg.release_ms = 40.0;
    band.set_dynamics(dyn_cfg).unwrap();

    // Supported at High resolution
    let mut lp = LinearPhaseFilterChain::new(sr, MAX_DYNAMIC_LINEAR_PHASE_RESOLUTION);
    lp.sync_from_chain(&chain).unwrap();

    let mut l_buf = vec![0.0_f32; 4_096];
    let mut r_buf = vec![0.0_f32; 4_096];
    for (i, (l, r)) in l_buf.iter_mut().zip(r_buf.iter_mut()).enumerate() {
        let s = (TAU * 1_000.0 * i as f64 / sr as f64).sin() as f32 * 0.5;
        *l = s;
        *r = s;
    }
    lp.process_block(&mut l_buf, &mut r_buf);
    let gr = lp.dynamic_bands()[0].gain_reduction_db();
    assert!(gr < -2.0, "expected dynamic gain reduction at High resolution, got {gr}");

    // Refused above MAX_DYNAMIC_LINEAR_PHASE_RESOLUTION
    let err = lp
        .set_resolution(LinearPhaseResolution::VeryHigh, true)
        .unwrap_err();
    assert_eq!(
        err,
        LinearPhaseError::DynamicBandsUnsupportedAtResolution {
            requested: LinearPhaseResolution::VeryHigh,
            max_supported: MAX_DYNAMIC_LINEAR_PHASE_RESOLUTION,
        }
    );
    let msg = err.to_string();
    assert!(!msg.is_empty());

    let mut lp_max = LinearPhaseFilterChain::new(sr, LinearPhaseResolution::Maximum);
    let sync_err = lp_max.sync_from_chain(&chain).unwrap_err();
    assert!(matches!(
        sync_err,
        LinearPhaseError::DynamicBandsUnsupportedAtResolution { .. }
    ));

    println!("P9_1_DYNAMIC gr_at_high={:.2}dB refused_msg=\"{}\"", gr, msg);
}

#[test]
fn p9_1_zero_audio_thread_allocations() {
    let sr = 48_000.0_f32;
    let mut chain = FilterChain::new(sr, 2);
    chain.band_mut(0).unwrap().configure(FilterShape::Bell, 800.0, 3.0, 1.2);
    chain.band_mut(1).unwrap().configure(FilterShape::LowCut, 60.0, 0.0, 0.707);

    let mut lp = LinearPhaseFilterChain::new(sr, LinearPhaseResolution::Medium);
    lp.sync_from_chain(&chain).unwrap();

    let mut l = vec![0.1_f32; 512];
    let mut r = vec![-0.1_f32; 512];
    // Warm up once, then measure
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    lp.process_block(&mut l, &mut r);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    println!("P9_1_ALLOCS allocs={allocs}");
    assert_eq!(allocs, 0, "linear-phase process_block allocated {allocs} times");
}
