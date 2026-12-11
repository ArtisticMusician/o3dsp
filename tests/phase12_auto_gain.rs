use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::f64::consts::TAU;
use std::sync::atomic::{AtomicUsize, Ordering};

use o3dsp::synthesis::filters::{FilterChain, FilterShape};
use o3dsp::synthesis::metering::LufsMeter;
use o3dsp::synthesis::utils::AutoGainCompensator;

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

fn pink_multisine_stereo(sr: f32, len: usize) -> (Vec<f32>, Vec<f32>) {
    let freqs: Vec<f64> = (0..40)
        .map(|k| 50.0_f64 * (12_000.0_f64 / 50.0_f64).powf(k as f64 / 39.0))
        .collect();
    let mut l = vec![0.0_f32; len];
    let mut r = vec![0.0_f32; len];
    for i in 0..len {
        let t = i as f64 / sr as f64;
        let mut sl = 0.0_f64;
        let mut sr_acc = 0.0_f64;
        for (k, &f) in freqs.iter().enumerate() {
            let w = 1.0 / (f / 200.0).sqrt();
            let ph_l = k as f64 * 0.73;
            let ph_r = k as f64 * 1.19;
            sl += w * (TAU * f * t + ph_l).sin();
            sr_acc += w * (TAU * f * t + ph_r).sin();
        }
        l[i] = (sl * 0.03) as f32;
        r[i] = (sr_acc * 0.03) as f32;
    }
    (l, r)
}

fn measure_lufs(sr: f32, left: &[f32], right: &[f32]) -> f32 {
    let mut meter = LufsMeter::new(sr);
    for (&l, &r) in left.iter().zip(right.iter()) {
        meter.process_stereo(l, r);
    }
    meter.integrated()
}

fn run_static_case(name: &str, chain: &mut FilterChain) {
    let sr = 48_000.0_f32;
    let total = 48_000 * 3; // 3 seconds
    let settle = 48_000; // skip first 1s settling
    let (dry_l, dry_r) = pink_multisine_stereo(sr, total);

    let mut off_l = dry_l.clone();
    let mut off_r = dry_r.clone();
    chain.process_block(&mut off_l, &mut off_r);

    let mut on_l = off_l.clone();
    let mut on_r = off_r.clone();
    let mut agc = AutoGainCompensator::new_k_weighted(sr);
    agc.process_block_stereo(&dry_l, &dry_r, &mut on_l, &mut on_r);

    let in_lufs = measure_lufs(sr, &dry_l[settle..], &dry_r[settle..]);
    let off_lufs = measure_lufs(sr, &off_l[settle..], &off_r[settle..]);
    let on_lufs = measure_lufs(sr, &on_l[settle..], &on_r[settle..]);

    let off_diff = off_lufs - in_lufs;
    let on_diff = on_lufs - in_lufs;
    println!(
        "P12_1_{name} in={in_lufs:.2}LUFS off_diff={off_diff:+.2}LU on_diff={on_diff:+.2}LU comp={:+.2}dB",
        agc.compensation_db()
    );
    assert!(
        off_diff.abs() > 1.0,
        "{name}: expected uncompensated EQ to shift loudness > 1 LU, got {off_diff}"
    );
    assert!(
        on_diff.abs() < 0.5,
        "{name}: expected auto-gain to match within 0.5 LU, got {on_diff}"
    );
}

#[test]
fn p12_1_static_cut_boost_mixed_and_moving_settings() {
    let sr = 48_000.0_f32;

    // 1. Cut-only
    let mut cut_chain = FilterChain::new(sr, 3);
    cut_chain.band_mut(0).unwrap().configure(FilterShape::LowShelf, 350.0, -5.5, 0.707);
    cut_chain.band_mut(1).unwrap().configure(FilterShape::Bell, 900.0, -9.0, 0.45);
    cut_chain.band_mut(2).unwrap().configure(FilterShape::HighShelf, 1_800.0, -6.0, 0.707);
    run_static_case("CUT_ONLY", &mut cut_chain);

    // 2. Boost-only
    let mut boost_chain = FilterChain::new(sr, 2);
    boost_chain.band_mut(0).unwrap().configure(FilterShape::Bell, 1_100.0, 8.0, 0.45);
    boost_chain.band_mut(1).unwrap().configure(FilterShape::LowShelf, 600.0, 5.0, 0.707);
    run_static_case("BOOST_ONLY", &mut boost_chain);

    // 3. Mixed
    let mut mixed_chain = FilterChain::new(sr, 3);
    mixed_chain.band_mut(0).unwrap().configure(FilterShape::Bell, 2_200.0, 9.0, 0.55);
    mixed_chain.band_mut(1).unwrap().configure(FilterShape::Bell, 220.0, -6.0, 0.9);
    mixed_chain.band_mut(2).unwrap().configure(FilterShape::HighShelf, 3_500.0, 5.0, 0.707);
    run_static_case("MIXED", &mut mixed_chain);

    // 4. Moving settings mid-stream (sweeping bell -9 dB -> +9 dB over 4 seconds)
    let total = 48_000 * 4;
    let settle = 48_000;
    let (dry_l, dry_r) = pink_multisine_stereo(sr, total);
    let mut off_l = dry_l.clone();
    let mut off_r = dry_r.clone();
    let mut on_l = vec![0.0_f32; total];
    let mut on_r = vec![0.0_f32; total];

    let mut sweep_chain = FilterChain::new(sr, 2);
    sweep_chain.band_mut(0).unwrap().configure(FilterShape::Bell, 1_200.0, -9.0, 0.65);
    sweep_chain.band_mut(1).unwrap().configure(FilterShape::HighShelf, 4_000.0, 3.0, 0.707);

    let mut agc = AutoGainCompensator::new_k_weighted(sr);
    let block = 512usize;
    for start in (0..total).step_by(block) {
        let end = (start + block).min(total);
        let progress = start as f32 / total as f32;
        let gain_db = -9.0 + 18.0 * progress;
        sweep_chain.band_mut(0).unwrap().set_gain_db(gain_db);
        sweep_chain.process_block(&mut off_l[start..end], &mut off_r[start..end]);
        on_l[start..end].copy_from_slice(&off_l[start..end]);
        on_r[start..end].copy_from_slice(&off_r[start..end]);
        agc.process_block_stereo(
            &dry_l[start..end],
            &dry_r[start..end],
            &mut on_l[start..end],
            &mut on_r[start..end],
        );
    }

    let in_lufs = measure_lufs(sr, &dry_l[settle..], &dry_r[settle..]);
    let off_lufs = measure_lufs(sr, &off_l[settle..], &off_r[settle..]);
    let on_lufs = measure_lufs(sr, &on_l[settle..], &on_r[settle..]);
    println!(
        "P12_1_MOVING in={in_lufs:.2}LUFS off_diff={:+.2}LU on_diff={:+.2}LU",
        off_lufs - in_lufs,
        on_lufs - in_lufs
    );
    assert!((on_lufs - in_lufs).abs() < 0.75);
}

#[test]
fn p12_1_zero_audio_thread_allocations() {
    let sr = 48_000.0_f32;
    let mut agc = AutoGainCompensator::new_k_weighted(sr);
    let dry_l = vec![0.25_f32; 512];
    let dry_r = vec![-0.25_f32; 512];
    let mut wet_l = vec![0.5_f32; 512];
    let mut wet_r = vec![-0.5_f32; 512];

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNTING.with(|c| c.set(true));
    agc.process_block_stereo(&dry_l, &dry_r, &mut wet_l, &mut wet_r);
    COUNTING.with(|c| c.set(false));
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    println!("P12_1_ALLOCS allocs={allocs}");
    assert_eq!(allocs, 0);
}
