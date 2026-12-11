//! Phase 13 proofs: click-free parameter ramping and enable/disable crossfading in `FilterBand`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::f64::consts::TAU;

use o3dsp::synthesis::filters::{FilterBand, FilterShape};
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

fn measure_gain_db_1khz(band: &mut FilterBand, sr: f64, window: usize, start_n: usize) -> f64 {
    let w = TAU * 1_000.0 / sr;
    let mut sum_sin = 0.0_f64;
    let mut sum_cos = 0.0_f64;
    for k in 0..window {
        let n = start_n + k;
        let angle = w * n as f64;
        let x = angle.sin() as f32;
        let y = band.process_sample(x) as f64;
        sum_sin += y * angle.sin();
        sum_cos += y * angle.cos();
    }
    let re = 2.0 * sum_sin / (window as f64);
    let im = 2.0 * sum_cos / (window as f64);
    let mag = (re * re + im * im).sqrt();
    20.0 * mag.max(1e-12).log10()
}

#[test]
fn no_click_on_enable() {
    const SR: f64 = 48_000.0;
    const N_ENABLE: usize = 48 * 10 + 12; // 492: sine peak straddles n_enable - 1 and n_enable
    const POST_SAMPLES: usize = 960; // 20 ms

    let run = |snap: bool| -> f32 {
        let mut band = FilterBand::new(SR as f32);
        band.configure(FilterShape::Bell, 1_000.0, 18.0, 1.0);
        band.set_enabled(false);
        assert_eq!(band.fade(), 0.0);

        let mut prev_y = 0.0_f32;
        let mut worst_step = 0.0_f32;
        for n in 0..(N_ENABLE + POST_SAMPLES) {
            let x = (TAU * 1_000.0 * (n as f64 + 0.5) / SR).sin() as f32;
            if n == N_ENABLE {
                band.set_enabled(true);
                if snap {
                    band.snap_ramp();
                }
            }
            let y = band.process_sample(x);
            assert!(y.is_finite(), "non-finite output at sample {n}");
            if n == N_ENABLE {
                worst_step = (y - prev_y).abs();
            }
            prev_y = y;
        }
        worst_step
    };

    let ramped_step = run(false);
    let snapped_step = run(true);
    let ratio = snapped_step / ramped_step.max(1e-12);
    println!(
        "P13_ENABLE_STEP ramped={ramped_step:.6} snapped={snapped_step:.6} ratio={ratio:.2}x"
    );
    assert!(
        ramped_step * 20.0 <= snapped_step,
        "expected ramped enable step ({ramped_step:.6}) to be at least 20x smaller than snapped ({snapped_step:.6})"
    );
}

#[test]
fn reaches_target_gain_after_20ms() {
    const SR: f64 = 48_000.0;
    const PRE_SAMPLES: usize = 480;
    const RAMP_SETTLE_SAMPLES: usize = 960; // 20 ms at 48 kHz

    let mut band = FilterBand::new(SR as f32);
    band.configure(FilterShape::Bell, 1_000.0, 18.0, 1.0);
    band.set_enabled(false);

    for n in 0..PRE_SAMPLES {
        let x = (TAU * 1_000.0 * n as f64 / SR).sin() as f32;
        let _ = band.process_sample(x);
    }

    band.set_enabled(true);
    for k in 0..RAMP_SETTLE_SAMPLES {
        let n = PRE_SAMPLES + k;
        let x = (TAU * 1_000.0 * n as f64 / SR).sin() as f32;
        let _ = band.process_sample(x);
    }
    assert_eq!(band.fade(), 1.0);

    let measured_db = measure_gain_db_1khz(&mut band, SR, 480, PRE_SAMPLES + RAMP_SETTLE_SAMPLES);
    println!("P13_SETTLED_GAIN_18DB measured={measured_db:.4} dB");
    assert!(
        (measured_db - 18.0).abs() <= 0.1,
        "expected gain within 0.1 dB of +18.0 dB after 20 ms, got {measured_db:.4} dB"
    );
}

#[test]
fn disable_returns_bit_identical_input() {
    const SR: f64 = 48_000.0;
    const WARMUP: usize = 480;
    const FADE_SAMPLES: usize = 240; // 5 ms at 48 kHz
    const CHECK_SAMPLES: usize = 512;

    // Mono path (Processor::process_sample)
    let mut mono = FilterBand::new(SR as f32);
    mono.configure(FilterShape::Bell, 1_000.0, 18.0, 1.0);
    for n in 0..WARMUP {
        let x = (TAU * 1_000.0 * n as f64 / SR).sin() as f32;
        let _ = mono.process_sample(x);
    }
    assert_eq!(mono.fade(), 1.0);

    mono.set_enabled(false);
    for k in 0..FADE_SAMPLES {
        let n = WARMUP + k;
        let x = (TAU * 1_000.0 * n as f64 / SR).sin() as f32;
        let _ = mono.process_sample(x);
    }
    assert_eq!(mono.fade(), 0.0);

    for k in 0..CHECK_SAMPLES {
        let n = WARMUP + FADE_SAMPLES + k;
        let x = (TAU * 1_000.0 * n as f64 / SR).sin() as f32;
        let y = mono.process_sample(x);
        assert_eq!(
            y.to_bits(),
            x.to_bits(),
            "mono output differed from input at sample {k}"
        );
    }

    // Stereo path (process_stereo)
    let mut stereo = FilterBand::new(SR as f32);
    stereo.configure(FilterShape::Bell, 1_000.0, 18.0, 1.0);
    for n in 0..WARMUP {
        let l = (TAU * 1_000.0 * n as f64 / SR).sin() as f32;
        let r = (TAU * 440.0 * n as f64 / SR).cos() as f32;
        let _ = stereo.process_stereo(l, r);
    }
    stereo.set_enabled(false);
    for k in 0..FADE_SAMPLES {
        let n = WARMUP + k;
        let l = (TAU * 1_000.0 * n as f64 / SR).sin() as f32;
        let r = (TAU * 440.0 * n as f64 / SR).cos() as f32;
        let _ = stereo.process_stereo(l, r);
    }
    assert_eq!(stereo.fade(), 0.0);

    for k in 0..CHECK_SAMPLES {
        let n = WARMUP + FADE_SAMPLES + k;
        let l = (TAU * 1_000.0 * n as f64 / SR).sin() as f32;
        let r = (TAU * 440.0 * n as f64 / SR).cos() as f32;
        let (ol, or) = stereo.process_stereo(l, r);
        assert_eq!(ol.to_bits(), l.to_bits(), "stereo L differed at sample {k}");
        assert_eq!(or.to_bits(), r.to_bits(), "stereo R differed at sample {k}");
    }
}

#[test]
fn gain_move_does_not_zipper() {
    const SR: f64 = 48_000.0;
    const N_MOVE: usize = 48 * 100 + 12; // 4812: settled at -12 dB, peak straddles n_move - 1..n_move
    const POST_SAMPLES: usize = 960; // 20 ms

    let run = |snap: bool| -> (f32, FilterBand) {
        let mut band = FilterBand::new(SR as f32);
        band.configure(FilterShape::Bell, 1_000.0, -12.0, 1.0);

        let mut prev_y = 0.0_f32;
        let mut worst_step = 0.0_f32;
        for n in 0..(N_MOVE + POST_SAMPLES) {
            let x = (TAU * 1_000.0 * (n as f64 + 0.5) / SR).sin() as f32;
            if n == N_MOVE {
                band.set_gain_db(12.0);
                if snap {
                    band.snap_ramp();
                }
            }
            let y = band.process_sample(x);
            assert!(y.is_finite(), "non-finite output at sample {n}");
            if n == N_MOVE {
                worst_step = (y - prev_y).abs();
            }
            prev_y = y;
        }
        (worst_step, band)
    };

    let (ramped_step, mut ramped_band) = run(false);
    let (snapped_step, _) = run(true);
    let ratio = snapped_step / ramped_step.max(1e-12);
    println!(
        "P13_GAIN_MOVE_STEP ramped={ramped_step:.6} snapped={snapped_step:.6} ratio={ratio:.2}x"
    );
    assert!(
        ramped_step * 20.0 < snapped_step,
        "expected ramped gain move step ({ramped_step:.6}) to be far below snapped ({snapped_step:.6})"
    );

    let settled_db = measure_gain_db_1khz(&mut ramped_band, SR, 480, N_MOVE + POST_SAMPLES);
    println!("P13_GAIN_MOVE_SETTLED measured={settled_db:.4} dB");
    assert!(
        (settled_db - 12.0).abs() <= 0.1,
        "expected +12.0 dB after 20 ms, got {settled_db:.4} dB"
    );
}

#[test]
fn enable_transition_allocates_nothing() {
    const SR: f32 = 48_000.0;

    let mut band = FilterBand::new(SR);
    band.configure(FilterShape::Bell, 1_000.0, 18.0, 1.0);
    band.set_enabled(false);
    for n in 0..480 {
        let s = (TAU * 1_000.0 * n as f64 / SR as f64).sin() as f32;
        let _ = band.process_stereo(s, s);
    }

    let ((), allocs) = allocations_during(|| {
        band.set_enabled(true);
        for n in 0..960 {
            let s = (TAU * 1_000.0 * n as f64 / SR as f64).sin() as f32;
            let (ol, or) = band.process_stereo(s, s);
            assert!(ol.is_finite() && or.is_finite());
        }
        band.set_gain_db(-12.0);
        band.set_frequency_hz(2_500.0);
        for n in 0..960 {
            let s = (TAU * 1_000.0 * n as f64 / SR as f64).sin() as f32;
            let (ol, or) = band.process_stereo(s, s);
            assert!(ol.is_finite() && or.is_finite());
        }
        band.set_enabled(false);
        for n in 0..480 {
            let s = (TAU * 1_000.0 * n as f64 / SR as f64).sin() as f32;
            let (ol, or) = band.process_stereo(s, s);
            assert!(ol.is_finite() && or.is_finite());
        }
    });
    assert_eq!(allocs, 0, "ramped audio path allocated {allocs} times");
}

#[test]
fn coeff_updates_grows_during_ramp_and_stops_when_settled() {
    const SR: f64 = 48_000.0;

    let mut band = FilterBand::new(SR as f32);
    band.configure(FilterShape::Bell, 1_000.0, -12.0, 1.0);
    for n in 0..480 {
        let x = (TAU * 1_000.0 * n as f64 / SR).sin() as f32;
        let _ = band.process_sample(x);
    }

    band.set_gain_db(12.0);
    let c_start = band.coeff_updates();

    for n in 0..480 {
        let x = (TAU * 1_000.0 * n as f64 / SR).sin() as f32;
        let _ = band.process_sample(x);
    }
    let c_after_ramp = band.coeff_updates();
    assert!(
        c_after_ramp > c_start,
        "expected coeff_updates to grow during ramp (start={c_start}, after={c_after_ramp})"
    );

    for n in 0..960 {
        let x = (TAU * 1_000.0 * n as f64 / SR).sin() as f32;
        let _ = band.process_sample(x);
    }
    let c_after_settle = band.coeff_updates();
    assert_eq!(
        c_after_settle, c_after_ramp,
        "expected coeff_updates to stop growing once settled (after_ramp={c_after_ramp}, after_settle={c_after_settle})"
    );
}

/// The ramp has to last the whole 10 ms, not one chunk: one redesign per 32 samples while it
/// runs, and none after it settles.
#[test]
fn value_move_redesigns_across_the_whole_ten_millisecond_ramp() {
    const SR: f64 = 48_000.0;

    let mut band = FilterBand::new(SR as f32);
    band.configure(FilterShape::Bell, 1_000.0, -12.0, 1.0);
    for n in 0..480 {
        let x = (TAU * 1_000.0 * n as f64 / SR).sin() as f32;
        let _ = band.process_sample(x);
    }

    let before = band.coeff_updates();
    band.set_gain_db(12.0);
    for n in 480..960 {
        let x = (TAU * 1_000.0 * n as f64 / SR).sin() as f32;
        let _ = band.process_sample(x);
    }
    let during = band.coeff_updates();
    for n in 960..1920 {
        let x = (TAU * 1_000.0 * n as f64 / SR).sin() as f32;
        let _ = band.process_sample(x);
    }
    let after = band.coeff_updates();

    let designs = during - before;
    assert!(
        designs >= 10,
        "expected a redesign every 32 samples across a 480-sample ramp, saw {designs}"
    );
    assert_eq!(
        after, during,
        "expected no redesigns after the ramp settled, saw {}",
        after - during
    );
    println!("P13_RAMP_SPAN designs_over_10ms={designs} designs_after_settle={}", after - during);
}

/// A shape switch has no parameter meaning between its two ends, so the band holds both designs
/// and lerps between them for the whole ramp: one design, no in-between redesigns, and a switch
/// step far below the instant one.
#[test]
fn shape_switch_spreads_over_the_ramp_with_no_redesigns() {
    const SR: f64 = 48_000.0;
    const SWITCH: usize = 492; // lands on a sine peak

    let run = |snap: bool| -> (f32, f32, bool, u64, u64) {
        let mut band = FilterBand::new(SR as f32);
        band.configure(FilterShape::Bell, 1_000.0, 12.0, 1.0);
        let mut prev = 0.0_f32;
        for n in 0..SWITCH {
            let x = (TAU * 1_000.0 * (n as f64 + 0.5) / SR).sin() as f32;
            prev = band.process_sample(x);
        }
        let before = band.coeff_updates();
        let _ = band.set_shape(FilterShape::HighShelf);
        if snap {
            band.snap_ramp();
        }
        let mut step = -1.0_f32;
        let mut peak = 0.0_f32;
        let mut finite = true;
        for k in 0..960 {
            let n = SWITCH + k;
            let x = (TAU * 1_000.0 * (n as f64 + 0.5) / SR).sin() as f32;
            let y = band.process_sample(x);
            finite &= y.is_finite();
            peak = peak.max(y.abs());
            if k == 0 {
                step = (y - prev).abs();
            }
            prev = y;
        }
        (step, peak, finite, before, band.coeff_updates())
    };

    let (ramped_step, peak, finite, before, after) = run(false);
    let (snapped_step, snapped_peak, snapped_finite, _, _) = run(true);

    assert!(finite && snapped_finite, "shape switch produced a non-finite sample");
    assert!(
        peak <= snapped_peak * 1.05,
        "ramped shape switch peaked at {peak} against {snapped_peak} snapped"
    );
    assert!(
        snapped_step >= ramped_step * 3.0,
        "expected the ramped shape switch step ({ramped_step:.6}) to be at least 3x below snapped ({snapped_step:.6})"
    );
    assert_eq!(
        after - before, 1,
        "expected exactly one design for a held-endpoint shape ramp, saw {}",
        after - before
    );
    println!(
        "P13_SHAPE_SPAN ramped_step={ramped_step:.6} snapped_step={snapped_step:.6} ratio={:.1}x designs={} peak={peak:.3}",
        snapped_step / ramped_step.max(1e-12),
        after - before
    );
}

/// A faded-out band is silent, so moving its values must cost one design per new value and nothing
/// more. Before this guard it redesigned every 32 samples for audio nobody hears: 44 designs for 20
/// ms of automation.
#[test]
fn disabled_band_does_no_design_work_while_its_values_move() {
    const SR: f64 = 48_000.0;

    let mut band = FilterBand::new(SR as f32);
    band.configure(FilterShape::Bell, 1_000.0, 6.0, 1.0);
    band.set_enabled(false);
    for n in 0..480 {
        let x = (TAU * 1_000.0 * n as f64 / SR).sin() as f32;
        let _ = band.process_stereo(x, x);
    }
    assert_eq!(band.fade(), 0.0);

    let before = band.coeff_updates();
    let mut writes = 0_u64;
    for n in 0..960 {
        if n % 64 == 0 {
            let gain = 6.0 + (n as f32 / 64.0);
            if gain.to_bits() != band.gain_db().to_bits() {
                writes += 1;
            }
            band.set_gain_db(gain);
        }
        let x = (TAU * 1_000.0 * (480 + n) as f64 / SR).sin() as f32;
        let _ = band.process_stereo(x, x);
    }
    let designs = band.coeff_updates() - before;

    assert_eq!(band.fade(), 0.0, "band was expected to stay faded out");
    assert!(writes > 10, "test wrote only {writes} distinct values");
    assert_eq!(
        designs, writes,
        "expected one design per written value ({writes}) on a silent band, saw {designs}"
    );
    println!("P13_SILENT_BAND writes={writes} designs={designs} fade={}", band.fade());
}

/// The mono chain must fade a band out like the stereo chain does, not cut it in one sample.
#[test]
fn mono_chain_disable_fades_instead_of_cutting() {
    use o3dsp::synthesis::filters::FilterChain;

    const SR: f64 = 48_000.0;
    const WARM: usize = 492; // lands on a sine peak

    let mut mono_chain = FilterChain::new(SR as f32, 1);
    mono_chain
        .band_mut(0)
        .unwrap()
        .configure(FilterShape::Bell, 1_000.0, 18.0, 1.0);

    let mut mono = vec![0.0_f32; WARM];
    for (n, s) in mono.iter_mut().enumerate() {
        *s = (TAU * 1_000.0 * n as f64 / SR).sin() as f32;
    }
    mono_chain.process_mono_block(&mut mono);
    let mono_prev = mono[WARM - 1];

    let mut mono_next = [(TAU * 1_000.0 * WARM as f64 / SR).sin() as f32];
    mono_chain.band_mut(0).unwrap().set_enabled(false);
    mono_chain.process_mono_block(&mut mono_next);
    let mono_step = (mono_next[0] - mono_prev).abs();

    let mut stereo_chain = FilterChain::new(SR as f32, 1);
    stereo_chain
        .band_mut(0)
        .unwrap()
        .configure(FilterShape::Bell, 1_000.0, 18.0, 1.0);

    let mut left = vec![0.0_f32; WARM];
    let mut right = vec![0.0_f32; WARM];
    for (n, (l, r)) in left.iter_mut().zip(right.iter_mut()).enumerate() {
        *l = (TAU * 1_000.0 * n as f64 / SR).sin() as f32;
        *r = *l;
    }
    stereo_chain.process_block(&mut left, &mut right);
    let stereo_prev = left[WARM - 1];

    let mut left_next = [(TAU * 1_000.0 * WARM as f64 / SR).sin() as f32];
    let mut right_next = left_next;
    stereo_chain.band_mut(0).unwrap().set_enabled(false);
    stereo_chain.process_block(&mut left_next, &mut right_next);
    let stereo_step = (left_next[0] - stereo_prev).abs();

    assert!(
        mono_step <= 0.1,
        "mono disable stepped {mono_step:.4} (a hard cut of an 18 dB band is about 6.9)"
    );
    assert!(
        mono_step <= stereo_step * 2.0 + 0.01,
        "mono disable stepped {mono_step:.4} against {stereo_step:.4} on the stereo path"
    );
    println!("P13_MONO_FADE mono_step={mono_step:.5} stereo_step={stereo_step:.5}");
}
