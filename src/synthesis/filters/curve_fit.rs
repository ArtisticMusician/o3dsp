//! Fits a [`FilterChain`] (or parameter set of [`FittedBand`]s) to an arbitrary
//! target magnitude curve in dB using greedy peak initialization followed by
//! joint Levenberg-Marquardt optimization.

use std::f64::consts::LN_2;

use crate::synthesis::filters::{FilterBand, FilterChain, FilterShape};

/// One fitted EQ band produced by [`fit_filter_chain`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FittedBand {
    pub shape: FilterShape,
    pub frequency_hz: f32,
    pub gain_db: f32,
    pub q: f32,
}

/// Summary of a curve fit.
#[derive(Debug, Clone)]
pub struct FitResult {
    pub bands: Vec<FittedBand>,
    pub max_error_db: f64,
    pub rms_error_db: f64,
}

fn solve_linear_system(a: &mut [Vec<f64>], b: &mut [f64]) -> Option<Vec<f64>> {
    let n = b.len();
    for i in 0..n {
        let mut pivot_row = i;
        let mut best = a[i][i].abs();
        for r in (i + 1)..n {
            let v = a[r][i].abs();
            if v > best {
                best = v;
                pivot_row = r;
            }
        }
        if best < 1e-18 {
            return None;
        }
        if pivot_row != i {
            a.swap(i, pivot_row);
            b.swap(i, pivot_row);
        }
        let inv = 1.0 / a[i][i];
        for r in (i + 1)..n {
            let factor = a[r][i] * inv;
            if factor == 0.0 {
                continue;
            }
            for c in i..n {
                a[r][c] -= factor * a[i][c];
            }
            b[r] -= factor * b[i];
        }
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for c in (i + 1)..n {
            s -= a[i][c] * x[c];
        }
        x[i] = s / a[i][i];
    }
    Some(x)
}

fn eval_band_curve(
    band: &mut FilterBand,
    freq_hz: f64,
    gain_db: f64,
    q: f64,
    freqs_hz: &[f64],
    out: &mut [f64],
) {
    band.configure(FilterShape::Bell, freq_hz as f32, gain_db as f32, q as f32);
    band.evaluate_magnitude_db(freqs_hz, out);
}

fn eval_total_sse(
    band_curves: &[Vec<f64>],
    target_db: &[f64],
    total_buf: &mut [f64],
) -> (f64, f64) {
    total_buf.fill(0.0);
    for bc in band_curves {
        for (dst, &v) in total_buf.iter_mut().zip(bc.iter()) {
            *dst += v;
        }
    }
    let mut sse = 0.0_f64;
    let mut max_err = 0.0_f64;
    for (&tot, &tgt) in total_buf.iter().zip(target_db.iter()) {
        let e = tgt - tot;
        sse += e * e;
        max_err = max_err.max(e.abs());
    }
    (sse, max_err)
}

/// Fits up to `max_bands` parametric bell bands to match `target_db` at `freqs_hz`.
pub fn fit_filter_chain(
    freqs_hz: &[f64],
    target_db: &[f64],
    sample_rate: f32,
    max_bands: usize,
) -> FitResult {
    let n = freqs_hz.len().min(target_db.len());
    if n == 0 || max_bands == 0 {
        return FitResult {
            bands: Vec::new(),
            max_error_db: 0.0,
            rms_error_db: 0.0,
        };
    }
    let freqs = &freqs_hz[..n];
    let target = &target_db[..n];
    let sr = if sample_rate.is_finite() {
        sample_rate.clamp(8_000.0, 768_000.0)
    } else {
        48_000.0
    };
    let f_max = (sr as f64 * 0.45).max(40.0);

    // 1. Greedy peak initialization on residual
    let mut residual = target.to_vec();
    let mut params: Vec<[f64; 3]> = Vec::with_capacity(max_bands); // [ln_f, gain_db, ln_q]
    let mut probe_band = FilterBand::new(sr);
    let mut probe_curve = vec![0.0_f64; n];

    for _ in 0..max_bands {
        let mut best_idx = 0usize;
        let mut best_abs = 0.0_f64;
        for (i, &r) in residual.iter().enumerate() {
            if r.abs() > best_abs {
                best_abs = r.abs();
                best_idx = i;
            }
        }
        if best_abs < 0.05 {
            break;
        }
        let f0 = freqs[best_idx].clamp(20.0, f_max);
        let gain = residual[best_idx].clamp(-24.0, 24.0);
        let half = 0.5 * residual[best_idx];

        let mut left_f = f0 * 0.707;
        for i in (0..best_idx).rev() {
            if (residual[best_idx] >= 0.0 && residual[i] <= half)
                || (residual[best_idx] < 0.0 && residual[i] >= half)
            {
                left_f = freqs[i];
                break;
            }
        }
        let mut right_f = f0 * 1.414;
        for i in (best_idx + 1)..n {
            if (residual[best_idx] >= 0.0 && residual[i] <= half)
                || (residual[best_idx] < 0.0 && residual[i] >= half)
            {
                right_f = freqs[i];
                break;
            }
        }
        let bw_oct = (right_f / left_f.max(1.0)).log2().clamp(0.1, 4.0);
        let q = (1.0 / (2.0 * (0.5 * LN_2 * bw_oct).sinh())).clamp(0.4, 16.0);

        params.push([f0.ln(), gain, q.ln()]);
        eval_band_curve(&mut probe_band, f0, gain, q, freqs, &mut probe_curve);
        for (r, &c) in residual.iter_mut().zip(probe_curve.iter()) {
            *r -= c;
        }
    }

    let k = params.len();
    if k == 0 {
        let sse: f64 = target.iter().map(|v| v * v).sum();
        let max_err = target.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        return FitResult {
            bands: Vec::new(),
            max_error_db: max_err,
            rms_error_db: (sse / n as f64).sqrt(),
        };
    }

    // 2. Joint Levenberg-Marquardt refinement over 3*k parameters
    let p_dim = 3 * k;
    let mut band_curves: Vec<Vec<f64>> = vec![vec![0.0; n]; k];
    for b in 0..k {
        eval_band_curve(
            &mut probe_band,
            params[b][0].exp(),
            params[b][1],
            params[b][2].exp(),
            freqs,
            &mut band_curves[b],
        );
    }

    let mut total_buf = vec![0.0_f64; n];
    let (mut sse, mut max_err) = eval_total_sse(&band_curves, target, &mut total_buf);
    let mut lambda = 1e-2_f64;
    let mut jac = vec![vec![0.0_f64; p_dim]; n];
    let mut pert_curve = vec![0.0_f64; n];
    let ln_f_lo = 20.0_f64.ln();
    let ln_f_hi = f_max.ln();
    let ln_q_lo = 0.2_f64.ln();
    let ln_q_hi = 24.0_f64.ln();

    for _ in 0..35 {
        if max_err < 0.01 {
            break;
        }
        // Build Jacobian columns by perturbing one band parameter at a time
        for b in 0..k {
            let f0 = params[b][0].exp();
            let g0 = params[b][1];
            let q0 = params[b][2].exp();
            let eps = [1e-4_f64, 1e-3_f64, 1e-4_f64];
            for p in 0..3 {
                let col = 3 * b + p;
                let mut pf = f0;
                let mut pg = g0;
                let mut pq = q0;
                match p {
                    0 => pf = (params[b][0] + eps[0]).exp(),
                    1 => pg = g0 + eps[1],
                    _ => pq = (params[b][2] + eps[2]).exp(),
                }
                eval_band_curve(&mut probe_band, pf, pg, pq, freqs, &mut pert_curve);
                let inv_eps = 1.0 / eps[p];
                for i in 0..n {
                    jac[i][col] = (pert_curve[i] - band_curves[b][i]) * inv_eps;
                }
            }
        }

        // Normal equations (J^T J + lambda * diag) dx = J^T r
        let mut jtj = vec![vec![0.0_f64; p_dim]; p_dim];
        let mut jtr = vec![0.0_f64; p_dim];
        for i in 0..n {
            let r = target[i] - total_buf[i];
            for c0 in 0..p_dim {
                let j0 = jac[i][c0];
                jtr[c0] += j0 * r;
                for c1 in c0..p_dim {
                    jtj[c0][c1] += j0 * jac[i][c1];
                }
            }
        }
        for c0 in 0..p_dim {
            for c1 in 0..c0 {
                jtj[c0][c1] = jtj[c1][c0];
            }
            jtj[c0][c0] += lambda * jtj[c0][c0].max(1e-6) + 1e-6;
        }

        let Some(dx) = solve_linear_system(&mut jtj, &mut jtr) else {
            lambda *= 10.0;
            continue;
        };

        let mut cand = params.clone();
        for b in 0..k {
            cand[b][0] = (cand[b][0] + dx[3 * b]).clamp(ln_f_lo, ln_f_hi);
            cand[b][1] = (cand[b][1] + dx[3 * b + 1]).clamp(-24.0, 24.0);
            cand[b][2] = (cand[b][2] + dx[3 * b + 2]).clamp(ln_q_lo, ln_q_hi);
        }

        let mut cand_curves = vec![vec![0.0_f64; n]; k];
        for b in 0..k {
            eval_band_curve(
                &mut probe_band,
                cand[b][0].exp(),
                cand[b][1],
                cand[b][2].exp(),
                freqs,
                &mut cand_curves[b],
            );
        }
        let mut cand_total = vec![0.0_f64; n];
        let (cand_sse, cand_max) = eval_total_sse(&cand_curves, target, &mut cand_total);

        if cand_sse < sse {
            params = cand;
            band_curves = cand_curves;
            total_buf = cand_total;
            sse = cand_sse;
            max_err = cand_max;
            lambda = (lambda * 0.5).max(1e-7);
        } else {
            lambda = (lambda * 4.0).min(1e6);
        }
    }

    let mut bands: Vec<FittedBand> = params
        .into_iter()
        .map(|p| FittedBand {
            shape: FilterShape::Bell,
            frequency_hz: p[0].exp() as f32,
            gain_db: p[1] as f32,
            q: p[2].exp() as f32,
        })
        .collect();
    bands.sort_by(|a, b| a.frequency_hz.total_cmp(&b.frequency_hz));

    FitResult {
        bands,
        max_error_db: max_err,
        rms_error_db: (sse / n as f64).sqrt(),
    }
}

/// Applies fitted bands to an existing [`FilterChain`], disabling any unused bands.
pub fn apply_fitted_bands(chain: &mut FilterChain, fitted: &[FittedBand]) {
    let count = chain.band_count();
    for i in 0..count {
        if let Some(band) = chain.band_mut(i) {
            if let Some(f) = fitted.get(i) {
                band.set_enabled(true);
                band.configure(f.shape, f.frequency_hz, f.gain_db, f.q);
            } else {
                band.set_enabled(false);
            }
        }
    }
}

/// Resamples an irregularly spaced freehand curve `(freq_hz, db)` onto a clean
/// 128-point log-frequency grid and fits up to `max_bands` via [`fit_filter_chain`].
pub fn fit_freehand_curve(
    drawn_points: &[(f64, f32)],
    sample_rate: f32,
    max_bands: usize,
) -> FitResult {
    let mut clean: Vec<(f64, f64)> = drawn_points
        .iter()
        .filter(|&&(f, d)| f.is_finite() && d.is_finite() && f >= 10.0 && f <= 24_000.0)
        .map(|&(f, d)| (f, (d as f64).clamp(-30.0, 30.0)))
        .collect();

    if clean.is_empty() || max_bands == 0 {
        return FitResult {
            bands: Vec::new(),
            max_error_db: 0.0,
            rms_error_db: 0.0,
        };
    }

    clean.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Merge near-duplicate frequencies by averaging their dB values.
    let mut merged: Vec<(f64, f64)> = Vec::with_capacity(clean.len());
    for (f, d) in clean {
        let merge = merged
            .last()
            .is_some_and(|last| (f / last.0 - 1.0).abs() < 1e-3);
        if merge {
            let last = merged.last_mut().unwrap();
            last.1 = 0.5 * (last.1 + d);
        } else {
            merged.push((f, d));
        }
    }

    if merged.len() == 1 {
        let (f, d) = merged[0];
        return fit_filter_chain(&[f], &[d], sample_rate, max_bands);
    }

    let grid_len = 128usize;
    let f_min = merged.first().unwrap().0.max(20.0);
    let f_max = merged.last().unwrap().0.min((sample_rate as f64 * 0.45).max(f_min * 1.1));
    let mut grid_freqs = Vec::with_capacity(grid_len);
    let mut grid_db = Vec::with_capacity(grid_len);

    let mut seg = 0usize;
    for i in 0..grid_len {
        let f = f_min * (f_max / f_min).powf(i as f64 / (grid_len - 1) as f64);
        while seg + 1 < merged.len() && merged[seg + 1].0 < f {
            seg += 1;
        }
        let d = if seg + 1 >= merged.len() {
            merged[merged.len() - 1].1
        } else {
            let (f0, d0) = merged[seg];
            let (f1, d1) = merged[seg + 1];
            let span = (f1.ln() - f0.ln()).max(1e-9);
            let t = ((f.ln() - f0.ln()) / span).clamp(0.0, 1.0);
            d0 + t * (d1 - d0)
        };
        grid_freqs.push(f);
        grid_db.push(d);
    }

    fit_filter_chain(&grid_freqs, &grid_db, sample_rate, max_bands)
}

/// Computes `(rms_db, max_db)` distance between `points` `(freq_hz, db)` and `chain`.
pub fn evaluate_curve_distance(points: &[(f64, f32)], chain: &FilterChain) -> (f64, f64) {
    let mut sse = 0.0_f64;
    let mut max_err = 0.0_f64;
    let mut count = 0usize;
    for &(f, d) in points {
        if !f.is_finite() || !d.is_finite() || f <= 0.0 {
            continue;
        }
        let err = (chain.magnitude_db_at(f) - d as f64).abs();
        sse += err * err;
        max_err = max_err.max(err);
        count += 1;
    }
    if count == 0 {
        (0.0, 0.0)
    } else {
        ((sse / count as f64).sqrt(), max_err)
    }
}

/// Spectral peak descriptor extracted from a frozen spectrum slice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetectedPeak {
    pub frequency_hz: f32,
    pub peak_db: f32,
    pub floor_db: f32,
    pub bandwidth_oct: f32,
    pub q: f32,
}

/// Locates the dominant local peak near `target_freq_hz` (within `±search_octaves`)
/// and derives its `-3 dB` bandwidth and corresponding bell `Q`.
pub fn detect_spectrum_peak(
    freqs_hz: &[f64],
    mags_db: &[f32],
    target_freq_hz: f64,
    search_octaves: f64,
) -> Option<DetectedPeak> {
    let n = freqs_hz.len().min(mags_db.len());
    if n < 3 || !target_freq_hz.is_finite() || target_freq_hz <= 0.0 {
        return None;
    }
    let ratio = 2.0_f64.powf(search_octaves.max(0.05));
    let f_lo_win = target_freq_hz / ratio;
    let f_hi_win = target_freq_hz * ratio;

    let mut best_idx = None;
    let mut best_val = f32::NEG_INFINITY;
    for i in 0..n {
        let f = freqs_hz[i];
        let m = mags_db[i];
        if f >= f_lo_win && f <= f_hi_win && m.is_finite() && m > best_val {
            best_val = m;
            best_idx = Some(i);
        }
    }
    let idx = best_idx?;

    // Parabolic refinement on log-frequency axis if interior point
    let refined_freq = if idx > 0 && idx + 1 < n {
        let y0 = mags_db[idx - 1] as f64;
        let y1 = mags_db[idx] as f64;
        let y2 = mags_db[idx + 1] as f64;
        let denom = 2.0 * (y0 - 2.0 * y1 + y2);
        if denom.abs() > 1e-9 && y1 >= y0 && y1 >= y2 {
            let delta = ((y0 - y2) / denom).clamp(-0.5, 0.5);
            let step_ln = if delta >= 0.0 {
                (freqs_hz[idx + 1] / freqs_hz[idx]).ln()
            } else {
                (freqs_hz[idx] / freqs_hz[idx - 1]).ln()
            };
            freqs_hz[idx] * (delta * step_ln).exp()
        } else {
            freqs_hz[idx]
        }
    } else {
        freqs_hz[idx]
    };

    // Estimate local floor from outer points in the search window
    let mut min_in_win = best_val;
    for i in 0..n {
        let f = freqs_hz[i];
        let m = mags_db[i];
        if f >= f_lo_win && f <= f_hi_win && m.is_finite() {
            min_in_win = min_in_win.min(m);
        }
    }
    let prominence = (best_val - min_in_win).max(0.5);
    let drop_db = (prominence * 0.5).min(3.0);
    let cross_level = best_val - drop_db;

    let mut f_left = freqs_hz[idx] * 0.707;
    for i in (0..idx).rev() {
        if mags_db[i] <= cross_level {
            let m0 = mags_db[i];
            let m1 = mags_db[i + 1];
            let t = if (m1 - m0).abs() > 1e-6 {
                ((cross_level - m0) / (m1 - m0)).clamp(0.0, 1.0) as f64
            } else {
                0.0
            };
            f_left = freqs_hz[i] * (freqs_hz[i + 1] / freqs_hz[i]).powf(t);
            break;
        }
    }

    let mut f_right = freqs_hz[idx] * 1.414;
    for i in (idx + 1)..n {
        if mags_db[i] <= cross_level {
            let m0 = mags_db[i - 1];
            let m1 = mags_db[i];
            let t = if (m0 - m1).abs() > 1e-6 {
                ((m0 - cross_level) / (m0 - m1)).clamp(0.0, 1.0) as f64
            } else {
                0.0
            };
            f_right = freqs_hz[i - 1] * (freqs_hz[i] / freqs_hz[i - 1]).powf(t);
            break;
        }
    }

    let bw_oct = (f_right / f_left.max(1.0)).log2().clamp(0.04, 6.0);
    // Scale Q appropriately if drop_db < 3.0 (half-power bandwidth adjustment for Gaussian/Lorentzian peak).
    let scale = (3.0 / drop_db as f64).sqrt();
    let bw_3db = bw_oct * scale;
    let q = (1.0 / (2.0 * (0.5 * LN_2 * bw_3db).sinh())).clamp(0.2, 24.0);

    Some(DetectedPeak {
        frequency_hz: refined_freq as f32,
        peak_db: best_val,
        floor_db: min_in_win,
        bandwidth_oct: bw_3db as f32,
        q: q as f32,
    })
}

/// Converts a grabbed spectral peak at `target_freq_hz` into a [`FittedBand`] tuned to its
/// frequency and width-derived `Q`, with the requested `gain_db`.
pub fn peak_to_filter(
    freqs_hz: &[f64],
    mags_db: &[f32],
    target_freq_hz: f64,
    gain_db: f32,
) -> Option<FittedBand> {
    let peak = detect_spectrum_peak(freqs_hz, mags_db, target_freq_hz, 0.35)?;
    Some(FittedBand {
        shape: FilterShape::Bell,
        frequency_hz: peak.frequency_hz,
        gain_db: if gain_db.is_finite() {
            gain_db.clamp(-30.0, 30.0)
        } else {
            0.0
        },
        q: peak.q,
    })
}

/// A band fitted from a freehand EQ Sketch stroke.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SketchBand {
    pub shape: FilterShape,
    pub frequency_hz: f32,
    pub gain_db: f32,
    pub q: f32,
    pub slope_db_per_oct: f32,
}

fn snap_cut_slope(raw_slope: f32) -> f32 {
    const STEPS: [f32; 6] = [6.0, 12.0, 18.0, 24.0, 36.0, 48.0];
    let mut best = 12.0;
    let mut best_d = f32::INFINITY;
    for &s in &STEPS {
        let d = (raw_slope - s).abs();
        if d < best_d {
            best_d = d;
            best = s;
        }
    }
    best
}

fn eval_sketch_band(band: &SketchBand, sr: f32, freqs: &[f64], out: &mut [f32]) {
    let mut fb = FilterBand::new(sr);
    fb.set_enabled(true);
    fb.set_shape(band.shape);
    fb.set_frequency_hz(band.frequency_hz);
    fb.set_gain_db(band.gain_db);
    fb.set_q(band.q);
    let _ = fb.set_slope_db_per_oct(band.slope_db_per_oct);
    fb.snap_ramp();
    for (i, &f) in freqs.iter().enumerate() {
        out[i] = fb.magnitude_db_at(f) as f32;
    }
}

/// Fits a freehand left-to-right EQ Sketch stroke into `LowCut`, `HighCut`, `LowShelf`,
/// `HighShelf`, and `Bell` bands according to edge steepness and interior excursions.
pub fn fit_eq_sketch(
    drawn_points: &[(f64, f32)],
    sample_rate: f32,
    max_bands: usize,
) -> Vec<SketchBand> {
    if max_bands == 0 || drawn_points.len() < 2 {
        return Vec::new();
    }
    let sr = if sample_rate.is_finite() {
        sample_rate.clamp(8_000.0, 768_000.0)
    } else {
        48_000.0
    };
    let max_f = (sr as f64 * 0.45).max(200.0);

    let mut clean: Vec<(f64, f32)> = drawn_points
        .iter()
        .filter(|(f, g)| f.is_finite() && g.is_finite())
        .map(|&(f, g)| (f.clamp(10.0, max_f), g.clamp(-30.0, 30.0)))
        .collect();
    if clean.len() < 2 {
        return Vec::new();
    }
    clean.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Deduplicate identical log-frequencies
    let mut dedup: Vec<(f64, f32)> = Vec::with_capacity(clean.len());
    for (f, g) in clean {
        if let Some(last) = dedup.last_mut() {
            if (f / last.0).ln().abs() < 1e-4 {
                last.1 = g;
                continue;
            }
        }
        dedup.push((f, g));
    }
    if dedup.len() < 2 {
        return Vec::new();
    }

    let f_min = dedup.first().unwrap().0;
    let f_max = dedup.last().unwrap().0;
    let total_oct = (f_max / f_min).log2();
    if total_oct < 0.08 {
        let avg_g = dedup.iter().map(|p| p.1).sum::<f32>() / dedup.len() as f32;
        if avg_g.abs() >= 0.5 {
            return vec![SketchBand {
                shape: FilterShape::Bell,
                frequency_hz: (f_min * f_max).sqrt() as f32,
                gain_db: avg_g,
                q: 1.0,
                slope_db_per_oct: 12.0,
            }];
        }
        return Vec::new();
    }

    // Resample onto a 96-point uniform log-frequency grid
    const N: usize = 96;
    let mut grid_f = [0.0_f64; N];
    let mut grid_g = [0.0_f32; N];
    let mut src_idx = 0usize;
    for i in 0..N {
        let t = i as f64 / (N - 1) as f64;
        let f = f_min * (f_max / f_min).powf(t);
        grid_f[i] = f;
        while src_idx + 1 < dedup.len() && dedup[src_idx + 1].0 < f {
            src_idx += 1;
        }
        let g = if src_idx + 1 < dedup.len() {
            let (f0, g0) = dedup[src_idx];
            let (f1, g1) = dedup[src_idx + 1];
            let u = ((f.ln() - f0.ln()) / (f1.ln() - f0.ln()).max(1e-9)).clamp(0.0, 1.0) as f32;
            g0 + u * (g1 - g0)
        } else {
            dedup.last().unwrap().1
        };
        grid_g[i] = g;
    }

    // Light 3-tap smoothing pass
    let mut target = grid_g;
    for i in 1..(N - 1) {
        target[i] = 0.25 * grid_g[i - 1] + 0.5 * grid_g[i] + 0.25 * grid_g[i + 1];
    }

    let mut out = Vec::new();
    let mut residual = target;
    let mut band_eval = [0.0_f32; N];

    let subtract_band = |band: &SketchBand, residual: &mut [f32; N], buf: &mut [f32; N]| {
        eval_sketch_band(band, sr, &grid_f, buf);
        for i in 0..N {
            residual[i] -= buf[i];
        }
    };

    // 1. LowCut detection on left edge
    let mut has_low_cut = false;
    if out.len() < max_bands && f_min < 2_500.0 && target[0] <= -8.0 {
        if let Some(cross_idx) = (0..(N * 2 / 3)).find(|&i| target[i] >= -3.0) {
            if cross_idx >= 2 {
                let fc = grid_f[cross_idx] as f32;
                let oct_span = (grid_f[cross_idx] / grid_f[0]).log2().max(0.15) as f32;
                let raw_slope = (-target[0] - 3.0).max(4.0) / oct_span;
                let slope = snap_cut_slope(raw_slope);
                let b = SketchBand {
                    shape: FilterShape::LowCut,
                    frequency_hz: fc,
                    gain_db: 0.0,
                    q: 0.707,
                    slope_db_per_oct: slope,
                };
                subtract_band(&b, &mut residual, &mut band_eval);
                out.push(b);
                has_low_cut = true;
            }
        }
    }

    // 2. HighCut detection on right edge
    let mut has_high_cut = false;
    if out.len() < max_bands && f_max > 500.0 && target[N - 1] <= -8.0 {
        if let Some(cross_idx) = ((N / 3)..N).rev().find(|&i| target[i] >= -3.0) {
            if cross_idx + 2 < N {
                let fc = grid_f[cross_idx] as f32;
                let oct_span = (grid_f[N - 1] / grid_f[cross_idx]).log2().max(0.15) as f32;
                let raw_slope = (-target[N - 1] - 3.0).max(4.0) / oct_span;
                let slope = snap_cut_slope(raw_slope);
                let b = SketchBand {
                    shape: FilterShape::HighCut,
                    frequency_hz: fc,
                    gain_db: 0.0,
                    q: 0.707,
                    slope_db_per_oct: slope,
                };
                subtract_band(&b, &mut residual, &mut band_eval);
                out.push(b);
                has_high_cut = true;
            }
        }
    }

    // 3. LowShelf detection if no LowCut
    if !has_low_cut && out.len() < max_bands {
        let left_mean = residual[..10].iter().sum::<f32>() / 10.0;
        let mid_mean = residual[(N / 3)..(N * 2 / 3)].iter().sum::<f32>() / (N / 3) as f32;
        if left_mean.abs() >= 1.8 && (left_mean - mid_mean).abs() >= 1.8 {
            let half_level = 0.5 * left_mean;
            if let Some(idx) = (2..(N / 2)).find(|&i| {
                if left_mean > 0.0 {
                    residual[i] <= half_level
                } else {
                    residual[i] >= half_level
                }
            }) {
                let fc = grid_f[idx] as f32;
                let b = SketchBand {
                    shape: FilterShape::LowShelf,
                    frequency_hz: fc,
                    gain_db: left_mean.clamp(-24.0, 24.0),
                    q: 0.707,
                    slope_db_per_oct: 12.0,
                };
                subtract_band(&b, &mut residual, &mut band_eval);
                out.push(b);
            }
        }
    }

    // 4. HighShelf detection if no HighCut
    if !has_high_cut && out.len() < max_bands {
        let right_mean = residual[(N - 10)..].iter().sum::<f32>() / 10.0;
        let mid_mean = residual[(N / 3)..(N * 2 / 3)].iter().sum::<f32>() / (N / 3) as f32;
        if right_mean.abs() >= 1.8 && (right_mean - mid_mean).abs() >= 1.8 {
            let half_level = 0.5 * right_mean;
            if let Some(idx) = ((N / 2)..(N - 2)).rev().find(|&i| {
                if right_mean > 0.0 {
                    residual[i] <= half_level
                } else {
                    residual[i] >= half_level
                }
            }) {
                let fc = grid_f[idx] as f32;
                let b = SketchBand {
                    shape: FilterShape::HighShelf,
                    frequency_hz: fc,
                    gain_db: right_mean.clamp(-24.0, 24.0),
                    q: 0.707,
                    slope_db_per_oct: 12.0,
                };
                subtract_band(&b, &mut residual, &mut band_eval);
                out.push(b);
            }
        }
    }

    // 5. Greedy residual Bell fitting
    while out.len() < max_bands.min(8) {
        let mut best_i = 0usize;
        let mut best_abs = 0.0_f32;
        for (i, &r) in residual.iter().enumerate() {
            if r.abs() > best_abs {
                let f_cand = grid_f[i] as f32;
                let too_close = out.iter().any(|b| {
                    b.shape == FilterShape::Bell
                        && ((f_cand / b.frequency_hz).log2().abs() < 0.28)
                });
                if !too_close {
                    best_abs = r.abs();
                    best_i = i;
                }
            }
        }
        if best_abs < 1.8 {
            break;
        }
        let peak_g = residual[best_i];
        let half_g = 0.5 * peak_g;
        let mut l_idx = best_i;
        while l_idx > 0 && (residual[l_idx] * peak_g.signum()) > half_g.abs() {
            l_idx -= 1;
        }
        let mut r_idx = best_i;
        while r_idx + 1 < N && (residual[r_idx] * peak_g.signum()) > half_g.abs() {
            r_idx += 1;
        }
        let bw_oct = (grid_f[r_idx] / grid_f[l_idx].max(1.0)).log2().clamp(0.12, 4.0) as f32;
        let q = (1.0 / bw_oct).clamp(0.35, 10.0);
        let b = SketchBand {
            shape: FilterShape::Bell,
            frequency_hz: grid_f[best_i] as f32,
            gain_db: peak_g.clamp(-30.0, 30.0),
            q,
            slope_db_per_oct: 12.0,
        };
        subtract_band(&b, &mut residual, &mut band_eval);
        out.push(b);
    }

    out
}

#[cfg(test)]
mod sketch_tests {
    use super::*;

    #[test]
    fn sketch_detects_low_cut_and_high_cut_with_steepness() {
        let mut pts = Vec::new();
        for i in 0..80 {
            let t = i as f64 / 79.0;
            let f = 20.0 * (20_000.0_f64 / 20.0).powf(t);
            let mut db = 0.0_f32;
            if f < 100.0 {
                db -= 24.0 * (100.0 / f).log2() as f32;
            }
            if f > 8_000.0 {
                db -= 24.0 * (f / 8_000.0).log2() as f32;
            }
            pts.push((f, db.clamp(-30.0, 30.0)));
        }
        let bands = fit_eq_sketch(&pts, 48_000.0, 12);
        assert!(bands.iter().any(|b| b.shape == FilterShape::LowCut));
        assert!(bands.iter().any(|b| b.shape == FilterShape::HighCut));
    }

    #[test]
    fn sketch_detects_shelves_and_bell() {
        let mut pts = Vec::new();
        for i in 0..80 {
            let t = i as f64 / 79.0;
            let f = 20.0 * (20_000.0_f64 / 20.0).powf(t);
            let mut db = 0.0_f32;
            if f < 120.0 {
                db += 4.5;
            }
            let bell = -6.0 * (-0.5 * ((f / 1_000.0).log2() / 0.35).powi(2)).exp();
            db += bell as f32;
            if f > 6_000.0 {
                db += 5.0;
            }
            pts.push((f, db));
        }
        let bands = fit_eq_sketch(&pts, 48_000.0, 12);
        assert!(bands.iter().any(|b| b.shape == FilterShape::LowShelf));
        assert!(bands.iter().any(|b| b.shape == FilterShape::HighShelf));
        assert!(bands.iter().any(|b| b.shape == FilterShape::Bell && b.gain_db < -2.0));
    }

    #[test]
    fn sketch_respects_max_bands_and_degenerate_inputs() {
        assert!(fit_eq_sketch(&[], 48_000.0, 8).is_empty());
        assert!(fit_eq_sketch(&[(1000.0, 3.0)], 48_000.0, 8).is_empty());
        let pts = vec![(100.0, 5.0), (500.0, -5.0), (2000.0, 6.0), (8000.0, -6.0)];
        let bands = fit_eq_sketch(&pts, 48_000.0, 2);
        assert!(bands.len() <= 2);
    }
}
