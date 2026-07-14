//! Slow-drift cell counting via a local-phase boundary tracker. Mirrors
//! pixelfixer/phasetrack.py: a local step field from windowed banded ACF,
//! a thirds-mean drift gate, and a Viterbi DP over integer cut positions
//! whose transition prior follows the local step, so phase error never
//! accumulates. Count = boundaries crossed on the best edge-to-edge path.

use crate::acf::{band_acf, band_profiles, comb_score, refine_step_acf, BAND};
use crate::autocorr::{arange, FeatMap};
use crate::sigproc::{gaussian_filter1d, interp, median};
use rayon::prelude::*;
use rustfft::FftPlanner;

pub const TRACK_WIN_CELLS: f64 = 12.0;
pub const TRACK_HOP_CELLS: f64 = 6.0;
pub const TRACK_SCAN_LO: f64 = 0.80;
pub const TRACK_SCAN_HI: f64 = 1.25;
pub const TRACK_SCAN_STEP: f64 = 0.01;
pub const TRACK_CLAMP_LO: f64 = 0.78;
pub const TRACK_CLAMP_HI: f64 = 1.30;
pub const TRACK_MIN_TREND: f64 = 0.09;
pub const TRACK_R_LO: f64 = 0.75;
pub const TRACK_R_HI: f64 = 1.30;
pub const TRACK_LAMBDA: f64 = 10.0;
pub const TRACK_MISS_PENALTY: f64 = 2.5;
pub const TRACK_E_CLIP_LO: f64 = -2.0;
pub const TRACK_E_CLIP_HI: f64 = 8.0;
pub const TRACK_SMOOTH_SIGMA: f64 = 1.0;
pub const TRACK_MIN_DELTA: f64 = 2.0;

/// Local step per window via banded ACF, as (centers, steps). None when
/// the axis cannot fit two windows.
fn step_field(maps: &[FeatMap], extent: usize, s0: f64) -> Option<(Vec<f64>, Vec<f64>)> {
    let win = TRACK_WIN_CELLS * s0;
    let hop = TRACK_HOP_CELLS * s0;
    if (extent as f64) < 2.0 * win {
        return None;
    }
    let n_hops = ((extent as f64 - win) / hop).floor() as usize + 1;
    let mut starts: Vec<f64> = (0..n_hops).map(|i| i as f64 * hop).collect();
    if starts[n_hops - 1] + win < extent as f64 {
        starts.push(extent as f64 - win);
    }
    let scan: Vec<f64> = arange(TRACK_SCAN_LO, TRACK_SCAN_HI, TRACK_SCAN_STEP)
        .iter()
        .map(|f| s0 * f)
        .collect();
    let results: Vec<(f64, f64)> = starts
        .par_iter()
        .map(|&a| {
            let ai = a.round_ties_even() as usize;
            let bi = std::cmp::min(extent, (a + win).round_ties_even() as usize);
            let wlen = bi - ai;
            let mut local = FftPlanner::new();
            let mut ac_loc = vec![0f64; wlen];
            for m in maps {
                // column slice [ai, bi) of the pre-oriented map
                let mut sl = vec![0f32; m.lines * wlen];
                for y in 0..m.lines {
                    let src = y * m.extent + ai;
                    sl[y * wlen..(y + 1) * wlen].copy_from_slice(&m.data[src..src + wlen]);
                }
                for band in [BAND, m.lines] {
                    let prof = band_profiles(&sl, m.lines, wlen, band);
                    let ac = band_acf(&prof, &mut local);
                    for i in 0..wlen {
                        ac_loc[i] += m.weight * ac[i];
                    }
                }
            }
            let sc: Vec<f64> = scan
                .iter()
                .map(|&s| comb_score(&ac_loc, s, 12, 8.0))
                .collect();
            let mut best = 0usize;
            for j in 0..sc.len() {
                if sc[j] > sc[best] {
                    best = j;
                }
            }
            let s_i = refine_step_acf(&ac_loc, scan[best], 10);
            let s_i = s_i.clamp(TRACK_CLAMP_LO * s0, TRACK_CLAMP_HI * s0);
            (ai as f64 + (bi - ai) as f64 / 2.0, s_i)
        })
        .collect();
    let centers: Vec<f64> = results.iter().map(|r| r.0).collect();
    let steps: Vec<f64> = results.iter().map(|r| r.1).collect();
    Some((centers, steps))
}

/// Thirds-mean contrast of the step field, relative to s0. Drift is
/// systematic; per-window ACF-refinement jitter on clean lattices is
/// zero-mean, so this separates the two far better than min/max spread.
fn trend(steps: &[f64], s0: f64) -> f64 {
    let k = std::cmp::max(1, steps.len() / 3);
    let head = steps[..k].iter().sum::<f64>() / k as f64;
    let tail = steps[steps.len() - k..].iter().sum::<f64>() / k as f64;
    (head - tail).abs() / s0
}

/// Boundary-strength profile: weighted full-height map sum, smoothed,
/// as a robust z clipped to [TRACK_E_CLIP_LO, TRACK_E_CLIP_HI].
fn emission(maps: &[FeatMap], extent: usize) -> Vec<f64> {
    let mut p = vec![0f64; extent];
    for (mi, m) in maps.iter().enumerate() {
        let mut prof = vec![0f64; extent];
        for y in 0..m.lines {
            let row = y * m.extent;
            for x in 0..extent {
                prof[x] += m.data[row + x] as f64;
            }
        }
        for x in 0..extent {
            if mi == 0 {
                p[x] = m.weight * prof[x];
            } else {
                p[x] += m.weight * prof[x];
            }
        }
    }
    // round through f32 so the reference's pairwise summation and these
    // sequential sums land on the same profile (band_profiles precedent)
    for v in p.iter_mut() {
        *v = *v as f32 as f64;
    }
    let p = gaussian_filter1d(&p, TRACK_SMOOTH_SIGMA);
    let med = median(&p);
    let mean = p.iter().sum::<f64>() / extent as f64;
    let var = p.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / extent as f64;
    let std = var.sqrt().max(1e-12);
    p.iter()
        .map(|&v| ((v - med) / std).clamp(TRACK_E_CLIP_LO, TRACK_E_CLIP_HI))
        .collect()
}

/// Best boundary chain from edge to edge; returns boundaries crossed.
/// Transitions target the local step at the transition midpoint (one
/// cell) or twice it minus a penalty (one missed boundary). First-wins
/// argmax keeps the DP deterministic and reference-exact.
fn viterbi(e: &[f64], centers: &[f64], steps: &[f64], extent: usize) -> Option<i64> {
    let s_half: Vec<f64> = (0..=2 * extent)
        .map(|i| interp(i as f64 * 0.5, centers, steps))
        .collect();
    let mut d = vec![f64::NEG_INFINITY; extent + 1];
    let mut cnt = vec![0i64; extent + 1];
    d[0] = 0.0;
    for c in 1..=extent {
        let ec = if c < extent { e[c] } else { 0.0 };
        let s = s_half[2 * c];
        let mut best = f64::NEG_INFINITY;
        let mut bc = 0i64;
        let lo = ((c as f64 - TRACK_R_HI * s).ceil() as i64).max(0);
        let hi = (c as f64 - TRACK_R_LO * s).floor() as i64;
        for p in lo..=hi {
            let pu = p as usize;
            if d[pu] == f64::NEG_INFINITY {
                continue;
            }
            let sp = s_half[pu + c];
            let dev = (c as f64 - p as f64 - sp) / sp;
            let cand = d[pu] + ec - TRACK_LAMBDA * (dev * dev);
            if cand > best {
                best = cand;
                bc = cnt[pu] + 1;
            }
        }
        let lo = ((c as f64 - 2.0 * TRACK_R_HI * s).ceil() as i64).max(0);
        let hi = (c as f64 - 2.0 * TRACK_R_LO * s).floor() as i64;
        for p in lo..=hi {
            let pu = p as usize;
            if d[pu] == f64::NEG_INFINITY {
                continue;
            }
            let sp = s_half[pu + c];
            let dev = (c as f64 - p as f64 - 2.0 * sp) / (2.0 * sp);
            let cand = d[pu] + ec - TRACK_MISS_PENALTY - TRACK_LAMBDA * (dev * dev);
            if cand > best {
                best = cand;
                bc = cnt[pu] + 2;
            }
        }
        d[c] = best;
        cnt[c] = bc;
    }
    if !d[extent].is_finite() {
        return None;
    }
    Some(cnt[extent])
}

/// Gated drift-aware count for one axis, or None to decline. Declines
/// when the axis is too short for a step field, when the field shows no
/// drift trend, or when the tracked count does not clearly disagree
/// with the uniform one.
pub fn track_count(maps: &[FeatMap], extent: usize, s0: f64) -> Option<f64> {
    let (centers, steps) = step_field(maps, extent, s0)?;
    if trend(&steps, s0) < TRACK_MIN_TREND {
        return None;
    }
    let e = emission(maps, extent);
    let count = viterbi(&e, &centers, &steps, extent)?;
    if count <= 0 {
        return None;
    }
    if (count as f64 - extent as f64 / s0).abs() < TRACK_MIN_DELTA {
        return None;
    }
    Some(count as f64)
}
