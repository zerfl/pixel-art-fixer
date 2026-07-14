//! Lattice boundary solving: line-faithful port of pixelfixer/lattice.py,
//! trimmed to the core-reachable surface (solve_axis for reconstruction's
//! DP cut candidate; count_cells was evaluated and rejected, not ported).

use crate::sigproc::{gaussian_filter1d, normalise};

const DEV_RATIO: f64 = 0.45;
const STIFFNESS: f64 = 4.0;
const ANCHOR: f64 = 0.5;
const MARGIN: f64 = 0.35;

/// Fixed-count lattice-anchored elastic dynamic program. Returns integer
/// positions of the interior chain elements (cuts).
pub fn lattice_dp(profile: &[f64], step: f64, phase: f64, n_targets: usize) -> Vec<i64> {
    let norm = gaussian_filter1d(&normalise(profile), 0.6);
    let n = (norm.len() - 1) as i64;
    let d_max = ((step * DEV_RATIO).round_ties_even() as i64).max(1);

    let lo_t = step * MARGIN;
    let hi_t = n as f64 - step * MARGIN;
    let k0 = ((lo_t - phase) / step).ceil() as i64;
    let k1 = ((hi_t - phase) / step).floor() as i64;
    if k1 < k0 {
        return Vec::new();
    }
    let mut targets: Vec<f64> = (k0..=k1).map(|k| phase + k as f64 * step).collect();

    // the period estimate is accurate, so the boundary count is known;
    // phase noise must not add or drop a cell
    if n_targets >= 1 {
        while targets.len() > n_targets {
            if targets[0] < n as f64 - targets[targets.len() - 1] {
                targets.remove(0);
            } else {
                targets.pop();
            }
        }
        while targets.len() < n_targets {
            let lo_gap = targets[0];
            let hi_gap = n as f64 - targets[targets.len() - 1];
            if lo_gap >= hi_gap {
                targets.insert(0, targets[0] - step);
            } else {
                targets.push(targets[targets.len() - 1] + step);
            }
        }
        for t in targets.iter_mut() {
            *t = t.clamp(1.0, n as f64 - 1.0);
        }
    }
    let k_n = targets.len();

    let wins: Vec<Vec<i64>> = targets
        .iter()
        .map(|&t| {
            let c = t.round_ties_even() as i64;
            ((c - d_max).max(1)..=(c + d_max).min(n - 1)).collect()
        })
        .collect();

    const NEG: f64 = -1e18;
    let mut prev_score: Vec<f64> = Vec::new();
    let mut parents: Vec<Option<Vec<usize>>> = Vec::with_capacity(k_n);
    for k in 0..k_n {
        let win = &wins[k];
        let gain: Vec<f64> = win
            .iter()
            .map(|&p| {
                let dev = (p as f64 - targets[k]) / step;
                norm[p as usize] - ANCHOR * dev * dev
            })
            .collect();
        if k == 0 {
            prev_score = gain;
            parents.push(None);
        } else {
            let pw = &wins[k - 1];
            let mut score = vec![0f64; win.len()];
            let mut bi = vec![0usize; win.len()];
            for (i, &p) in win.iter().enumerate() {
                let mut best = f64::MIN;
                let mut best_j = 0usize;
                for (j, &q) in pw.iter().enumerate() {
                    let t = if p > q {
                        let dd = (p - q) as f64 - step;
                        prev_score[j] - STIFFNESS * (dd / step) * (dd / step)
                    } else {
                        NEG
                    };
                    if t > best {
                        best = t;
                        best_j = j;
                    }
                }
                score[i] = best + gain[i];
                bi[i] = best_j;
            }
            prev_score = score;
            parents.push(Some(bi));
        }
    }

    let mut j = 0usize;
    for (i, &v) in prev_score.iter().enumerate() {
        if v > prev_score[j] {
            j = i;
        }
    }
    let mut out = vec![0i64; k_n];
    for k in (0..k_n).rev() {
        out[k] = wins[k][j];
        if let Some(bi) = &parents[k] {
            j = bi[j];
        }
    }
    out
}

/// Interior chain positions -> full cut array [0 .. extent] (cut mode).
pub fn chain_to_cuts(positions: &[i64], extent: usize) -> Vec<i64> {
    let mut cuts: Vec<i64> = Vec::with_capacity(positions.len() + 2);
    cuts.push(0);
    cuts.extend(positions.iter().map(|&p| p.clamp(0, extent as i64)));
    cuts.push(extent as i64);
    cuts.sort_unstable();
    cuts.dedup();
    cuts
}

/// Exact-count cut positions for one axis, or None: lattice_dp +
/// chain_to_cuts held to the caller's contract of exactly n_cells+1
/// strictly increasing cuts spanning [0, extent].
pub fn solve_axis(
    profile: &[f64],
    step: f64,
    phase: f64,
    extent: usize,
    n_cells: usize,
) -> Option<Vec<i64>> {
    if n_cells < 1 {
        return None;
    }
    if n_cells == 1 {
        return Some(vec![0, extent as i64]);
    }
    let chain = lattice_dp(profile, step, phase, n_cells - 1);
    let cuts = chain_to_cuts(&chain, extent);
    if cuts.len() != n_cells + 1 || cuts.windows(2).any(|w| w[1] <= w[0]) {
        return None;
    }
    Some(cuts)
}
