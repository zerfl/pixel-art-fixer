"""Slow-drift cell counting via a local-phase boundary tracker.

Family: phase-carrying counters (Viterbi walker over cut positions).

Under slow drift every phase-blind estimator (banded ACF, run-length
combs) locks to the *modal* cell spacing, but the count depends on the
*mean* (HOW_IT_WORKS #9). The fixed-count elastic chain
(lattice.count_cells) cannot fix this either: its uniform target
lattice cannot reach boundaries that accumulated drift pushes beyond
~0.45*step, so the true count scores worse than the modal one.

This module carries phase locally instead:

1. A local step field s_loc(x): sliding-window banded ACF re-scanned
   around the seed step, linearly interpolated between window centers.
2. A drift gate: the field's thirds-mean trend must clear
   TRACK_MIN_TREND, so uniform lattices (where local estimates jitter
   but do not trend) never reach the walker and gated callers stay
   byte-identical on non-drift images.
3. A Viterbi DP over integer cut positions whose transition prior is
   s_loc at the transition midpoint - phase error never accumulates
   because the target follows the local step, not a global lattice.
   Count = boundaries crossed on the best path into the far edge.

All constants here are new code, outside the ADR-0001 freeze.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import autocorr as A

TRACK_WIN_CELLS = 12.0      # step-field window width, in cells
TRACK_HOP_CELLS = 6.0       # step-field hop
TRACK_SCAN_LO = 0.80        # per-window comb re-scan around s0
TRACK_SCAN_HI = 1.25
TRACK_SCAN_STEP = 0.01
TRACK_CLAMP_LO = 0.78       # local step clamp
TRACK_CLAMP_HI = 1.30
TRACK_MIN_TREND = 0.09      # drift gate: thirds-mean contrast / s0
TRACK_R_LO = 0.75           # transition window, ratio of local step
TRACK_R_HI = 1.30
TRACK_LAMBDA = 10.0         # spacing-deviation penalty
TRACK_MISS_PENALTY = 2.5    # double-step (missed boundary) penalty
TRACK_E_CLIP_LO = -2.0      # emission z clip
TRACK_E_CLIP_HI = 8.0
TRACK_SMOOTH_SIGMA = 1.0    # emission smoothing
TRACK_MIN_DELTA = 2.0       # adoption hysteresis vs the uniform count


def _step_field(maps, axis, extent, s0):
    """Local step per window via banded ACF, as (centers, steps).

    Returns None when the axis cannot fit two windows - the tracker
    declines rather than extrapolate from a single estimate.
    """
    win = TRACK_WIN_CELLS * s0
    hop = TRACK_HOP_CELLS * s0
    if extent < 2.0 * win:
        return None
    n_hops = int(np.floor((extent - win) / hop)) + 1
    starts = [i * hop for i in range(n_hops)]
    if starts[-1] + win < extent:
        starts.append(extent - win)
    scan = s0 * np.arange(TRACK_SCAN_LO, TRACK_SCAN_HI, TRACK_SCAN_STEP)
    centers, steps = [], []
    for a in starts:
        ai = int(round(a))
        bi = min(extent, int(round(a + win)))
        ac_loc = np.zeros(bi - ai)
        for feat, wgt in maps:
            sl = feat[:, ai:bi] if axis == 1 else feat[ai:bi, :]
            n_lines = sl.shape[0] if axis == 1 else sl.shape[1]
            for band in (A.BAND, n_lines):
                ac_loc += wgt * A.band_acf(A.band_profiles(sl, axis, band))
        sc = np.array([A.comb_score(ac_loc, s, k_max=12, k0=8.0)
                       for s in scan])
        s_i = A.refine_step_acf(ac_loc, float(scan[int(np.argmax(sc))]),
                                k_max=10)
        s_i = float(np.clip(s_i, TRACK_CLAMP_LO * s0, TRACK_CLAMP_HI * s0))
        centers.append(ai + (bi - ai) / 2.0)
        steps.append(s_i)
    return np.array(centers), np.array(steps)


def _trend(steps, s0):
    """Thirds-mean contrast of the step field, relative to s0.

    Drift is systematic (leading and trailing thirds disagree); the
    per-window ACF-refinement jitter on clean lattices is zero-mean,
    so this separates the two far better than min/max spread.
    """
    k = max(1, len(steps) // 3)
    return abs(float(np.mean(steps[:k])) - float(np.mean(steps[-k:]))) / s0


def _emission(maps, axis):
    """Boundary-strength profile: weighted full-height map sum, smoothed,
    as a robust z clipped to [TRACK_E_CLIP_LO, TRACK_E_CLIP_HI]."""
    p = None
    for feat, wgt in maps:
        prof = feat.astype(np.float64).sum(axis=0 if axis == 1 else 1)
        p = wgt * prof if p is None else p + wgt * prof
    # round through f32 so numpy's pairwise summation and the Rust port's
    # sequential sums land on the same profile (band_profiles precedent)
    p = p.astype(np.float32).astype(np.float64)
    p = gaussian_filter1d(p, TRACK_SMOOTH_SIGMA)
    z = (p - np.median(p)) / max(float(p.std()), 1e-12)
    return np.clip(z, TRACK_E_CLIP_LO, TRACK_E_CLIP_HI)


def _viterbi(e, centers, steps, extent):
    """Best boundary chain from edge to edge; returns boundaries crossed.

    States are integer cut positions with virtual boundaries pinned at 0
    and extent. Transitions target the local step at the transition
    midpoint (one cell), or twice it minus a penalty (one missed
    boundary). First-wins argmax keeps the DP deterministic and
    port-exact.
    """
    s_half = np.interp(np.arange(2 * extent + 1) * 0.5, centers, steps)
    D = np.full(extent + 1, -np.inf)
    CNT = np.zeros(extent + 1, np.int64)
    D[0] = 0.0
    for c in range(1, extent + 1):
        ec = float(e[c]) if c < extent else 0.0
        s = s_half[2 * c]
        best = -np.inf
        cnt = 0
        lo = max(0, int(np.ceil(c - TRACK_R_HI * s)))
        hi = int(np.floor(c - TRACK_R_LO * s))
        for p in range(lo, hi + 1):
            if D[p] == -np.inf:
                continue
            sp = s_half[p + c]
            cand = D[p] + ec - TRACK_LAMBDA * ((c - p - sp) / sp) ** 2
            if cand > best:
                best, cnt = cand, CNT[p] + 1
        lo = max(0, int(np.ceil(c - 2.0 * TRACK_R_HI * s)))
        hi = int(np.floor(c - 2.0 * TRACK_R_LO * s))
        for p in range(lo, hi + 1):
            if D[p] == -np.inf:
                continue
            sp = s_half[p + c]
            cand = (D[p] + ec - TRACK_MISS_PENALTY
                    - TRACK_LAMBDA * ((c - p - 2.0 * sp) / (2.0 * sp)) ** 2)
            if cand > best:
                best, cnt = cand, CNT[p] + 2
        D[c], CNT[c] = best, cnt
    if not np.isfinite(D[extent]):
        return None
    return int(CNT[extent])


def track_count(maps, axis, extent, s0):
    """Gated drift-aware count for one axis, or None to decline.

    Declines when the axis is too short for a step field, when the
    field shows no drift trend, or when the tracked count does not
    clearly disagree with the uniform one (real drift shifts the count
    by several cells; near-agreement means adoption could only jitter
    the derived float step).
    """
    field = _step_field(maps, axis, extent, s0)
    if field is None:
        return None
    centers, steps = field
    if _trend(steps, s0) < TRACK_MIN_TREND:
        return None
    count = _viterbi(_emission(maps, axis), centers, steps, extent)
    if count is None or count <= 0:
        return None
    if abs(count - extent / s0) < TRACK_MIN_DELTA:
        return None
    return float(count)
