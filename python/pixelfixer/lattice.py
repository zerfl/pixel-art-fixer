"""Lattice boundary solving: the elastic-chain DP.

One physical model underlies cut placement, counting, and the grid
overlay: boundary positions b_k ~ phase + k*step, bent by jitter, drift,
and warp. This module solves it globally - a fixed-count, lattice-
anchored dynamic program over a boundary-energy profile - instead of
greedy per-cut snapping.

    solve_axis    exact-count cut positions for one axis
    count_cells   drift-tolerant cell count + gate metrics
    comb_phase    sub-pixel grid phase of a cut-energy profile
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.ndimage import gaussian_filter1d


def normalise(profile: np.ndarray) -> np.ndarray:
    interior = profile[1:-1]
    if interior.size == 0:
        return profile.astype(np.float64)
    scale = np.percentile(interior, 95)
    if scale <= 0:
        scale = interior.max() if interior.max() > 0 else 1.0
    return np.clip(profile / (scale + 1e-9), 0.0, 1.5)


def comb_phase(profile: np.ndarray, step: float) -> tuple:
    """(phase, strength): sub-pixel comb phase of the cut-energy profile.

    Synthetic upscales have phase ~0 and razor-sharp combs; real images
    wobble. Strength (peak/mean of the phase response) gates whether the
    comb is trusted over a variance sweep."""
    n = len(profile)
    if step < 1.5 or n < 3 * step:
        return 0.0, 0.0
    n_ph = max(8, int(round(step * 4)))
    phases = np.arange(n_ph) * (step / n_ph)
    ks = np.arange(0, int((n - 2) / step) + 1)
    pos = phases[:, None] + ks[None, :] * step
    valid = pos <= n - 2
    i0 = np.clip(pos.astype(int), 0, n - 2)
    f = pos - i0
    vals = profile[i0] * (1 - f) + profile[i0 + 1] * f
    resp = (vals * valid).sum(1) / np.maximum(valid.sum(1), 1)
    b = int(np.argmax(resp))
    strength = float(resp[b] / (resp.mean() + 1e-9))
    # parabolic sub-bin refinement (cyclic)
    lo, hi = resp[(b - 1) % n_ph], resp[(b + 1) % n_ph]
    denom = (lo - 2 * resp[b] + hi)
    d = 0.5 * (lo - hi) / denom if abs(denom) > 1e-12 else 0.0
    ph = (phases[b] + np.clip(d, -1, 1) * (step / n_ph)) % step
    return float(ph), strength


def lattice_dp(profile: np.ndarray, step: float, phase: float,
               n_targets: Optional[int] = None,
               dev_ratio: float = 0.45, stiffness: float = 4.0,
               anchor: float = 0.5, margin: float = 0.35) -> np.ndarray:
    """Fixed-count lattice-anchored elastic dynamic program.

    The period estimate is sub-pixel accurate, so the number of boundaries is
    *known*: one per lattice target phase + k*step. Each is allowed to deviate
    within +-dev_ratio*step to land on real edge energy, paying quadratic
    penalties on spacing irregularity (stiffness) and on distance from its
    target (anchor). Fixing the count removes the stretch/squeeze bias a free
    chain has in flat image regions, and the DP is globally optimal.

    Returns integer positions of the interior chain elements (cuts or knots).
    """
    norm = gaussian_filter1d(normalise(profile), sigma=0.6)
    n = len(norm) - 1
    D = max(1, int(round(step * dev_ratio)))

    lo_t, hi_t = step * margin, n - step * margin
    k0 = int(np.ceil((lo_t - phase) / step))
    k1 = int(np.floor((hi_t - phase) / step))
    if k1 < k0:
        return np.array([], dtype=int)
    targets = phase + np.arange(k0, k1 + 1) * step

    # the period estimate is accurate, so the boundary count is known;
    # phase noise must not add or drop a cell
    if n_targets is not None and n_targets >= 1:
        while len(targets) > n_targets:
            targets = targets[1:] if targets[0] < n - targets[-1] else targets[:-1]
        while len(targets) < n_targets:
            lo_gap = targets[0]
            hi_gap = n - targets[-1]
            if lo_gap >= hi_gap:
                targets = np.concatenate([[targets[0] - step], targets])
            else:
                targets = np.concatenate([targets, [targets[-1] + step]])
        targets = np.clip(targets, 1.0, n - 1.0)
    K = len(targets)

    wins = []
    for t in targets:
        c = int(round(t))
        wins.append(np.arange(max(1, c - D), min(n - 1, c + D) + 1))

    NEG = -1e18
    prev_score = None
    parents: list = []
    for k in range(K):
        win = wins[k]
        gain = norm[win] - anchor * ((win - targets[k]) / step) ** 2
        if k == 0:
            score = gain
            parents.append(None)
        else:
            pw = wins[k - 1]
            d = (win[:, None] - pw[None, :] - step) / step
            trans = prev_score[None, :] - stiffness * d ** 2
            trans = np.where(win[:, None] > pw[None, :], trans, NEG)
            bi = np.argmax(trans, axis=1)
            score = trans[np.arange(len(win)), bi] + gain
            parents.append(bi)
        prev_score = score

    out = np.empty(K, dtype=int)
    j = int(np.argmax(prev_score))
    for k in range(K - 1, -1, -1):
        out[k] = wins[k][j]
        if parents[k] is not None:
            j = int(parents[k][j])
    return out


def axis_chain(profile: np.ndarray, step: float, phase: float,
               extent: int, mode: str) -> np.ndarray:
    """DP chain for one axis, resolving ambiguous cell counts.

    When extent/step falls near a half cell, both candidate counts are tried
    and the chain whose cuts capture more edge energy wins."""
    r = extent / step
    base = int(round(r))
    counts = {base, base - 1, base + 1}
    if abs(r - base) > 0.15:
        counts.update({base - 2, base + 2})
    counts = {c for c in counts if c >= 1}

    norm = gaussian_filter1d(normalise(profile), sigma=0.6)
    best_chain, best_e = None, -1e18
    for c in sorted(counts):
        nt = (c - 1) if mode == "cut" else c
        if nt < 1:
            chain = np.array([], dtype=int)
            e = 0.0
        else:
            s = extent / c
            chain = lattice_dp(profile, s, phase, n_targets=nt)
            e = float(norm[chain].mean()) if len(chain) else -1e18
            e -= 0.08 * abs(c - r)   # stay close to the step-implied count
            frac_int = abs(extent / c - round(extent / c))
            e += 0.06 * max(0.0, 1.0 - 4.0 * frac_int)  # integer steps common
            if len(chain) > 3:
                # true grids have regular spacing even when they drift;
                # wrong counts force irregular squeezes
                sp = np.diff(chain)
                e -= 0.30 * float(sp.std()) / max(float(sp.mean()), 1e-9)
        if e > best_e:
            best_e, best_chain = e, chain
    return best_chain if best_chain is not None else np.array([], dtype=int)


def chain_to_cuts(positions: np.ndarray, extent: int, mode: str) -> np.ndarray:
    """Interior chain positions -> full cut array [0 .. extent]."""
    if mode == "knot":
        if len(positions) < 2:
            return np.array([0, extent], dtype=int)
        mids = (positions[:-1] + positions[1:] + 1) // 2
        cuts = np.concatenate([[0], mids, [extent]])
    else:
        cuts = np.concatenate([[0], positions, [extent]])
    return np.unique(np.clip(cuts, 0, extent))


def chain_energy_z(profile: np.ndarray, step: float, phase: float) -> float:
    """How well a full elastic chain at `step` explains the profile.

    Runs the lattice DP and z-scores the mean edge energy under the chosen
    cuts, corrected for the expected max-of-window inflation, so candidates
    with different window sizes compare fairly. The decisive test under
    heavy jitter: a true step snaps every cut onto a peak, a wrong step
    cannot."""
    n = len(profile) - 1
    if step < 1.5 or step > n / 3:
        return -1e9
    chain = lattice_dp(profile, step, phase,
                       n_targets=max(1, int(round(n / step)) - 1))
    if len(chain) < 3:
        return -1e9
    norm = gaussian_filter1d(normalise(profile), sigma=0.6)
    interior = norm[1:-1]
    base_mean = float(interior.mean())
    base_std = float(interior.std()) + 1e-9
    D = max(1, int(round(step * 0.45)))
    inflation = np.sqrt(2.0 * np.log(2 * D + 1))
    K = len(chain)
    return float((norm[chain].mean() - base_mean - base_std * inflation)
                 / (base_std / np.sqrt(K)))


def solve_axis(profile: np.ndarray, step: float, phase: float,
               extent: int, n_cells: int,
               mode: str = "cut") -> Optional[np.ndarray]:
    """Exact-count cut positions for one axis, or None.

    lattice_dp + chain_to_cuts, held to the caller's contract: exactly
    n_cells+1 strictly increasing cuts spanning [0, extent]. chain_to_cuts
    deduplicates, so a degenerate chain can lose cuts - the caller's
    output dimensions must never change, hence the None."""
    if n_cells < 1:
        return None
    nt = (n_cells - 1) if mode == "cut" else n_cells
    if nt < 1:
        return np.array([0, extent], dtype=np.int64) if n_cells == 1 else None
    chain = lattice_dp(profile, step, phase, n_targets=nt)
    cuts = chain_to_cuts(chain, extent, mode)
    if len(cuts) != n_cells + 1 or np.any(np.diff(cuts) <= 0):
        return None
    return cuts.astype(np.int64)


def count_cells(profile: np.ndarray, step: float, phase: float,
                extent: int) -> tuple:
    """(count, energy_z, spacing_cv): count confirmation + gate metrics.

    axis_chain's count sweep around the step-implied count, plus the
    metrics a caller needs to decide whether to trust it: the chain's
    z-scored edge energy and its spacing coefficient of variation.

    Envelope: targets are a *uniform* lattice, so the chain can only
    reach boundaries within dev_ratio*step of it. Accumulated drift
    (raven-class slow drift) pushes true boundaries far beyond that -
    evaluated against detection's counting stage and rejected there: at
    the true count the chain scores WORSE than at the modal count,
    because neither can reach the drifted peaks. Counting under drift
    needs a local-phase boundary tracker, not this. Confirms counts;
    does not discover drifted ones."""
    chain = axis_chain(profile, step, phase, extent, "cut")
    if len(chain) < 2:
        return extent / step, -1e9, float("inf")
    count = float(len(chain) + 1)
    sp = np.diff(chain)
    cv = float(sp.std() / max(float(sp.mean()), 1e-9))
    ez = chain_energy_z(profile, extent / count, phase)
    return count, ez, cv
