"""Periodicity evidence primitives for the fused arbitration channels.

The measurement layer under fusion.py: everything here scores how
periodic an image is at a candidate cell size, through one physical
signal each.

- Two edge signals per axis:
    E1 (edge profile)      - sum of |first difference|. Sharp (nearest
                             neighbour) upscales put peaks exactly on the
                             cut lines between pseudo-pixels.
    E2 (curvature profile) - sum of |second difference|. Smooth
                             (bilinear/bicubic) upscales have *no* E1
                             peaks, but the piecewise-linear knots at
                             cell centres put sharp peaks in E2.
- Comb scoring with bias-corrected z-scores over jitter-tolerance pools
  (PooledProfile, comb_score); Rayleigh phase-coherence globally
  (rayleigh_score) and per 2D tile with local phase (tile_peaks,
  tiles_ray_z); Welch spectral z on gradient maps (axis_spectrum,
  spectral_z); JPEG 8px-lattice detection and notching.

The elastic-chain cut placement that used to live here is lattice.py;
note this module's comb_score (profile comb z) is unrelated to
autocorr.comb_score (ACF comb-minus-anticomb).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .lattice import normalise as _normalise


# ---------------------------------------------------------------- profiles


def _flatten_channels(rgba: np.ndarray) -> np.ndarray:
    """float32 (H, W, C) with alpha premultiplied and kept as a channel."""
    img = rgba.astype(np.float32)
    if img.ndim == 2:
        img = img[:, :, None]
    if img.shape[2] == 4:
        a = img[:, :, 3:4] / 255.0
        img = np.concatenate([img[:, :, :3] * a, img[:, :, 3:4]], axis=2)
    return img


def axis_profiles(rgba: np.ndarray) -> dict:
    """Compute E1 (edge) and E2 (curvature) profiles for both axes.

    Returns dict with:
      e1x: (W+1,) energy of a vertical cut at x  (cut positions 0..W)
      e1y: (H+1,)
      e2x: (W,)   curvature energy at column x   (pixel positions)
      e2y: (H,)
    """
    img = _flatten_channels(rgba)
    h, w = img.shape[:2]

    dx = np.sqrt(((img[:, 1:, :] - img[:, :-1, :]) ** 2).sum(axis=2))
    dy = np.sqrt(((img[1:, :, :] - img[:-1, :, :]) ** 2).sum(axis=2))

    e1x = np.zeros(w + 1)
    e1y = np.zeros(h + 1)
    e1x[1:w] = dx.sum(axis=0)
    e1y[1:h] = dy.sum(axis=1)
    top = max(e1x[1:w].max() if w > 1 else 0.0,
              e1y[1:h].max() if h > 1 else 0.0, 1.0)
    e1x[0] = e1x[w] = top   # image borders are always cuts
    e1y[0] = e1y[h] = top

    cxx = img[:, 2:, :] - 2 * img[:, 1:-1, :] + img[:, :-2, :]
    cyy = img[2:, :, :] - 2 * img[1:-1, :, :] + img[:-2, :, :]
    e2x = np.zeros(w)
    e2y = np.zeros(h)
    e2x[1:w - 1] = np.sqrt((cxx ** 2).sum(axis=2)).sum(axis=0)
    e2y[1:h - 1] = np.sqrt((cyy ** 2).sum(axis=2)).sum(axis=1)

    return {"e1x": e1x, "e1y": e1y, "e2x": e2x, "e2y": e2y}




# ------------------------------------------------------- period estimation


class PooledProfile:
    """Pre-pooled/blurred variants of a profile for jitter-tolerant combs."""

    POOLS = (1, 3, 5, 7)

    def __init__(self, profile: np.ndarray):
        norm = _normalise(profile)
        self.variants = {}
        for p in self.POOLS:
            v = maximum_filter1d(norm, size=p) if p > 1 else norm
            v = gaussian_filter1d(v, sigma=0.6)
            interior = v[1:-1]
            self.variants[p] = (v, float(interior.mean()),
                                float(interior.std()) + 1e-9)

    def for_step(self, step: float):
        """All variants applicable to this step (pool must stay < step)."""
        limit = 3 if step >= 3.5 else 1
        if step >= 8:
            limit = 5
        if step >= 12:
            limit = 7
        return [self.variants[p] for p in self.POOLS if p <= limit]


def comb_score(pp: PooledProfile, step: float,
                phase_res: float = 0.25) -> tuple[float, float]:
    """Best (score, phase) of a regular comb of spacing `step`.

    Score is a bias-corrected z-score (see module docstring), maximised over
    the jitter-tolerance pools narrow enough for this step."""
    variants = pp.for_step(step)
    if not variants:
        return 0.0, 0.0
    n = len(variants[0][0]) - 1
    if step < 1.25 or step > n / 4:
        return 0.0, 0.0

    n_cuts = int(round(n / step))
    ks = np.arange(1, n_cuts)
    if len(ks) < 4:
        return 0.0, 0.0

    phases = np.arange(0.0, step, phase_res)
    pos = phases[:, None] + ks[None, :] * step
    valid = pos < n - 0.51
    pos = np.where(valid, pos, 0.0)
    i0 = pos.astype(np.int64)
    frac = pos - i0
    counts = valid.sum(axis=1)
    ok = counts >= 4
    if not ok.any():
        return 0.0, 0.0
    penalty = np.sqrt(2.0 * np.log(max(len(phases), 2)))

    best_score, best_phase = -1e18, 0.0
    for blur, base_mean, base_std in variants:
        vals = blur[i0] * (1 - frac) + blur[i0 + 1] * frac
        means = np.where(ok, (vals * valid).sum(axis=1) / np.maximum(counts, 1),
                         -np.inf)
        z = (means - base_mean) / (base_std / np.sqrt(np.maximum(counts, 1)) + 1e-9)
        b = int(np.argmax(z))
        sc = float(z[b] - penalty)
        if sc > best_score:
            best_score, best_phase = sc, float(phases[b])
    return best_score, best_phase


def rayleigh_score(profile: np.ndarray, step: float) -> tuple[float, float]:
    """Phase-coherence score of profile peaks against a lattice of `step`.

    A Rayleigh-style test: project every peak onto the unit circle at angle
    2*pi*position/step. Independent per-boundary jitter only attenuates the
    resultant vector (a 30% jitter still leaves |R| ~ 0.3) whereas comb
    sampling collapses entirely, so this channel rescues wobbly grids.
    Scaled by lattice occupancy so half-period harmonics (every second slot
    empty) don't tie with the fundamental. Returns (z_like, phase)."""
    from scipy.signal import find_peaks
    norm = _normalise(profile)
    n = len(norm) - 1
    if step < 2.0 or step > n / 4:
        return 0.0, 0.0
    peaks, props = find_peaks(norm[1:-1], height=0.15,
                              distance=max(1, int(step * 0.4)))
    if len(peaks) < 5:
        return 0.0, 0.0
    p = (peaks + 1).astype(np.float64)
    h = props["peak_heights"]

    ph = np.exp(2j * np.pi * p / step)
    resultant = (h * ph).sum()
    R = np.abs(resultant) / h.sum()
    n_eff = h.sum() ** 2 / (h ** 2).sum()

    # fraction of lattice slots that actually contain a peak
    phase = (np.angle(resultant) / (2 * np.pi) * step) % step
    slots = np.round((p - phase) / step)
    hits = np.abs(p - (phase + slots * step)) < 0.35 * step
    n_slots = max(1, int(n / step) - 1)
    occupancy = min(1.0, len(np.unique(slots[hits])) / n_slots)

    z = np.sqrt(2.0 * n_eff) * R * occupancy
    return float(z), float(phase)


def jpeg_lattice_strength(profile: np.ndarray) -> float:
    """Differential z-score of the phase-0 8px lattice (jpeg block edges).

    A real 4px art grid puts energy on 8k AND 8k+4; jpeg blocks only on 8k.
    Scoring the difference keeps true 4/8px grids from being mistaken for
    compression artifacts."""
    norm = gaussian_filter1d(_normalise(profile), sigma=0.6)
    n = len(norm) - 1
    on = np.arange(8, n - 7, 8)
    off = np.arange(4, n - 3, 8)
    if len(on) < 4 or len(off) < 4:
        return 0.0
    interior = norm[1:-1]
    base_mean = float(interior.mean())
    base_std = float(interior.std()) + 1e-9
    z_on = (norm[on].mean() - base_mean) / (base_std / np.sqrt(len(on)))
    z_off = (norm[off].mean() - base_mean) / (base_std / np.sqrt(len(off)))
    return float(z_on - max(z_off, 0.0))


def notch_jpeg(profile: np.ndarray, width: float = 1.0) -> np.ndarray:
    """Remove the 8px block lattice: values within `width` of a multiple of 8
    are replaced by interpolation from unaffected neighbours."""
    n = len(profile) - 1
    pos = np.arange(n + 1)
    m = np.minimum(pos % 8, 8 - (pos % 8))
    mask = m <= width
    mask[0] = mask[-1] = False
    if not mask.any() or mask.all():
        return profile
    out = profile.astype(np.float64).copy()
    good = ~mask
    out[mask] = np.interp(pos[mask], pos[good], out[good])
    return out



def grad_maps(rgba, quantized):
    """2D gradient/curvature magnitude maps used for tile evidence.

    dqx: (H, W-1) first-diff magnitude of the quantized image along x
    dqy: (H-1, W) along y;  cox/coy: curvature magnitudes of the original."""
    q = _flatten_channels(quantized)
    o = _flatten_channels(rgba)
    return {
        "dqx": np.sqrt(((q[:, 1:, :] - q[:, :-1, :]) ** 2).sum(axis=2)),
        "dqy": np.sqrt(((q[1:, :, :] - q[:-1, :, :]) ** 2).sum(axis=2)),
        "cox": np.sqrt(((o[:, 2:, :] - 2 * o[:, 1:-1, :] + o[:, :-2, :]) ** 2).sum(axis=2)),
        "coy": np.sqrt(((o[2:, :, :] - 2 * o[1:-1, :, :] + o[:-2, :, :]) ** 2).sum(axis=2)),
    }


def tile_peaks(dmap, axis, offset=1, max_tiles=360):
    """Peak lists for 2D tiles of a gradient map.

    axis=0: peaks along x within each tile (dmap rows summed).
    Returns [(positions, heights, tile_extent), ...] with positions in
    absolute axis coordinates. Local tiles keep their own grid phase, which
    is what sprite sheets and heavily warped images need."""
    from scipy.signal import find_peaks
    if axis == 1:
        dmap = dmap.T
    H, W = dmap.shape
    tw = int(np.clip(W // 6, 48, 192))
    th = int(np.clip(H // 6, 48, 192))
    tiles = []
    for y0 in range(0, max(H - th // 2, 1), th):
        for x0 in range(0, max(W - tw // 2, 1), tw):
            seg = dmap[y0:y0 + th, x0:x0 + tw]
            if seg.size == 0:
                continue
            prof = seg.sum(axis=0)
            scale = np.percentile(prof, 95)
            if scale <= 0:
                continue
            norm = np.clip(prof / scale, 0, 1.5)
            pk, props = find_peaks(norm, height=0.2, distance=2)
            if len(pk) < 4:
                continue
            tiles.append(((pk + x0 + offset).astype(np.float64),
                          props["peak_heights"], len(prof)))
    if len(tiles) > max_tiles:
        idx = np.linspace(0, len(tiles) - 1, max_tiles).astype(int)
        tiles = [tiles[i] for i in idx]
    return tiles


def tiles_ray_z(tiles, step):
    """Stouffer-combined per-tile Rayleigh coherence at `step`.

    Every tile gets its own phase; only tiles with enough peaks vote."""
    if not tiles or step < 2.0:
        return 0.0
    zs = []
    for p, h, ext in tiles:
        if step > ext / 3 or len(p) < 4:
            continue
        ph = np.exp(2j * np.pi * p / step)
        resultant = (h * ph).sum()
        R = np.abs(resultant) / (h.sum() + 1e-9)
        n_eff = h.sum() ** 2 / ((h ** 2).sum() + 1e-9)
        phase = (np.angle(resultant) / (2 * np.pi) * step) % step
        slots = np.round((p - phase) / step)
        hits = np.abs(p - (phase + slots * step)) < 0.35 * step
        n_slots = max(1, int(ext / step))
        occ = min(1.0, len(np.unique(slots[hits])) / n_slots)
        # centre so that noise tiles average to ~0 instead of diluting
        zs.append(np.sqrt(2.0 * n_eff) * R * occ - 1.0)
    if len(zs) < 2:
        return 0.0
    return float(np.sum(zs) / np.sqrt(len(zs)))


def axis_spectrum(dmaps, axis, row_group=4, max_win=1024):
    """Welch-averaged power spectrum of gradient scanline groups.

    Magnitude spectra are phase-free, so mushy, warped, per-sprite-shifted
    grids all contribute power at the same frequency comb k/step. Rows are
    summed in small groups (local phase is coherent over a few rows even
    under warp), Hann-windowed, and averaged. Returns (freqs, power)."""
    specs = None
    count = 0
    for dmap in dmaps:
        d = dmap.T if axis == 1 else dmap
        H, W = d.shape
        win = int(min(W, max_win))
        if win < 32:
            continue
        window = np.hanning(win)
        hop = max(win // 2, 1)
        for y0 in range(0, H - row_group + 1, row_group):
            prof = d[y0:y0 + row_group].sum(axis=0)
            prof = prof - prof.mean()
            for x0 in range(0, W - win + 1, hop):
                seg = prof[x0:x0 + win] * window
                sp = np.abs(np.fft.rfft(seg)) ** 2
                if specs is None:
                    specs = sp
                else:
                    specs = specs + sp
                count += 1
    if specs is None or count == 0:
        return np.array([0.0]), np.array([0.0])
    freqs = np.fft.rfftfreq(win)
    return freqs, specs / count


def spectral_background(power):
    """Smooth local background of a power spectrum (median filter)."""
    from scipy.ndimage import median_filter
    k = max(5, len(power) // 24)
    if k % 2 == 0:
        k += 1
    return median_filter(power, size=k, mode="nearest")


def spectral_z(freqs, power, bg, step):
    """Prominence (z-like) of the spectral peak at frequency 1/step."""
    if step < 2.0 or len(freqs) < 8:
        return 0.0
    f = 1.0 / step
    if f <= freqs[1] or f >= freqs[-1]:
        return 0.0
    # sample peak power with +-1 bin tolerance; log-ratio scale so the
    # score is commensurate with the comb/Rayleigh z channels
    idx = np.searchsorted(freqs, f)
    lo, hi = max(1, idx - 1), min(len(power) - 1, idx + 1)
    p = power[lo:hi + 1].max()
    b = bg[idx] + 1e-12
    ratio = max(p / b, 1e-6)
    return float(6.0 * np.log10(ratio))


# ------------------------------------------------------------ cut placement




# ----------------------------------------------------------- warp refinement


def band_profiles(rgba: np.ndarray, n_bands: int, axis: int, kind: str) -> np.ndarray:
    """Edge/curvature profiles restricted to bands.

    axis=0 -> vertical cuts scored within horizontal row-bands: (n_bands, W+1)
    kind: "cut" uses first differences, "knot" second differences."""
    img = _flatten_channels(rgba)
    h, w = img.shape[:2]
    if axis == 0:
        if kind == "cut":
            d = np.sqrt(((img[:, 1:, :] - img[:, :-1, :]) ** 2).sum(axis=2))
            m = w + 1
            off = 1
        else:
            d = np.sqrt(((img[:, 2:, :] - 2 * img[:, 1:-1, :] + img[:, :-2, :]) ** 2).sum(axis=2))
            m = w
            off = 1
        bounds = np.linspace(0, h, n_bands + 1).astype(int)
        out = np.zeros((n_bands, m))
        for b in range(n_bands):
            seg = d[bounds[b]:bounds[b + 1]]
            out[b, off:off + seg.shape[1]] = seg.sum(axis=0)
    else:
        if kind == "cut":
            d = np.sqrt(((img[1:, :, :] - img[:-1, :, :]) ** 2).sum(axis=2))
            m = h + 1
            off = 1
        else:
            d = np.sqrt(((img[2:, :, :] - 2 * img[1:-1, :, :] + img[:-2, :, :]) ** 2).sum(axis=2))
            m = h
            off = 1
        bounds = np.linspace(0, w, n_bands + 1).astype(int)
        out = np.zeros((n_bands, m))
        for b in range(n_bands):
            seg = d[:, bounds[b]:bounds[b + 1]]
            out[b, off:off + seg.shape[0]] = seg.sum(axis=1)
    return out


# ----------------------------------------------------------------- grid fit


# ------------------------------------------------------------------ overlay


