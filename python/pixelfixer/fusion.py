"""Sum-fused evidence channels for grid arbitration.

When the three cheap Stage-1 detectors disagree, the detector arbitrates per
axis over a fused evidence curve built here. Each channel measures periodicity
a different way; the fused score is an equal-weight sum of the per-scan
max-normalized channels that rank the true step best on graded data
("core4": ray_e1, tile_e1, tile_e2, spec_e1).

Channels recorded per (axis, step):
    comb_e1  comb z on pooled E1 (quantized-image edge profile)
    comb_e2  comb z on pooled E2 (original-image curvature profile)
    ray_e1   Rayleigh peak coherence on E1
    ray_e2   Rayleigh peak coherence on E2
    band_e1  Stouffer combo of per-band max(comb, rayleigh), E1 bands
    band_e2  same for E2 bands
    tile_e1  2D-tile Rayleigh (quantized gradient map)
    tile_e2  2D-tile Rayleigh (original curvature map)
    spec_e1  Welch spectral z (quantized gradient map)
    spec_e2  Welch spectral z (original curvature map)
    vc       within-cell variance contrast (square cells; same for both axes)
"""

import numpy as np

from .channels import (                                   # noqa: E402
    axis_profiles, band_profiles,
    PooledProfile, comb_score, rayleigh_score,
    grad_maps, tile_peaks, tiles_ray_z,
    axis_spectrum, spectral_background, spectral_z,
    jpeg_lattice_strength, notch_jpeg)
from .quantize import kmeans_quantize                 # noqa: E402
from .varcontrast import CellVarContrast              # noqa: E402

CHANNELS = ["comb_e1", "comb_e2", "ray_e1", "ray_e2",
            "band_e1", "band_e2", "tile_e1", "tile_e2",
            "spec_e1", "spec_e2", "vc"]



def ladder(lo: float = 2.0, hi: float = 64.0, ratio: float = 1.03):
    steps = []
    s = lo
    while s <= hi + 1e-9:
        steps.append(round(s, 4))
        s *= ratio
    return steps


# ------------------------------------------------------------- evidence

def build_evidence(rgba: np.ndarray, lean: bool = False) -> dict:
    """Construct the channel inputs (quantized profiles, tiles, spectra).

    lean=True builds only what the ACTIVE (weighted) channels read:
    profiles, tiles and E1 spectra - skipping the duplicate square-packer
    curve, comb pooled profiles and band stacks roughly halves the cost."""
    h, w = rgba.shape[:2]
    try:
        import cv2
        base = cv2.medianBlur(np.ascontiguousarray(rgba), 3)
    except Exception:
        base = rgba
    quantized, _, _ = kmeans_quantize(base, k=16)

    prof_q = axis_profiles(quantized)   # E1 source
    prof_o = axis_profiles(rgba)        # E2 source
    prof = {"e1x": prof_q["e1x"], "e1y": prof_q["e1y"],
            "e2x": prof_o["e2x"], "e2y": prof_o["e2y"]}

    jpeg_z = max(jpeg_lattice_strength(prof["e1x"]),
                 jpeg_lattice_strength(prof["e1y"]))
    if jpeg_z > 5.0:
        for key in prof:
            prof[key] = notch_jpeg(prof[key])

    n_bands_y = 0 if lean else (4 if h >= 200 else (2 if h >= 96 else 0))
    n_bands_x = 0 if lean else (4 if w >= 200 else (2 if w >= 96 else 0))
    bx1 = band_profiles(quantized, n_bands_y, axis=0, kind="cut") if n_bands_y else None
    bx2 = band_profiles(rgba, n_bands_y, axis=0, kind="knot") if n_bands_y else None
    by1 = band_profiles(quantized, n_bands_x, axis=1, kind="cut") if n_bands_x else None
    by2 = band_profiles(rgba, n_bands_x, axis=1, kind="knot") if n_bands_x else None
    if jpeg_z > 5.0:
        for bands in (bx1, bx2, by1, by2):
            if bands is not None:
                for i in range(bands.shape[0]):
                    bands[i] = notch_jpeg(bands[i])

    gm = grad_maps(rgba, quantized)

    def spec(dmap, axis):
        freqs, power = axis_spectrum([dmap], axis=axis)
        return freqs, power, spectral_background(power)

    if lean:
        vc = None
        vc_z_of, vc_cands = (lambda s: 0.0), []
    else:
        vc = CellVarContrast(rgba)
        vc_z_of, vc_cands = vc.z_channel()

    def axis_pack(e1, e2, b1, b2, t1, t2, s1, s2, extent):
        return {
            "e1": e1, "e2": e2,
            "pp1": None if lean else PooledProfile(e1),
            "pp2": None if lean else PooledProfile(e2),
            "bands1": b1, "bands2": b2,
            "bpp1": [PooledProfile(b) for b in b1] if b1 is not None else [],
            "bpp2": [PooledProfile(b) for b in b2] if b2 is not None else [],
            "tiles1": t1, "tiles2": t2,
            "spec1": s1, "spec2": s2,
            "extent": extent,
        }

    ev = {
        "w": w, "h": h, "jpeg_z": float(jpeg_z),
        "vc": vc, "vc_z_of": vc_z_of, "vc_cands": vc_cands,
        "x": axis_pack(prof["e1x"], prof["e2x"], bx1, bx2,
                       tile_peaks(gm["dqx"], axis=0),
                       tile_peaks(gm["cox"], axis=0),
                       spec(gm["dqx"], 0), spec(gm["cox"], 0), w),
        "y": axis_pack(prof["e1y"], prof["e2y"], by1, by2,
                       tile_peaks(gm["dqy"], axis=1),
                       tile_peaks(gm["coy"], axis=1),
                       spec(gm["dqy"], 1), spec(gm["coy"], 1), h),
    }
    return ev


def channel_scores(ev: dict, axis: str, step: float, only=None) -> dict:
    ax = ev[axis]
    fns = {
        "comb_e1": lambda: comb_score(ax["pp1"], step)[0],
        "comb_e2": lambda: comb_score(ax["pp2"], step)[0],
        "ray_e1": lambda: rayleigh_score(ax["e1"], step)[0],
        "ray_e2": lambda: rayleigh_score(ax["e2"], step)[0],
        "tile_e1": lambda: tiles_ray_z(ax["tiles1"], step),
        "tile_e2": lambda: tiles_ray_z(ax["tiles2"], step),
        "spec_e1": lambda: spectral_z(*ax["spec1"], step),
        "spec_e2": lambda: spectral_z(*ax["spec2"], step),
        "vc": lambda: ev["vc_z_of"](step),
    }
    return {c: float(fn()) for c, fn in fns.items()
            if only is None or c in only}


def channel_matrix(ev: dict, axis: str, steps, only=None) -> np.ndarray:
    """(n_steps, n_channels) raw channel scores.

    `only`: restrict computation to these channels (others stay 0) - the
    fused curve weights most channels at zero, so skipping them cuts the
    evidence build several-fold."""
    rows = []
    for s in steps:
        sc = channel_scores(ev, axis, s, only=only)
        rows.append([sc.get(c, 0.0) for c in CHANNELS])
    return np.array(rows)


# ------------------------------------------------------------- extraction

# Fusion rule (from --analyze + fuse_search on the channel table):
# equal-weight sum of per-scan max-normalized {ray_e1, tile_e1, tile_e2,
# spec_e1}. This "core4" reaches 36/40 scan-argmax accuracy on knowns vs 32
# for the best single channel (tile_e1); oracle over all channels is 37.
# Adding comb, band, ray_e2, spec_e2, vc or reliability floors never helped
# (ray_e2 pulls half-steps on clean sprites, floors cost 1-2 scans).
WEIGHTS = {c: 0.0 for c in CHANNELS}
WEIGHTS.update({"ray_e1": 1.0, "tile_e1": 1.0, "tile_e2": 1.0,
                "spec_e1": 1.0})

ACTIVE_CHANNELS = [c for c in CHANNELS if WEIGHTS.get(c, 0.0) > 0.0]

def fused_curve(mat: np.ndarray) -> np.ndarray:
    """Weighted sum of per-scan max-normalized channels."""
    fused = np.zeros(mat.shape[0])
    for j, c in enumerate(CHANNELS):
        if WEIGHTS[c] == 0.0:
            continue
        col = np.clip(mat[:, j], 0.0, None)
        m = col.max()
        if m <= 1e-9:
            continue
        fused += WEIGHTS[c] * (col / m)
    return fused


