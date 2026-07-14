"""Grid detection by reconstruction search ("distillability").

The native resolution is the smallest grid whose box-downscale -> nearest-
upscale reconstruction still explains the image.  Key identity: the L2 error
of that round trip equals the total *within-cell variance* under the
(step, phase) grid, computable from cumulative sums of I and I^2 without
ever resizing:

    E(s, p) = sum(I^2) - sum_cells (sum_cell I)^2 / n_cell

Search runs per axis (cells = 1 row x band along the axis), so E_x measures
only horizontal information destruction.  The image is k-means quantized
first so AA/mush ramps snap to flat colors (otherwise their residual
variance swamps the curve).

Signals:
  * phase contrast  c(s) = (E(s, anti-phase) - E(s, best-phase)) / (sum):
    ~0 below the true step (any phase subdivides cells), peaked where the
    grid locks on.  Contrast also peaks at DIVISORS of the true step;
  * reconstruction error E(s): flat-ish below the true step, jumps above.

Final answer: error-gated harmonic promotion over refined candidates -
the largest step whose aligned reconstruction error stays near the small-
step floor and whose contrast remains significant.

Alignment matters: a 1% step error de-phases the grid across a wide image
and erases both signals.  Hence (a) tiles (row-blocks x column-segments)
each pick their own phase (absorbs sprite-sheet phase shifts + slow drift),
and (b) coarse peaks are refined on a dense local (s, phase) grid.
"""
import numpy as np
import cv2

S_MIN = 1.6
S_MAX = 24.0
S_RATIO = 1.025          # coarse geometric s grid spacing
MAX_ROWS = 360           # row subsampling cap
N_ROWBLOCKS = 5          # per-tile phase freedom (rows)
N_COLSEGS = 8            # max column segments (peak-locating tier only)
KMEANS_K = 14
C_FLOOR = 0.012          # contrast below this = "no grid signal"


# --------------------------------------------------------------- preprocess

def _quantize(rgb, k=KMEANS_K, sample=48000, seed=0):
    """k-means quantize premultiplied RGB; return centroid-color image."""
    h, w, _ = rgb.shape
    flat = rgb.reshape(-1, 3)
    n = flat.shape[0]
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(12345 + seed)   # cv2.kmeans uses OpenCV's global RNG;
    # without this, results depend on how many images ran earlier
    idx = rng.choice(n, min(sample, n), replace=False)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.25)
    k = min(k, max(2, len(np.unique(np.round(flat[idx][::7] / 8), axis=0))))
    _, _, centers = cv2.kmeans(flat[idx].astype(np.float32), k, None, crit, 3,
                               cv2.KMEANS_PP_CENTERS)
    out = np.empty((n,), np.int32)
    c2 = (centers ** 2).sum(1)
    for i in range(0, n, 262144):
        blk = flat[i:i + 262144]
        out[i:i + 262144] = np.argmax(2.0 * (blk @ centers.T) - c2[None, :], 1)
    return centers[out].reshape(h, w, 3)


def _pca_channels(img3, alpha, n_comp=2):
    """Project HxWx3 onto its top PCA axes; append alpha if it varies."""
    h, w, _ = img3.shape
    flat = img3.reshape(-1, 3)
    mu = flat.mean(0)
    x = flat - mu
    cov = (x.T @ x) / max(x.shape[0], 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1][:n_comp]
    comps = (x @ evecs[:, order]).reshape(h, w, -1).astype(np.float32)
    if alpha is not None and alpha.std() > 2.0:
        a = (alpha - alpha.mean())[..., None].astype(np.float32)
        comps = np.concatenate([comps, a], 2)
    return comps


def _prep(rgba):
    a = rgba[..., 3].astype(np.float32)
    rgb = rgba[..., :3].astype(np.float32) * (a[..., None] / 255.0)
    q = _quantize(rgb)
    return _pca_channels(q, a)


# ------------------------------------------------- per-axis energy machinery

class AxisData:
    """Cumsum tables for one axis of a channel stack (rows subsampled).

    axis=0: analyze along the width (x); axis=1: transpose first (y).
    """

    def __init__(self, ch, axis):
        img = ch if axis == 0 else ch.transpose(1, 0, 2)
        H, W, C = img.shape
        if H > MAX_ROWS:
            rows = np.linspace(0, H - 1, MAX_ROWS).astype(int)
            img = img[rows]
            H = MAX_ROWS
        self.H, self.W, self.C = H, W, C
        # channels are zero-mean (PCA), so float32 cumsums stay accurate
        self.S = np.zeros((H, W + 1, C), np.float32)
        np.cumsum(img, 1, out=self.S[:, 1:])
        self.Q = np.zeros((H, W + 1, C), np.float32)
        np.cumsum(img * img, 1, out=self.Q[:, 1:])
        # row blocks: phase freedom PERPENDICULAR to the analysis axis
        # (handles sprite rows at different offsets) is always safe.
        # Phase freedom ALONG the axis (column segments) absorbs step error
        # and biases the error minimum, so it is used only to LOCATE peaks
        # on wide images (where genuine drift prevents a global lock) and
        # is followed by phase-drift regression to de-bias the step.
        self.nbr = max(1, min(N_ROWBLOCKS, H // 48))
        self.r_edges = np.linspace(0, H, self.nbr + 1).astype(int)
        self.max_nbc = max(1, min(N_COLSEGS, W // 96))
        self.seg = {}
        for nbc in range(1, self.max_nbc + 1):
            c_edges = np.linspace(0, W, nbc + 1).astype(int)
            qcol = np.diff(self.Q[:, c_edges, :].astype(np.float64),
                           axis=1).sum(2)
            q_t = np.add.reduceat(qcol, self.r_edges[:-1], axis=0)
            self.seg[nbc] = (c_edges, q_t)
        # normalizer: total variance about per-rowblock means
        c_edges, q_t = self.seg[1]
        scol = np.diff(self.S[:, c_edges, :].astype(np.float64), axis=1)
        en1 = ((scol ** 2).sum(2) / float(W))
        t_t = q_t - np.add.reduceat(en1, self.r_edges[:-1], axis=0)
        self.t_sum = float(np.maximum(t_t, 1e-9).sum())

    def energy_tiles_multi(self, s, phases, nbc):
        """Per-tile cell energies for several phases: (P, nbr, nbc).

        Cell boundaries are FRACTIONAL: band sums come from linearly
        interpolated cumsums (an exact fractional box-downscale under a
        piecewise-constant image model).  Integer-rounded boundaries would
        systematically mismatch the unknown rasterization of the original
        upscale and shift the error minimum away from the true step.
        """
        W = self.W
        c_edges = self.seg[nbc][0]
        J = int(np.ceil(W / s)) + 2
        k = np.arange(-1, J)
        B = np.asarray(phases, np.float64)[:, None] + s * k[None, :]
        B = np.clip(B, 0.0, float(W))                      # P x (J+1)
        P = B.shape[0]
        wds = np.diff(B, axis=1).astype(np.float32)        # P x J
        wds_safe = np.maximum(wds, 1e-3)
        i0 = np.clip(np.floor(B), 0, W - 1).astype(np.int64)
        f = (B - i0).astype(np.float32).reshape(-1)
        g0 = self.S[:, i0.reshape(-1), :]                  # H x P(J+1) x C
        g1 = self.S[:, i0.reshape(-1) + 1, :]
        g = g0 + (g1 - g0) * f[None, :, None]
        g = g.reshape(self.H, P, J + 1, self.C)
        bs = np.diff(g, axis=2)                            # H x P x J x C
        en = (bs * bs).sum(3) / wds_safe[None]             # H x P x J
        if nbc == 1:
            en_row = en.sum(2)                             # H x P
            out = np.add.reduceat(en_row.astype(np.float64),
                                  self.r_edges[:-1], axis=0).T
            return out[:, :, None]                         # P x nbr x 1
        out = np.empty((P, self.nbr, nbc))
        for i in range(P):
            centers = 0.5 * (B[i, 1:] + B[i, :-1])
            splits = np.searchsorted(centers, c_edges[1:-1])
            idx = np.concatenate([[0], splits])
            en_seg = np.add.reduceat(en[:, i, :], idx, axis=1)
            out[i] = np.add.reduceat(en_seg.astype(np.float64),
                                     self.r_edges[:-1], axis=0)
        return out

    def _n_phase(self, s, dense=False):
        """Phase samples ~0.5px apart (0.25px when dense), even count."""
        n = int(np.clip((4.0 if dense else 2.0) * s, 8, 40))
        return n & ~1

    def eval_s(self, s, dense=False, nbc=1):
        """(e_best, e_anti) at step s; per-(rowblock x segment) best phase.

        e_anti evaluates each tile at the anti-phase (best + s/2), the
        maximally-wrong phase.  Both normalized by total variance.
        """
        n = self._n_phase(s, dense)
        phases = np.arange(n) * (s / n)
        q_t = self.seg[nbc][1]
        ens = self.energy_tiles_multi(s, phases, nbc)      # n x nbr x nbc
        ib = ens.argmax(0)
        best = np.take_along_axis(ens, ib[None], 0)[0]
        ref = np.take_along_axis(ens, ((ib + n // 2) % n)[None], 0)[0]
        err_b = np.maximum(q_t - best, 0.0)
        err_r = np.maximum(q_t - ref, 0.0)
        return err_b.sum() / self.t_sum, err_r.sum() / self.t_sum

# ------------------------------------------------------------ search logic

def _s_grid(w):
    smax = min(S_MAX, w / 8.0)
    n = int(np.ceil(np.log(smax / S_MIN) / np.log(S_RATIO)))
    return S_MIN * (S_RATIO ** np.arange(n + 1))


def _coarse_curves(ad, s_list):
    eb = np.empty(len(s_list))
    er = np.empty(len(s_list))
    for i, s in enumerate(s_list):
        eb[i], er[i] = ad.eval_s(s)
    return eb, er


def _trend_fn(s_list, eb):
    """Running median of coarse error vs s = misaligned-baseline error."""
    ls = np.log(s_list)
    trend = np.empty_like(eb)
    for i in range(len(s_list)):
        m = np.abs(ls - ls[i]) <= 0.14
        trend[i] = np.median(eb[m])
    trend = np.maximum(trend, 1e-6)

    def fn(s):
        return float(np.interp(np.log(s), ls, trend))
    return fn


def _score(eb, er, trend_e):
    """Distillability score: anti-phase penalty x alignment advantage.

    (er - eb) is how much reconstruction degrades when the grid phase is
    maximally wrong (zero below the true step, large at it).  The trend
    factor measures how far the aligned error drops below the misaligned
    baseline; multiples of the true step have eb ~ trend and die here.
    """
    return max(er - eb, 0.0) * max(1.0 - eb / trend_e, 0.0)


class Evidence:
    """Distillability evidence for both axes, ready to score candidates.

    Owns the quantize/prep, the per-axis energy tables, and the coarse
    trend baselines; eval(axis, s) is everything arbitration needs."""

    def __init__(self, rgba):
        h, w = rgba.shape[:2]
        ch = _prep(rgba)
        self._axes = {}
        for axis, extent in (("x", w), ("y", h)):
            ad = AxisData(ch, 0 if axis == "x" else 1)
            s_list = _s_grid(extent)[::3]
            eb, _er = _coarse_curves(ad, s_list)
            self._axes[axis] = (ad, _trend_fn(s_list, eb), extent)

    def eval(self, axis, s):
        """Distillability of step s on an axis; 0.0 out of range."""
        ad, trend, extent = self._axes[axis]
        if s < 2.0 or s > extent / 8.0:
            return 0.0
        eb, er = ad.eval_s(s)
        return _score(eb, er, trend(s))


def build_evidence(rgba) -> "Evidence":
    return Evidence(rgba)


# ---------------------------------------------------------------- detect

