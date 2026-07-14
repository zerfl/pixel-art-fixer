"""Synthetic fake-pixel-art with construction-known ground truth.

The graded benchmark is unavailable, so these images are the accuracy
oracle: a true low-res image is generated first, then upscaled onto a
known lattice (uniform, phased, or drifting), so cols/rows/step are known
exactly by construction.

Palette values are all ==16 (mod 32): every color owns its own 5-bit bin,
which makes the reconstructor's binned-mode pooling an exact inverse on
clean nearest-neighbor upscales (the round-trip test relies on this).
"""

from __future__ import annotations

import io

import numpy as np

PALETTE_LEVELS = np.arange(16, 256, 32, dtype=np.uint8)


def make_native(cols: int, rows: int, seed: int) -> np.ndarray:
    """True pixel art, RGBA uint8 (rows, cols, 4): seeded random color
    blocks, a sprite-like ellipse, and a 1px outline."""
    rng = np.random.default_rng(seed)
    img = np.zeros((rows, cols, 4), np.uint8)
    img[..., 3] = 255
    img[..., :3] = rng.choice(PALETTE_LEVELS, 3)

    for _ in range(max(6, cols * rows // 48)):
        bw = int(rng.integers(2, max(3, cols // 4)))
        bh = int(rng.integers(2, max(3, rows // 4)))
        x = int(rng.integers(0, cols - bw + 1))
        y = int(rng.integers(0, rows - bh + 1))
        img[y:y + bh, x:x + bw, :3] = rng.choice(PALETTE_LEVELS, 3)

    yy, xx = np.mgrid[0:rows, 0:cols]
    d = (((yy - rows / 2) / max(3, rows // 4)) ** 2
         + ((xx - cols / 2) / max(3, cols // 4)) ** 2)
    body = d <= 1.0
    img[body, :3] = rng.choice(PALETTE_LEVELS, 3)
    core = body.copy()
    core[1:-1, 1:-1] = (body[1:-1, 1:-1]
                        & body[:-2, 1:-1] & body[2:, 1:-1]
                        & body[1:-1, :-2] & body[1:-1, 2:])
    img[body & ~core, :3] = PALETTE_LEVELS[0]
    return img


def steps_uniform(n: int, s: float) -> np.ndarray:
    return np.full(n, float(s))


def steps_squeeze(n: int, s: float, frac: float = 0.3,
                  factor: float = 0.85) -> np.ndarray:
    """Modal step s over the leading cells, factor*s over the trailing
    frac. The count-defining mean step differs from the modal step, so
    counting from a single global step lands several cells wrong (the
    raven / slow-drift failure class)."""
    st = np.full(n, float(s))
    k = int(round(n * frac))
    if k:
        st[-k:] = s * factor
    return st


def _src_coords(bounds: np.ndarray, phase: float, extent: int,
                n: int) -> np.ndarray:
    """Continuous source coordinate (cell units) per output pixel center."""
    pos = np.arange(extent) + 0.5 - phase
    k = np.clip(np.searchsorted(bounds, pos, side="right") - 1, 0, n - 1)
    frac = (pos - bounds[k]) / (bounds[k + 1] - bounds[k])
    return np.clip(k + frac, 0.0, n - 1e-6)


def upscale(native: np.ndarray, steps_x, steps_y,
            method: str = "nearest",
            phase_x: float = 0.0, phase_y: float = 0.0) -> np.ndarray:
    """Upscale onto the lattice defined by per-cell steps (scalar or
    per-cell array) with optional sub-cell phase. The true cols/rows stay
    the native size by construction, whatever the steps do."""
    rows, cols = native.shape[:2]
    sx = steps_uniform(cols, steps_x) if np.isscalar(steps_x) \
        else np.asarray(steps_x, float)
    sy = steps_uniform(rows, steps_y) if np.isscalar(steps_y) \
        else np.asarray(steps_y, float)
    bx = np.concatenate([[0.0], np.cumsum(sx)])
    by = np.concatenate([[0.0], np.cumsum(sy)])
    w = int(round(bx[-1]))
    h = int(round(by[-1]))
    fx = _src_coords(bx, phase_x, w, cols)
    fy = _src_coords(by, phase_y, h, rows)

    if method == "nearest":
        return native[np.floor(fy).astype(int)[:, None],
                      np.floor(fx).astype(int)[None, :]]

    import cv2
    interp = {"bilinear": cv2.INTER_LINEAR,
              "bicubic": cv2.INTER_CUBIC}[method]
    mx = np.tile((fx - 0.5).astype(np.float32), (h, 1))
    my = np.tile((fy - 0.5).astype(np.float32)[:, None], (1, w))
    return cv2.remap(native, mx, my, interp, borderMode=cv2.BORDER_REPLICATE)


def degrade(rgba: np.ndarray, jpeg_q: int = 0, noise: float = 0.0,
            seed: int = 0) -> np.ndarray:
    out = rgba
    if jpeg_q:
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(out[..., :3]).save(buf, "JPEG", quality=jpeg_q)
        rgb = np.array(Image.open(buf).convert("RGB"))
        out = np.dstack([rgb, out[..., 3]])
    if noise:
        rng = np.random.default_rng(seed)
        f = (out[..., :3].astype(np.float32)
             + rng.normal(0.0, noise * 255.0, out.shape[:2] + (3,)))
        out = np.dstack([np.clip(f, 0, 255).astype(np.uint8), out[..., 3]])
    return out
