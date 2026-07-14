"""sRGB -> Oklab, closed form (self-contained for the server build)."""

import numpy as np


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """rgb float in [0,1], shape (..., 3) -> Oklab (..., 3)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    def lin(u):
        return np.where(u <= 0.04045, u / 12.92, ((u + 0.055) / 1.055) ** 2.4)

    r, g, b = lin(r), lin(g), lin(b)
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l, m, s = np.cbrt(l), np.cbrt(m), np.cbrt(s)
    return np.stack([
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ], axis=-1)
