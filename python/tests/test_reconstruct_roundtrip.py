from __future__ import annotations

import numpy as np

import synth
from pixelfixer.reconstruct import reconstruct


def test_nn_integer_roundtrip():
    """A clean x4 nearest-neighbor upscale must reconstruct exactly.

    Holds because every palette color owns its own 5-bit bin (synth
    palette is ==16 mod 32) and banded refinement cannot beat the zero
    within-cell variance of the true cuts."""
    native = synth.make_native(64, 64, seed=1)
    up = synth.upscale(native, 4.0, 4.0)
    out = reconstruct(up, 4.0, 4.0, 64, 64, color="mode",
                      palette_snap=False)
    assert out.shape == native.shape
    assert np.array_equal(out, native)


def test_overlay_draws_plan_cuts():
    """The CLI overlay renders the cuts reconstruction actually uses."""
    from pixelfixer.cli import _overlay
    native = synth.make_native(48, 48, seed=3)
    up = synth.upscale(native, 5.0, 5.0)
    r = {"step_x": 5.0, "step_y": 5.0, "cols": 48, "rows": 48}
    out = _overlay(up, r)
    assert out.shape == up.shape[:2] + (3,)
    magenta = np.array([255, 40, 220], np.float32)
    d = np.abs(out.astype(np.float32) - magenta).sum(-1)
    # at least one painted line per interior cut on each axis
    assert (d < 300).sum() >= 47 * up.shape[0]


def test_nn_fractional_roundtrip():
    """Fractional NN upscale: colors must round-trip exactly too — cuts
    land on real boundaries, cells are pure."""
    native = synth.make_native(72, 72, seed=2)
    up = synth.upscale(native, 3.7, 3.7)
    out = reconstruct(up, 3.7, 3.7, 72, 72, color="mode",
                      palette_snap=False)
    assert out.shape == native.shape
    assert np.array_equal(out, native)
