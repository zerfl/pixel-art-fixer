"""Unit tests for the local-phase boundary tracker.

Construction-known drift lattices (synth.steps_squeeze) are the oracle:
the tracker must count them exactly (NN) or within 1 (bicubic), while
the drift gate must decline uniform lattices so gated callers stay
byte-identical on non-drift images.
"""
import numpy as np

import synth
from pixelfixer import autocorr as A
from pixelfixer import phasetrack as P


def _maps(rgba, axis):
    g = A.to_gray(rgba)
    gq = A.median_quant(g)
    return [(A.d2_along(g, axis), 1.0), (A.d1_along(gq, axis), 0.7)]


def _build(cols, rows, seed, steps_x, steps_y, method="nearest"):
    native = synth.make_native(cols, rows, seed)
    return synth.upscale(native, steps_x, steps_y, method=method)


def test_uniform_gate_declines_and_walker_counts_exactly():
    up = _build(96, 72, 12, 5.13, 5.13)
    maps = _maps(up, 1)
    w = up.shape[1]
    assert P.track_count(maps, 1, w, 5.13) is None

    # ungated, the walker itself still counts the uniform lattice exactly
    centers, steps = P._step_field(maps, 1, w, 5.13)
    e = P._emission(maps, 1)
    assert P._viterbi(e, centers, steps, w) == 96


def test_drift_nn_counts_exactly():
    # mirrors conftest drift_nn: true 96, modal step 5.13
    up = _build(96, 72, 12,
                synth.steps_squeeze(96, 5.13, frac=0.30, factor=0.85), 5.13)
    maps = _maps(up, 1)
    w = up.shape[1]
    t = P.track_count(maps, 1, w, 5.13)
    assert t is not None and int(round(t)) == 96
    # the early exit seeds s0 from the modal count (w / 92 today)
    t = P.track_count(maps, 1, w, w / 92)
    assert t is not None and int(round(t)) == 96


def test_drift_bicub_counts_within_one():
    # mirrors conftest drift_bicub: true 88, modal step 6.7
    up = _build(88, 64, 13,
                synth.steps_squeeze(88, 6.7, frac=0.35, factor=0.86), 6.7,
                method="bicubic")
    maps = _maps(up, 1)
    w = up.shape[1]
    t = P.track_count(maps, 1, w, 6.7)
    assert t is not None and abs(t - 88) <= 1


def test_short_axis_declines():
    up = _build(16, 16, 3, 5.0, 5.0)
    maps = _maps(up, 1)
    assert P.track_count(maps, 1, up.shape[1], 5.0) is None


def test_trend_monotonic_in_squeeze():
    trends = []
    for factor in (1.0, 0.92, 0.85):
        up = _build(96, 72, 12,
                    synth.steps_squeeze(96, 5.13, frac=0.30, factor=factor),
                    5.13)
        centers, steps = P._step_field(_maps(up, 1), 1, up.shape[1], 5.13)
        trends.append(P._trend(steps, 5.13))
    assert trends[0] < trends[1] < trends[2]
    assert trends[0] < P.TRACK_MIN_TREND <= trends[2]
