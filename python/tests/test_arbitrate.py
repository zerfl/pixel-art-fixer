from __future__ import annotations

import numpy as np
import pytest

from pixelfixer import arbitrate as arb


def hooks(fused=None, vc=None, recon=None):
    return arb.EvidenceHooks(
        fused_at=fused or (lambda axis, s: 0.0),
        vc_at=vc or (lambda s: 0.0),
        recon_at=recon or (lambda axis, s: 0.0),
    )


def cosine_acf(period, n=256):
    """ACF with clean peaks at multiples of the period, so
    refine_step_acf is a fixed point near the true step."""
    i = np.arange(n)
    return (1.0 + np.cos(2 * np.pi * i / period)) * np.exp(-i / n)


def test_smallest_qualified_beats_octave():
    """A 2x step scoring slightly better still loses: among near-best
    candidates the smallest step is the fundamental."""
    h = hooks(fused=lambda axis, s: {10.0: 0.9, 20.0: 1.0}.get(s, 0.0))
    s = arb.pick_axis("x", {"a": 10.0, "b": 20.0}, [], 400, h,
                      detail_cap=100.0)
    assert s == 10.0


def test_detail_cap_penalizes_content_scale():
    """A strong content-scale period above the detail cap is knocked out
    of the qualified set by the 0.35 penalty."""
    h = hooks(fused=lambda axis, s: {30.0: 1.0, 5.0: 0.5}.get(s, 0.0))
    s = arb.pick_axis("x", {"a": 30.0, "b": 5.0}, [], 400, h,
                      detail_cap=10.0)
    assert s == 5.0


def test_agreement_bonus_rewards_consensus():
    """Two sources on one step outvote a slightly stronger loner."""
    h = hooks(fused=lambda axis, s: {8.0: 0.75, 12.0: 1.0}.get(s, 0.0))
    s = arb.pick_axis("x", {"a": 8.0, "b": 8.0, "c": 12.0}, [], 400, h,
                      detail_cap=100.0)
    # 8.0 scores 0.75 + 0.25 (two agreeing sources) = 1.0; qualified with
    # 12.0, smaller wins
    assert s == 8.0


def test_prefer_fine_on_wild_disagreement():
    """Axes 5 vs 12 disagree wildly; the finer step with real fused
    support is adopted on both axes."""
    ac5 = cosine_acf(5.0)
    ac12 = cosine_acf(12.0)
    h = hooks(fused=lambda axis, s: 1.0 if abs(s - 5.0) < 0.5 else
              (1.0 if (axis == "y" and abs(s - 12.0) < 0.5) else 0.0))
    sx, sy = arb.arbitrate({"a": 5.0}, {"a": 12.0}, [], [],
                           ac5, ac12, 400, 400, h)
    # refinement is per-axis after unification, so near-equal, not equal
    assert abs(sx - 5.0) < 0.2 and abs(sy - 5.0) < 0.2


def test_joint_fallback_when_fine_lacks_support():
    """Fine step has no fused support; the joint score adopts the step
    both axes' distillability actually supports."""
    ac5 = cosine_acf(5.0)
    ac12 = cosine_acf(12.0)
    h = hooks(
        fused=lambda axis, s: 0.6 if (axis == "y" and abs(s - 12.0) < 0.5)
        else 0.0,
        recon=lambda axis, s: 0.5 if abs(s - 12.0) < 0.5 else 0.0,
    )
    sx, sy = arb.arbitrate({"a": 5.0}, {"a": 12.0}, [], [],
                           ac5, ac12, 400, 400, h)
    assert abs(sx - 12.0) < 0.3 and abs(sy - 12.0) < 0.3


def test_square_snap_unifies_near_equal_axes():
    """Steps within 8% snap to the harmonic mean and re-refine equal."""
    ac10 = cosine_acf(10.0)
    h = hooks(fused=lambda axis, s: 1.0)
    sx, sy = arb.arbitrate({"a": 9.8}, {"a": 10.2}, [], [],
                           ac10, ac10, 400, 400, h)
    assert sx == sy
    assert abs(sx - 10.0) < 0.2


def test_acf_detail_cap_from_peak_width():
    ac = np.zeros(128)
    ac[0] = 1.0
    ac[1] = 0.8
    ac[2] = 0.5
    ac[3] = 0.1   # first lag below 0.30 * c0
    assert arb.acf_detail_cap(ac) == pytest.approx(8.0 * 3.0)
