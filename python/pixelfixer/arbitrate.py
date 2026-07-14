"""Stage-2 decision policy: pure functions over proposals and evidence.

Everything here is a function of plain data plus three evidence hooks -
no image access, no builds - so every rule (smallest-qualified-peak,
detail-scale cap, prefer-fine, joint fallback, square snap) is testable
with synthetic evidence curves. The orchestration (threads, evidence
construction, counting) stays in core.detect.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np

from .autocorr import refine_step_acf

AGREE_TOL = 0.02
AGREE_BONUS = 0.25
VC_W = 0.20
SMALLEST_QUALIFIED = 0.78


class EvidenceHooks(NamedTuple):
    """The three evidence sources arbitration scores candidates against."""
    fused_at: Callable        # (axis, s) -> normalized fused-curve value
    vc_at: Callable           # (s) -> clipped square-packer z
    recon_at: Callable        # (axis, s) -> distillability score


def acf_detail_cap(ac) -> float:
    """Detail-scale bound: a cell is flat inside, so the finest feature
    scale (ACF central peak half-width x 8) caps the plausible step.
    60px cells cannot coexist with 3px detail."""
    tail = ac[32:96] if len(ac) > 40 else ac[len(ac) // 2:]
    base = float(np.median(tail)) if len(tail) else 0.0
    c0 = max(ac[0] - base, 1e-9)
    width = 64.0
    for lag in range(1, min(len(ac), 64)):
        if ac[lag] - base < 0.30 * c0:
            width = float(lag)
            break
    return 8.0 * width


def pick_axis(axis, steps_by_source, ac_cands, extent, hooks,
              detail_cap) -> float:
    """Score the candidate pool for one axis; smallest qualified step wins.

    steps_by_source: {method: proposed step}. ac_cands: autocorr's ranked
    (step, z) candidates. Among everything scoring >= SMALLEST_QUALIFIED
    of the best, the smallest step is the fundamental - multiples of the
    true step score nearly as well, divisors clearly lower."""
    pool = list(steps_by_source.values()) + [s for s, _z in ac_cands[:5]]

    cands = []
    seen = []
    for s in pool:
        if s <= 1.2 or s > extent / 3:
            continue
        if any(abs(np.log(s / s2)) < 0.01 for s2 in seen):
            continue
        seen.append(s)
        cands.append(s)
    if not cands:
        return steps_by_source.get("ac", 4.0)

    rn = {s: hooks.recon_at(axis, s) for s in cands}
    rmax = max(rn.values())
    # a lattice must actually exist for the distillability term to mean
    # anything; below this floor it is pure noise (warped-cell images)
    recon_ok = rmax > 0.005

    scored = []
    for s in cands:
        agree = sum(1 for v in steps_by_source.values()
                    if abs(np.log(max(v, 1e-9) / s)) < AGREE_TOL)
        sc = (hooks.fused_at(axis, s) + VC_W * hooks.vc_at(s)
              + AGREE_BONUS * max(0, agree - 1))
        if recon_ok:
            sc += 0.6 * (rn[s] / rmax)
        if s > detail_cap:
            sc *= 0.35   # step incompatible with the finest detail
        scored.append((s, sc))
    best = max(sc for _s, sc in scored)
    qualified = [s for s, sc in scored if sc >= SMALLEST_QUALIFIED * best]
    return min(qualified)


def arbitrate(steps_x, steps_y, ac_cands_x, ac_cands_y,
              ac_x, ac_y, w, h, hooks) -> tuple:
    """Full stage-2 policy; returns (step_x, step_y) ready for counting.

    Per-axis pick, then the cross-axis rules: prefer the finer step on
    wild disagreement (a too-fine grid subdivides losslessly, a too-coarse
    one destroys detail), a joint score fallback, ACF peak-train
    refinement, and the near-square snap to the harmonic mean."""
    from concurrent.futures import ThreadPoolExecutor

    cap_x = acf_detail_cap(ac_x)
    cap_y = acf_detail_cap(ac_y)
    with ThreadPoolExecutor(max_workers=2) as pool:
        fx = pool.submit(pick_axis, "x", steps_x, ac_cands_x, w, hooks, cap_x)
        fy = pool.submit(pick_axis, "y", steps_y, ac_cands_y, h, hooks, cap_y)
        sx = fx.result()
        sy = fy.result()

    # aspect guard: pseudo-pixel cells are never wildly non-square (worst
    # confirmed real case is 1.5:1)
    if abs(np.log(sx / sy)) > 0.45:
        s_fine, ax_fine = (sx, "x") if sx < sy else (sy, "y")
        if hooks.fused_at(ax_fine, s_fine) >= 0.35:
            sx = sy = s_fine
    if abs(np.log(sx / sy)) > 0.45:
        def _both(s):
            rx, ry = hooks.recon_at("x", s), hooks.recon_at("y", s)
            r_term = (0.5 * (rx + ry) / max(rx, ry, 1e-9)
                      if max(rx, ry) > 0.005 else 0.0)
            v = (r_term + hooks.fused_at("x", s) + hooks.fused_at("y", s)
                 + 2 * VC_W * hooks.vc_at(s))
            if s > min(cap_x, cap_y):
                v *= 0.35
            return v
        sx, sy = (sx, sx) if _both(sx) >= _both(sy) else (sy, sy)

    sx = refine_step_acf(ac_x, sx)
    sy = refine_step_acf(ac_y, sy)

    if abs(np.log(sx / sy)) < 0.08 and abs(sx - sy) > 1e-6:
        s = 2.0 * sx * sy / (sx + sy)
        sx = refine_step_acf(ac_x, s)
        sy = refine_step_acf(ac_y, s)
    return sx, sy
