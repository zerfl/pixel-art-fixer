"""pixelfixer detector core: consensus-first ensemble of four detection methods.

autocorr (banded ACF, 17/26), runlengths (boundary combs, 17/26),
fusion (sum-fused channels, 17/26), selfsim (shift dissimilarity, 16/26)
fail on different images; oracle union 18 exact / 26 near.

Stage 1 - consensus: if >=3 of the 4 proposals agree on the output size
(within max(1 cell, 1%)) with a sane aspect, adopt the median counts.
2-of-4 is deliberately not enough: the methods share texture/content
locks, so a bare majority can be a correlated failure.

Stage 2 - arbitration (real disagreement): the decision policy lives in
arbitrate.py as pure functions over proposals and evidence hooks; this
module orchestrates (threads, evidence builds, counting) and hands it
the data.
"""
import numpy as np

from . import arbitrate as arb
from . import autocorr as A
from . import phasetrack as pt
from . import runlengths as m_rl
from . import fusion as m_fu
from . import selfsim as m_ss


def _size_close(a, b):
    tol_c = max(1, round(0.01 * b["cols"]))
    tol_r = max(1, round(0.01 * b["rows"]))
    return (abs(a["cols"] - b["cols"]) <= tol_c and
            abs(a["rows"] - b["rows"]) <= tol_r)


def detect(rgba, mode: str = "full", low_memory: bool = False):
    """mode "full": consensus + arbitration (best accuracy).
    mode "fast": cheap detectors only; on disagreement returns the
    autocorr answer flagged low-confidence (bounded latency, ~1-3s).
    low_memory: serialize the heavy stage-2 builds (~40% lower peak)."""
    h, w = rgba.shape[:2]

    # ---- run the three cheap detectors concurrently (numpy releases the
    # GIL on the large array ops, so threads buy real wall-clock)
    from concurrent.futures import ThreadPoolExecutor

    shared = {}

    def _run_ac():
        g = A.to_gray(rgba)
        gq = A.median_quant(g)
        maps_x = [(A.d2_along(g, 1), 1.0), (A.d1_along(gq, 1), 0.7)]
        maps_y = [(A.d2_along(g, 0), 1.0), (A.d1_along(gq, 0), 0.7)]
        est_x = A.axis_estimate(maps_x, 1, w)
        est_y = A.axis_estimate(maps_y, 0, h)
        shared.update(maps_x=maps_x, maps_y=maps_y,
                      est_x=est_x, est_y=est_y)
        return A.detect(rgba, pre={"maps_x": maps_x, "maps_y": maps_y,
                                   "est_x": est_x, "est_y": est_y})

    props = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_ac = pool.submit(_run_ac)
        f_rl = pool.submit(m_rl.detect, rgba)
        for name, fut in (("ac", f_ac), ("rl", f_rl)):
            try:
                props[name] = fut.result()
            except Exception:
                pass

        # calibrated early exit: runlengths' comb peak height S >= 0.3 was
        # always correct on the benchmark; when ac agrees on the size too,
        # selfsim adds nothing - skip it (biggest fast-path cost)
        if ("ac" in props and "rl" in props
                and _size_close(props["ac"], props["rl"])
                and min(props["rl"].get("score_x", 0.0),
                        props["rl"].get("score_y", 0.0)) >= 0.30):
            a, b = props["ac"], props["rl"]
            cols = int(round((a["cols"] + b["cols"]) / 2))
            rows = int(round((a["rows"] + b["rows"]) / 2))
            # ac and rl are phase-blind: under slow drift they agree on
            # the modal count while truth follows the mean. The tracker
            # declines (None) on non-drift images, keeping them
            # byte-identical.
            consensus = "fast:ac+rl(S)"
            if "maps_x" in shared:
                tx = pt.track_count(shared["maps_x"], 1, w, w / cols)
                ty = pt.track_count(shared["maps_y"], 0, h, h / rows)
                if tx is not None:
                    cols = int(round(tx))
                if ty is not None:
                    rows = int(round(ty))
                if tx is not None or ty is not None:
                    consensus = "fast:ac+rl(S)+track"
            return dict(step_x=float(w / cols), step_y=float(h / rows),
                        cols=cols, rows=rows,
                        consensus=consensus,
                        path="fast", voters=["ac", "rl"])

        try:
            props["ss"] = pool.submit(m_ss.detect, rgba).result()
        except Exception:
            pass
    if not props:
        raise RuntimeError("all sub-detectors failed")

    if mode == "fast":
        # bounded latency: no arbitration; prefer any 2-way agreement,
        # else autocorr, flagged low-confidence
        names = list(props)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = props[names[i]], props[names[j]]
                if _size_close(a, b):
                    return dict(step_x=a["step_x"], step_y=a["step_y"],
                                cols=a["cols"], rows=a["rows"],
                                consensus=f"fastmode:{names[i]}+{names[j]}",
                                path="fastmode_agree",
                                voters=[names[i], names[j]])
        a = props.get("ac") or props[names[0]]
        return dict(step_x=a["step_x"], step_y=a["step_y"],
                    cols=a["cols"], rows=a["rows"],
                    consensus="fastmode:lowconf",
                    path="fastmode_lowconf", voters=[])
    if "maps_x" not in shared:      # ac thread failed; rebuild serially
        g = A.to_gray(rgba)
        gq = A.median_quant(g)
        shared["maps_x"] = [(A.d2_along(g, 1), 1.0), (A.d1_along(gq, 1), 0.7)]
        shared["maps_y"] = [(A.d2_along(g, 0), 1.0), (A.d1_along(gq, 0), 0.7)]
        shared["est_x"] = A.axis_estimate(shared["maps_x"], 1, w)
        shared["est_y"] = A.axis_estimate(shared["maps_y"], 0, h)
    maps_x, maps_y = shared["maps_x"], shared["maps_y"]
    est_x, est_y = shared["est_x"], shared["est_y"]

    # fast path: when the three cheap detectors already agree on the size,
    # skip the expensive fusion/arbitration machinery entirely
    if len(props) >= 3:
        fast = list(props)
        agree = [n for n in fast if _size_close(props[n], props[fast[0]])]
        r0 = (props[fast[0]]["cols"] / max(props[fast[0]]["rows"], 1)) / (w / h)
        if len(agree) >= 3 and abs(np.log(r0)) < 0.35:
            cols = int(np.median([props[n]["cols"] for n in agree]))
            rows = int(np.median([props[n]["rows"] for n in agree]))
            return dict(step_x=float(w / cols), step_y=float(h / rows),
                        cols=cols, rows=rows,
                        consensus="fast:" + "+".join(agree),
                        path="fast", voters=list(agree))

    # slow evidence needed. The three heavy builds (fused evidence,
    # square-packer curve, distillability tables) are independent - build
    # them concurrently, then derive the fused-argmax fourth voter.
    from concurrent.futures import ThreadPoolExecutor as _TPE
    from .varcontrast import CellVarContrast
    from . import reconsearch as R

    def _build_ev():
        return m_fu.build_evidence(rgba, lean=True)

    def _build_vc():
        vc = CellVarContrast(rgba)
        vc_z, vc_cands_ = vc.z_channel()
        return vc, vc_z, vc_cands_

    def _build_recon():
        return R.build_evidence(rgba)

    if low_memory:
        ev = _build_ev()
        vc, vc_z, _vc_cands = _build_vc()
        recon = _build_recon()
    else:
        with _TPE(max_workers=3) as pool:
            f_ev = pool.submit(_build_ev)
            f_vc = pool.submit(_build_vc)
            f_re = pool.submit(_build_recon)
            ev = f_ev.result()
            vc, vc_z, _vc_cands = f_vc.result()
            recon = f_re.result()

    steps = m_fu.ladder()
    log_steps = np.log(steps)
    curves = {}
    for axis in ("x", "y"):
        mat = m_fu.channel_matrix(ev, axis, steps, only=m_fu.ACTIVE_CHANNELS)
        c = m_fu.fused_curve(mat)
        m = float(np.max(c))
        curves[axis] = c / m if m > 0 else c
    fu_prop = {
        "step_x": float(steps[int(np.argmax(curves["x"]))]),
        "step_y": float(steps[int(np.argmax(curves["y"]))]),
    }
    fu_prop["cols"] = max(1, round(w / fu_prop["step_x"]))
    fu_prop["rows"] = max(1, round(h / fu_prop["step_y"]))
    props["fu"] = fu_prop

    # ---- stage 1: consensus on output size
    names = list(props)
    groups = []
    for n1 in names:
        grp = [n2 for n2 in names if _size_close(props[n2], props[n1])]
        groups.append((len(grp), n1, grp))
    groups.sort(key=lambda t: -t[0])
    # correlated failures make 2-of-4 unsafe (methods share texture/content
    # locks); only a supermajority short-circuits arbitration, and it must
    # respect the image's aspect (cols/rows ~ w/h for near-square cells)
    def _aspect_ok(n1):
        r = (props[n1]["cols"] / max(props[n1]["rows"], 1)) / (w / h)
        return abs(np.log(r)) < 0.35
    groups = [g for g in groups if _aspect_ok(g[1])]
    if groups and groups[0][0] >= 3:
        grp = groups[0][2]
        cols = int(np.median([props[n]["cols"] for n in grp]))
        rows = int(np.median([props[n]["rows"] for n in grp]))
        return dict(step_x=float(w / cols), step_y=float(h / rows),
                    cols=cols, rows=rows,
                    consensus="+".join(grp),
                    path="supermajority", voters=list(grp))

    # ---- stage 2: arbitration (pure decision policy in arbitrate.py)
    _sx_ac, cand_x, ac_x = est_x
    _sy_ac, cand_y, ac_y = est_y

    def fused_at(axis, s):
        if s < steps[0] or s > steps[-1]:
            return 0.0
        return float(np.interp(np.log(s), log_steps, curves[axis]))

    def vc_at(s):
        return max(0.0, min(vc_z(s) / 10.0, 1.0))

    hooks = arb.EvidenceHooks(fused_at=fused_at, vc_at=vc_at,
                              recon_at=recon.eval)
    sx, sy = arb.arbitrate(
        {n: float(p["step_x"]) for n, p in props.items()},
        {n: float(p["step_y"]) for n, p in props.items()},
        cand_x, cand_y, ac_x, ac_y, w, h, hooks)

    n_cols = A.local_count(maps_x, 1, w, sx)
    n_rows = A.local_count(maps_y, 0, h, sy)
    # local_count integrates windowed steps but is gated to >=96 cells;
    # the tracker carries phase and needs no size gate.
    tx = pt.track_count(maps_x, 1, w, sx)
    ty = pt.track_count(maps_y, 0, h, sy)
    if tx is not None:
        n_cols = tx
    if ty is not None:
        n_rows = ty

    return dict(step_x=float(w / n_cols), step_y=float(h / n_rows),
                cols=int(round(n_cols)), rows=int(round(n_rows)),
                consensus="arbitrated",
                path="arbitrated", voters=[])
