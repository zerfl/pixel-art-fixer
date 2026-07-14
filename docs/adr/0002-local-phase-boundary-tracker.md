# ADR-0002: Slow-drift counting via a local-phase boundary tracker

Status: accepted (2026-07-14)

## Context

The last documented counting failure class (HOW_IT_WORKS #9): under slow
lattice drift, every phase-blind estimator (banded ACF, run-length combs)
locks to the *modal* cell spacing, while the count depends on the *mean*.
The synthetic reproductions `drift_nn` (returned 92, true 96) and
`drift_bicub` (84, true 88) were strict xfails. ADR-0001 records that a
fixed-count elastic chain against a uniform lattice (`lattice.count_cells`)
was evaluated and rejected — accumulated drift pushes true boundaries
beyond its ±0.45·step reach, so the true count scores worse than the modal
one — and named a local-phase boundary tracker as the principled fix.

Two wiring facts shaped the solution: the `fast:ac+rl(S)` early exit
returns modal counts before any counting stage and fires for both drift
repros in both modes, and `autocorr.local_count` is gated to axes of ≥96
uniform cells, below which both repros sit.

## Decision

`phasetrack.py` / `phasetrack.rs` (ported in lockstep) carry phase
locally instead of assuming a global lattice:

1. **Local step field**: sliding windows (12 cells wide, hop 6) each
   re-estimate their step from their own banded ACF via a comb re-scan
   around the seed step, linearly interpolated between window centers.
2. **Drift gate**: the field's thirds-mean contrast relative to the seed
   step must reach `TRACK_MIN_TREND` (0.09). Drift is systematic while
   per-window refinement jitter on clean lattices is zero-mean, so the
   gate separates them cleanly (measured at the real call sites: all
   non-drift axes ≤ 0.068, all drift axes ≥ 0.112).
3. **Viterbi DP over integer cut positions**, virtual boundaries pinned
   at the image edges: transitions target the local step at the
   transition midpoint (or twice it, minus a miss penalty), scored by a
   smoothed boundary-strength profile minus a quadratic spacing penalty.
   Phase error cannot accumulate because the prior follows the local
   step. Count = boundaries crossed on the best edge-to-edge path.
4. **Adoption hysteresis**: the tracked count must differ from the
   uniform count by ≥ 2 cells; near-agreement adoption could only
   jitter the derived float steps (observed on frog.png's y axis,
   trend 0.068, where adoption moved step_y by 0.006 with no count
   change — caught by the golden and gated out).

Wired at both counting surfaces: inside the `fast:ac+rl(S)` early exit
(consensus becomes `fast:ac+rl(S)+track` when a tracked count is
adopted; the string appears only on drifted images) and after
`local_count` on the arbitrated path (consensus unchanged). All
`TRACK_*` constants are new code, outside the ADR-0001 freeze; no
frozen constant moved.

## Validation (per ADR-0001's measurable-criterion policy)

- `drift_nn`: 92×72 → **96×72** (true 96), both modes — strict xfail
  flipped to XPASS, marker removed.
- `drift_bicub`: 84×64 → **88×64** (true 88), both modes — same.
- `drift_bicub_big` (full): content-sensitive 113–116 → deterministic
  **113**×64 (true 112, tol 2).
- `drift_nn_big` (full): **129**×72 (true 128, tol 1); the fast-mode
  marginal (`fastmode:rl+ss` adopts modal counts before the exit the
  tracker guards) remains a non-strict xfail.
- Everything else bit-identical: all other synthetics, all four example
  goldens (zero regeneration), `tools/parity.py` clean with
  frog.png/full still the only KNOWN divergence.
- Unit tests (`test_phasetrack.py`) pin exact counting on
  construction-known drift lattices, gate declines on uniform ones, and
  trend monotonicity in the squeeze factor.
- Cost: the step field adds ~0.1 s/axis to the Python fast path
  (lighthouse 0.92 s total, budget 1–3 s); the DP runs only when the
  trend gate fires.

## Consequences

- The slow-drift limitation in HOW_IT_WORKS #9 is fixed for the
  synthetic reproductions; the raven-class real images that defined the
  failure cannot be re-verified (the graded benchmark is gone, ADR-0001).
- `TRACK_*` constants were validated against the synthetic suite and the
  goldens, not fitted to a graded corpus; treat them like the frozen
  constants in practice — retuning wants the future graded corpus, not
  the regression net.
- A future estimator that changes counts on drifted axes must keep the
  tracker's gate semantics or re-justify the `+track` consensus string —
  parity compares it verbatim.
