# ADR-0001: The graded benchmark is unavailable; verification is rebuilt in-repo

Status: accepted (2026-07-14)

## Context

Every tuning constant and accuracy claim in this repository (the "17/26
exact" family of numbers, the calibrated `S >= 0.3` early-exit gate, the
`0.78` smallest-qualified ratio, the channel-fusion weights) was settled
empirically against a set of ~26 user-graded ground-truth images. That
benchmark - the images and the grades - is permanently unavailable. It
cannot be shipped, re-run, or extended.

## Decision

1. **All tuning constants are frozen.** Without the graded data there is
   no way to tell an improvement from a regression on the distribution
   they were fitted to. Changes to detection behavior must be either
   provable defect fixes or upgrades gated by a measurable criterion.
2. **Accuracy claims are historical.** Numbers quoted in
   `docs/HOW_IT_WORKS.md` and the READMEs describe the state at the time
   of grading and are not reproducible from this repository.
3. **The substitute verification stack** (all in-repo):
   - **Construction-truth synthetics** (`python/tests/`,
     `testdata/synth/`): true low-res pixel art upscaled onto known
     uniform, phased, and drifting lattices - cols/rows/step exact by
     construction. Strict xfail markers pin the known failure classes.
   - **Golden snapshots** (`python/tests/goldens/`): detection fields and
     raw reconstruction-array hashes for `examples/*.png`. Goldens pin
     behavior, not accuracy; any diff is a deliberate, reviewed decision,
     regenerated via `tools/gen_goldens.py`.
   - **Parity runner** (`tools/parity.py`): Python and Rust detection
     compared field-by-field over all fixtures and examples.
     `testdata/parity_known.json` records accepted divergences with
     reasons - currently one, frog.png's arbitrated path, where
     distillability quantization uses cv2 k-means in Python and the
     deterministic xorshift port in Rust.

## Consequences

- Retuning requires building a new graded corpus first; do not adjust
  constants against the synthetic suite alone (it is a regression net,
  not a fitting target).
- cv2's k-means reads a process-global RNG. Tests seed
  `cv2.setRNGSeed(12345)` and goldens run `low_memory=True` (serialized
  evidence builds) for determinism; `low_memory=False` results can vary
  at the margin on arbitrated images.
- **Gated DP counting was evaluated under this policy and rejected**
  (see `lattice.count_cells`): the uniform-target elastic chain cannot
  reach boundaries that accumulated drift pushes beyond ~0.45*step, so
  at the true count it scores worse than at the modal count. The
  slow-drift counting limitation in HOW_IT_WORKS #9 stands; the
  principled fix is a local-phase boundary tracker, which is future
  work and must be validated on the synthetic drift cases.
- The DP **cut placement** upgrade did ship (variance-gated, commit
  history has per-image deltas): adopted only where it measurably
  reduces within-cell variance, which the goldens then re-pinned.

Future architecture reviews should not re-suggest "ship the graded
benchmark" - the data does not exist to ship.
