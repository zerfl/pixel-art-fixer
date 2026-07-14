from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import synth


@pytest.fixture(autouse=True)
def _seed_cv2_rng():
    # cv2.kmeans reads a process-global RNG; unseeded, arbitrated results
    # would depend on test order (see ADR-0001)
    import cv2
    cv2.setRNGSeed(12345)


class Case:
    def __init__(self, name, cols, rows, seed, steps_x, steps_y,
                 method="nearest", phase_x=0.0, phase_y=0.0,
                 jpeg_q=0, noise=0.0, tol=0, xfail="", xfail_fast="",
                 strict=True):
        self.name = name
        self.cols = cols
        self.rows = rows
        self.seed = seed
        self.steps_x = steps_x
        self.steps_y = steps_y
        self.method = method
        self.phase_x = phase_x
        self.phase_y = phase_y
        self.jpeg_q = jpeg_q
        self.noise = noise
        self.tol = tol          # allowed |count error| per axis
        self.xfail = xfail      # reason if current code can't solve it at all
        self.xfail_fast = xfail_fast    # reason if only fast mode fails
        self.strict = strict    # False: content-sensitive marginal, may pass

    def xfail_reason(self, mode):
        return self.xfail or (self.xfail_fast if mode == "fast" else "")

    def build(self):
        native = synth.make_native(self.cols, self.rows, self.seed)
        up = synth.upscale(native, self.steps_x, self.steps_y,
                           method=self.method,
                           phase_x=self.phase_x, phase_y=self.phase_y)
        return native, synth.degrade(up, jpeg_q=self.jpeg_q,
                                     noise=self.noise, seed=self.seed)


CASES = [
    Case("nn_int", 64, 64, 1, 4.0, 4.0, tol=0),
    Case("nn_frac", 72, 72, 2, 3.7, 3.7, tol=0),
    Case("nn_frac_phase", 56, 64, 3, 6.38, 6.38,
         phase_x=2.3, phase_y=1.1, tol=0),
    Case("nn_rect_cells", 64, 48, 4, 4.0, 6.0, tol=0),
    Case("nn_weird_aspect", 56, 48, 5, 6.38, 8.0, tol=1),
    Case("bilin", 56, 56, 6, 6.38, 6.38, method="bilinear", tol=1),
    Case("bilin_phase", 72, 72, 7, 5.0, 5.0, method="bilinear",
         phase_x=1.7, phase_y=0.6, tol=1),
    Case("bicub", 48, 48, 8, 10.44, 10.44, method="bicubic", tol=1),
    Case("nn_jpeg", 72, 72, 9, 3.7, 3.7, jpeg_q=75, tol=1),
    Case("bilin_jpeg_noise", 56, 56, 10, 6.38, 6.38, method="bilinear",
         jpeg_q=70, noise=0.02, tol=2),
    Case("small_step", 100, 100, 11, 2.6, 2.6, tol=1,
         xfail_fast="sub-3px cells sit at the fast-path resolution floor "
                    "(HOW_IT_WORKS #9)"),
    Case("drift_nn", 96, 72, 12,
         synth.steps_squeeze(96, 5.13, frac=0.30, factor=0.85), 5.13,
         tol=2,
         xfail="slow-drift counting below local_count's >=96-cell gate "
               "(HOW_IT_WORKS #9); gated DP counting target"),
    Case("drift_bicub", 88, 64, 13,
         synth.steps_squeeze(88, 6.7, frac=0.35, factor=0.86), 6.7,
         method="bicubic", tol=2,
         xfail="slow-drift counting below local_count's >=96-cell gate "
               "(HOW_IT_WORKS #9); gated DP counting target"),
    Case("drift_nn_big", 128, 72, 14,
         synth.steps_squeeze(128, 5.13, frac=0.30, factor=0.85), 5.13,
         tol=1,
         xfail_fast="fast-mode 2-way consensus may adopt modal counts "
                    "under drift (content-sensitive)", strict=False),
    Case("drift_bicub_big", 112, 64, 15,
         synth.steps_squeeze(112, 6.7, frac=0.35, factor=0.86), 6.7,
         method="bicubic", tol=2,
         xfail="drift integration is content-sensitive on smooth upscales "
               "(baseline 113-116 vs true 112 across seeds)", strict=False),
]


@pytest.fixture(scope="session")
def built_cases():
    return {c.name: c.build() for c in CASES}
