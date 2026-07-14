from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from pixelfixer.api import process

REPO = Path(__file__).resolve().parents[2]
GOLDENS = Path(__file__).parent / "goldens"


def _load(name):
    with open(GOLDENS / name) as f:
        return json.load(f)


@pytest.mark.golden
@pytest.mark.parametrize("name", sorted(
    p.name for p in (REPO / "examples").glob("*.png")))
def test_example_golden(name):
    """Behavior pin, not accuracy: regenerate via tools/gen_goldens.py
    when a change to these values is deliberate."""
    detect_g = _load("examples_detect.json")[name]
    recon_g = _load("examples_recon.json")[name]

    r = process((REPO / "examples" / name).read_bytes(),
                low_memory=True, return_png=False)
    arr = r["array"]

    assert r["cols"] == detect_g["cols"]
    assert r["rows"] == detect_g["rows"]
    assert r["step_x"] == pytest.approx(detect_g["step_x"], abs=1e-4)
    assert r["step_y"] == pytest.approx(detect_g["step_y"], abs=1e-4)
    assert r["consensus"] == detect_g["consensus"]
    assert r["confidence"] == detect_g["confidence"]
    assert list(arr.shape) == recon_g["shape"]
    assert hashlib.sha256(arr.tobytes()).hexdigest() == recon_g["sha256"]


@pytest.mark.golden
def test_low_memory_equivalence():
    """cv2.kmeans reads a process-global RNG; low_memory=False builds race
    in threads. This documents that counts still agree (ADR-0001)."""
    import cv2
    name = sorted((REPO / "examples").glob("*.png"))[0]
    cv2.setRNGSeed(12345)
    a = process(name.read_bytes(), low_memory=True, return_png=False)
    cv2.setRNGSeed(12345)
    b = process(name.read_bytes(), low_memory=False, return_png=False)
    assert (a["cols"], a["rows"]) == (b["cols"], b["rows"])
