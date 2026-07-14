"""Regenerate golden snapshots of current behavior on examples/*.png.

Goldens pin behavior, not accuracy: any diff after a change is a
deliberate, reviewed decision. Detection runs full mode with
low_memory=True and a seeded cv2 RNG so results are order-independent
(cv2.kmeans reads a process-global RNG; see ADR-0001). Reconstruction is
hashed as the raw output array, never PNG bytes.

Usage: python/.venv/bin/python tools/gen_goldens.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))

import cv2

from pixelfixer.api import process


def main() -> None:
    goldens_dir = REPO / "python" / "tests" / "goldens"
    goldens_dir.mkdir(parents=True, exist_ok=True)
    detect_g = {}
    recon_g = {}
    for png in sorted((REPO / "examples").glob("*.png")):
        cv2.setRNGSeed(12345)
        r = process(png.read_bytes(), low_memory=True, return_png=False)
        arr = r.pop("array")
        detect_g[png.name] = {
            "cols": r["cols"], "rows": r["rows"],
            "step_x": r["step_x"], "step_y": r["step_y"],
            "consensus": r["consensus"], "confidence": r["confidence"],
        }
        recon_g[png.name] = {
            "shape": list(arr.shape),
            "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
        }
        print(f"{png.name}: {r['cols']}x{r['rows']} "
              f"{r['consensus']} ({r['confidence']})")
    with open(goldens_dir / "examples_detect.json", "w") as f:
        json.dump(detect_g, f, indent=1, sort_keys=True)
    with open(goldens_dir / "examples_recon.json", "w") as f:
        json.dump(recon_g, f, indent=1, sort_keys=True)
    print("wrote goldens to", goldens_dir)


if __name__ == "__main__":
    main()
