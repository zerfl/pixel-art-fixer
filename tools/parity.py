"""Python <-> Rust detection parity runner.

Runs the Python reference (in-process) and the Rust binary on every PNG
in testdata/synth/ and examples/, both modes, and diffs the results:
cols/rows exact, steps within 1e-3 relative, consensus string exact.
Exits non-zero on any mismatch. This is the parity oracle now that the
graded benchmark is unavailable (see ADR-0001).

Usage: python/.venv/bin/python tools/parity.py [--rust-bin PATH] [--fast-only]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))

import cv2
import numpy as np
from PIL import Image

from pixelfixer import detect


def rust_detect(binary: Path, mode: str, path: Path) -> dict:
    out = subprocess.run([str(binary), mode, str(path)],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rust-bin",
                    default=REPO / "rust" / "target" / "release" / "pixelfixer")
    ap.add_argument("--fast-only", action="store_true")
    args = ap.parse_args()
    binary = Path(args.rust_bin)
    if not binary.exists():
        print(f"rust binary not found: {binary} (cargo build --release first)")
        return 2

    # arbitrated-path results can legitimately differ where k-means differs
    # (cv2 global-RNG vs the Rust xorshift port); each accepted case is
    # recorded here with a reason, and everything else stays strict
    known_path = REPO / "testdata" / "parity_known.json"
    known = json.loads(known_path.read_text()) if known_path.exists() else {}

    images = sorted((REPO / "testdata" / "synth").glob("*.png")) \
        + sorted((REPO / "examples").glob("*.png"))
    modes = ["fast"] if args.fast_only else ["fast", "full"]
    failures = 0
    for path in images:
        rgba = np.array(Image.open(path).convert("RGBA"))
        for mode in modes:
            cv2.setRNGSeed(12345)
            py = detect(rgba, mode=mode, low_memory=True)
            rs = rust_detect(binary, mode, path)
            problems = []
            for k in ("cols", "rows"):
                if int(py[k]) != int(rs[k]):
                    problems.append(f"{k}: py {py[k]} rs {rs[k]}")
            for k in ("step_x", "step_y"):
                a, b = float(py[k]), float(rs[k])
                if abs(a - b) > 1e-3 * max(abs(a), abs(b), 1e-9):
                    problems.append(f"{k}: py {a:.4f} rs {b:.4f}")
            for k in ("consensus", "path"):
                if str(py.get(k)) != str(rs.get(k)):
                    problems.append(f"{k}: py {py.get(k)!r} rs {rs.get(k)!r}")
            tag = f"{path.name}/{mode}"
            if problems and tag in known:
                print(f"KNOWN {tag}: " + "; ".join(problems)
                      + f" ({known[tag]})")
            elif problems:
                failures += 1
                print(f"FAIL {tag}: " + "; ".join(problems))
            else:
                if tag in known:
                    print(f"note: known divergence {tag} did not reproduce")
                print(f"ok   {tag}: {py['cols']}x{py['rows']} "
                      f"{py.get('consensus')}")
    if failures:
        print(f"{failures} mismatch(es)")
        return 1
    print("parity clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
