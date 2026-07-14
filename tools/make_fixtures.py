"""Generate committed synthetic fixtures for the parity runner.

Writes testdata/synth/<case>.png + manifest.json (construction truth).
JPEG-degraded cases are committed post-decode so Pillow-version encoder
drift cannot change the bytes two implementations are compared on.

Usage: python/.venv/bin/python tools/make_fixtures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python" / "tests"))

from PIL import Image

from conftest import CASES


def main() -> None:
    out_dir = REPO / "testdata" / "synth"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for case in CASES:
        _, fake = case.build()
        Image.fromarray(fake).save(out_dir / f"{case.name}.png")
        manifest[case.name] = {
            "cols": case.cols, "rows": case.rows, "tol": case.tol,
        }
        print(f"{case.name}: {fake.shape[1]}x{fake.shape[0]} "
              f"(true {case.cols}x{case.rows})")
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    print("wrote", out_dir / "manifest.json")


if __name__ == "__main__":
    main()
