# pixelfixer (Rust)

The native core of the [Pixel Art Fixer](../README.md): one dependency-free
binary, built for servers and batch jobs. It is a line-faithful port of the
[Python reference](../python/) and produces the same answers, 11-24x faster at
2.5-4x lower memory.

## Build

Requires a stable Rust toolchain. No system libraries, no OpenCV, nothing to
`apt install`. It builds the same on Linux, macOS, Windows, and ARM.

```bash
cargo build --release        # -> target/release/pixelfixer
```

Dependencies (pure Rust): `image`, `rustfft`, `rayon`, `serde`.

## Commands

```bash
# detect + reconstruct, writing the fixed image (mode defaults to full;
# "snap" enables the optional Oklab palette snap)
pixelfixer process    <image> <out.png> [full|fast] [snap]

# detection only, one JSON line per image
pixelfixer full       <image...>
pixelfixer fast       <image...>

# reconstruct with a known grid
pixelfixer recon      <image> <step_x> <step_y> <cols> <rows> <out.png>

# single channels, for debugging
pixelfixer autocorr   <image...>
pixelfixer runlengths <image...>
pixelfixer selfsim    <image...>
```

`process` prints one JSON line:

```json
{"file": "input.png", "cols": 104, "rows": 138, "step_x": 10.44,
 "step_y": 10.49, "consensus": "fast:ac+rl(S)", "mode": "full",
 "detect_s": 0.19, "recon_s": 0.11, "peak_rss_mb": 147.6}
```

## Performance

Measured on an AMD 5800X, a fresh process per image:

- Typical 256-512 px inputs: 0.1-0.3 s.
- Worst-case 4 MP arbitrated images: about 1.5 s.
- Peak memory: roughly 50-170 MB per running job.

One process handles one image using all cores (rayon). For a busy endpoint, run
requests through a small job queue, or cap threads with `RAYON_NUM_THREADS` and
run a few processes in parallel.

## Parity with the reference

Parity is enforced by `tools/parity.py` (repo root): it runs both
implementations over every committed synthetic fixture (`testdata/synth/`,
ground truth known by construction) and every example image, in both modes,
comparing counts exactly, steps to 1e-3 relative, and the decision-path
strings verbatim. The one accepted divergence is recorded with its reason in
`testdata/parity_known.json`: on frog.png's arbitrated path the
distillability quantization uses cv2 k-means in Python and this crate's
deterministic xorshift port, shifting one axis by two rows. Reconstruction
is pixel-exact against the reference on identical grids (spot-checked over
fixtures and examples), except with the opt-in palette snap: its k-means has
the same cv2-vs-xorshift caveat, so snapped output is deterministic but not
bit-exact across implementations (no parity impact — the runner compares
detection fields only, and no parity caller enables snap). See
`docs/adr/0001` for the verification policy.

The algorithm is documented in full in
[`../docs/HOW_IT_WORKS.md`](../docs/HOW_IT_WORKS.md).
