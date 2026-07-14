from __future__ import annotations

import numpy as np

from pixelfixer import lattice


def comb(extent, bounds, seed=0):
    """Cut-energy profile: unit spikes at boundary positions over a small
    noise floor (profile[c] = energy of a cut between c-1 and c)."""
    rng = np.random.default_rng(seed)
    prof = rng.uniform(0, 0.08, extent + 1)
    for b in bounds:
        p = int(round(b))
        if 1 <= p <= extent - 1:
            prof[p] = 1.0
    return prof


def test_solve_axis_clean_exact():
    bounds = np.arange(1, 20) * 10 + 3
    cuts = lattice.solve_axis(comb(200, bounds), 10.0, 3.0, 200, 20)
    assert cuts is not None
    assert cuts[0] == 0 and cuts[-1] == 200
    assert np.array_equal(cuts[1:-1], bounds)


def test_solve_axis_jittered_tracks_peaks():
    rng = np.random.default_rng(5)
    bounds = np.arange(1, 20) * 10 + rng.integers(-2, 3, 19)
    cuts = lattice.solve_axis(comb(200, bounds), 10.0, 0.0, 200, 20)
    assert cuts is not None and len(cuts) == 21
    assert np.all(np.diff(cuts) > 0)
    assert np.abs(np.sort(cuts[1:-1]) - np.sort(bounds)).max() <= 4


def test_solve_axis_contract_violation_returns_none():
    # more cells than positions: the chain must collapse, and the caller's
    # output dimensions must never change
    assert lattice.solve_axis(comb(20, [5, 10, 15]), 1.0, 0.0, 20, 30) is None


def test_solve_axis_single_cell():
    cuts = lattice.solve_axis(comb(40, [20]), 40.0, 0.0, 40, 1)
    assert cuts is not None and np.array_equal(cuts, [0, 40])


def test_count_cells_confirms_uniform_count():
    # jitter of +-2 on a step of 10 puts the spacing CV near 0.2 by itself
    for seed, jitter, cv_max in ((0, 0, 0.05), (7, 2, 0.25)):
        rng = np.random.default_rng(seed)
        bounds = np.arange(1, 40) * 10
        if jitter:
            bounds = bounds + rng.integers(-jitter, jitter + 1, len(bounds))
        count, ez, cv = lattice.count_cells(comb(400, bounds, seed), 10.0,
                                            0.0, 400)
        assert count == 40.0
        assert ez > 2.0
        assert cv < cv_max


def test_chain_energy_z_discriminates_step():
    rng = np.random.default_rng(9)
    bounds = np.arange(1, 20) * 10 + rng.integers(-1, 2, 19)
    prof = comb(200, bounds, seed=9)
    z_true = lattice.chain_energy_z(prof, 10.0, 0.0)
    assert z_true > 2.0
    assert z_true > lattice.chain_energy_z(prof, 7.3, 0.0) + 2.0
    assert z_true > lattice.chain_energy_z(prof, 15.0, 0.0) + 2.0


def test_comb_phase_recovers_phase():
    bounds = np.arange(0, 20) * 10 + 3
    ph, strength = lattice.comb_phase(comb(203, bounds), 10.0)
    assert strength > 1.35
    assert min(abs(ph - 3.0), abs(ph - 13.0) % 10) < 0.5
