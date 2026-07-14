from __future__ import annotations

import numpy as np
import pytest

from pixelfixer import detect

from conftest import CASES


def _octave_free(got: int, true: int) -> bool:
    """The answer must not sit within 2% of double or half the truth."""
    for f in (2.0, 0.5):
        if abs(got - f * true) <= max(1.0, 0.02 * f * true):
            return False
    return True


@pytest.mark.parametrize("mode", ["full", "fast"])
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_detect(case, mode, built_cases):
    _, fake = built_cases[case.name]
    r = detect(fake, mode=mode, low_memory=True)

    err_c = abs(r["cols"] - case.cols)
    err_r = abs(r["rows"] - case.rows)
    tol = case.tol if mode == "full" else max(case.tol, 2)
    reason = case.xfail_reason(mode)

    try:
        assert _octave_free(r["cols"], case.cols), \
            f"{case.name}/{mode}: cols {r['cols']} is an octave of {case.cols}"
        assert _octave_free(r["rows"], case.rows), \
            f"{case.name}/{mode}: rows {r['rows']} is an octave of {case.rows}"
        assert err_c <= tol and err_r <= tol, \
            (f"{case.name}/{mode}: got {r['cols']}x{r['rows']}, "
             f"true {case.cols}x{case.rows} (tol {tol}, consensus "
             f"{r.get('consensus')})")
    except AssertionError:
        if reason:
            pytest.xfail(reason)
        raise
    if reason and case.strict:
        pytest.fail(f"XPASS {case.name}/{mode}: now passes - remove the "
                    f"xfail marker ({reason})")
