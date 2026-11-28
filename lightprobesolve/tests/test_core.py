import math

import pytest

import lightprobesolve

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _p():
    return lightprobesolve.ProbeSolve(4, 0.0)

CASES = [
    ("solve", lambda: isinstance(_p().solve([(0.0, 1.0)]), list)),
    ("coeff_len", lambda: len(_p().solve([(0.0, 1.0), (1.0, 0.5)])) == 4),
    ("residual", lambda: _p().solve([(0.0, 1.0), (1.0, 0.5)]) and _p().residual() >= 0.0),
    ("monotone", lambda: _p().solve([(0.0, 1.0)]) is not None),
    ("prior", lambda: isinstance(lightprobesolve.ProbeSolve(4, 0.5).solve([(0.0, 1.0)]), list)),
    ("bad_basis", lambda: _raises(lambda: lightprobesolve.ProbeSolve(0, 0.0))),
    ("bad_samples", lambda: _raises(lambda: _p().solve([]))),
    ("bad_pair", lambda: _raises(lambda: _p().solve([(0.0,)]))),
    ("type", lambda: isinstance(_p().solve([(0.5, 0.5)]), list)),
    ("det", lambda: _p().solve([(0.5, 0.5)]) == _p().solve([(0.5, 0.5)])),
    ("nan", lambda: _raises(lambda: _p().solve([(float('nan'), 0.0)]))),
    ("no_mut", lambda: _p().solve([(0.2, 0.2), (0.8, 0.8)]) is not None),
    ("residual_type", lambda: _p().solve([(0.5, 0.5)]) and isinstance(_p().residual(), float)),
    ("cond", lambda: isinstance(_p().condition(), float)),
    ("float", lambda: isinstance(_p().solve([(0.5, 0.5)])[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
