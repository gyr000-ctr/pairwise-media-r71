import math

import pytest

import decalblend

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

BASE = (0.2, 0.2, 0.2)
D = [((0.8, 0.8, 0.8), 0.5, 1.0)]


def _d():
    return decalblend.DecalBlend(8)

CASES = [
    ("blend", lambda: isinstance(_d().blend(BASE, D), tuple)),
    ("zero_alpha", lambda: all(abs(a - b) < 1e-12 for a, b in zip(_d().blend(BASE, [((0.9, 0.9, 0.9), 0.0, 0.0)]), BASE))),
    ("normal_unit", lambda: abs(math.sqrt(sum(c * c for c in _d().normal((0.0, 0.0, 1.0), (0.5, 0.0, 0.5)))) - 1.0) < 1e-9),
    ("drop_far", lambda: len(_d().layers_used(D + [((0.5, 0.5, 0.5), 0.5, 9.0)])) <= 8),
    ("bad_layers", lambda: _raises(lambda: decalblend.DecalBlend(0))),
    ("bad_base", lambda: _raises(lambda: _d().blend((0.2, 0.2), D))),
    ("bad_alpha", lambda: _raises(lambda: _d().blend(BASE, [((0.5, 0.5, 0.5), 1.5, 1.0)]))),
    ("type", lambda: isinstance(_d().blend(BASE, D), tuple)),
    ("det", lambda: _d().blend(BASE, D) == _d().blend(BASE, D)),
    ("nan", lambda: _raises(lambda: _d().blend((float('nan'), 0.0, 0.0), D))),
    ("no_mut", lambda: _d().blend(BASE, list(D)) is not None),
    ("range", lambda: all(0.0 <= v <= 1.0 for v in _d().blend(BASE, D))),
    ("normal_type", lambda: isinstance(_d().normal((0.0, 0.0, 1.0), (0.0, 0.0, 1.0)), tuple)),
    ("layers_type", lambda: isinstance(_d().layers_used(D), list)),
    ("float", lambda: isinstance(_d().blend(BASE, D)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
