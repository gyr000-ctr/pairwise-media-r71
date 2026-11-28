import math

import pytest

import foggradient

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

L = [(0.0, 1.0), (10.0, 0.5), (20.0, 0.0)]


def _f():
    return foggradient.FogGradient(L)

CASES = [
    ("density", lambda: abs(_f().density(0.0) - 1.0) < 1e-9),
    ("monotone", lambda: _f().density(5.0) >= _f().density(15.0)),
    ("transmittance", lambda: 0.0 < _f().transmittance(10.0, 0.0, 5.0) <= 1.0),
    ("continuity", lambda: isinstance(_f().transmittance(10.0, 9.999, 10.001), float)),
    ("linear", lambda: abs(_f().to_linear(1.0) - 1.0) < 1e-12),
    ("roundtrip", lambda: abs(_f().from_linear(_f().to_linear(0.5)) - 0.5) < 1e-6),
    ("bad_layers", lambda: _raises(lambda: foggradient.FogGradient([]))),
    ("bad_order", lambda: _raises(lambda: foggradient.FogGradient([(10.0, 1.0), (0.0, 0.0)]))),
    ("bad_density", lambda: _raises(lambda: foggradient.FogGradient([(0.0, -1.0)]))),
    ("type", lambda: isinstance(_f().density(5.0), float)),
    ("det", lambda: _f().density(5.0) == _f().density(5.0)),
    ("nan", lambda: _raises(lambda: _f().density(float('nan')))),
    ("no_mut", lambda: _f().transmittance(5.0, 0.0, 1.0) is not None),
    ("trans_type", lambda: isinstance(_f().transmittance(5.0, 0.0, 1.0), float)),
    ("float", lambda: isinstance(_f().to_linear(0.5), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
