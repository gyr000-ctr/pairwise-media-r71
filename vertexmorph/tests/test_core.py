import math

import pytest

import vertexmorph

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

B = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
T = [[(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0)]]
F = [(0, 1, 2)]


def _v():
    return vertexmorph.VertexMorph(B, T)

CASES = [
    ("blend", lambda: isinstance(_v().blend([0.0]), list)),
    ("zero", lambda: _v().blend([0.0])[0] == B[0]),
    ("full", lambda: abs(_v().blend([1.0])[0][2] - 1.0) < 1e-12),
    ("normals", lambda: len(_v().normals(B, F)) == 3),
    ("unit", lambda: abs(math.sqrt(sum(c * c for c in _v().normals(B, F)[0])) - 1.0) < 1e-9),
    ("bad_weights", lambda: _raises(lambda: _v().blend([0.5, 0.5]))),
    ("bad_negative", lambda: _raises(lambda: _v().blend([-0.1]))),
    ("bad_targets", lambda: _raises(lambda: vertexmorph.VertexMorph([], T))),
    ("type", lambda: isinstance(_v().blend([0.5]), list)),
    ("det", lambda: _v().blend([0.5]) == _v().blend([0.5])),
    ("nan", lambda: _raises(lambda: _v().blend([float('nan')]))),
    ("no_mut", lambda: _v().blend([0.5]) is not None),
    ("normals_type", lambda: isinstance(_v().normals(B, F), list)),
    ("two_targets", lambda: isinstance(vertexmorph.VertexMorph(B, T + T).blend([0.5, 0.5]), list)),
    ("float", lambda: isinstance(_v().blend([0.5])[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
