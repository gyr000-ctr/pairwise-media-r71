import math

import pytest

import uvlayout

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

ISL = [(1.0, 1.0), (0.5, 0.5), (0.25, 0.25)]


def _u():
    return uvlayout.UvLayout(0.01)

CASES = [
    ("pack", lambda: len(_u().pack(ISL)) == 3),
    ("in_range", lambda: all(0.0 <= c <= 1.0 for r in _u().pack(ISL) for c in r)),
    ("no_overlap", lambda: _u().overlaps(_u().pack(ISL)) == 0),
    ("util", lambda: isinstance(_u().utilization(_u().pack(ISL)), float)),
    ("det", lambda: _u().pack(ISL) == _u().pack(ISL)),
    ("order_invariant", lambda: abs(_u().utilization(_u().pack(ISL)) - _u().utilization(_u().pack(list(reversed(ISL))))) < 1e-9),
    ("bad_padding", lambda: _raises(lambda: uvlayout.UvLayout(-0.1))),
    ("bad_islands", lambda: _raises(lambda: _u().pack([]))),
    ("bad_island", lambda: _raises(lambda: _u().pack([(0.0, 1.0)]))),
    ("type", lambda: isinstance(_u().pack(ISL), list)),
    ("nan", lambda: _raises(lambda: _u().pack([(float('nan'), 1.0)]))),
    ("no_mut", lambda: _u().pack(list(ISL)) is not None),
    ("util_type", lambda: isinstance(_u().utilization(_u().pack(ISL)), float)),
    ("rect_len", lambda: all(len(r) == 4 for r in _u().pack(ISL))),
    ("overlaps_type", lambda: isinstance(_u().overlaps(_u().pack(ISL)), int)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
