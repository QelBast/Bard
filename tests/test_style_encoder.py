from random import Random

import numpy as np
import pytest

from bard.personal import Personal
from bard.style_encoder import Expression, decode, describe, encode, weights


def features(reverse=False):
    rows = np.zeros((32 * 16, 5))
    for bar in range(32):
        k = bar * 16
        rows[k : k + 16 : 4, 0] = 65 + 2 * (bar % 4)
        rows[k : k + 16 : 4, 1] = 1
        rows[k : k + 16 : 4, 2] = 1
        rows[k + 2 : k + 16 : 4, 3] = 1
        rows[k : k + 16, 4] = 32 - bar if reverse else bar + 1
    return describe(rows)


def test_temporal_contrast():
    a, b = features(), features(True)
    assert a[0][10] > 0 and a[0][11] < 0
    assert a[0][4] < a[0][7]
    assert a[0][9] == 1
    x = encode([a])
    assert x == encode([a, a])
    assert len(x["code"]) == 12
    assert sum(w.size + b.size for w, b in weights()) == 2144
    y = encode([b])
    assert y["code"] != x["code"]
    assert decode(x)[12] < decode(x)[19] and decode(y)[12] > decode(y)[19]


def test_controls_and_inactive_groups():
    style = encode([features()])
    phr = Expression(style, 1, 0, 0)
    assert phr.energy(0, 64) == 0
    assert phr.recall > 16 and phr.voice(1, 0, 50, True) == 0
    assert phr.voice(0, 3, 80, False) > phr.voice(0, 0, 80, False)
    link = Expression(style, 0, 1, 0)
    assert link.voice(1, 0, 50, True) < link.voice(1, 0, 50, False)
    hits = [[True] + [False] * 7 for _ in range(16)]
    changed = link.arrange(hits, 0, 64, Random(1))
    assert any(h[4] for h in changed)
    assert not any(h[4] for h in hits)
    assert link.recall == 16
    assert Expression(style, 0, 0, 1).energy(0, 64) < 0


def test_absent_evidence_and_invalid_profile():
    rows = np.zeros((64, 5))
    assert encode([describe(rows)]) is None
    rows[::4, 0] = 70
    data = encode([describe(rows)])
    assert not np.any(decode(data)[10:])
    with pytest.raises(ValueError):
        decode(dict(data, code=[0] * 11))
    with pytest.raises(ValueError):
        Expression(data, 1.1, 0, 0)


def test_legacy_profile():
    old = dict(
        version=1,
        intervals=[0] * 25,
        roots=[0] * 12,
        moves=[0] * 12,
        active=[0] * 8,
        groove=[[0] * 16] * 8,
    )
    assert Personal(old, 1, 1, 1, [1, 1, 1]).expression is None
    assert Personal(dict(old, encoder=encode([features()])), 1, 1, 1, [0, 0, 0]).expression is None
