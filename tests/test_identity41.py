from copy import deepcopy

import numpy as np

from bard.bass import features
from bard.core import Note, Project, Track
from bard.genres import rhythm
from bard.identity41 import shape


def test_trap_pocket():
    rng = np.random.default_rng(1)
    kicks = set()
    for b in range(4):
        (kick, snare, hats, _, bass), gate = rhythm("trap", "Drop", b, 8, False, rng)
        assert 24 in snare and any(j % 3 for j in hats)
        assert 0 in bass and bass <= kick and gate > 20
        kicks.add(tuple(sorted(kick)))
    assert len(kicks) == 4
    assert len(features("trap", [], False)) == 9


def test_identity_protection_and_amount():
    notes = [Note(j * 240, j * 240 + 225, 74 + j % 5, 90) for j in range(32)]
    song = Project(480, [Track(str(i), notes.copy()) for i in range(12)])

    def apply(key, power, manual=False):
        copy = deepcopy(song)
        shape(copy, {"sections": [{"name": "Verse", "bars": 4}]}, key, 36, power, [7], manual)
        return [t.notes for t in copy.tracks]

    a = apply("trap", 100)
    assert a == apply("trap", 100)
    assert a[7] == notes and a[8] != apply("trap", 0)[8]
    assert apply("trap", 100, True)[8] == notes == apply("trance", 100)[8]
    assert len(a[6]) < len(notes) and len(a[9]) < len(notes)
    assert all(x.start < x.end <= y.start for x, y in zip(a[8], a[8][1:]))
    assert (
        len(
            {
                tuple(n.start for n in apply(k, 65)[8])
                for k in [
                    "trap",
                    "dubstep",
                    "brostep",
                    "brazilian-phonk",
                    "riddim-dubstep",
                    "melodic-dubstep",
                ]
            }
        )
        == 6
    )
