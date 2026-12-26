import numpy as np
import pytest

from bard.core import Note
from bard.generate import Sampler, generate, quartet
from bard.tokens import VOCAB


class Fake:
    def reset(self):
        pass

    def push(self, _):
        return {k: np.zeros(VOCAB[k]) for k in ("pitch", "velocity", "duration")}


def make(source, parts, start, stop, seed=10):
    return generate(source, Fake(), Sampler(seed, 1, 8, 0.92), parts, start, stop, "normal")


def test_generation():
    p = quartet(8, 96)
    result = make(p, [1, 2, 3, 4], 0, 8)
    assert make(p, [1, 2, 3, 4], 0, 8) == result
    assert not p.tracks[1].notes
    for t in result.tracks[1:]:
        assert t.notes[0].start == 0 and t.notes[-1].end == 8 * 1920
        assert all(a.end == b.start for a, b in zip(t.notes, t.notes[1:]))
    edited = make(result, [3], 2, 6, 73)
    for i, t in enumerate(edited.tracks):
        if i != 3:
            assert t == result.tracks[i]

    def outside(project):
        return [n for n in project.tracks[3].notes if not 3840 <= n.start < 11520]

    assert outside(result) == outside(edited)
    assert edited != result


def test_carry():
    p = quartet(2, 100)
    held = Note(1900, 2130, 67, 80)
    p.tracks[1].notes = [held]
    updated = make(p, [1], 1, 2)
    assert updated.tracks[1].notes[0] == held
    assert updated.tracks[1].notes[1].start >= held.end


def test_selection_and_sampling():
    with pytest.raises(ValueError):
        make(quartet(2, 100), [2], 1, 3)
    with pytest.raises(ValueError):
        Sampler(1, 0, 3, 1)
    assert Sampler(1, 1, 1, 1).draw(np.arange(10), [1, 2, 3], [0, 0, 0]) == 3
