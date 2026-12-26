import numpy as np
import pytest

from bard import synth38 as s
from bard.core import Note, Project, Track
from bard.live import Engine
from bard.producer_audio import mix_for


def make(mode="auto", width=72, space=32):
    doc = {
        "tracks": [{}, {"role": "lead"}, {"role": "chords"}, {"role": "pad"}],
        "pinned": [2],
        "studio_mix": {"3": {"instrument": "sample"}},
    }
    report = {}
    s.design(doc, report, mode, width, space, {"lead": [0.5] * 16}, 75)
    return doc, report


def test_patches():
    doc, r = make()
    assert r["synth38"]["voices"] == {"lead": "reference"}
    assert all("curves" not in t for t in doc["tracks"][2:])
    assert make("classic")[1] == {}
    assert make("warm") != make("bright")
    for bad in [{"lead": [np.nan] * 16}, {"bass": [0] * 16}, {"pad": [1] * 17}]:
        with pytest.raises(ValueError):
            s.validate(bad)


def audio(width, space):
    doc, _ = make(width=width, space=space)
    song = Project(
        480,
        [
            Track("meta", events=[dict(type="set_tempo", time=0, tempo=500000)]),
            Track("lead", [Note(0, 170, 62, 110)], role="lead"),
        ],
    )
    engine = Engine(song, {"1": mix_for(doc)["1"]})

    def blocks():
        return np.concatenate([engine.pull(1024) for _ in range(32)])

    engine.seek(0)
    out = blocks()
    engine.seek(0)
    np.testing.assert_allclose(blocks(), out, atol=1e-6)
    return out


def test_stereo_and_tail():
    mono = audio(0, 0)
    np.testing.assert_allclose(mono[:, 0], mono[:, 1], atol=1e-6)
    wet = audio(90, 65)
    assert np.std(wet[:, 0] - wet[:, 1]) > 0.001
    assert not mono[-4096:].any() and wet[-4096:].std() > 1e-6


@pytest.mark.parametrize("role", ["lead", "pad", "chords"])
def test_split_voice(role):
    t = np.arange(4096) / 44100

    def run(x):
        return s.voice(role, (0.2,) * 16, 70, x, 0.07, 44100, 0.72)

    y = run(t)
    assert np.isfinite(y).all() and np.max(abs(y)) > 0
    np.testing.assert_allclose(y[:, 199:], run(t[199:]))
