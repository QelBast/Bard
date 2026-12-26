import json

import numpy as np
import pytest

from bard import punch50
from bard.core import Note, Project, Track
from trainer.punch50 import dataset


def case():
    tracks = [Track(str(i)) for i in range(6)]
    tracks[1].notes = [Note(i, i + 60, 36, 120, 9) for i in (0, 960)]
    tracks[5].notes = [Note(i, i + 180, 35, 92) for i in (0, 480, 960, 1920)]
    r = dict(
        settings=dict(genre="hard-trap", bass50=85, drums50=88),
        sections=[dict(name="Drop", first_bar=1, bars=2)],
        chart=[[0, 4, 7]] * 2,
        evolution49=dict(rests=[[1440, 1920]]),
    )
    return Project(480, tracks), r


def test_performance():
    song, r = case()
    lanes = punch50.apply(song, r)
    bend = lanes[5]["bend39"]
    assert bend[-1]["value"] == 0.5 and max(p["value"] for p in bend) > 0.7
    assert all(0 <= p["value"] <= 1 for p in bend)
    assert all(n.velocity <= 127 for n in song.tracks[1].notes)
    assert song.tracks[5].notes[2].end <= 1440
    assert song.tracks[5].notes[0].velocity > song.tracks[5].notes[1].velocity


def test_locked_and_legacy():
    s, r = case()
    r["pinned"] = [1, 5]
    before = [t.notes.copy() for t in s.tracks]
    lanes = punch50.apply(s, r)
    assert 1 not in lanes and 5 not in lanes and [t.notes for t in s.tracks] == before
    r["settings"]["legacy49"] = True
    assert punch50.apply(s, r) == {}


def test_profile(tmp_path):
    params = punch50.load()
    assert 0 < float(punch50.predict(params, [[0] * 10])[0, 0]) < 1
    data = json.loads(punch50.DEFAULT.read_bytes())
    data["weights"][1][0] = float("nan")
    p = tmp_path / "bad.bardpunch"
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        punch50.load(p)
    with pytest.raises(ValueError):
        dataset(tmp_path)


def test_transient():
    t = np.arange(4000) / 44100
    x = 0.15 * np.sin(2 * np.pi * 70 * t)
    y = punch50.transient(x, t, 1, True)
    assert np.std(y[:500]) > np.std(x[:500])
    np.testing.assert_allclose(y[400:], punch50.transient(x[400:], t[400:], 1, True))
    np.testing.assert_allclose(x, punch50.color(x, t, 40, 0.15, t, 0))
    np.testing.assert_allclose(x, punch50.transient(x, t, 0, True))
