import copy
import json

import numpy as np
import pytest

from bard import groove51 as groove
from bard.core import Note, Project, Track
from trainer.groove51 import dataset


def example():
    s = Project(480, [Track(str(i)) for i in range(12)])
    for b in range(8):
        for i, pitch, ticks in [
            (1, 36, [0, 1440]),
            (2, 38, [960]),
            (3, 42, range(0, 1920, 240)),
            (8, 72, [0, 960]),
        ]:
            for tick in ticks:
                t = b * 1920 + tick
                s.tracks[i].notes.append(Note(t, t + 60, pitch, 88, 9 if i < 5 else 3))
    s.tracks[8].role = "lead"
    r = dict(
        settings=dict(genre="trap", groove51=100, palette51=80, synth_mode="auto"),
        sections=[dict(name="Drop", first_bar=1, bars=8)],
        chart=[[0, 4, 7]] * 8,
    )
    return s, r


def test_reproducible():
    a, r = example()
    b, d = copy.deepcopy((a, r))
    for song, report in [(a, r), (b, d)]:
        groove.apply(song, report, 18)
    assert a == b and r == d
    assert len(r["relay51"]) == 2 and r["groove51"]["rolls"] == 4 and r["groove51"]["ghosts"] == 4
    assert a.tracks[6].notes and a.tracks[10].notes
    for t in a.tracks:
        assert all(0 <= n.start < n.end <= 8 * 1920 for n in t.notes)
        assert all(x.end <= y.start for x, y in zip(t.notes, t.notes[1:]))


def test_exclusions():
    s, r = example()
    before = copy.deepcopy(s)
    r["settings"]["legacy50"] = True
    groove.apply(s, r, 1)
    assert s == before
    r["settings"]["legacy50"] = False
    r.update(pinned=[2, 3], hook_composer=dict(manual=True))
    groove.apply(s, r, 1)
    assert s == before


def test_palette(tmp_path):
    s, r = example()
    p = tmp_path / "song.bard"
    s.save(p)
    a = json.loads(p.read_bytes())
    b = copy.deepcopy(a)
    groove.palette(s, a, r, 1)
    groove.palette(s, b, r, 2)
    curves = a["tracks"][8]["curves"]
    assert curves != b["tracks"][8]["curves"]
    assert all(0 <= point["value"] <= 1 for lane in curves.values() for point in lane)
    r["synth38"] = dict(voices={"lead": "reference"})
    original = json.loads(p.read_bytes())
    groove.palette(s, original, r, 2)
    assert "curves" not in original["tracks"][8]


def test_network_and_input(tmp_path):
    x = groove.features("trap", 1, {0, 9}, {0, 12})
    result = groove.predict(groove.load(), x)
    assert result.shape == (48, 4) and np.isfinite(result).all()
    assert (result[:, :2] >= 0).all() and (result[:, :2] <= 1).all()
    p = tmp_path / "bad.bardgroove"
    p.write_text('{"schema":"bard.groove/1","weights":[]}')
    with pytest.raises(ValueError):
        groove.load(p)
    with pytest.raises(ValueError):
        dataset(tmp_path)
