import json
from types import SimpleNamespace

import numpy as np
import pytest

from bard import evolution49 as evo
from bard.core import Note, Project, Track
from trainer.evolution49 import pairs


def fixture():
    parts = [Track(str(i)) for i in range(12)]
    for i in (1, 3, 5, 8):
        parts[i].notes = [
            Note(b * 1920 + t, b * 1920 + t + 100, 60 + b % 3, 80)
            for b in range(16)
            for t in (0, 960, 1440)
        ]
    song = Project(480, parts)
    report = dict(
        settings={},
        chart=[[0, 4, 7]] * 16,
        sections=[
            dict(name=name, first_bar=b, bars=4)
            for b, name in zip([1, 5, 9, 13], ["Drop", "Verse", "Drop", "Verse"])
        ],
    )
    args = SimpleNamespace(
        genre="trap",
        context=None,
        legacy46=False,
        legacy47=False,
        legacy48=False,
        drop_mode="auto",
        evolution="fast",
        evolution_profile=None,
    )
    return song, report, args


def test_fast():
    song, r, a = fixture()
    result = evo.choose(song, r, a)
    info = r["evolution49"]
    assert info["similar_bars"] and info["recalls"] and info["answers"]
    assert all(v["audio"] is None for v in info["scores"].values())
    assert result.tracks[10].notes and not song.tracks[10].notes
    for t in result.tracks:
        assert all(0 <= n.start < n.end <= 16 * 1920 for n in t.notes)
        assert all(left.end <= right.start for left, right in zip(t.notes, t.notes[1:]))


def test_protected():
    song, r, a = fixture()
    r.update(pinned=[1, 5], hook_composer=dict(manual=True))
    result = evo.choose(song, r, a)
    for i in [1, 5, 8, 10, 11]:
        assert song.tracks[i] == result.tracks[i]
    assert result.tracks[3] != song.tracks[3]
    a.legacy48 = True
    assert evo.choose(song, {}, a) is song


def test_audio_choice(monkeypatch):
    song, r, a = fixture()
    a.evolution = "auto"
    scores = iter([0, 100])
    monkeypatch.setattr(evo, "audition", lambda *args: next(scores))
    monkeypatch.setattr(evo, "predict", lambda *args: 1.0)
    evo.choose(song, r, a)
    assert r["evolution49"]["selected"] == "break"
    assert r["evolution49"]["audition_bar"] == 9


def test_profile(tmp_path):
    data = json.loads(evo.DEFAULT.read_bytes())
    data["weights"][0][0][0] = float("inf")
    path = tmp_path / "bad.bardevo"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        evo.load(path)


def test_discontinuous_training():
    y = np.ones(288)
    rows = [(np.ones(297), y, None)] * 4
    assert pairs(rows, "trap")
    rows[2] = (np.zeros(297), y, None)
    assert not pairs(rows, "trap")
